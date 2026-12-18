#! /usr/bin/env python
"""
Legible-collaboration evaluation of the end-to-end MAPPO pairs of Pursuit (src/trainers/train_pursuit_mappo_jax.py).

Run <n> starts as run <n> of tests/test_pursuit_legible_collaboration.py --jax: same PursuitJax reset and step keys (seed RNG_SEED + n),
so the hunters and preys start in the same cells, and the targets come in the order that test draws them (the next target is the first prey
of that order still alive, also after another prey was caught by accident). Results can be paired by test_nr with those of the DQN teams.
Every run is played at once by the MAPPO leader (hunter 0) and follower (hunter 1). The follower never sees the target (unless its models
are the 'both' variant), the GRUs start from zero, actions are greedy (--sample-actions samples them) and there is no deadlock handling or
action coordination (the MAPPO agents act on their own).

A run succeeds after preys - 1 targets and fails at the step limit. The DQN test ends as soon as one prey is left, even if some were not
caught as the target, so compare its num_steps with the num_steps_one_left column (empty when the run timed out with more preys).

The team options are described in src/utilities/tests/mappo_collaboration.py. Results go to data/performances/pursuit/
mappo[_informed|_blind|_legible]_field_<F>-<F>_hunters-<N>_<n>-<type>-preys_L<leader>_F[<follower variant>-]<follower>[_sampled].csv, one
row per run: steps, success, targets caught, other preys caught, steps per target, steps until one prey was left, and the follower's mean
distance to the current target and to the leader (shadowing diagnostic).
"""

import argparse
import logging
import numpy as np
import jax
import jax.numpy as jnp

from dl_envs.pursuit_jax import PursuitJax
from trainers.mappo_jax_common import MAPPONetworks, SeqState, load_model_config
from trainers.pursuit_jax_mappo_common import SequentialPreysEnv
from trainers.train_pursuit_mappo_jax import config_path, model_dir_name
from utilities.tests.legible_collaboration import RNG_SEED, field_size_and_sight, resolve_dirs, setup_jax
from utilities.tests.mappo_collaboration import (FOLLOWER_ID, LEADER_ID, add_pair_arguments, check_pair_arguments, load_checked_team, make_play,
                                                 pair_goal_access, pair_name, run_evaluation, summarize_steps)
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# CSV column -> key in the results of a test run
RESULT_COLUMNS = {'num_steps': 'n_steps', 'success': 'success', 'num_caught_preys': 'caught_preys', 'num_wrong_preys': 'wrong_preys',
                  'prey_steps': 'steps_prey', 'num_steps_one_left': 'steps_one_left', 'follower_target_dist': 'follower_target_dist',
                  'follower_leader_dist': 'follower_leader_dist'}


def target_order(run: int, n_preys: int) -> List[int]:
	"""Preys in the order run_test_iteration_jax of test_pursuit_legible_collaboration.py draws the targets when no other prey is caught."""
	rng_gen = np.random.default_rng(RNG_SEED + run)
	preys_left = list(range(n_preys))
	return [preys_left.pop(rng_gen.integers(len(preys_left))) for _ in range(n_preys)]


def build_runs(runs: List[int], env: PursuitJax) -> Tuple:
	"""Batched initial states, position of each prey in the target order, and keys of the environment's steps."""
	states, priorities, keys = [], [], []
	for run in runs:
		order = target_order(run, env.n_preys)
		key, key_reset = jax.random.split(jax.random.PRNGKey(RNG_SEED + run))
		states.append(env.reset(key_reset, order[0])[1])
		priorities.append(np.argsort(order))
		keys.append(key)
	return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *states), jnp.asarray(np.stack(priorities), jnp.int32), jnp.stack(keys)


def make_pursuit_play(seq_env: SequentialPreysEnv, nets: MAPPONetworks, greedy: bool = True):
	"""make_play with the distances of the follower to the target and to the leader, the other preys caught and the preys left."""

	def distances(state: SeqState) -> Dict[str, jax.Array]:
		pos, target = state.env.hunter_pos, state.env.prey_pos[state.env.target]
		return {'target_dist': jnp.abs(pos[FOLLOWER_ID] - target).sum(), 'leader_dist': jnp.abs(pos[FOLLOWER_ID] - pos[LEADER_ID]).sum()}

	def count(env_state, new_env_state, reward, caught) -> Dict[str, jax.Array]:
		return {'other_caught': jnp.sum(env_state.prey_alive & ~new_env_state.prey_alive) - caught.astype(jnp.int32),
		        'preys_left': jnp.sum(new_env_state.prey_alive)}

	return make_play(seq_env, nets, greedy, measure=distances, count=count)


def summarize_run(records: Dict[str, np.ndarray], idx: int) -> Dict:
	"""Results of run idx from the per-step records of make_pursuit_play."""
	n_steps, success, steps_prey = summarize_steps(records, idx)
	one_left = np.nonzero(records['preys_left'][:n_steps, idx] <= 1)[0]
	return {'n_steps': n_steps, 'success': success, 'caught_preys': int(records['picked'][:n_steps, idx].sum()),
	        'wrong_preys': int(records['other_caught'][:n_steps, idx].sum()), 'steps_prey': steps_prey,
	        'steps_one_left': int(one_left[0]) + 1 if len(one_left) else '',
	        'follower_target_dist': float(records['target_dist'][:n_steps, idx].mean()), 'follower_leader_dist': float(records['leader_dist'][:n_steps, idx].mean())}


def eval_mappo(runs: List[int], logger: logging.Logger, leader_dir: Path, follower_dir: Path, n_hunters: int, n_preys: int, prey_type: str,
               field_size: Tuple[int, int], sight: int, n_catch: int, catch_reward: float, max_steps: int, leader_variant: str, follower_variant: str,
               greedy: bool = True, rng_seed: int = RNG_SEED) -> Dict[int, Dict]:
	"""Results of the given runs, keyed by run number."""
	env = PursuitJax(n_hunters, [prey_type] * n_preys, field_size, sight, n_catch, max_steps, catch_reward,
	                 grid_observation=bool(load_model_config(leader_dir)['cnn']))
	seq_env = SequentialPreysEnv(env, max(n_preys - 1, 1), pair_goal_access(leader_variant, follower_variant))
	nets, params = load_checked_team(leader_dir, follower_dir, seq_env, leader_variant, follower_variant,
	                                 {'field_size': list(field_size), 'n_agents': n_hunters, 'n_preys': n_preys, 'prey_type': prey_type, 'n_catch': n_catch},
	                                 {'n_objectives': seq_env.n_objectives}, logger)
	states, priorities, keys = build_runs(runs, env)
	states = SeqState(env=states, objectives_done=jnp.zeros(len(runs), jnp.int32))
	play = make_pursuit_play(seq_env, nets, greedy)
	records = jax.device_get(play(params, states, priorities, jax.random.PRNGKey(rng_seed + runs[0]), keys))
	return {run: summarize_run(records, idx) for idx, run in enumerate(runs)}


def main(argv: Optional[List[str]] = None):
	parser = argparse.ArgumentParser(description='Legible-collaboration evaluation of the Pursuit MAPPO pairs, on the configurations of the DQN tests (--jax).')
	add_pair_arguments(parser)
	parser.add_argument('--n-hunters', dest='n_hunters', type=int, default=2, help='Number of hunters (hunter 0 is the leader)')
	parser.add_argument('--n-preys', dest='n_preys', type=int, required=True, help='Number of preys at the start of each run')
	parser.add_argument('--prey-type', dest='prey_type', type=str, required=True, choices=['idle', 'greedy', 'random'], help='Type of prey')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--n-hunters-catch', dest='require_catch', type=int, default=2, help='Minimum number of hunters required to catch a prey')
	parser.add_argument('--catch-reward', dest='catch_reward', type=float, default=5.0, help='Catch reward for catching a prey')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps of a run')
	args = parser.parse_args(argv)

	variant, follower_variant, follower_model = check_pair_arguments(parser, args)
	if args.n_hunters != 2:
		parser.error('The evaluation plays a leader and one follower: --n-hunters must be 2')
	if args.n_preys < 2:
		parser.error('--n-preys must be at least 2: with one prey there is no goal to tell')

	setup_jax(args.fraction, args.gpu)
	field = field_size_and_sight(args.field_lengths)
	if field is None:
		return 1
	field_size, sight = field
	log_dir, data_dir, models_dir = resolve_dirs(args)
	greedy = not args.sample_actions
	name = pair_name(variant, 'field_%d-%d_hunters-%d_%d-%s-preys' % (*field_size, args.n_hunters, args.n_preys, args.prey_type), args.leader_model,
	                 follower_model, greedy, follower_variant)
	config_dirs = tuple(models_dir / model_dir_name(role_variant) / config_path(field_size, args.n_hunters, args.prey_type, args.n_preys)
	                    for role_variant in (variant, follower_variant))
	runs = list(range(args.start_run, args.nruns))

	def evaluate(leader_dir: Path, follower_dir: Path, logger: logging.Logger) -> Dict[int, Dict]:
		return eval_mappo(runs, logger, leader_dir, follower_dir, args.n_hunters, args.n_preys, args.prey_type, field_size, sight, args.require_catch,
		                  args.catch_reward, args.max_steps, variant, follower_variant, greedy)

	return run_evaluation(name, 'test_pursuit_coop', config_dirs, args.leader_model, follower_model, runs, evaluate,
	                      data_dir / 'performances' / 'pursuit', log_dir, RESULT_COLUMNS)


if __name__ == '__main__':
	main()
