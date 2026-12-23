#! /usr/bin/env python
"""
Legible-collaboration evaluation of the end-to-end MAPPO pairs of LB-Foraging (src/trainers/train_lb_mappo_jax.py).

Each test run starts from the same configuration as run <n> of tests/test_lb_legible_collaboration.py: the NumPy environment is built
and reset with seed RNG_SEED + n through the same calls, so agents, food levels, spawned foods and the target sequence are the ones the
DQN teams play, and the results can be paired by test_nr. That state is mirrored into the pure-JAX environment the MAPPO models were
trained on (same observations, see tests/test_lb_foraging_jax.py), where every run is played at once (vmap over runs, lax.scan over
steps) by the MAPPO leader (agent 0) and follower (agent 1):
	- the target sequence is the DQN test's: the starting target, then the spawned foods in the order the DQN test would draw them
	  (the next target is the first food of that order still on the field);
	- the run succeeds after foods spawned - 1 targets (the DQN test stops with one food left) and fails at the step limit;
	- the follower never sees the target (unless its models are the 'both' variant), the GRUs start from zero, actions are greedy
	  (--sample-actions samples them); there is no deadlock handling (the MAPPO agents act on their own).

Team: --leader-model and --follower-model select each agent's models ('best' or a training seed, whose latest run is used); a
different follower seed gives cross-play. --legible plays the teams trained with a legible leader (train_lb_mappo_jax.py --legible).
--follower-variant takes the follower from a team of another variant (mixed pair), e.g. --legible --follower-variant baseline plays a
legible leader with a follower trained with a baseline leader; each agent sees the target only if it did in its own training.
Results go to data/performances/lb_foraging/mappo[_informed|_blind|_legible]_field_<F>-<F>_foods-<n>_
agents-<N>[_fixed-obs]_L<leader>_F[<follower variant>-]<follower>[_sampled].csv (the variant only for mixed pairs), one row per run: steps, success, targets picked, wrong foods picked, steps
per target, and the follower's mean distance to the current target and to the leader (shadowing diagnostic). The team options, the checks on
the models and the play loop are shared with the Pursuit and Overcooked evaluations (src/utilities/tests/mappo_collaboration.py).
"""

import argparse
import logging
import numpy as np
import jax
import jax.numpy as jnp

from dl_envs.lb_foraging.food_layouts import add_food_layout_argument, food_layout_suffix, load_food_locs
from dl_envs.lb_foraging.lb_foraging_coop import FoodCOOPLBForaging
from dl_envs.lb_foraging_jax import LBForagingJax
from trainers.lb_jax_mappo_common import MAPPONetworks, SequentialObjectivesEnv, SeqState, load_model_config
# noinspection PyUnresolvedReferences
from trainers.train_lb_mappo_jax import LEGIBLE, model_dir_name
from utilities.tests.legible_collaboration import RNG_SEED, field_size_and_sight, resolve_dirs, setup_jax
# noinspection PyUnresolvedReferences
from utilities.tests.mappo_collaboration import (FOLLOWER_ID, LEADER_ID, NO_PRIORITY as NOT_SPAWNED, add_pair_arguments, check_pair_arguments,
                                                 load_checked_team, make_play as make_goal_play, model_run_dir, pair_goal_access, pair_name,
                                                 run_evaluation, summarize_steps)
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# CSV column -> key in the results of a test run
RESULT_COLUMNS = {'num_steps': 'n_steps', 'success': 'success', 'num_caught_foods': 'caught_foods', 'num_wrong_foods': 'wrong_foods',
                  'food_steps': 'steps_food', 'follower_target_dist': 'follower_target_dist', 'follower_leader_dist': 'follower_leader_dist'}


#####################
### CONFIGURATIONS ###
#####################
def initial_configuration(run: int, n_agents: int, player_level: int, field_size: Tuple[int, int], max_foods: int, sight: int, max_steps: int,
                          foods_lvl: int, food_locs: List[Tuple], n_spawn: int) -> Tuple[FoodCOOPLBForaging, List[Tuple]]:
	"""
	The NumPy environment reset as in run_test_iteration of test_lb_legible_collaboration.py, and the targets in the order that test
	draws them when every pick is the target's.
	"""
	rng_seed = RNG_SEED + run
	env = FoodCOOPLBForaging(n_agents, player_level, field_size, max_foods, sight, max_steps, True, foods_lvl, rng_seed, food_locs,
	                         use_encoding=True, agent_center=True)
	rng_gen = np.random.default_rng(rng_seed)
	spawned_foods = [food_locs[idx] for idx in rng_gen.choice(max_foods, size=n_spawn, replace=False)]
	foods_left = spawned_foods.copy()
	order = [foods_left.pop(rng_gen.integers(n_spawn))]
	env.food_spawn_pos = spawned_foods
	env.n_food_spawn = n_spawn
	env.set_objective(order[0])
	env.spawn_players()
	env.spawn_food(n_spawn, foods_lvl)
	env.reset()
	while foods_left:
		order.append(foods_left.pop(rng_gen.integers(len(foods_left))))
	return env, order


def mirror_state(jax_env: LBForagingJax, env: FoodCOOPLBForaging, food_locs: List[Tuple]):
	"""JAX state equal to the current state of the NumPy environment."""
	food_lvl = np.zeros(len(food_locs), dtype=np.int32)
	food_active = np.zeros(len(food_locs), dtype=bool)
	for food in env.foods:
		idx = food_locs.index(tuple(int(x) for x in food.position))
		food_lvl[idx] = food.level
		food_active[idx] = not food.picked
	return jax_env.make_state(agent_pos=[p.position for p in env.players], agent_lvl=[p.level for p in env.players], food_lvl=food_lvl,
	                          food_active=food_active, objective=food_locs.index(tuple(env.obj_food)), n_spawn=len(env.foods), timestep=env.timestep)


def target_priorities(order: List[Tuple], food_locs: List[Tuple]) -> np.ndarray:
	"""Position of each food location in the target order (NOT_SPAWNED for the others)."""
	priority = np.full(len(food_locs), NOT_SPAWNED, dtype=np.int32)
	for rank, loc in enumerate(order):
		priority[food_locs.index(tuple(loc))] = rank
	return priority


def build_runs(runs: List[int], jax_env: LBForagingJax, food_locs: List[Tuple], **config_kwds):
	"""Batched JAX states and target priorities of the given runs."""
	states, priorities = [], []
	for run in runs:
		env, order = initial_configuration(run, food_locs=food_locs, **config_kwds)
		states.append(mirror_state(jax_env, env, food_locs))
		priorities.append(target_priorities(order, food_locs))
		env.close()
	stack = lambda *xs: jnp.stack(xs)
	return jax.tree_util.tree_map(stack, *states), jnp.asarray(np.stack(priorities))


##################
### EVALUATION ###
##################
def make_play(seq_env: SequentialObjectivesEnv, nets: MAPPONetworks, greedy: bool = True):
	"""
	play(params, states, priorities, key), see make_play of utilities/tests/mappo_collaboration.py. Records: alive, success, picked, other
	foods picked, follower distances to the target and to the leader.
	"""
	food_locs = jnp.asarray(seq_env.env.food_locs)

	def distances(state: SeqState) -> Dict[str, jax.Array]:
		pos = state.env.agent_pos
		return {'target_dist': jnp.abs(pos[FOLLOWER_ID] - food_locs[state.env.objective]).sum(), 'leader_dist': jnp.abs(pos[FOLLOWER_ID] - pos[LEADER_ID]).sum()}

	def count(env_state, new_env_state, reward, picked) -> Dict[str, jax.Array]:
		return {'other_picked': jnp.sum(env_state.food_active & ~new_env_state.food_active) - picked.astype(jnp.int32)}

	return make_goal_play(seq_env, nets, greedy, measure=distances, count=count)


def summarize_run(records: Dict[str, np.ndarray], idx: int) -> Dict:
	"""Results of run idx from the per-step records of make_play."""
	n_steps, success, steps_food = summarize_steps(records, idx)
	return {'n_steps': n_steps, 'success': success, 'caught_foods': int(records['picked'][:n_steps, idx].sum()),
	        'wrong_foods': int(records['other_picked'][:n_steps, idx].sum()), 'steps_food': steps_food,
	        'follower_target_dist': float(records['target_dist'][:n_steps, idx].mean()), 'follower_leader_dist': float(records['leader_dist'][:n_steps, idx].mean())}


def eval_mappo(runs: List[int], logger: logging.Logger, leader_dir: Path, follower_dir: Path, n_agents: int, player_level: int, field_size: Tuple[int, int],
               sight: int, max_foods: int, n_spawn: int, food_locs: List[Tuple], food_level: int, max_steps: int, obs_layout: str, leader_variant: str,
               follower_variant: str, greedy: bool = True, rng_seed: int = RNG_SEED) -> Dict[int, Dict]:
	"""Results of the given runs, keyed by run number."""
	goal_access = pair_goal_access(leader_variant, follower_variant)
	jax_env = LBForagingJax(n_agents, player_level, field_size, food_locs, sight, max_steps, True, food_level,
	                        grid_observation=bool(load_model_config(leader_dir)['cnn']), obs_layout=obs_layout)
	seq_env = SequentialObjectivesEnv(jax_env, max(n_spawn - 1, 1), goal_access)
	nets, params = load_checked_team(leader_dir, follower_dir, seq_env, leader_variant, follower_variant,
	                                 {'field_size': list(field_size), 'n_agents': n_agents, 'food_level': food_level, 'obs_layout': obs_layout},
	                                 {'n_foods_spawn': n_spawn, 'n_objectives': n_spawn - 1}, logger, n_spawn)
	states, priorities = build_runs(runs, jax_env, food_locs, n_agents=n_agents, player_level=player_level, field_size=field_size, max_foods=max_foods,
	                                sight=sight, max_steps=max_steps, foods_lvl=food_level, n_spawn=n_spawn)
	states = SeqState(env=states, objectives_done=jnp.zeros(len(runs), jnp.int32))
	play = make_play(seq_env, nets, greedy)
	records = jax.device_get(play(params, states, priorities, jax.random.PRNGKey(rng_seed + runs[0])))
	return {run: summarize_run(records, idx) for idx, run in enumerate(runs)}


def main(argv: Optional[List[str]] = None):
	parser = argparse.ArgumentParser(description='Legible-collaboration evaluation of the LB-Foraging MAPPO pairs, on the configurations of the DQN tests.')
	add_pair_arguments(parser)
	parser.add_argument('--n-agents', dest='n_agents', type=int, default=2, help='Number of agents (agent 0 is the leader)')
	parser.add_argument('--player-level', dest='player_level', type=int, required=True, help='Level of the agents collecting food')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--n-food', dest='n_foods', type=int, required=True, help='Number of food locations in the field')
	parser.add_argument('--food-level', dest='food_level', type=int, required=True, help='Level of the food items')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps of a run')
	parser.add_argument('--n-foods-spawn', dest='n_foods_spawn', type=int, required=True, help='Number of foods spawned at the start of each run')
	parser.add_argument('--obs-layout', dest='obs_layout', type=str, default='legacy', choices=['legacy', 'fixed'], help='Observation layout of the models')
	add_food_layout_argument(parser)
	parser.add_argument('--no-force-coop', dest='no_force_coop', action='store_true', help='Models of the mixed scenario (lb_coop_mixed_mappo*)')
	args = parser.parse_args(argv)

	variant, follower_variant, follower_model = check_pair_arguments(parser, args)
	if args.n_agents != 2:
		parser.error('The evaluation plays a leader and one follower: --n-agents must be 2')

	setup_jax(args.fraction, args.gpu)
	field = field_size_and_sight(args.field_lengths)
	if field is None:
		return 1
	field_size, sight = field
	log_dir, data_dir, models_dir = resolve_dirs(args)
	food_locs = load_food_locs(data_dir, field_size, args.food_layout)
	if len(food_locs) != args.n_foods:
		parser.error('--n-food is %d but the %dx%d layout has %d food locations' % (args.n_foods, *field_size, len(food_locs)))

	greedy = not args.sample_actions
	name = pair_name(variant, 'field_%d-%d_foods-%d_agents-%d%s' % (*field_size, args.n_foods_spawn, args.n_agents, 
	                                                                          ('' if args.obs_layout == 'legacy' else '_fixed-obs') + food_layout_suffix(args.food_layout)),
	                 args.leader_model, follower_model, greedy, follower_variant)
	config_path = Path('%dx%d-field' % field_size) / ('%d-agents' % args.n_agents) / ('%d-foods_%d-food-level' % (args.n_foods_spawn, args.food_level))
	config_dirs = tuple(models_dir / model_dir_name(not args.no_force_coop, role_variant, args.obs_layout, args.food_layout) / config_path
	                    for role_variant in (variant, follower_variant))
	runs = list(range(args.start_run, args.nruns))

	def evaluate(leader_dir: Path, follower_dir: Path, logger: logging.Logger) -> Dict[int, Dict]:
		return eval_mappo(runs, logger, leader_dir, follower_dir, args.n_agents, args.player_level, field_size, sight, args.n_foods, args.n_foods_spawn,
		                  food_locs, args.food_level, args.max_steps, args.obs_layout, variant, follower_variant, greedy)

	return run_evaluation(name, 'test_lb_coop', config_dirs, args.leader_model, follower_model, runs, evaluate,
	                      data_dir / 'performances' / 'lb_foraging', log_dir, RESULT_COLUMNS)


if __name__ == '__main__':
	main()
