#! /usr/bin/env python
"""
Collaboration evaluation of the end-to-end MAPPO pairs of Overcooked (src/trainers/train_overcooked_mappo_jax.py).

Run <n> is fixed by seed RNG_SEED + n: the recipe of every delivery, and the agents' start positions (inside their room) and directions
(the layout's own with --fixed-positions, where the greedy runs of a recipe are all the same). So every pair plays the same runs and their
results can be paired by test_nr; there is no DQN evaluation in Overcooked to pair them with. Every run is played at once by the MAPPO
leader (agent 0) and follower (agent 1). The follower never sees the recipe (unless its models are the 'both' variant), the GRUs start from
zero and actions are greedy (--sample-actions samples them). A run succeeds after --objectives correct deliveries (default 1) and fails at
the step limit. A wrong dish only costs the time it takes, so a pair that does not communicate can still succeed by trying the recipes: look
at the wrong deliveries and the number of steps too.

The team options are described in src/utilities/tests/mappo_collaboration.py. Results go to data/performances/overcooked/
mappo[_informed|_blind|_legible]_<layout>[_r<recipes>][_view<k>]_agents-<N>[_objectives-<n>][_fixed-start]_L<leader>_F[<follower variant>-]<follower>
[_sampled].csv, one row per run: steps, success, correct and wrong deliveries, steps per delivery, and the first recipe. --recipes plays
with the custom recipe list the models were trained with (train_overcooked_mappo_jax.py --recipes).
"""

import argparse
import logging
import numpy as np
import jax
import jax.numpy as jnp

from dl_envs.overcooked_v2_jax import OvercookedV2Jax
from jaxmarl.environments.overcooked_v2.settings import DELIVERY_REWARD
from trainers.mappo_jax_common import MAPPONetworks, SeqState
from trainers.overcooked_jax_common import add_recipes_arg, layout_key
from trainers.overcooked_jax_mappo_common import SequentialRecipesEnv
from trainers.train_overcooked_mappo_jax import config_path, model_dir_name
from utilities.tests.legible_collaboration import RNG_SEED, resolve_dirs, setup_jax
from utilities.tests.mappo_collaboration import (add_pair_arguments, check_pair_arguments, load_checked_team, make_play, pair_goal_access, pair_name,
                                                 run_evaluation, summarize_steps)
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# CSV column -> key in the results of a test run
RESULT_COLUMNS = {'num_steps': 'n_steps', 'success': 'success', 'num_deliveries': 'deliveries', 'num_wrong_deliveries': 'wrong_deliveries',
                  'delivery_steps': 'steps_delivery', 'recipe': 'recipe'}
N_AGENTS = 2


def build_runs(runs: List[int], env: OvercookedV2Jax, n_objectives: int) -> Tuple:
	"""Batched initial states, recipe of each delivery (runs, n_objectives), and keys of the environment's steps."""
	states, recipes, keys = [], [], []
	for run in runs:
		recipes.append(np.random.default_rng(RNG_SEED + run).integers(env.n_goals, size=n_objectives))
		key, key_reset = jax.random.split(jax.random.PRNGKey(RNG_SEED + run))
		states.append(env.reset(key_reset, int(recipes[-1][0]))[1])
		keys.append(key)
	return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *states), jnp.asarray(np.stack(recipes), jnp.int32), jnp.stack(keys)


def make_overcooked_play(seq_env: SequentialRecipesEnv, nets: MAPPONetworks, greedy: bool = True):
	"""
	make_play with the run's sequence of recipes and the wrong deliveries. seq_env must have negative_rewards and no shaped rewards, so that
	the team reward of a step is -DELIVERY_REWARD per wrong delivery (minus the smaller cost of pressing an indicator button).
	"""

	def next_goal(recipes, objectives_done, candidates):
		return recipes[jnp.minimum(objectives_done, recipes.shape[0] - 1)]

	def count(env_state, new_env_state, reward, delivered) -> Dict[str, jax.Array]:
		return {'wrong': jnp.floor((DELIVERY_REWARD * delivered - reward) / DELIVERY_REWARD + 1e-4).astype(jnp.int32)}

	return make_play(seq_env, nets, greedy, next_goal=next_goal, count=count)


def summarize_run(records: Dict[str, np.ndarray], idx: int, recipe: int) -> Dict:
	"""Results of run idx from the per-step records of make_overcooked_play."""
	n_steps, success, steps_delivery = summarize_steps(records, idx)
	return {'n_steps': n_steps, 'success': success, 'deliveries': int(records['picked'][:n_steps, idx].sum()),
	        'wrong_deliveries': int(records['wrong'][:n_steps, idx].sum()), 'steps_delivery': steps_delivery, 'recipe': recipe}


def eval_mappo(runs: List[int], logger: logging.Logger, leader_dir: Path, follower_dir: Path, layout: str, agent_view_size: Optional[int],
               start_cooking_interaction: bool, n_objectives: int, max_steps: int, random_positions: bool, leader_variant: str, follower_variant: str,
               greedy: bool = True, rng_seed: int = RNG_SEED, recipes: Optional[List[List[int]]] = None) -> Dict[int, Dict]:
	"""Results of the given runs, keyed by run number (recipes: custom recipe list, None for the layout's)."""
	env = OvercookedV2Jax(layout, recipes=recipes, max_steps=max_steps, agent_view_size=agent_view_size, shaped_reward_scale=0.0, negative_rewards=True,
	                      start_cooking_interaction=start_cooking_interaction, random_agent_positions=random_positions)
	if env.n_agents != N_AGENTS:
		raise ValueError('The evaluation plays a leader and one follower: layout %s has %d agents' % (layout, env.n_agents))
	seq_env = SequentialRecipesEnv(env, n_objectives, pair_goal_access(leader_variant, follower_variant), shaped_weight=0.0)
	nets, params = load_checked_team(leader_dir, follower_dir, seq_env, leader_variant, follower_variant,
	                                 {'layout': layout, 'recipes': env.recipes.tolist(), 'agent_view_size': agent_view_size, 'n_agents': env.n_agents,
	                                  'start_cooking_interaction': start_cooking_interaction},
	                                 {'n_objectives': n_objectives}, logger)
	states, recipes, keys = build_runs(runs, env, n_objectives)
	states = SeqState(env=states, objectives_done=jnp.zeros(len(runs), jnp.int32))
	play = make_overcooked_play(seq_env, nets, greedy)
	records = jax.device_get(play(params, states, recipes, jax.random.PRNGKey(rng_seed + runs[0]), keys))
	return {run: summarize_run(records, idx, int(recipes[idx, 0])) for idx, run in enumerate(runs)}


def main(argv: Optional[List[str]] = None):
	parser = argparse.ArgumentParser(description='Collaboration evaluation of the Overcooked MAPPO pairs.')
	add_pair_arguments(parser)
	parser.add_argument('--layout', dest='layout', type=str, required=True, help='OvercookedV2 layout')
	add_recipes_arg(parser)
	parser.add_argument('--agent-view-size', dest='agent_view_size', type=int, default=None, help='Radius of the observation window of the models')
	parser.add_argument('--start-cooking-interaction', dest='start_cooking_interaction', action='store_true', help='Pots start cooking only with an interaction')
	parser.add_argument('--objectives', dest='n_objectives', type=int, default=1, help='Correct deliveries of a successful run')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, default=400, help='Maximum number of steps of a run')
	parser.add_argument('--fixed-positions', dest='fixed_positions', action='store_true', help='Start from the layout\'s positions instead of random ones')
	args = parser.parse_args(argv)

	variant, follower_variant, follower_model = check_pair_arguments(parser, args)
	if args.n_objectives < 1:
		parser.error('--objectives must be positive')
	setup_jax(args.fraction, args.gpu)
	log_dir, data_dir, models_dir = resolve_dirs(args)
	greedy = not args.sample_actions
	setting = '%s_agents-%d%s%s' % (layout_key(args.layout, args.agent_view_size, args.recipes), N_AGENTS, '_objectives-%d' % args.n_objectives if args.n_objectives > 1 else '',
	                                '_fixed-start' if args.fixed_positions else '')
	name = pair_name(variant, setting, args.leader_model, follower_model, greedy, follower_variant)
	config_dirs = tuple(models_dir / model_dir_name(role_variant) / config_path(args.layout, args.agent_view_size, N_AGENTS, args.recipes)
	                    for role_variant in (variant, follower_variant))
	runs = list(range(args.start_run, args.nruns))

	def evaluate(leader_dir: Path, follower_dir: Path, logger: logging.Logger) -> Dict[int, Dict]:
		return eval_mappo(runs, logger, leader_dir, follower_dir, args.layout, args.agent_view_size, args.start_cooking_interaction, args.n_objectives,
		                  args.max_steps, not args.fixed_positions, variant, follower_variant, greedy, recipes=args.recipes)

	return run_evaluation(name, 'test_overcooked', config_dirs, args.leader_model, follower_model, runs, evaluate,
	                      data_dir / 'performances' / 'overcooked', log_dir, RESULT_COLUMNS)


if __name__ == '__main__':
	main()
