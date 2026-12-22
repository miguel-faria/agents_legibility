#! /usr/bin/env python
"""
End-to-end MAPPO baseline for Overcooked, trained on JaxMARL's OvercookedV2 (through dl_envs.overcooked_v2_jax.OvercookedV2Jax): the
Overcooked counterpart of train_lb_mappo_jax.py.

A leader that sees the recipe (agent 0) and recurrent followers that do not are trained together with a centralised, goal-aware critic on
the team reward: the delivery reward plus a weight times OvercookedV2's shaped rewards, the weight going linearly from --shaped-reward to
--shaped-reward-final over --shaped-reward-steps environment steps (constant by default; a --restart starts the schedule again). The
recipe is random at each reset, an episode succeeds after --objectives correct deliveries (default 1). See overcooked_jax_mappo_common.py
for the observations and episode rules, mappo_jax_common.py for the algorithm and mappo_jax_training.py for the training loop and the shared
arguments. --goal-access selects the variant: leader (the baseline), both (the followers also see the recipe: full-information ceiling),
none (no actor sees it: lower bound).

--legible trains a legible leader on the probability of the true recipe given its action, computed from the frozen best leader of the
--reference variant already trained for the same layout (--reward, --beta, --legibility-temp), with its own critic; the followers keep the
team reward. It stops if that model is missing, and uses the team reward in layouts with a single recipe. The reference must act
differently for each recipe: in layouts where the leader cannot handle the recipe's ingredients (e.g. grounded_coord_simple) an informed
team leaves the recipe to the follower, and the reward says little.

Tests start from random agent positions (inside their room) and directions unless --fixed-test-positions, and their returns use the final
weight of the shaped rewards.

Models: models/overcooked_mappo[_informed|_blind|_legible]_jax/<layout>[_r<recipes>][_view<k>]/<n>-agents/{<seed>/<timestamp>,best}/,
	files mappo_{leader,follower,critic}.model (and mappo_leader_critic.model with --legible), mappo_config.yaml and mappo.checkpoint.
Performances: data/performances/overcooked/train_performances_mappo[_informed|_blind|_legible]_jax.yaml,
	<layout>[_r<recipes>][_view<k>] -> <n>-agents -> best test success rate.
--recipes replaces the layout's recipes with a custom list (e.g. --recipes 0,0,1 0,1,1 1,1,1), stored under <layout>_r<recipes> (e.g. _r001-011-111).
"""

import argparse

from jaxmarl.environments.overcooked_v2 import overcooked_v2_layouts
from trainers.lb_jax_common import check_positive, configure_jax
from trainers.mappo_jax_training import VARIANT_SUFFIX, MAPPOTask, add_mappo_args, check_mappo_args, run_training, setup_dirs, variant_name
from trainers.overcooked_jax_common import add_recipes_arg, check_cnn_fits, layout_key, make_envs, obs_storage_dtype
from trainers.overcooked_jax_mappo_common import SequentialRecipesEnv
from pathlib import Path
from typing import Optional, Sequence


def args_parser(argv=None):
	parser = argparse.ArgumentParser(description='Train the end-to-end MAPPO baseline (leader that sees the recipe, recurrent followers that do not) for '
	                                             'OvercookedV2 with a vectorised pure-JAX training loop')
	add_mappo_args(parser, 'Correct deliveries in an episode, with a new recipe after each one (default: 1)')

	# Environment parameters
	parser.add_argument('--layout', dest='layout', type=str, required=True, choices=sorted(overcooked_v2_layouts.keys()), help='OvercookedV2 layout')
	add_recipes_arg(parser)
	parser.add_argument('--steps-episode', dest='max_steps', type=int, default=400, help='Maximum number of steps an episode can take')
	parser.add_argument('--agent-view-size', dest='agent_view_size', type=int, default=None, help='Radius of the observation window (full grid by default)')
	parser.add_argument('--shaped-reward', dest='shaped_reward_scale', type=float, default=1.0, help='Initial weight of OvercookedV2\'s shaped rewards')
	parser.add_argument('--shaped-reward-final', dest='shaped_reward_final', type=float, default=None,
	                    help='Weight of the shaped rewards after --shaped-reward-steps environment steps (default: the initial weight)')
	parser.add_argument('--shaped-reward-steps', dest='shaped_reward_steps', type=int, default=0,
	                    help='Environment steps over which the weight goes linearly to --shaped-reward-final (0: constant weight)')
	parser.add_argument('--negative-rewards', dest='negative_rewards', action='store_true', help='Negative rewards for wrong deliveries and useless pot placements')
	parser.add_argument('--start-cooking-interaction', dest='start_cooking_interaction', action='store_true',
	                    help='Pots start cooking only when an agent interacts with them (otherwise as soon as they are full)')
	parser.add_argument('--random-agent-positions', dest='random_agent_positions', action='store_true',
	                    help='Random agent positions (inside their room) and directions at each reset, in training and tests')
	parser.add_argument('--fixed-test-positions', dest='fixed_test_positions', action='store_true',
	                    help='Test from the layout\'s start positions when training from them (greedy tests of a recipe are then the same episode)')
	return parser.parse_args(argv)


def config_path(layout: str, agent_view_size: Optional[int], n_agents: int, recipes: Optional[Sequence[Sequence[int]]] = None) -> Path:
	return Path(layout_key(layout, agent_view_size, recipes)) / ('%d-agents' % n_agents)


def model_dir_name(variant: str) -> str:
	"""variant: one of GOAL_ACCESS, or LEGIBLE for the teams with a legible leader."""
	return 'overcooked_mappo%s_jax' % VARIANT_SUFFIX[variant]


def perf_file_name(variant: str) -> str:
	return 'train_performances_mappo%s_jax.yaml' % VARIANT_SUFFIX[variant]


def main(argv=None):
	args = args_parser(argv)
	variant = variant_name(args)
	n_objectives = args.n_objectives if args.n_objectives > 0 else 1
	shaped_final = args.shaped_reward_scale if args.shaped_reward_final is None else args.shaped_reward_final

	error = check_mappo_args(args) or check_positive(steps_episode=args.max_steps, **({} if args.agent_view_size is None else {'agent_view_size': args.agent_view_size}))
	if not error and args.shaped_reward_steps < 0:
		error = '--shaped-reward-steps must not be negative'
	if not error and shaped_final != args.shaped_reward_scale and args.shaped_reward_steps == 0:
		error = '--shaped-reward-final needs --shaped-reward-steps (the number of environment steps to reach it)'
	if error:
		print(error)
		return

	configure_jax(args.fraction, args.use_gpu)
	dirs = setup_dirs(args)
	_, data_dir, models_dir = dirs
	try:
		env, test_env = make_envs(args.layout, args.max_steps, args.agent_view_size, None, 0.0, args.negative_rewards, args.start_cooking_interaction,
		                          args.random_agent_positions, not args.fixed_test_positions, recipes=args.recipes)
	except ValueError as e:
		print(e)
		return
	if env.n_agents < 2:
		print('Layout %s has a single agent, MAPPO needs a leader and a follower' % args.layout)
		return
	layout_idx = layout_key(args.layout, args.agent_view_size, args.recipes)
	task = MAPPOTask(
			title='Overcooked', project='overcooked-mappo',
			log_name='train_overcooked_mappo%s_jax_%s_%d-agents' % (VARIANT_SUFFIX[variant], layout_idx, env.n_agents),
			run_name='mappo-%s-%s-%da' % (variant, layout_idx, env.n_agents), tracker_panel=layout_idx,
			seq_env=SequentialRecipesEnv(env, n_objectives, args.goal_access, args.shaped_reward_scale, shaped_final, args.shaped_reward_steps, args.n_envs),
			test_seq_env=SequentialRecipesEnv(test_env, n_objectives, args.goal_access, shaped_final),
			n_episode_goals=env.n_goals,
			config_dir=lambda name: models_dir / model_dir_name(name) / config_path(args.layout, args.agent_view_size, env.n_agents, args.recipes),
			perf_file=data_dir / 'performances' / 'overcooked' / perf_file_name(variant),
			perf_keys=[layout_idx, '%d-agents' % env.n_agents],
			model_config={'layout': args.layout, 'agent_view_size': args.agent_view_size, 'n_agents': env.n_agents, 'recipes': env.recipes.tolist(),
			              'max_steps': args.max_steps, 'start_cooking_interaction': args.start_cooking_interaction, 'negative_rewards': args.negative_rewards,
			              'random_agent_positions': args.random_agent_positions, 'shaped_reward': args.shaped_reward_scale,
			              'shaped_reward_final': shaped_final, 'shaped_reward_steps': args.shaped_reward_steps},
			reference_keys=('layout', 'recipes', 'agent_view_size', 'n_agents', 'start_cooking_interaction'),
			obs_dtype=obs_storage_dtype(), goal_name=lambda goal: 'recipe %d' % goal, render=env.render_text,
			tracker_config={"layout": args.layout, "recipes": env.recipes.tolist(), "agent_view_size": args.agent_view_size, "agents": env.n_agents,
			                "shaped_reward": args.shaped_reward_scale, "shaped_reward_final": shaped_final, "shaped_reward_steps": args.shaped_reward_steps})
	run_training(args, task, dirs, lambda cnn_properties: check_cnn_fits(env.obs_shape, cnn_properties))


if __name__ == '__main__':
	main()
