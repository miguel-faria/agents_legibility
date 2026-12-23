#! /usr/bin/env python
"""
End-to-end MAPPO baseline for cooperative LB-Foraging, trained on the pure-JAX environment (dl_envs.lb_foraging_jax).

A goal-conditioned leader and a goal-free recurrent follower are trained together with a centralised, goal-aware critic on the shared
task reward only (no legibility reward, no hand-coded goal inference). Episodes have consecutive targets, as the legible-collaboration
evaluation, until --objectives targets are picked (default: foods spawned - 1, the number the evaluation plays). See
lb_jax_mappo_common.py for the observations and episode rules, mappo_jax_common.py for the algorithm and mappo_jax_training.py for the
training loop and the arguments shared with the Pursuit and Overcooked trainers. --goal-access selects the variant: leader (the
baseline), both (the follower also sees the target: MAPPO's full-information ceiling), none (no actor sees it: lower bound).

--legible trains a legible leader instead: its reward is the probability of the true target given its action, computed from a frozen
reference leader (GoalLegibilityReward in mappo_jax_common.py; --reward, --beta, --legibility-temp), with its own critic. The follower is
trained along with it on the task reward, without seeing the target. The reference is the best leader already trained for the same
configuration by this trainer, of the --reference variant: both (default; the leader of a team that all sees the target, which has no
reason to signal) or leader (the baseline's). As the DQN legible trainers, it stops if that model is missing, and uses the task reward
when a single food is spawned (there is nothing to tell apart).

Training runs --total-steps environment steps (rounded up to whole updates of --n-envs x --rollout-steps steps), --updates-per-chunk
updates per jitted call, logging between chunks. Each seed's models are then tested on N_TESTS episodes (greedy actions unless
--test-sample) and kept as the best models when they beat the recorded success rate.

Models: models/lb_coop[_mixed]_mappo[_informed|_blind|_legible]_jax[_fixed-obs][_foods-<layout>]/<rows>x<cols>-field/<n>-agents/<n>-foods_<lvl>-food-level/
	<seed>/<timestamp>/ and best/, files mappo_{leader,follower,critic}.model (and mappo_leader_critic.model with --legible),
	mappo_config.yaml and mappo.checkpoint.
Performances: data/performances/lb_foraging/train_performances_mappo[_informed|_blind|_legible]_<n>a[_mixed][_fixed-obs][_foods-<layout>]_jax.yaml,
	field -> <n>-food -> best test success rate.
"""

import argparse

from dl_envs.lb_foraging.food_layouts import DEFAULT_FOOD_LAYOUT, add_food_layout_argument, food_layout_suffix, load_food_locs
from trainers.lb_jax_common import check_positive, parse_field, obs_storage_dtype, make_envs, configure_jax
from trainers.lb_jax_mappo_common import SequentialObjectivesEnv
# noinspection PyUnresolvedReferences
from trainers.mappo_jax_training import (LEGIBLE, N_TESTS, VARIANT_SUFFIX, MAPPOTask, add_mappo_args, check_mappo_args, load_reference, run_training, setup_dirs,
                                         variant_name)
from pathlib import Path


def args_parser(argv=None):
	parser = argparse.ArgumentParser(description='Train the end-to-end MAPPO baseline (goal-aware leader, goal-free recurrent follower) for LB Foraging '
	                                             'with a vectorised pure-JAX training loop')
	add_mappo_args(parser, 'Targets to pick in an episode (default: foods spawned - 1, at least 1, as the legible-collaboration evaluation)')

	# Environment parameters
	parser.add_argument('--nagents', dest='n_agents', type=int, required=True, help='Number of agents in the environment (agent 0 is the leader)')
	parser.add_argument('--obs-layout', dest='obs_layout', type=str, default='legacy', choices=['legacy', 'fixed'],
						help='legacy: observations identical to FoodCOOPLBForaging; fixed: corrected encoding, models and performances stored with a '
						     '"_fixed-obs" suffix')
	parser.add_argument('--player-level', dest='player_level', type=int, required=True, help='Level of the agents collecting food')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--n-food', dest='n_foods', type=int, required=True, help='Number of food items in the field')
	parser.add_argument('--food-level', dest='food_level', type=int, required=True, help='Level of the food items')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps an episode can take')
	parser.add_argument('--n-foods-spawn', dest='n_foods_spawn', type=int, required=True, help='Number of foods spawned in each episode')
	add_food_layout_argument(parser)
	parser.add_argument('--no-force-coop', dest='no_force_coop', action='store_true', help='Flag denoting that the agents do not need to pick all items in full cooperation')
	return parser.parse_args(argv)


def model_dir_name(force_coop: bool, goal_access: str, obs_layout: str, food_layout: str = DEFAULT_FOOD_LAYOUT) -> str:
	"""goal_access: one of GOAL_ACCESS, or LEGIBLE for the teams with a legible leader."""
	return 'lb_coop%s_mappo%s_jax%s' % ('' if force_coop else '_mixed', VARIANT_SUFFIX[goal_access],
	                                      ('' if obs_layout == 'legacy' else '_fixed-obs') + food_layout_suffix(food_layout))


def perf_file_name(n_agents: int, force_coop: bool, goal_access: str, obs_layout: str, food_layout: str = DEFAULT_FOOD_LAYOUT) -> str:
	return 'train_performances_mappo%s_%da%s%s_jax.yaml' % (VARIANT_SUFFIX[goal_access], n_agents, '' if force_coop else '_mixed',
	                                                        ('' if obs_layout == 'legacy' else '_fixed-obs') + food_layout_suffix(food_layout))


def main(argv=None):
	args = args_parser(argv)
	n_agents, n_foods, n_foods_spawn, food_level = args.n_agents, args.n_foods, args.n_foods_spawn, args.food_level
	force_coop = not args.no_force_coop
	obs_layout = args.obs_layout
	variant = variant_name(args)
	n_objectives = args.n_objectives if args.n_objectives > 0 else max(n_foods_spawn - 1, 1)

	error = check_mappo_args(args) or check_positive(n_foods_spawn=n_foods_spawn)
	if not error and n_agents < 2:
		error = '--nagents must be at least 2 (a leader and a follower)'
	if not error and n_foods_spawn > n_foods:
		error = '--n-foods-spawn (%d) cannot exceed --n-food (%d)' % (n_foods_spawn, n_foods)
	if not error and n_objectives > n_foods_spawn:
		error = '--objectives (%d) cannot exceed --n-foods-spawn (%d)' % (n_objectives, n_foods_spawn)
	if error:
		print(error)
		return

	configure_jax(args.fraction, args.use_gpu)
	field_size, sight = parse_field(args.field_lengths)
	dirs = setup_dirs(args)
	_, data_dir, models_dir = dirs
	field_idx = '%dx%d' % field_size
	food_locs = load_food_locs(data_dir, field_size, args.food_layout)
	if len(food_locs) != n_foods:
		print('The JAX environment needs one observation slot per food location: --n-food is %d but the %s layout has %d locations'
		      % (n_foods, field_idx, len(food_locs)))
		return

	env, test_env = make_envs(n_agents, args.player_level, field_size, food_locs, sight, args.max_steps, force_coop, food_level, args.use_cnn, obs_layout)
	config_path = Path('%s-field' % field_idx) / ('%d-agents' % n_agents) / ('%d-foods_%d-food-level' % (n_foods_spawn, food_level))
	task = MAPPOTask(
			title='LB Foraging', project='lb-foraging-mappo',
			log_name='train_lb_coop_mappo%s_jax_%s-field_%d-agents_%d-foods_%d-food-level%s' % (VARIANT_SUFFIX[variant], field_idx, n_agents, n_foods_spawn, food_level,
			                                                                                               food_layout_suffix(args.food_layout)),
			run_name='%smappo-%s-l%s-%df' % ('mixed-' if not force_coop else '', variant, field_idx, n_foods_spawn),
			tracker_panel='l%s-%df' % (field_idx, n_foods_spawn),
			seq_env=SequentialObjectivesEnv(env, n_objectives, args.goal_access), test_seq_env=SequentialObjectivesEnv(test_env, n_objectives, args.goal_access),
			n_episode_goals=n_foods_spawn,
			config_dir=lambda name: models_dir / model_dir_name(force_coop, name, obs_layout, args.food_layout) / config_path,
			perf_file=data_dir / 'performances' / 'lb_foraging' / perf_file_name(n_agents, force_coop, variant, obs_layout, args.food_layout),
			perf_keys=[field_idx, str(n_foods_spawn) + '-food'],
			model_config={'field_size': list(field_size), 'n_agents': n_agents, 'n_foods': n_foods, 'n_foods_spawn': n_foods_spawn, 'food_level': food_level,
			              'player_level': args.player_level, 'max_steps': args.max_steps, 'force_coop': force_coop, 'obs_layout': obs_layout,
			              'food_layout': args.food_layout},
			reference_keys=('field_size', 'n_agents', 'food_level', 'player_level', 'force_coop', 'obs_layout'),
			obs_dtype=obs_storage_dtype(field_size, food_level, args.player_level),
			goal_name=lambda goal: '%dx%d' % tuple(food_locs[goal]), render=env.render_text, reset_arg=n_foods_spawn,
			tracker_config={"field": field_idx, "agents": n_agents, "foods": n_foods, "foods_spawn": n_foods_spawn, "full_cooperation": force_coop,
			                "obs_layout": obs_layout, "food_layout": args.food_layout})
	run_training(args, task, dirs)


if __name__ == '__main__':
	main()
