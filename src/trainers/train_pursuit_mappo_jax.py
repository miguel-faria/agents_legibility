#! /usr/bin/env python
"""
End-to-end MAPPO baseline for Pursuit, trained on the pure-JAX environment (dl_envs.pursuit_jax): the Pursuit counterpart of
train_lb_mappo_jax.py.

A goal-conditioned leader (hunter 0) and goal-free recurrent followers are trained together with a centralised, goal-aware critic on the
shared task reward only. Episodes have consecutive target preys, as the legible-collaboration evaluation, until --objectives targets are
caught (default: preys - 1, the number the evaluation plays). See pursuit_jax_mappo_common.py for the observations and episode rules,
mappo_jax_common.py for the algorithm and mappo_jax_training.py for the training loop and the shared arguments. --goal-access selects the
variant: leader (the baseline), both (the followers also see the target: full-information ceiling), none (no actor sees it: lower bound).

--legible trains a legible leader on the probability of the true target given its action, computed from the frozen best leader of the
--reference variant already trained for the same configuration (--reward, --beta, --legibility-temp), with its own critic; the followers
keep the task reward. It stops if that model is missing, and uses the task reward with a single prey.

Models: models/pursuit_mappo[_informed|_blind|_legible]_jax/<rows>x<cols>-field/<n>-hunters/<prey>-prey/<n>-preys/{<seed>/<timestamp>,best}/,
	files mappo_{leader,follower,critic}.model (and mappo_leader_critic.model with --legible), mappo_config.yaml and mappo.checkpoint.
Performances: data/performances/pursuit/train_performances_mappo[_informed|_blind|_legible]_<prey>_jax.yaml,
	field -> <n>-hunters -> <n>-preys -> best test success rate.
"""

import argparse

from trainers.lb_jax_common import check_positive, parse_field, configure_jax
from trainers.mappo_jax_training import VARIANT_SUFFIX, MAPPOTask, add_mappo_args, check_mappo_args, run_training, setup_dirs, variant_name
from trainers.pursuit_jax_common import make_envs, obs_storage_dtype
from trainers.pursuit_jax_mappo_common import SequentialPreysEnv
from pathlib import Path
from typing import Tuple


def args_parser(argv=None):
	parser = argparse.ArgumentParser(description='Train the end-to-end MAPPO baseline (goal-aware leader, goal-free recurrent followers) for Pursuit '
	                                             'with a vectorised pure-JAX training loop')
	add_mappo_args(parser, 'Targets to catch in an episode (default: preys - 1, at least 1, as the legible-collaboration evaluation)')

	# Environment parameters
	parser.add_argument('--n-hunters', dest='n_hunters', type=int, required=True, help='Number of hunters (hunter 0 is the leader)')
	parser.add_argument('--n-preys', dest='n_preys', type=int, required=True, help='Number of preys at the start of each episode')
	parser.add_argument('--prey-type', dest='prey_type', type=str, required=True, choices=['idle', 'greedy', 'random'], help='Type of prey in the environment')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--n-hunters-catch', dest='require_catch', type=int, required=True, help='Minimum number of hunters required to catch a prey')
	parser.add_argument('--catch-reward', dest='catch_reward', type=float, default=5.0, help='Reward of each hunter that catches the target')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps an episode can take')
	return parser.parse_args(argv)


def config_path(field_size: Tuple[int, int], n_hunters: int, prey_type: str, n_preys: int) -> Path:
	return Path('%dx%d-field' % field_size) / ('%d-hunters' % n_hunters) / ('%s-prey' % prey_type) / ('%d-preys' % n_preys)


def model_dir_name(variant: str) -> str:
	"""variant: one of GOAL_ACCESS, or LEGIBLE for the teams with a legible leader."""
	return 'pursuit_mappo%s_jax' % VARIANT_SUFFIX[variant]


def perf_file_name(variant: str, prey_type: str) -> str:
	return 'train_performances_mappo%s_%s_jax.yaml' % (VARIANT_SUFFIX[variant], prey_type)


def main(argv=None):
	args = args_parser(argv)
	n_hunters, n_preys, prey_type = args.n_hunters, args.n_preys, args.prey_type
	variant = variant_name(args)
	n_objectives = args.n_objectives if args.n_objectives > 0 else max(n_preys - 1, 1)

	error = check_mappo_args(args) or check_positive(n_preys=n_preys, steps_episode=args.max_steps)
	if not error and n_hunters < 2:
		error = '--n-hunters must be at least 2 (a leader and a follower)'
	if not error and not 1 <= args.require_catch <= min(4, n_hunters):
		error = '--n-hunters-catch must be between 1 and the number of hunters (at most 4), got %d' % args.require_catch
	if not error and n_objectives > n_preys:
		error = '--objectives (%d) cannot exceed --n-preys (%d)' % (n_objectives, n_preys)
	if error:
		print(error)
		return

	configure_jax(args.fraction, args.use_gpu)
	field_size, sight = parse_field(args.field_lengths)
	dirs = setup_dirs(args)
	_, data_dir, models_dir = dirs
	field_idx = '%dx%d' % field_size
	env, test_env = make_envs(n_hunters, prey_type, n_preys, field_size, sight, args.require_catch, args.max_steps, args.catch_reward, args.use_cnn)
	task = MAPPOTask(
			title='Pursuit', project='pursuit-mappo',
			log_name='train_pursuit_mappo%s_jax_%s-field_%d-hunters_%d-%s-preys' % (VARIANT_SUFFIX[variant], field_idx, n_hunters, n_preys, prey_type),
			run_name='mappo-%s-l%s-%dh-%dp-%s' % (variant, field_idx, n_hunters, n_preys, prey_type),
			tracker_panel='l%s-%dp' % (field_idx, n_preys),
			seq_env=SequentialPreysEnv(env, n_objectives, args.goal_access), test_seq_env=SequentialPreysEnv(test_env, n_objectives, args.goal_access),
			n_episode_goals=n_preys,
			config_dir=lambda name: models_dir / model_dir_name(name) / config_path(field_size, n_hunters, prey_type, n_preys),
			perf_file=data_dir / 'performances' / 'pursuit' / perf_file_name(variant, prey_type),
			perf_keys=[field_idx, '%d-hunters' % n_hunters, '%d-preys' % n_preys],
			model_config={'field_size': list(field_size), 'n_agents': n_hunters, 'n_preys': n_preys, 'prey_type': prey_type, 'n_catch': args.require_catch,
			              'catch_reward': args.catch_reward, 'max_steps': args.max_steps},
			reference_keys=('field_size', 'n_agents', 'n_preys', 'prey_type', 'n_catch'),
			obs_dtype=obs_storage_dtype(field_size), goal_name=lambda goal: 'prey %d' % goal, render=env.render_text,
			tracker_config={"field": field_idx, "hunters": n_hunters, "preys": n_preys, "prey_type": prey_type, "n_catch": args.require_catch})
	run_training(args, task, dirs)


if __name__ == '__main__':
	main()
