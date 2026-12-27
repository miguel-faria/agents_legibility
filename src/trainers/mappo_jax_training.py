#! /usr/bin/env python
"""
Training script logic shared by the end-to-end MAPPO trainers (train_lb_mappo_jax.py, train_pursuit_mappo_jax.py,
train_overcooked_mappo_jax.py): command line arguments and their checks, the reference of a legible leader, logging, and the loop over
seeds that trains, tests and stores the models. Each trainer adds its environment's arguments and describes its task in a MAPPOTask.

Training runs --total-steps environment steps (rounded up to whole updates of --n-envs x --rollout-steps steps), --updates-per-chunk
updates per jitted call, logging between chunks. Each seed's models are then tested on N_TESTS episodes (greedy actions unless
--test-sample) and kept as the best models when they beat the recorded success rate.

Curriculum learning: --curriculum starts the team from the models of another one (the optimal team, the best one of the same variant or any
directory) instead of random parameters, after --critic-warmup updates in which only the critics learn.

Files in <models of the configuration>/<seed>/<timestamp>/ and best/: mappo_{leader,follower,critic}.model (and
mappo_leader_critic.model with --legible), mappo_config.yaml and mappo.checkpoint.
"""

import argparse
import gc
import logging
import math
import sys
import time
import numpy as np
import jax
import wandb

from dataclasses import dataclass, field
from dl_utilities.performance_records import read_seed_record, record_seed_result, seed_trained, seeds_to_train
from trainers.lb_jax_common import check_positive, load_architecture, setup_logging
from trainers.mappo_jax_common import (GOAL_ACCESS, LEGIBLE_REWARDS, MODEL_NAME, GoalSequenceEnv, MAPPONetworks, MAPPOConfig, GoalLegibilityReward,
                                       make_optimizer, make_update, make_train_chunk, init_runner, make_evaluate, save_models, load_models,
                                       load_model_config, read_bootstrap_models, bootstrap_params, save_checkpoint, load_checkpoint, summarize_tests, as_reset_arg)
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


RNG_SEED = 13042023
TEST_RNG_SEED = 4072023
N_TESTS = 100
MIN_TRAIN_PERFORMANCE = 0.9
LEGIBLE = 'legible'
VARIANT_SUFFIX = {'leader': '', 'both': '_informed', 'none': '_blind', LEGIBLE: '_legible'}		# goal access, or LEGIBLE
REFERENCES = ('both', 'leader')
OPTIMAL = 'leader'					# variant of the optimal team, trained on the task reward only
CURRICULUMS = ('none', 'optimal', 'best', 'path')


@dataclass
class MAPPOTask:
	"""What the shared training loop needs to know about an environment and its configuration."""
	title: str										# environment name in the log header
	project: str									# wandb project
	log_name: str									# log file name, without timestamp
	run_name: str									# wandb run name, without seed and timestamp
	tracker_panel: str
	seq_env: GoalSequenceEnv
	test_seq_env: GoalSequenceEnv
	n_episode_goals: int							# candidate goals at the start of an episode (the legibility reward needs at least 2)
	config_dir: Callable[[str], Path]				# variant (goal access or LEGIBLE) -> model directory of this configuration
	perf_file: Path
	perf_keys: List[str]
	model_config: Dict								# environment settings stored in mappo_config.yaml
	reference_keys: Sequence[str]					# settings a reference leader must share with this training
	obs_dtype: Any									# storage type of the observations in the rollouts
	goal_name: Callable[[int], str]
	render: Callable								# text of one (non-batched) environment state
	reset_arg: Any = None							# see GoalSequenceEnv.reset_env
	tracker_config: Dict = field(default_factory=dict)	# environment settings logged to wandb


#################
### ARGUMENTS ###
#################
def add_mappo_args(parser: argparse.ArgumentParser, objectives_help: str) -> None:
	"""Arguments shared by the MAPPO trainers."""
	# MAPPO params
	parser.add_argument('--architecture', dest='architecture', type=str, required=True, help='Actor architecture from q_network_architectures.yaml')
	parser.add_argument('--critic-architecture', dest='critic_architecture', type=str, default='', help='Critic architecture (default: --architecture)')
	parser.add_argument('--goal-access', dest='goal_access', type=str, default='leader', choices=GOAL_ACCESS,
						help='Actors that see the goal: leader (baseline), both (full-information ceiling), none (lower bound)')
	parser.add_argument('--gru-size', dest='gru_size', type=int, default=128, help='Hidden size of the recurrent actors')
	parser.add_argument('--leader-gru', dest='leader_gru', action='store_true', help='Make the leader recurrent too (feed-forward by default)')
	parser.add_argument('--no-follower-gru', dest='no_follower_gru', action='store_true', help='Make the follower feed-forward (recurrent by default)')
	parser.add_argument('--cnn', dest='use_cnn', action='store_true', help='Grid observations and convolutional torsos')
	parser.add_argument('--gamma', dest='gamma', type=float, default=0.99, help='Discount factor')
	parser.add_argument('--gae-lambda', dest='gae_lambda', type=float, default=0.95, help='GAE lambda')
	parser.add_argument('--alpha', dest='learn_rate', type=float, default=5e-4, help='Adam learning rate')
	parser.add_argument('--anneal-lr', dest='anneal_lr', action='store_true', help='Decay the learning rate linearly to 0 over training')
	parser.add_argument('--clip-eps', dest='clip_eps', type=float, default=0.2, help='PPO clipping range')
	parser.add_argument('--vf-coef', dest='vf_coef', type=float, default=0.5, help='Value loss coefficient')
	parser.add_argument('--ent-coef', dest='ent_coef', type=float, default=0.01, help='Entropy bonus coefficient at the start of training')
	parser.add_argument('--ent-coef-final', dest='ent_coef_final', type=float, default=0.0, help='Entropy coefficient at the end (linear annealing)')
	parser.add_argument('--max-grad-norm', dest='max_grad_norm', type=float, default=0.5, help='Global gradient norm clipping')
	parser.add_argument('--epochs', dest='epochs', type=int, default=5, help='PPO epochs per update')
	parser.add_argument('--minibatches', dest='minibatches', type=int, default=2, help='Minibatches per epoch (each with n-envs / minibatches whole sequences)')
	parser.add_argument('--no-value-norm', dest='no_value_norm', action='store_true', help='Do not normalise the critic targets')
	parser.add_argument('--gpu', dest='use_gpu', action='store_true', help='Flag that signals the use of gpu for the training')
	parser.add_argument('--tensorboard', dest='use_tensorboard', action='store_true', help='Flag the signals the use of the wandb performance tracker')

	# Legible leader params
	parser.add_argument('--legible', dest='legible', action='store_true', help='Train the leader on the legibility reward (needs --goal-access leader)')
	parser.add_argument('--reward', dest='legible_reward', type=str, default='simple', choices=LEGIBLE_REWARDS,
						help='Legible reward: simple (p), reward (p * task reward) or info (p + task reward), p = P(goal | leader\'s action)')
	parser.add_argument('--beta', dest='beta', type=float, default=1.0, help='Weight of the reference leader\'s log-probabilities in the legibility softmax')
	parser.add_argument('--legibility-temp', dest='temp', type=float, default=1.0, help='Temperature of the legibility softmax')
	parser.add_argument('--reference', dest='reference', type=str, default='both', choices=REFERENCES,
						help='Variant whose best leader gives the probabilities: both (follower sees the goal too) or leader (the baseline)')

	# Curriculum learning params
	parser.add_argument('--curriculum', dest='curriculum', type=str, default='none', choices=CURRICULUMS,
						help='Initial models: none (random), optimal (best team trained on the task reward with --goal-access leader for the same '
						     'configuration), best (best team of the variant to train, to improve it) or path (--curriculum-path)')
	parser.add_argument('--curriculum-path', dest='curriculum_path', type=str, default='',
						help='With --curriculum path: directory with the mappo_*.model files, relative to the models directory or absolute. Layers with '
						     'another shape there (e.g. another layout) start from random parameters')
	parser.add_argument('--critic-warmup', dest='critic_warmup', type=int, default=10,
						help='With --curriculum: first updates in which only the critics are trained, to adapt to the rewards before the actors change')

	# Train parameters
	parser.add_argument('--total-steps', dest='total_steps', type=int, required=True, help='Environment steps of training (rounded up to whole updates)')
	parser.add_argument('--n-envs', dest='n_envs', type=int, default=64, help='Number of environments stepped in parallel with vmap')
	parser.add_argument('--rollout-steps', dest='rollout_steps', type=int, default=128, help='Steps per environment in each rollout (BPTT length)')
	parser.add_argument('--updates-per-chunk', dest='updates_per_chunk', type=int, default=10, help='Updates run in each jitted call (logging between calls)')
	parser.add_argument('--objectives', dest='n_objectives', type=int, default=0,
						help=objectives_help)
	parser.add_argument('--test-sample', dest='test_sample', action='store_true', help='Sample the test actions instead of taking the greedy ones')
	parser.add_argument('--eval-every', dest='eval_every', type=int, default=0, help='Also test the models every this many chunks (0: only at the end)')
	parser.add_argument('--train-performance', dest='min_train_performance', type=float, default=MIN_TRAIN_PERFORMANCE, help='Minimum performance threshold to skip model train')
	parser.add_argument('--restart', dest='restart_train', action='store_true', help='Continue from a mappo.checkpoint (see --restart-info)')
	parser.add_argument('--restart-info', dest='restart_info', type=str, nargs='+', required=False, default=None,
						help='<checkpoint_dir>: directory with mappo.checkpoint, relative to the configuration\'s model directory or absolute')
	parser.add_argument('--debug', dest='debug', action='store_true', help='Log the state of the first environment after each chunk')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
	parser.add_argument('--train-tags', dest='tags', type=str, nargs='+', required=False, default=None, help='Tags for grouping in weights and biases')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='', help='Directory to store trained models, if left blank stored in default location')
	parser.add_argument('--data-dir', dest='data_dir', type=str, default='',
						help='Directory to retrieve data regarding configs and model performances, if left blank using default location')
	parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Directory to store logs, if left blank stored in default location')
	parser.add_argument('--tracker-dir', dest='tracker_dir', type=str, default='', help='Path to the directory to store the tracker data')
	parser.add_argument('--seeds', dest='seeds', nargs='+', type=int, required=False, default=None, help='List of seeds to run the training with.')


def variant_name(args: argparse.Namespace) -> str:
	return LEGIBLE if args.legible else args.goal_access


def check_mappo_args(args: argparse.Namespace) -> Optional[str]:
	"""Error message for invalid values of the shared arguments, None if they are valid."""
	error = check_positive(n_envs=args.n_envs, rollout_steps=args.rollout_steps, updates_per_chunk=args.updates_per_chunk, epochs=args.epochs,
	                       minibatches=args.minibatches, total_steps=args.total_steps)
	if error:
		return error
	if args.n_envs % args.minibatches != 0:
		return '--n-envs (%d) must be a multiple of --minibatches (%d)' % (args.n_envs, args.minibatches)
	if args.gru_size < 1 and (args.leader_gru or not args.no_follower_gru):
		return '--gru-size must be positive for recurrent actors'
	if args.legible and args.goal_access != 'leader':
		return '--legible needs --goal-access leader (got %s)' % args.goal_access
	if args.legible and (args.beta <= 0 or args.temp <= 0):
		return '--beta and --legibility-temp must be positive'
	if args.restart_train and not args.restart_info:
		return '--restart needs --restart-info <checkpoint_dir>'
	if (args.curriculum == 'path') != bool(args.curriculum_path):
		return '--curriculum path and --curriculum-path must be used together'
	if args.curriculum != 'none':
		if args.restart_train:
			return '--curriculum sets the initial models, it cannot be used with --restart'
		n_updates = math.ceil(args.total_steps / (args.n_envs * args.rollout_steps))
		if not 0 <= args.critic_warmup < n_updates:
			return '--critic-warmup (%d) must be between 0 and the number of updates (%d)' % (args.critic_warmup, n_updates)
	return None


def setup_dirs(args: argparse.Namespace) -> Tuple[Path, Path, Path]:
	"""(logs, data, models) directories, created if missing; the repository's by default."""
	home_dir = Path(__file__).parent.parent.parent.absolute()
	dirs = tuple(Path(value) if value != '' else home_dir / name for value, name in ((args.logs_dir, 'logs'), (args.data_dir, 'data'), (args.models_dir, 'models')))
	for directory in dirs:
		Path.mkdir(directory, parents=True, exist_ok=True)
	return dirs


######################
### LEGIBLE LEADER ###
######################
def load_reference(reference_dir: Path, expected: dict, sample_obs):
	"""
	Feed-forward actor and parameters of the leader saved in reference_dir. Raises FileNotFoundError if it is missing and ValueError if
	it was trained for another setting (expected: configuration key -> value).
	"""
	if not (reference_dir / (MODEL_NAME + '_leader.model')).is_file():
		raise FileNotFoundError('Reference leader not found in %s: train it first' % reference_dir)
	config = load_model_config(reference_dir)
	wrong = ['%s (reference %s, training %s)' % (key, config.get(key), value) for key, value in expected.items() if config.get(key) != value]
	if wrong:
		raise ValueError('The reference leader in %s was trained for another setting: %s' % (reference_dir, ', '.join(wrong)))
	nets = MAPPONetworks(config['n_actions'], config['n_layers'], config['layer_sizes'], config['critic_n_layers'], config['critic_layer_sizes'],
	                     config['leader_gru'], config['follower_gru'], config['cnn_properties'] if config['cnn'] else None)
	template = nets.init_params(jax.random.PRNGKey(0), sample_obs)
	return nets.leader, load_models(reference_dir, template, roles=('leader',))['leader']


###########################
### CURRICULUM LEARNING ###
###########################
def curriculum_dir(args: argparse.Namespace, task: MAPPOTask, models_dir: Path) -> Optional[Path]:
	"""Directory of the models the training starts from, None for random parameters."""
	if args.curriculum == 'none':
		return None
	if args.curriculum == 'path':
		return Path(models_dir) / args.curriculum_path		# an absolute path replaces models_dir
	return task.config_dir(OPTIMAL if args.curriculum == 'optimal' else variant_name(args)) / 'best'


def log_chunk(logger, chunk_idx: int, runner, metrics, n_updates: int, start_time: float, use_tracker: bool, tracker_panel: str) -> None:
	valid = ~np.isnan(metrics['pg_loss'])
	if not np.any(valid):
		return
	# Updates skipped after the last one (see make_train_chunk) report NaN: only the valid ones are used
	total = lambda key: float(np.sum(metrics[key][valid]))
	mean = lambda key: float(np.mean(metrics[key][valid]))
	n_done = int(total('episodes_done'))
	if n_done > 0:
		success = total('successes') / n_done
		mean_return = total('return') / n_done
		mean_len = total('length') / n_done
		mean_objectives = total('objectives') / n_done
	else:
		success = mean_return = mean_len = mean_objectives = float('nan')
	logger.info('Chunk %d: updates %d/%d\tenv steps: %d\tepisodes: %d (+%d)\ttrain success: %.3f\tmean return: %.3f\tmean length: %.1f\t'
	            'mean objectives: %.2f\tpg loss: %.4f\tvalue loss: %.4f\tentropy: %.3f\tkl: %.4f\tclip frac: %.3f\telapsed: %.1fs'
	            % (chunk_idx, int(runner.update_idx), n_updates, int(runner.env_steps), int(runner.episodes), n_done, success, mean_return, mean_len,
	               mean_objectives, mean('pg_loss'), mean('value_loss'), mean('entropy'), mean('approx_kl'), mean('clip_frac'), time.time() - start_time))
	legible = 'posterior' in metrics
	if legible:
		logger.info('Chunk %d: legible leader\ttarget posterior: %.3f\treward per step: %.3f\tvalue loss: %.4f'
		            % (chunk_idx, mean('posterior'), mean('leader_reward'), mean('leader_value_loss')))
	if use_tracker:
		data = {
				tracker_panel + "-charts/control/update":                 int(runner.update_idx),
				tracker_panel + "-charts/control/env_steps":              int(runner.env_steps),
				tracker_panel + "-charts/control/episodes":               int(runner.episodes),
				tracker_panel + "-charts/control/ent_coef":               float(metrics['ent_coef'][valid][-1]),
				tracker_panel + "-charts/losses/pg_loss":                 mean('pg_loss'),
				tracker_panel + "-charts/losses/value_loss":              mean('value_loss'),
				tracker_panel + "-charts/losses/entropy":                 mean('entropy'),
				tracker_panel + "-charts/losses/approx_kl":               mean('approx_kl'),
				tracker_panel + "-charts/losses/clip_frac":               mean('clip_frac'),
				tracker_panel + "-charts/performance/value_mean":         mean('value_mean'),
		}
		if legible:
			data.update({
					tracker_panel + "-charts/legibility/target_posterior":  mean('posterior'),
					tracker_panel + "-charts/legibility/reward_per_step":   mean('leader_reward'),
					tracker_panel + "-charts/legibility/value_mean":        mean('leader_value_mean'),
					tracker_panel + "-charts/losses/leader_value_loss":     mean('leader_value_loss'),
			})
		if n_done > 0:
			data.update({
					tracker_panel + "-charts/performance/train_success_rate":  success,
					tracker_panel + "-charts/performance/mean_episode_return": mean_return,
					tracker_panel + "-charts/performance/episodic_length":     mean_len,
					tracker_panel + "-charts/performance/mean_objectives":     mean_objectives,
			})
		wandb.log(data)


def log_tests(logger, success, length, objectives, returns, first_goals, goal_name: Callable[[int], str], n_objectives: int) -> None:
	for i in range(len(success)):
		logger.info('Test %d (first target %s) %s in %d steps, %d/%d objectives, team return %.2f'
		            % (i + 1, goal_name(int(first_goals[i])), 'finished in success' if success[i] else 'timed out', length[i], objectives[i], n_objectives,
		               returns[i]))


################
### TRAINING ###
################
def run_training(args: argparse.Namespace, task: MAPPOTask, dirs: Tuple[Path, Path, Path],
                 check_architecture: Optional[Callable[[List], Optional[str]]] = None) -> None:
	"""
	Train, test and store the models of every seed (see module docstring). check_architecture(cnn_properties): error message when the
	convolutional layers do not fit the environment's observations.
	"""
	log_dir, data_dir, models_dir = dirs
	start_time = datetime.now().strftime("%Y%m%d-%H%M%S")
	tracker_dir = args.tracker_dir if args.tracker_dir != '' else log_dir
	seeds = args.seeds if args.seeds is not None else [RNG_SEED]
	seq_env, tracker_panel = task.seq_env, task.tracker_panel
	n_objectives = seq_env.n_objectives
	goal_access, variant = args.goal_access, variant_name(args)
	use_legibility = args.legible and task.n_episode_goals > 1
	use_cnn, use_tracker = args.use_cnn, args.use_tensorboard
	model_path = task.config_dir(variant)
	# Per-seed record of this configuration and variant (performance_records.record_seed_result)
	train_acc = read_seed_record(task.perf_file, task.perf_keys)

	architectures = {}
	for role, name in (('actor', args.architecture), ('critic', args.critic_architecture or args.architecture)):
		architectures[role] = load_architecture(data_dir, name)
		if architectures[role] is None:
			print('Architecture %s not found in q_network_architectures.yaml' % name)
			return
	n_layers, layer_sizes, cnn_properties = architectures['actor']
	critic_layers, critic_sizes, critic_cnn = architectures['critic']
	if use_cnn and critic_cnn != cnn_properties:
		print('The actor and critic architectures must have the same convolutional layers with --cnn')
		return

	if check_architecture is not None and use_cnn:
		error = check_architecture(cnn_properties)
		if error:
			print(error)
			return

	logger = setup_logging(log_dir / (task.log_name + '_' + start_time + '_log.txt'))
	logger.info('##########################################')
	logger.info('Starting %s JAX MAPPO Train (%s)' % (task.title, variant))
	logger.info('##########################################')
	gc.enable()

	leader_gru = args.gru_size if args.leader_gru else 0
	follower_gru = 0 if args.no_follower_gru else args.gru_size
	nets = MAPPONetworks(seq_env.n_actions, n_layers, layer_sizes, critic_layers, critic_sizes, leader_gru, follower_gru, cnn_properties if use_cnn else None,
	                     legible=use_legibility)
	legibility, ref_params = None, None
	if use_legibility:
		reference_dir = task.config_dir(args.reference) / 'best'
		sample_obs, _ = seq_env.reset(jax.random.PRNGKey(0), as_reset_arg(task.reset_arg))
		expected = dict({key: task.model_config[key] for key in task.reference_keys}, cnn=use_cnn, goal_access=args.reference)
		try:
			reference, ref_params = load_reference(reference_dir, expected, sample_obs)
			legibility = GoalLegibilityReward(seq_env, reference, args.legible_reward, args.beta, args.temp, args.gamma)
		except (FileNotFoundError, ValueError) as error:
			logger.error(str(error))
			print(error)
			return
		logger.info('Legible leader: %s reward, beta %.2f, temperature %.2f, reference leader %s' % (args.legible_reward, args.beta, args.temp, reference_dir))
	elif args.legible:
		logger.info('A single goal is possible: the leader is trained on the task reward')
	initial_dir = curriculum_dir(args, task, models_dir)
	if initial_dir is not None:
		sample_obs, _ = seq_env.reset(jax.random.PRNGKey(0), as_reset_arg(task.reset_arg))
		partial = args.curriculum == 'path'
		try:
			# Read once: with --curriculum best, a seed may replace these files before the next one starts
			template = nets.init_params(jax.random.PRNGKey(0), sample_obs)
			initial_models = read_bootstrap_models(initial_dir, template)
			_, kept = bootstrap_params(initial_models, template, partial)
		except (FileNotFoundError, ValueError) as error:
			logger.error(str(error))
			print(error)
			return
		logger.info('Curriculum learning (%s): starting from the models in %s, actors frozen for %d updates' % (args.curriculum, initial_dir, args.critic_warmup))
		for role, names in kept.items():
			logger.warning('Curriculum learning: random initial values for the %s\'s %s' % (role, ', '.join(names)))
	steps_per_update = args.n_envs * args.rollout_steps
	n_updates = math.ceil(args.total_steps / steps_per_update)
	n_chunks = math.ceil(n_updates / args.updates_per_chunk)
	config = MAPPOConfig(n_envs=args.n_envs, rollout_steps=args.rollout_steps, n_updates=n_updates, epochs=args.epochs, minibatches=args.minibatches,
	                     gamma=args.gamma, gae_lambda=args.gae_lambda, clip_eps=args.clip_eps, vf_coef=args.vf_coef, ent_coef=args.ent_coef,
	                     ent_coef_final=args.ent_coef_final, value_norm=not args.no_value_norm, greedy_tests=not args.test_sample,
	                     critic_warmup=args.critic_warmup if initial_dir is not None else 0)
	tx = make_optimizer(args.learn_rate, args.max_grad_norm, n_updates * args.epochs * args.minibatches if args.anneal_lr else None)
	train_chunk = make_train_chunk(make_update(seq_env, nets, config, task.obs_dtype, legibility), args.updates_per_chunk, n_updates)
	evaluate = make_evaluate(task.test_seq_env, nets, N_TESTS, greedy=not args.test_sample)
	model_config = {
			**task.model_config, 'cnn': use_cnn, 'goal_access': goal_access, 'n_objectives': n_objectives, 'n_actions': seq_env.n_actions,
			'architecture': args.architecture,
			'critic_architecture': args.critic_architecture or args.architecture, 'n_layers': n_layers, 'layer_sizes': list(layer_sizes),
			'critic_n_layers': critic_layers, 'critic_layer_sizes': list(critic_sizes), 'leader_gru': leader_gru, 'follower_gru': follower_gru,
			'cnn_properties': [cnn_properties[0], list(cnn_properties[1]), [list(k) for k in cnn_properties[2]], [list(p) for p in cnn_properties[3]]]
			if use_cnn else None,
			'legible': {'reward': args.legible_reward, 'beta': args.beta, 'temp': args.temp, 'reference': args.reference} if use_legibility else None,
			'curriculum': {'source': args.curriculum, 'models': str(initial_dir), 'critic_warmup': args.critic_warmup} if initial_dir is not None else None,
	}
	logger.info('Observation shape per agent: %s, critic state %s, %d objectives per episode' % (str(seq_env.obs_shape), str(seq_env.state_shape), n_objectives))
	logger.info('%d updates of %d environment steps (%d environments x %d steps), %d per chunk' % (n_updates, steps_per_update, args.n_envs,
	                                                                                                args.rollout_steps, args.updates_per_chunk))

	if not seeds_to_train(train_acc, seeds, args.min_train_performance):
		logger.info('Every seed already reached %.3f, nothing to train' % args.min_train_performance)
		return

	try:
		for seed in seeds:
			if seed_trained(train_acc, seed, args.min_train_performance):
				logger.info('Seed %d already reached %.3f, skipping' % (seed, args.min_train_performance))
				continue
			logger.info('Starting training for seed: %d' % seed)
			wandb_run = wandb.init(
					project=task.project, entity='miguel-faria',
					config={
							**task.tracker_config,
							"objectives": n_objectives,
							"goal_access": goal_access,
							"legible": args.legible,
							"legible_reward": args.legible_reward if use_legibility else None,
							"beta": args.beta if use_legibility else None,
							"legibility_temp": args.temp if use_legibility else None,
							"reference": args.reference if use_legibility else None,
							"curriculum_learning": args.curriculum,
							"curriculum_models": str(initial_dir) if initial_dir is not None else None,
							"critic_warmup": config.critic_warmup,
							"learning_rate": args.learn_rate,
							"discount": args.gamma,
							"gae_lambda": args.gae_lambda,
							"clip_eps": args.clip_eps,
							"ent_coef": args.ent_coef,
							"ent_coef_final": args.ent_coef_final,
							"epochs": args.epochs,
							"minibatches": args.minibatches,
							"architecture": args.architecture,
							"critic_architecture": args.critic_architecture or args.architecture,
							"leader_gru": leader_gru,
							"follower_gru": follower_gru,
							"value_norm": not args.no_value_norm,
							"total_steps": n_updates * steps_per_update,
							"n_envs": args.n_envs,
							"rollout_steps": args.rollout_steps,
							"seed": seed,
							"cnn": use_cnn,
							"trainer": "mappo_jax",
					},
					dir=tracker_dir,
					name=task.run_name + '-s%d-%s' % (seed, start_time),
					tags=args.tags,
					sync_tensorboard=True)
			if use_tracker:
				wandb.define_metric(tracker_panel + "-charts/control/env_steps")
				wandb.define_metric(tracker_panel + "-charts/*", step_metric=tracker_panel + "-charts/control/env_steps")

			key = jax.random.PRNGKey(seed)
			key, key_init = jax.random.split(key)
			runner = init_runner(seq_env, nets, tx, args.n_envs, task.reset_arg, key_init, ref_params=ref_params)
			if initial_dir is not None:
				params, _ = bootstrap_params(initial_models, runner.train_state.params, partial)
				runner = runner.replace(train_state=runner.train_state.replace(params=params))
				results = summarize_tests(*jax.device_get(evaluate(params, jax.random.PRNGKey(TEST_RNG_SEED), as_reset_arg(task.reset_arg)))[:4])
				logger.info('Initial models: test success rate %.3f, mean length %.1f' % (results['success_rate'], results['mean_length']))
			if args.restart_train:
				checkpoint_dir = Path(args.restart_info[0])
				checkpoint_dir = checkpoint_dir if checkpoint_dir.is_absolute() else model_path.absolute() / checkpoint_dir
				logger.info('Continuing from checkpoint %s' % (checkpoint_dir / (MODEL_NAME + '.checkpoint')))
				runner = load_checkpoint(runner, checkpoint_dir / (MODEL_NAME + '.checkpoint'))

			logger.info('Starting train')
			train_start = time.time()
			for chunk_idx in range(1, n_chunks + 1):
				key, key_chunk = jax.random.split(key)
				runner, metrics = train_chunk(runner, key_chunk)
				log_chunk(logger, chunk_idx, runner, jax.device_get(metrics), n_updates, train_start, use_tracker, tracker_panel)
				if args.debug:
					logger.info('Environment 0 state:\n' + task.render(jax.tree_util.tree_map(lambda x: x[0], runner.env_states.env)))
				if args.eval_every > 0 and chunk_idx % args.eval_every == 0 and chunk_idx < n_chunks:
					results = summarize_tests(*jax.device_get(evaluate(runner.train_state.params, jax.random.PRNGKey(TEST_RNG_SEED), as_reset_arg(task.reset_arg)))[:4])
					logger.info('Test at %d env steps: success rate %.3f, mean length %.1f, mean objectives %.2f'
					            % (int(runner.env_steps), results['success_rate'], results['mean_length'], results['mean_objectives']))
					if use_tracker:
						wandb.log({tracker_panel + "-charts/performance/test_success_rate": results['success_rate'],
						           tracker_panel + "-charts/performance/test_length": results['mean_length'],
						           tracker_panel + "-charts/control/env_steps": int(runner.env_steps)})
				sys.stdout.flush()
			logger.info('Training finished: %d updates, %d episodes, %d environment steps in %.1fs' % (int(runner.update_idx), int(runner.episodes),
			                                                                                           int(runner.env_steps), time.time() - train_start))
			params = jax.device_get(runner.train_state.params)
			run_dir = model_path / str(seed) / start_time
			logger.info('Saving final model')
			save_models(params, run_dir, dict(model_config, seed=seed), logger)
			save_checkpoint(runner, run_dir)

			###################
			## Testing Model ##
			###################
			logger.info('Testing trained model')
			success, length, objectives, returns, first_targets = jax.device_get(evaluate(params, jax.random.PRNGKey(TEST_RNG_SEED), as_reset_arg(task.reset_arg)))
			log_tests(logger, success, length, objectives, returns, first_targets, task.goal_name, n_objectives)
			results = summarize_tests(success, length, objectives, returns)
			tests_passed = int(np.sum(success))
			logger.info('Passed %d tests out of %d' % (tests_passed, N_TESTS))
			logger.info('Average number of steps per test: %.1f, average objectives picked: %.2f' % (results['mean_length'], results['mean_objectives']))
			if use_tracker:
				wandb.log({tracker_panel + "-charts/performance/test_success_rate": results['success_rate'],
				           tracker_panel + "-charts/performance/test_length": results['mean_length'],
				           tracker_panel + "-charts/performance/test_average_goals": results['mean_objectives'],
				           tracker_panel + "-charts/control/env_steps": int(runner.env_steps)})

			logger.info('Recording seed %d results' % seed)
			if record_seed_result(task.perf_file, task.perf_keys, seed, start_time, tests_passed / N_TESTS, results['mean_length']):
				logger.info('Updating best model')
				save_models(params, model_path.absolute() / 'best', dict(model_config, seed=seed), logger)
				save_checkpoint(runner, model_path.absolute() / 'best')

			del runner
			gc.collect()
			wandb_run.finish()

	except KeyboardInterrupt:
		logger.info('Caught keyboard interrupt, cleaning up and closing.')

	finally:
		wandb.finish()
