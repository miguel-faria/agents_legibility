#! /usr/bin/env python
"""
JAX-native version of train_lb_single_dqn_v2.py: trains one (VDN or independent) DQN model per target food location in the
cooperative LB-Foraging environment, then tests it and keeps the best model per location.

Instead of a Python `for`/`while` loop over episodes and steps with a NumPy environment, the whole interaction loop runs on the
accelerator: `--n-envs` copies of the pure-JAX environment (dl_envs.lb_foraging_jax) are stepped together with `jax.vmap`, the
environments reset themselves when an episode ends, transitions go to a replay buffer held in JAX arrays, and `jax.lax.scan`
iterates `--chunk-steps` vectorised steps (acting, storing, gradient and target updates) inside one jitted call. The Python loop
only runs between chunks, to log and to check whether `--iterations` episodes have been completed. The tests run the
N_TESTS episodes in parallel with `vmap` and `lax.scan`.

CLI and model/checkpoint formats are the same as train_lb_single_dqn_v2.py, but the models go to their own directory,
models/lb_coop[_mixed]_single[_vdn]_dqn[_fixed-obs][_foods-<layout>]_jax/ (v2's without the _jax suffix), so that JAX- and NumPy-trained models are
never mixed (test_lb_legible_collaboration.py --jax evaluates them). The best success rates are recorded in a JAX-only performance
file, train_performances[_vdn]_<n>a[_mixed][_fixed-obs][_foods-<layout>]_jax.yaml, separate from v2's. The building blocks are in lb_jax_common.py.

Differences to v2:
	- with --n-envs > 1, --train-freq and --target-freq count vectorised steps (each adds n-envs transitions), --warmup-steps
	  counts transitions, and the exploration schedule is indexed by the number of completed episodes (as v2 with one env) or,
	  with --eps-steps, by the number of environment steps;
	- training stops after exactly --iterations episodes (the rest of the last chunk is skipped);
	- logging happens once per chunk (--epoch-logging, --debug per step and --render are not available);
	- --buffer-smart-add replaces random samples when the buffer is full for both --buffer-method values.
"""

import os
import sys
import argparse
import logging
import gc
import yaml
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
import wandb

from dl_algos.dqn import DQNetwork, EPS_TYPE
from dl_envs.lb_foraging.food_layouts import add_food_layout_argument, food_layout_suffix, load_food_locs
from dl_envs.lb_foraging_jax import LBForagingJax
from dl_utilities.performance_records import empty_seed_record, read_seed_records, record_seed_result, seed_trained, seeds_to_train
from trainers.lb_jax_common import (make_eps_fn, MODEL_SUFFIX, BufferState, TrainCarry, init_buffer, buffer_add, eps_schedule, make_q_values, greedy_random_ties,
                                    make_loss, make_update, make_train_chunk, make_evaluate, save_model, load_checkpoint, train_lb_model)
from pathlib import Path
from datetime import datetime


RNG_SEED = 13042023
TEST_RNG_SEED = 4072023
N_TESTS = 100
MIN_TRAIN_PERFORMANCE = 0.9


def args_parser():
	parser = argparse.ArgumentParser(description='Train DQN for LB Foraging with fixed foods in environment, with a vectorised pure-JAX training loop')

	# Multi-agent DQN params
	parser.add_argument('--nagents', dest='n_agents', type=int, required=True, help='Number of agents in the environment')
	parser.add_argument('--architecture', dest='architecture', type=str, required=True, help='DQN architecture to use from the architectures yaml')
	parser.add_argument('--buffer', dest='buffer_size', type=int, required=True, help='Size of the replay buffer in the DQN')
	parser.add_argument('--gamma', dest='gamma', type=float, required=False, default=0.99, help='Discount factor for agent\'s future rewards')
	parser.add_argument('--gpu', dest='use_gpu', action='store_true', help='Flag that signals the use of gpu for the training')
	parser.add_argument('--ddqn', dest='use_ddqn', action='store_true', help='Flag that signals the use of a Double DQN')
	parser.add_argument('--vdn', dest='use_vdn', action='store_true', help='Flag that signals the use of a VDN DQN architecture')
	parser.add_argument('--cnn', dest='use_cnn', action='store_true', help='Flag that signals the use of a CNN as entry for the DQN architecture')
	parser.add_argument('--dueling', dest='dueling_dqn', action='store_true', help='Flag that signals the use of a Dueling DQN architecture')
	parser.add_argument('--tensorboard', dest='use_tensorboard', action='store_true',
						help='Flag the signals the use of a tensorboard summary writer. Expects argument --tensorboardDetails to be present')

	# Train parameters
	parser.add_argument('--train-performance', dest='min_train_performance', type=float, default=MIN_TRAIN_PERFORMANCE, help='Minimum performance threshold to skip model train')
	parser.add_argument('--max-cycles', dest='max_cycles', type=int, default=1, help='Unused, kept for compatibility with v2')
	parser.add_argument('--iterations', dest='n_iterations', type=int, required=True, help='Number of episodes to run training')
	parser.add_argument('--batch', dest='batch_size', type=int, required=True, help='Number of samples in each training batch')
	parser.add_argument('--train-freq', dest='train_freq', type=int, required=True, help='Number of (vectorised) steps between each training update')
	parser.add_argument('--target-freq', dest='target_freq', type=int, required=True, help='Number of (vectorised) steps between updates to target network')
	parser.add_argument('--alpha', dest='learn_rate', type=float, required=False, default=2.5e-4, help='Learn rate for DQN\'s Q network')
	parser.add_argument('--tau', dest='target_learn_rate', type=float, required=False, default=2.5e-6, help='Learn rate for the target network')
	parser.add_argument('--init-eps', dest='initial_eps', type=float, required=False, default=1., help='Exploration rate when training starts')
	parser.add_argument('--final-eps', dest='final_eps', type=float, required=False, default=0.05, help='Minimum exploration rate for training')
	parser.add_argument('--eps-decay', dest='eps_decay', type=float, required=False, default=0.5, help='Decay rate for the exploration update')
	parser.add_argument('--cycle-eps-decay', dest='cycle_eps_decay', type=float, required=False, default=0.95, help='Unused, kept for compatibility with v2')
	parser.add_argument('--eps-type', dest='eps_type', type=str, required=False, default='log', choices=['linear', 'exp', 'log', 'epoch'],
						help='Type of exploration rate update to use: linear, exponential (exp), logarithmic (log), epoch based (epoch)')
	parser.add_argument('--cycle-type', dest='cycle_type', type=str, required=False, default='log', choices=['linear', 'log'], help='Unused, kept for compatibility with v2')
	parser.add_argument('--warmup-steps', dest='warmup', type=int, required=False, default=10000, help='Number of transitions to collect before training starts')
	parser.add_argument('--tensorboard-freq', dest='tensorboard_freq', type=int, required=False, default=1, help='Unused, logging happens once per chunk')
	parser.add_argument('--restart', dest='restart_train', action='store_true',
						help='Flag that signals that train is suppose to restart from a previously saved point.')
	parser.add_argument('--restart-info', dest='restart_info', type=str, nargs='+', required=False, default=None,
						help='List with the info required to recover previously saved model and restart from same point: '
								'<model_dirname: str> <model_filename: str> <last_cycle: int> Use only in combination with --restart option')
	parser.add_argument('--debug', dest='debug', action='store_true', help='Log the state of the first environment after each chunk')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
	parser.add_argument('--epoch-logging', dest='ep_log', action='store_true', help='Unused, logging happens once per chunk')
	parser.add_argument('--train-tags', dest='tags', type=str, nargs='+', required=False, default=None,
						help='List of tags for grouping in weights and biases, empty by default signaling not to train under a specific set of tags')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='', help='Directory to store trained models, if left blank stored in default location')
	parser.add_argument('--data-dir', dest='data_dir', type=str, default='',
						help='Directory to retrieve data regarding configs and model performances, if left blank using default location')
	parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Directory to store logs, if left blank stored in default location')
	parser.add_argument('--tracker-dir', dest='tracker_dir', type=str, default='', help='Path to the directory to store the tracker data')
	parser.add_argument('--use-lower-model', dest='use_lower_model', action='store_true',
						help='Flag that signals using curriculum learning using a model with one less food item spawned (when using with only 1 item, defaults to false).')
	parser.add_argument('--use-higher-model', dest='use_higher_model', action='store_true',
						help='Flag that signals using curriculum learning using a model with one more food item spawned (when using with only all items, defaults to false).')
	parser.add_argument('--improve-trained-model', dest='improve_trained_model', action='store_true',
						help='FLag that signals curriculum learning to continue improving previous trained model for the number of food items spawned.')
	parser.add_argument('--use-general-model', dest='use_general_model', action='store_true',
						help='Flag that signals using curriculum learning using a model as initial weights.')
	parser.add_argument('--curriculum-path', dest='curriculum_path', type=str, default='', help='Path to the curriculum model to use.')
	parser.add_argument('--buffer-smart-add', dest='buffer_smart_add', action='store_true',
						help='Flag denoting the use of random replacement of samples once the replay buffer is full instead of first-in first-out')
	parser.add_argument('--buffer-method', dest='buffer_method', type=str, required=False, default='uniform', choices=['uniform', 'weighted'],
						help='Method of deciding how to add new experience samples when replay buffer is full (only uniform is implemented)')
	parser.add_argument('--seeds', dest='seeds', nargs='+', type=int, required=False, default=None, help='List of seeds to run the training with.')

	# Vectorised training parameters
	parser.add_argument('--n-envs', dest='n_envs', type=int, default=16, help='Number of environments stepped in parallel with vmap')
	parser.add_argument('--chunk-steps', dest='chunk_steps', type=int, default=1000,
						help='Number of vectorised steps run by lax.scan in each jitted call (logging happens between chunks)')
	parser.add_argument('--grad-steps', dest='grad_steps', type=int, default=1, help='Number of gradient updates at each training step')
	parser.add_argument('--eps-steps', dest='eps_steps', type=int, default=None,
						help='Follow the number of environment steps in the exploration schedule: every --eps-type (but epoch) reaches --final-eps '
						     'after eps-decay * eps-steps steps, eps-decay being the fraction of eps-steps over which it decays. Default: the schedule '
						     'follows completed episodes as v2')
	parser.add_argument('--obs-layout', dest='obs_layout', type=str, default='legacy', choices=['legacy', 'fixed'],
						help='legacy: observations identical to FoodCOOPLBForaging (models usable by the other scripts); fixed: corrected encoding, '
						     'models and performances stored with a "_fixed-obs" suffix')

	# Environment parameters
	parser.add_argument('--player-level', dest='player_level', type=int, required=True, help='Level of the agents collecting food')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--n-food', dest='n_foods', type=int, required=True, help='Number of food items in the field')
	parser.add_argument('--food-level', dest='food_level', type=int, required=True, help='Level of the food items')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps an episode can to take')
	parser.add_argument('--render', dest='use_render', action='store_true', help='Not available in the JAX trainer')
	parser.add_argument('--n-foods-spawn', dest='n_foods_spawn', type=int, required=True, help='Number of foods to be spawned for training.')
	add_food_layout_argument(parser)
	parser.add_argument('--no-force-coop', dest='no_force_coop', action='store_true', help='Flag denoting that the agents do not need to pick all items in full cooperation')

	args = parser.parse_args()
	return args


# noinspection DuplicatedCode
def main():
	args = args_parser()
	# DQN args
	n_agents = args.n_agents
	architecture = args.architecture
	buffer_size = args.buffer_size
	gamma = args.gamma
	use_gpu = args.use_gpu
	dueling_dqn = args.dueling_dqn
	use_ddqn = args.use_ddqn
	use_vdn = args.use_vdn
	use_cnn = args.use_cnn
	use_tracker = args.use_tensorboard
	tracker_dir = args.tracker_dir

	# Train args
	train_thresh = args.min_train_performance
	n_iterations = args.n_iterations
	batch_size = args.batch_size
	train_freq = args.train_freq
	target_freq = args.target_freq
	online_lr = args.learn_rate
	target_lr = args.target_learn_rate
	initial_eps = args.initial_eps
	final_eps = args.final_eps
	eps_decay = args.eps_decay
	eps_type = args.eps_type
	warmup = args.warmup
	restart_train = args.restart_train
	restart_info = args.restart_info
	debug = args.debug
	use_lower_model = args.use_lower_model
	use_higher_model = args.use_higher_model
	use_general_model = args.use_general_model
	improve_trained_model = args.improve_trained_model
	seeds = args.seeds if args.seeds is not None else [RNG_SEED]
	n_envs = args.n_envs
	chunk_steps = args.chunk_steps
	grad_steps = args.grad_steps
	obs_layout = args.obs_layout

	# LB-Foraging environment args
	player_level = args.player_level
	field_lengths = args.field_lengths
	n_foods = args.n_foods
	food_level = args.food_level
	max_steps = args.max_steps
	n_foods_spawn = args.n_foods_spawn
	force_coop = not args.no_force_coop

	if use_higher_model and use_lower_model:
		print('Attempt at using curriculum learning using both model trained with one more and one less food item spawned')
		return
	if min(n_envs, chunk_steps, grad_steps, train_freq, target_freq, batch_size, buffer_size) < 1:
		print('--n-envs, --chunk-steps, --grad-steps, --train-freq, --target-freq, --batch and --buffer must be positive')
		return
	if args.eps_steps is not None and (args.eps_steps < 1 or eps_decay <= 0):
		print('--eps-steps and --eps-decay must be positive')
		return

	os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = args.fraction
	if not use_gpu:
		jax.config.update('jax_platform_name', 'cpu')

	field_dims = len(field_lengths)
	if 2 >= field_dims > 0:
		if field_dims == 1:
			field_size = (field_lengths[0], field_lengths[0])
			sight = field_lengths[0]
		else:
			field_size = (field_lengths[0], field_lengths[1])
			sight = max(field_lengths[0], field_lengths[1])
	else:
		logging.error('[ARGS ERROR] Field size must either be composed of only 1 or 2 arguments; %d were given. Exiting program' % field_dims)
		return

	now = datetime.now()
	home_dir = Path(__file__).parent.parent.parent.absolute()
	log_dir = Path(args.logs_dir) if args.logs_dir != '' else home_dir / 'logs'
	data_dir = Path(args.data_dir) if args.data_dir != '' else home_dir / 'data'
	models_dir = Path(args.models_dir) if args.models_dir != '' else home_dir / 'models'
	Path.mkdir(models_dir, parents=True, exist_ok=True)
	Path.mkdir(log_dir, parents=True, exist_ok=True)
	Path.mkdir(data_dir, parents=True, exist_ok=True)
	if tracker_dir == '':
		tracker_dir = log_dir
	start_time = now.strftime("%Y%m%d-%H%M%S")
	layout_suffix = ('' if obs_layout == 'legacy' else '_fixed-obs') + food_layout_suffix(args.food_layout)
	log_filename = (('train_lb_coop_single_jax_dqn_%dx%d-field_%d-agents_%d-foods_%d-food-level' % (field_size[0], field_size[1], n_agents,
	                                                                                                n_foods_spawn, food_level)) +
	                food_layout_suffix(args.food_layout) + '_' + start_time)
	model_path = (models_dir / ('lb_coop%s_single_jax%s_dqn%s' % ('_mixed' if not force_coop else '', '_vdn' if use_vdn else '', layout_suffix)) /
	              ('%dx%d-field' % (field_size[0], field_size[1])) / ('%d-agents' % n_agents) / ('%d-foods_%d-food-level' % (n_foods_spawn, food_level)))
	perf_file = (data_dir / 'performances' / 'lb_foraging' /
	             ('train_performances%s_%sa%s%s_jax.yaml' % ('_vdn' if use_vdn else '', str(n_agents), '_mixed' if not force_coop else '', layout_suffix)))
	field_idx = str(field_size[0]) + 'x' + str(field_size[1])
	food_idx = str(n_foods_spawn) + '-food'
	# Per-seed record of each location (performance_records.record_seed_result)
	train_acc = read_seed_records(perf_file, [field_idx, food_idx])

	food_locs = load_food_locs(data_dir, field_size, args.food_layout)
	locs_train = []
	for loc in food_locs:
		key = '%s, %s' % (loc[0], loc[1])
		if seeds_to_train(train_acc.get(key, empty_seed_record()), seeds, train_thresh):
			locs_train += [loc]
	if len(food_locs) != n_foods:
		print('The JAX environment needs one observation slot per food location: --n-food is %d but the %s layout has %d locations'
		      % (n_foods, field_idx, len(food_locs)))
		return

	with open(data_dir / 'configs' / 'q_network_architectures.yaml') as architecture_file:
		arch_data = yaml.safe_load(architecture_file)
		if architecture not in arch_data.keys():
			print('Architecture %s not found in q_network_architectures.yaml' % architecture)
			return
		n_layers = arch_data[architecture]['n_layers']
		layer_sizes = arch_data[architecture]['layer_sizes']
		n_conv_layers = arch_data[architecture]['n_cnn_layers']
		cnn_size = arch_data[architecture]['cnn_size']
		cnn_kernel = [tuple(elem) for elem in arch_data[architecture]['cnn_kernel']]
		pool_window = [tuple(elem) for elem in arch_data[architecture]['pool_window']]
		cnn_properties = [n_conv_layers, cnn_size, cnn_kernel, pool_window]

	if len(logging.root.handlers) > 0:
		for handler in logging.root.handlers:
			logging.root.removeHandler(handler)

	logging.basicConfig(filename=(log_dir / (log_filename + '_log.txt')), filemode='w', format='%(name)s %(asctime)s %(levelname)s:\t%(message)s',
	                    level=logging.INFO)
	logger = logging.getLogger('INFO')
	err_logger = logging.getLogger('ERROR')
	handler = logging.StreamHandler(sys.stderr)
	handler.setFormatter(logging.Formatter('%(name)s - %(levelname)s - %(message)s'))
	err_logger.addHandler(handler)

	logger.info('##################################')
	logger.info('Starting LB Foraging JAX DQN Train')
	logger.info('##################################')
	for flag, name in ((args.use_render, '--render'), (args.ep_log, '--epoch-logging')):
		if flag:
			logger.warning('%s is not available in the JAX trainer and is ignored' % name)
	if args.buffer_smart_add and args.buffer_method == 'weighted':
		logger.warning('--buffer-method weighted is not implemented in the JAX trainer, using uniform random replacement')
	gc.enable()

	# Environments: the test env uses the same cooperation mode as the train env
	env = LBForagingJax(n_agents, player_level, field_size, food_locs, sight, max_steps, force_coop, food_level, agent_center=True,
	                    grid_observation=use_cnn, obs_layout=obs_layout)
	test_env = LBForagingJax(n_agents, player_level, field_size, food_locs, sight, max_steps, force_coop, food_level, agent_center=True,
	                         grid_observation=use_cnn, obs_layout=obs_layout)
	obs_shape = env.obs_shape
	cnn_shape = (*obs_shape[1:], obs_shape[0]) if use_cnn else None
	ckpt_obs_shape = (1, *cnn_shape) if use_cnn else obs_shape
	obs_dtype = jnp.int8 if max(field_size) + 1 < 127 and food_level < 127 and player_level < 127 else jnp.int16

	# Network description and jitted functions, shared by all locations so they are compiled only once
	template_dqn = DQNetwork(env.n_actions, n_layers, nn.relu, layer_sizes, gamma, dueling_dqn, use_ddqn, use_cnn, cnn_properties)
	q_network = template_dqn.q_network
	tx = optax.adam(learning_rate=online_lr)
	q_values = make_q_values(q_network, obs_shape, cnn_shape)
	loss_fn = make_loss(q_values, gamma, use_vdn, use_ddqn)
	update = make_update(loss_fn, batch_size, use_vdn, n_agents)
	eps_fn = make_eps_fn(eps_type, initial_eps, final_eps, eps_decay, n_iterations, max_steps, args.eps_steps)
	train_chunk = make_train_chunk(env, q_values, update, n_envs, chunk_steps, grad_steps, warmup, train_freq, target_freq, target_lr, eps_fn,
	                               args.buffer_smart_add)
	evaluate = make_evaluate(test_env, q_values, N_TESTS)
	logger.info('Observation shape per agent: %s, %d parallel environments, %d steps per chunk' % (str(obs_shape), n_envs, chunk_steps))

	####################
	## Training Model ##
	####################
	if len(locs_train) > 0:
		try:
			for seed in seeds:
				if all(seed_trained(train_acc.get('%s, %s' % (loc[0], loc[1]), empty_seed_record()), seed, train_thresh) for loc in locs_train):
					logger.info('Seed %d already reached %.3f for every location, skipping' % (seed, train_thresh))
					continue
				logger.info('Starting training for seed: %d' % seed)
				wandb_run = wandb.init(
					project='lb-foraging-optimal', entity='miguel-faria',
					config={
							"field": "%dx%d" % (field_size[0], field_size[1]),
							"agents": n_agents,
							"foods": n_foods,
							"online_learing_rate": online_lr,
							"target_learning_rate": target_lr,
							"discount": gamma,
							"eps_decay": eps_type,
							"eps_rate": eps_decay,
							"dqn_architecture": architecture,
							"iterations": n_iterations,
							"cycles": 1,
							"buffer_size": buffer_size,
							"buffer_add": "smart" if args.buffer_smart_add else "plain",
							"buffer_add_method": "uniform" if args.buffer_smart_add else "fifo",
							"batch_size": batch_size,
							"curriculum_learning": 'no' if not (use_higher_model or use_lower_model) else ('lower_model' if use_lower_model else 'higher_model'),
							"full_cooperation": force_coop,
							"seed": seed,
							"vdn": use_vdn,
							"n_envs": n_envs,
							"chunk_steps": chunk_steps,
							"grad_steps": grad_steps,
							"obs_layout": obs_layout, "food_layout": args.food_layout,
							"trainer": "jax",
					},
					dir=tracker_dir,
					name=('%s%ssingle_jax-l%dx%d-%df-s%d-' % ('mixed-' if not force_coop else '', 'vdn-' if use_vdn else 'independent-', field_size[0], field_size[1],
					                                         n_foods_spawn, seed) + start_time),
					tags=args.tags,
					sync_tensorboard=True)
				Path.mkdir(model_path / str(seed) / start_time, parents=True, exist_ok=True)
				logger.info('Starting training for different food locations')
				for loc in locs_train:
					if seed_trained(train_acc.get('%s, %s' % (loc[0], loc[1]), empty_seed_record()), seed, train_thresh):
						logger.info('Seed %d already reached %.3f for location %d, %d, skipping' % (seed, train_thresh, loc[0], loc[1]))
						continue
					logger.info('Training for location: %d, %d' % (loc[0], loc[1]))
					objective = env.objective_index(loc)
					tracker_panel = 'l%dx%d-%df-t%dx%d' % (field_size[0], field_size[1], n_foods_spawn, loc[0], loc[1])
					if use_tracker:
						wandb.define_metric(tracker_panel + "-charts/control/iteration")
						wandb.define_metric(tracker_panel + "-charts/*", step_metric=tracker_panel + "-charts/control/iteration")
					agent_dqn = DQNetwork(env.n_actions, n_layers, nn.relu, layer_sizes, gamma, dueling_dqn, use_ddqn, use_cnn, cnn_properties)
					if restart_train:
						logger.info('Load trained model')
						load_checkpoint(agent_dqn, restart_info[1], model_path.parent.absolute() / restart_info[0], logger, ckpt_obs_shape, online_lr)

					if use_general_model:
						curriculum_model_path = args.curriculum_path
					elif improve_trained_model:
						prev_model_path = model_path.parent.absolute() / ('%d-foods_%d-food-level' % (n_foods_spawn, food_level)) / 'best'
						if (prev_model_path / ('food_%dx%d_single_model.model' % (loc[0], loc[1]))).exists():
							logger.info('Improving model trained with %d foods spawned' % n_foods_spawn)
							curriculum_model_path = str(prev_model_path / ('food_%dx%d_single_model.model' % (loc[0], loc[1])))
						else:
							logger.info('Previously trained model not found, training from scratch')
							curriculum_model_path = ''
					elif use_lower_model and n_foods_spawn > 1:
						prev_model_path = model_path.parent.absolute() / ('%d-foods_%d-food-level' % (max(n_foods_spawn - 1, 1), food_level)) / 'best'
						if (prev_model_path / ('food_%dx%d_single_model.model' % (loc[0], loc[1]))).exists():
							logger.info('Using model trained with %d foods spawned as a baseline' % (max(n_foods_spawn - 1, 1)))
							curriculum_model_path = str(prev_model_path / ('food_%dx%d_single_model.model' % (loc[0], loc[1])))
						else:
							logger.info('Model with one less food item not found, training from scratch')
							curriculum_model_path = ''
					elif use_higher_model and n_foods_spawn < n_foods:
						next_model_path = model_path.parent.absolute() / ('%d-foods_%d-food-level' % (min(n_foods_spawn + 1, n_foods), food_level)) / 'best'
						if (next_model_path / ('food_%dx%d_single_model.model' % (loc[0], loc[1]))).exists():
							logger.info('Using model trained with %d foods spawned as a baseline' % (min(n_foods_spawn + 1, n_foods)))
							curriculum_model_path = str(next_model_path / ('food_%dx%d_single_model.model' % (loc[0], loc[1])))
						else:
							logger.info('Model with one more food item not found, training from scratch')
							curriculum_model_path = ''
					else:
						logger.info('Training model from scratch')
						curriculum_model_path = ''

					logger.info('Starting train')
					trained_episodes = train_lb_model(env, agent_dqn, q_network, train_chunk, objective, n_foods_spawn, n_iterations, buffer_size, obs_dtype, online_lr, tx, n_envs,
					                                  seed, logger, cnn_shape, curriculum_model_path, use_tracker, tracker_panel, debug,
					                                  final_eps=final_eps)

					logger.info('Saving final model')
					save_model(agent_dqn, 'food_%dx%d' % (loc[0], loc[1]), model_path / str(seed) / start_time, logger)

					###################
					## Testing Model ##
					###################
					logger.info('Testing for location: %dx%d' % (loc[0], loc[1]))
					success, length, returns = jax.device_get(evaluate(agent_dqn.online_state.params, jax.random.PRNGKey(TEST_RNG_SEED), jnp.int32(objective),
					                                                   jnp.int32(n_foods_spawn)))
					for i in range(N_TESTS):
						logger.info('Test %d %s in %d steps, accumulated reward: %s' % (i + 1, 'finished in success' if success[i] else 'timed out', length[i],
						                                                                ', '.join('%.2f' % r for r in returns[i])))
					tests_passed = int(success.sum())
					logger.info('Passed %d tests out of %d for location %dx%d' % (tests_passed, N_TESTS, loc[0], loc[1]))
					logger.info('Average number of steps per test: %d' % np.mean(length))
					if use_tracker:
						wandb.log({tracker_panel + "-charts/performance/test_average_steps": np.mean(length), tracker_panel + "-charts/control/iteration": trained_episodes})
						wandb.log({tracker_panel + "-charts/performance/test_success_rate": tests_passed / N_TESTS, tracker_panel + "-charts/control/iteration": trained_episodes})

					logger.info('Recording seed %d results for location %dx%d' % (seed, loc[0], loc[1]))
					if record_seed_result(perf_file, [field_idx, food_idx, '%s, %s' % (loc[0], loc[1])], seed, start_time, tests_passed / N_TESTS, np.mean(length)):
						logger.info('Updating best model for current loc')
						Path.mkdir(model_path.absolute() / 'best', parents=True, exist_ok=True)
						save_model(agent_dqn, 'food_%dx%d' % (loc[0], loc[1]), model_path.absolute() / 'best', logger)

					del agent_dqn
					gc.collect()

				wandb_run.finish()

		except KeyboardInterrupt:
			logger.info('Caught keyboard interrupt, cleaning up and closing.')

		finally:
			wandb.finish()


if __name__ == '__main__':
	main()
