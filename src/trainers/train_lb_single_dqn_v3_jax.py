#! /usr/bin/env python
"""
JAX-native version of train_lb_single_dqn_v3.py: trains one location-agnostic (VDN or independent) DQN model for all food locations
in the cooperative LB-Foraging environment. At every reset the target food is drawn uniformly among the food locations (v3 picks a
random spawned food, which gives the same distribution), then the model is tested on N_TESTS episodes with random targets and kept
as the best model when it beats the recorded success rate.

The training loop is the vectorised one of train_lb_single_dqn_v2_jax.py (see lb_jax_common.py): `--n-envs` pure-JAX environments
stepped with `vmap`, `--chunk-steps` steps per jitted `lax.scan` call.

Model/checkpoint names (all_foods_single_model) are the same as train_lb_single_dqn_v3.py, but the models go to the JAX directory
models/lb_coop[_mixed]_single[_vdn]_dqn[_fixed-obs][_foods-<layout>]_jax/ (as train_lb_single_dqn_v2_jax.py), apart from the NumPy ones. The best success rates are recorded in a JAX-only performance
file, train_performances[_vdn]_<n>a[_mixed][_fixed-obs][_foods-<layout>]_all_foods_jax.yaml, separate from v3's.

Differences to v3:
	- the differences of train_lb_single_dqn_v2_jax.py to v2 (step counters with --n-envs > 1, exact stop at --iterations episodes, --eps-steps, logging per
	  chunk, random replacement with --buffer-smart-add);
	- --obs-layout fixed is available (models and performances stored with a "_fixed-obs" suffix);
	- --improve-trained-model continues from the best all_foods model of the same configuration (v3 looks for a per-location model);
	- the cycle options of v3 (--max-cycles, --cycle-eps-decay, --cycle-type), which it does not use, are not accepted.
"""

import argparse
import gc
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
import wandb

from dl_algos.dqn import DQNetwork, EPS_TYPE
from dl_envs.lb_foraging.food_layouts import add_food_layout_argument, food_layout_suffix, load_food_locs
from dl_utilities.performance_records import read_seed_record, record_seed_result, seed_trained, seeds_to_train
from trainers.lb_jax_common import (make_eps_fn, make_q_values, make_loss, make_update, make_train_chunk, make_evaluate_policy, greedy_random_ties, eps_schedule,
                                    save_model, load_checkpoint, train_lb_model, log_tests, add_jax_args, check_positive, parse_field,
                                    load_architecture, setup_logging, obs_storage_dtype, make_envs, curriculum_model_path, configure_jax)
from pathlib import Path
from datetime import datetime


RNG_SEED = 13042023
TEST_RNG_SEED = 4072023
N_TESTS = 100
MIN_TRAIN_PERFORMANCE = 0.9
MODEL_NAME = 'all_foods'


def args_parser():
	parser = argparse.ArgumentParser(description='Train a location-agnostic DQN for LB Foraging, with a vectorised pure-JAX training loop')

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
	parser.add_argument('--tensorboard', dest='use_tensorboard', action='store_true', help='Flag the signals the use of the wandb performance tracker')

	# Train parameters
	parser.add_argument('--train-performance', dest='min_train_performance', type=float, default=MIN_TRAIN_PERFORMANCE, help='Minimum performance threshold to skip model train')
	parser.add_argument('--iterations', dest='n_iterations', type=int, required=True, help='Number of episodes to run training')
	parser.add_argument('--batch', dest='batch_size', type=int, required=True, help='Number of samples in each training batch')
	parser.add_argument('--train-freq', dest='train_freq', type=int, required=True, help='Number of (vectorised) steps between each training update')
	parser.add_argument('--target-freq', dest='target_freq', type=int, required=True, help='Number of (vectorised) steps between updates to target network')
	parser.add_argument('--alpha', dest='learn_rate', type=float, required=False, default=2.5e-4, help='Learn rate for DQN\'s Q network')
	parser.add_argument('--tau', dest='target_learn_rate', type=float, required=False, default=2.5e-6, help='Learn rate for the target network')
	parser.add_argument('--init-eps', dest='initial_eps', type=float, required=False, default=1., help='Exploration rate when training starts')
	parser.add_argument('--final-eps', dest='final_eps', type=float, required=False, default=0.05, help='Minimum exploration rate for training')
	parser.add_argument('--eps-decay', dest='eps_decay', type=float, required=False, default=0.5, help='Decay rate for the exploration update')
	parser.add_argument('--eps-type', dest='eps_type', type=str, required=False, default='log', choices=['linear', 'exp', 'log', 'epoch'],
						help='Type of exploration rate update to use: linear, exponential (exp), logarithmic (log), epoch based (epoch)')
	parser.add_argument('--warmup-steps', dest='warmup', type=int, required=False, default=10000, help='Number of transitions to collect before training starts')
	parser.add_argument('--restart', dest='restart_train', action='store_true',
						help='Flag that signals that train is suppose to restart from a previously saved point.')
	parser.add_argument('--restart-info', dest='restart_info', type=str, nargs='+', required=False, default=None,
						help='List with the info required to recover previously saved model and restart from same point: '
								'<model_dirname: str> <model_filename: str> <last_cycle: int> Use only in combination with --restart option')
	parser.add_argument('--debug', dest='debug', action='store_true', help='Log the state of the first environment after each chunk')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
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
	add_jax_args(parser)

	# Environment parameters
	parser.add_argument('--player-level', dest='player_level', type=int, required=True, help='Level of the agents collecting food')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--n-food', dest='n_foods', type=int, required=True, help='Number of food items in the field')
	parser.add_argument('--food-level', dest='food_level', type=int, required=True, help='Level of the food items')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps an episode can to take')
	parser.add_argument('--n-foods-spawn', dest='n_foods_spawn', type=int, required=True, help='Number of foods to be spawned for training.')
	add_food_layout_argument(parser)
	parser.add_argument('--no-force-coop', dest='no_force_coop', action='store_true', help='Flag denoting that the agents do not need to pick all items in full cooperation')

	return parser.parse_args()


# noinspection DuplicatedCode
def main():
	args = args_parser()
	n_agents = args.n_agents
	use_vdn = args.use_vdn
	use_cnn = args.use_cnn
	use_tracker = args.use_tensorboard
	n_iterations = args.n_iterations
	online_lr = args.learn_rate
	eps_type = args.eps_type
	seeds = args.seeds if args.seeds is not None else [RNG_SEED]
	n_envs = args.n_envs
	obs_layout = args.obs_layout
	food_level = args.food_level
	max_steps = args.max_steps
	n_foods = args.n_foods
	n_foods_spawn = args.n_foods_spawn
	force_coop = not args.no_force_coop

	if args.use_higher_model and args.use_lower_model:
		print('Attempt at using curriculum learning using both model trained with one more and one less food item spawned')
		return
	error = check_positive(n_envs=n_envs, chunk_steps=args.chunk_steps, grad_steps=args.grad_steps, train_freq=args.train_freq,
	                       target_freq=args.target_freq, batch=args.batch_size, buffer=args.buffer_size,
	                       **({} if args.eps_steps is None else {'eps_steps': args.eps_steps}))
	if not error and args.eps_steps is not None and args.eps_decay <= 0:
		error = '--eps-decay must be positive with --eps-steps'
	if error:
		print(error)
		return
	if args.restart_train and (args.restart_info is None or len(args.restart_info) < 2):
		print('--restart needs --restart-info <model_dirname> <model_filename> [<last_cycle>]')
		return

	configure_jax(args.fraction, args.use_gpu)
	field_size, sight = parse_field(args.field_lengths)

	now = datetime.now()
	home_dir = Path(__file__).parent.parent.parent.absolute()
	log_dir = Path(args.logs_dir) if args.logs_dir != '' else home_dir / 'logs'
	data_dir = Path(args.data_dir) if args.data_dir != '' else home_dir / 'data'
	models_dir = Path(args.models_dir) if args.models_dir != '' else home_dir / 'models'
	for directory in (models_dir, log_dir, data_dir):
		Path.mkdir(directory, parents=True, exist_ok=True)
	tracker_dir = args.tracker_dir if args.tracker_dir != '' else log_dir
	start_time = now.strftime("%Y%m%d-%H%M%S")
	layout_suffix = ('' if obs_layout == 'legacy' else '_fixed-obs') + food_layout_suffix(args.food_layout)
	log_filename = ('train_lb_coop_single_v3_jax_dqn_%dx%d-field_%d-agents_%d-foods_%d-food-level' % (field_size[0], field_size[1], n_agents, n_foods_spawn,
	                                                                                                   food_level)) + food_layout_suffix(args.food_layout) + '_' + start_time
	model_path = (models_dir / ('lb_coop%s_single_jax%s_dqn%s' % ('_mixed' if not force_coop else '', '_vdn' if use_vdn else '', layout_suffix)) /
	              ('%dx%d-field' % field_size) / ('%d-agents' % n_agents) / ('%d-foods_%d-food-level' % (n_foods_spawn, food_level)))
	perf_file = (data_dir / 'performances' / 'lb_foraging' /
	             ('train_performances%s_%sa%s%s_all_foods_jax.yaml' % ('_vdn' if use_vdn else '', str(n_agents), '_mixed' if not force_coop else '', layout_suffix)))
	field_idx = '%dx%d' % field_size
	food_idx = str(n_foods_spawn) + '-food'
	# Per-seed record of the all-foods model (performance_records.record_seed_result)
	train_acc = read_seed_record(perf_file, [field_idx, food_idx])

	food_locs = load_food_locs(data_dir, field_size, args.food_layout)
	if len(food_locs) != n_foods:
		print('The JAX environment needs one observation slot per food location: --n-food is %d but the %s layout has %d locations'
		      % (n_foods, field_idx, len(food_locs)))
		return
	architecture = load_architecture(data_dir, args.architecture)
	if architecture is None:
		print('Architecture %s not found in q_network_architectures.yaml' % args.architecture)
		return
	n_layers, layer_sizes, cnn_properties = architecture

	logger = setup_logging(log_dir / (log_filename + '_log.txt'))
	logger.info('#####################################')
	logger.info('Starting LB Foraging JAX v3 DQN Train')
	logger.info('#####################################')
	if args.buffer_smart_add and args.buffer_method == 'weighted':
		logger.warning('--buffer-method weighted is not implemented in the JAX trainer, using uniform random replacement')
	gc.enable()

	env, test_env = make_envs(n_agents, args.player_level, field_size, food_locs, sight, max_steps, force_coop, food_level, use_cnn, obs_layout)
	obs_shape = env.obs_shape
	cnn_shape = (*obs_shape[1:], obs_shape[0]) if use_cnn else None
	ckpt_obs_shape = (1, *cnn_shape) if use_cnn else obs_shape
	obs_dtype = obs_storage_dtype(field_size, food_level, args.player_level)

	dqn_args = (env.n_actions, n_layers, nn.relu, layer_sizes, args.gamma, args.dueling_dqn, args.use_ddqn, use_cnn, cnn_properties)
	q_network = DQNetwork(*dqn_args).q_network
	tx = optax.adam(learning_rate=online_lr)
	q_values = make_q_values(q_network, obs_shape, cnn_shape)
	update = make_update(make_loss(q_values, args.gamma, use_vdn, args.use_ddqn), args.batch_size, use_vdn, n_agents)
	eps_fn = make_eps_fn(eps_type, args.initial_eps, args.final_eps, args.eps_decay, n_iterations, max_steps, args.eps_steps)
	train_chunk = make_train_chunk(env, q_values, update, n_envs, args.chunk_steps, args.grad_steps, args.warmup, args.train_freq, args.target_freq,
	                               args.target_learn_rate, eps_fn, args.buffer_smart_add, random_objective=True)
	evaluate = make_evaluate_policy(test_env, lambda params, key, obs, objectives: greedy_random_ties(key, q_values(params, obs)), N_TESTS,
	                                random_objective=True)
	logger.info('Observation shape per agent: %s, %d parallel environments, %d steps per chunk' % (str(obs_shape), n_envs, args.chunk_steps))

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
					project='lb-foraging-optimal', entity='miguel-faria',
					config={
							"field": "%dx%d" % field_size,
							"agents": n_agents,
							"foods": n_foods,
							"online_learing_rate": online_lr,
							"target_learning_rate": args.target_learn_rate,
							"discount": args.gamma,
							"eps_decay": eps_type,
							"eps_rate": args.eps_decay,
							"dqn_architecture": args.architecture,
							"iterations": n_iterations,
							"cycles": 1,
							"buffer_size": args.buffer_size,
							"buffer_add": "smart" if args.buffer_smart_add else "plain",
							"buffer_add_method": "uniform" if args.buffer_smart_add else "fifo",
							"batch_size": args.batch_size,
							"curriculum_learning": 'no' if not (args.use_higher_model or args.use_lower_model) else ('lower_model' if args.use_lower_model else 'higher_model'),
							"full_cooperation": force_coop,
							"seed": seed,
							"vdn": use_vdn,
							"n_envs": n_envs,
							"chunk_steps": args.chunk_steps,
							"grad_steps": args.grad_steps,
							"obs_layout": obs_layout, "food_layout": args.food_layout,
							"trainer": "v3_jax",
					},
					dir=tracker_dir,
					name=('%s%ssingle_v3_jax-l%dx%d-%df-s%d-' % ('mixed-' if not force_coop else '', 'vdn-' if use_vdn else 'independent-', field_size[0], field_size[1],
					                                            n_foods_spawn, seed) + start_time),
					tags=args.tags,
					sync_tensorboard=True)
			Path.mkdir(model_path / str(seed) / start_time, parents=True, exist_ok=True)
			logger.info('Starting training model location agnostic')
			tracker_panel = 'l%dx%d-%df' % (field_size[0], field_size[1], n_foods_spawn)
			if use_tracker:
				wandb.define_metric(tracker_panel + "-charts/control/iteration")
				wandb.define_metric(tracker_panel + "-charts/*", step_metric=tracker_panel + "-charts/control/iteration")
			agent_dqn = DQNetwork(*dqn_args)
			if args.restart_train:
				logger.info('Load trained model')
				load_checkpoint(agent_dqn, args.restart_info[1], model_path.absolute() / args.restart_info[0], logger, ckpt_obs_shape, online_lr)
			initial_model = curriculum_model_path(model_path.parent.absolute(), MODEL_NAME + '_single_model.model', n_foods_spawn, n_foods, food_level, logger,
			                                      args.use_general_model, args.curriculum_path, args.improve_trained_model, args.use_lower_model,
			                                      args.use_higher_model)

			logger.info('Starting train')
			trained_episodes = train_lb_model(env, agent_dqn, q_network, train_chunk, 0, n_foods_spawn, n_iterations, args.buffer_size, obs_dtype, online_lr, tx, n_envs, seed,
			                                  logger, cnn_shape, initial_model, use_tracker, tracker_panel, args.debug, random_objective=True,
			                                  final_eps=args.final_eps)
			logger.info('Saving final model')
			save_model(agent_dqn, MODEL_NAME, model_path / str(seed) / start_time, logger)

			###################
			## Testing Model ##
			###################
			logger.info('Testing trained model')
			success, length, returns, objectives = jax.device_get(evaluate(agent_dqn.online_state.params, jax.random.PRNGKey(TEST_RNG_SEED), jnp.int32(0),
			                                                                jnp.int32(n_foods_spawn)))
			tests_passed = log_tests(logger, success, length, returns, objectives, food_locs)
			logger.info('Passed %d tests out of %d' % (tests_passed, N_TESTS))
			logger.info('Average number of steps per test: %d' % np.mean(length))
			if use_tracker:
				wandb.log({tracker_panel + "-charts/performance/test_average_steps": np.mean(length), tracker_panel + "-charts/control/iteration": trained_episodes})
				wandb.log({tracker_panel + "-charts/performance/test_success_rate": tests_passed / N_TESTS, tracker_panel + "-charts/control/iteration": trained_episodes})

			logger.info('Recording seed %d results' % seed)
			if record_seed_result(perf_file, [field_idx, food_idx], seed, start_time, tests_passed / N_TESTS, np.mean(length)):
				logger.info('Updating best model')
				Path.mkdir(model_path.absolute() / 'best', parents=True, exist_ok=True)
				save_model(agent_dqn, MODEL_NAME, model_path.absolute() / 'best', logger)

			del agent_dqn
			gc.collect()
			wandb_run.finish()

	except KeyboardInterrupt:
		logger.info('Caught keyboard interrupt, cleaning up and closing.')

	finally:
		wandb.finish()


if __name__ == '__main__':
	main()
