#! /usr/bin/env python
"""
JAX-native version of train_pursuit_single_dqn.py: trains one (VDN or independent) DQN model shared by all hunters to catch the target prey
in the pure-JAX Pursuit environment (dl_envs.pursuit_jax), with a uniformly random target at every reset, then tests it on N_TESTS episodes
with random targets and keeps it as the best model when it beats the recorded success rate.

The training loop is the vectorised one of the LB-Foraging JAX trainers (see pursuit_jax_common.py): `--n-envs` environments stepped with
`vmap`, `--chunk-steps` steps per jitted `lax.scan` call, training stops after exactly `--iterations` episodes.

PursuitJax fixes the bugs of the NumPy environment, so the models are not compatible with the NumPy pursuit models. They are stored in
models/pursuit_single[_vdn]_dqn_jax/<field>/<n>-hunters/<prey>-prey/{<seed>/<time>,best}/<n>-preys_single_model.model (with the
checkpoints next to them) and the success rates in data/performances/pursuit/train_performances_<prey>[_vdn]_jax.yaml (keys
field -> <n>-hunters -> <n>-preys, as the NumPy file).

Differences to train_pursuit_single_dqn.py:
	- the differences of the vectorised loop (step counters with --n-envs > 1, exact stop at --iterations episodes, --eps-steps, logging per chunk,
	  random replacement with --buffer-smart-add, --seeds);
	- without --cnn the hunters see the vector observations of PursuitJax (the NumPy trainer feeds the grid to the MLP);
	- --use-higher-model works (up to --max-preys; the NumPy condition is never true);
	- the options the NumPy trainer does not use (--cycles, --epoch-logging, --tensorboard-freq, --render, --n-preys-catch, --train-targets) are
	  not accepted, and --hunter-classes is optional and unused.
"""

import argparse
import gc
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
import wandb

from dl_algos.dqn import DQNetwork
from dl_utilities.performance_records import read_seed_record, record_seed_result, seed_trained, seeds_to_train
from trainers.lb_jax_common import (make_eps_fn, make_q_values, make_loss, make_update, make_train_chunk, save_model, load_checkpoint, parse_field,
                                    load_architecture, setup_logging, configure_jax)
from trainers.pursuit_jax_common import (make_envs, make_evaluate, greedy_argmax, log_tests, train_optimal_model, model_name, models_root, performance_file,
                                         curriculum_model_path, add_common_args, check_args, network_shapes, obs_storage_dtype)
from pathlib import Path
from datetime import datetime


RNG_SEED = 6102023
TEST_RNG_SEED = 4072023
N_TESTS = 250
MIN_TRAIN_PERFORMANCE = 0.9


def args_parser() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description='Train an optimal DQN for Pursuit with a vectorised pure-JAX training loop')
	add_common_args(parser)
	parser.add_argument('--tensorboard', dest='use_tensorboard', action='store_true', help='Flag the signals the use of the wandb performance tracker')
	parser.set_defaults(min_train_performance=MIN_TRAIN_PERFORMANCE)
	return parser.parse_args()


# noinspection DuplicatedCode
def main():
	args = args_parser()
	error = check_args(args)
	if error:
		print(error)
		return

	n_agents = args.n_agents
	use_vdn = args.use_vdn
	use_cnn = args.use_cnn
	use_tracker = args.use_tensorboard
	n_iterations = args.n_iterations
	online_lr = args.learn_rate
	eps_type = args.eps_type
	seeds = args.seeds if args.seeds is not None else [RNG_SEED]
	n_envs = args.n_envs
	prey_type = args.prey_type
	n_hunters = len(args.hunter_ids)
	n_preys = len(args.prey_ids)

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
	log_filename = ('train_pursuit_single%s_%s-prey_dqn_jax_%dx%d-field_%d-hunters_%d-preys' % ('_vdn' if use_vdn else '', prey_type, field_size[0], field_size[1],
	                                                                                             n_hunters, n_preys)) + '_' + start_time
	model_root = models_root(models_dir, 'single', use_vdn, field_size, n_hunters, prey_type)
	perf_file = performance_file(data_dir, False, prey_type, use_vdn)
	perf_keys = ['%dx%d' % field_size, '%d-hunters' % n_hunters, '%d-preys' % n_preys]
	# Per-seed record of this number of preys (performance_records.record_seed_result)
	train_acc = read_seed_record(perf_file, perf_keys)

	architecture = load_architecture(data_dir, args.architecture)
	if architecture is None:
		print('Architecture %s not found in q_network_architectures.yaml' % args.architecture)
		return
	n_layers, layer_sizes, cnn_properties = architecture

	logger = setup_logging(log_dir / (log_filename + '_log.txt'))
	logger.info('##############################')
	logger.info('Starting Pursuit JAX DQN Train')
	logger.info('##############################')
	if args.buffer_smart_add and args.buffer_method == 'weighted':
		logger.warning('--buffer-method weighted is not implemented in the JAX trainer, using uniform random replacement')
	gc.enable()

	env, test_env = make_envs(n_hunters, prey_type, n_preys, field_size, sight, args.require_catch, args.max_steps, args.catch_reward, use_cnn)
	obs_shape, cnn_shape, ckpt_obs_shape = network_shapes(env, use_cnn)
	obs_dtype = obs_storage_dtype(field_size)

	dqn_args = (env.n_actions, n_layers, nn.relu, layer_sizes, args.gamma, args.dueling_dqn, args.use_ddqn, use_cnn, cnn_properties)
	q_network = DQNetwork(*dqn_args).q_network
	tx = optax.adam(learning_rate=online_lr)
	q_values = make_q_values(q_network, obs_shape, cnn_shape)
	update = make_update(make_loss(q_values, args.gamma, use_vdn, args.use_ddqn), args.batch_size, use_vdn, n_agents)
	eps_fn = make_eps_fn(eps_type, args.initial_eps, args.final_eps, args.eps_decay, n_iterations, args.max_steps, args.eps_steps)
	train_chunk = make_train_chunk(env, q_values, update, n_envs, args.chunk_steps, args.grad_steps, args.warmup, args.train_freq, args.target_freq,
	                               args.target_learn_rate, eps_fn, args.buffer_smart_add)
	evaluate = make_evaluate(test_env, lambda params, key, obs: greedy_argmax(q_values(params, obs)), N_TESTS)
	logger.info('Observation shape per hunter: %s, %d parallel environments, %d steps per chunk' % (str(obs_shape), n_envs, args.chunk_steps))

	if not seeds_to_train(train_acc, seeds, args.min_train_performance):
		logger.info('Every seed already reached %.3f, nothing to train' % args.min_train_performance)
		return

	name = model_name(n_preys)
	try:
		for seed in seeds:
			if seed_trained(train_acc, seed, args.min_train_performance):
				logger.info('Seed %d already reached %.3f, skipping' % (seed, args.min_train_performance))
				continue
			logger.info('Starting training for seed: %d' % seed)
			wandb_run = wandb.init(
					project='pursuit-optimal', entity='miguel-faria',
					config={
							"field": "%dx%d" % field_size,
							"agents": n_agents,
							"max_preys": n_preys,
							"prey_type": prey_type,
							"hunters": n_hunters,
							"online_learing_rate": online_lr,
							"target_learning_rate": args.target_learn_rate,
							"discount": args.gamma,
							"eps_decay": eps_type,
							"eps_rate": args.eps_decay,
							"dqn_architecture": args.architecture,
							"iterations": n_iterations,
							"buffer_size": args.buffer_size,
							"buffer_add": "smart" if args.buffer_smart_add else "plain",
							"buffer_add_method": "uniform" if args.buffer_smart_add else "fifo",
							"batch_size": args.batch_size,
							"curriculum_learning": 'no' if not (args.use_higher_model or args.use_lower_model) else ('lower_model' if args.use_lower_model else 'higher_model'),
							"seed": seed,
							"n_envs": n_envs,
							"chunk_steps": args.chunk_steps,
							"grad_steps": args.grad_steps,
							"trainer": "jax",
					},
					dir=tracker_dir,
					name=('%ssingle_jax-l%dx%d-%dh-%dp-%s-s%d-' % ('vdn-' if use_vdn else 'independent-', field_size[0], field_size[1], n_hunters, n_preys,
					                                             prey_type, seed) + start_time),
					tags=args.tags,
					sync_tensorboard=True)
			run_dir = model_root / str(seed) / start_time
			Path.mkdir(run_dir, parents=True, exist_ok=True)
			tracker_panel = 'l%dx%d-%dp' % (field_size[0], field_size[1], n_preys)
			if use_tracker:
				wandb.define_metric(tracker_panel + "-charts/control/iteration")
				wandb.define_metric(tracker_panel + "-charts/*", step_metric=tracker_panel + "-charts/control/iteration")
			agent_dqn = DQNetwork(*dqn_args)
			if args.restart_train:
				logger.info('Load trained model')
				load_checkpoint(agent_dqn, args.restart_info[1], model_root.absolute() / args.restart_info[0], logger, ckpt_obs_shape, online_lr)
			initial_model, _ = curriculum_model_path(model_root.absolute() / 'best', n_preys, args.max_preys, logger, args.use_general_model, args.curriculum_path,
			                                         args.improve_trained_model, args.use_lower_model, args.use_higher_model)

			logger.info('Starting training')
			trained_episodes = train_optimal_model(env, agent_dqn, q_network, train_chunk, n_iterations, args.buffer_size, obs_dtype, online_lr, tx, n_envs, seed,
			                                       logger, cnn_shape, initial_model, use_tracker, tracker_panel, args.debug, final_eps=args.final_eps)
			logger.info('Saving final model')
			save_model(agent_dqn, name, run_dir, logger)

			###################
			## Testing Model ##
			###################
			logger.info('Testing trained model')
			success, length, returns, targets = jax.device_get(evaluate(agent_dqn.online_state.params, jax.random.PRNGKey(TEST_RNG_SEED)))
			tests_passed = log_tests(logger, success, length, returns, targets)
			logger.info('Passed %d tests out of %d' % (tests_passed, N_TESTS))
			logger.info('Average number of steps per test: %d' % np.mean(length))
			if use_tracker:
				wandb.log({tracker_panel + "-charts/performance/test_average_steps": np.mean(length), tracker_panel + "-charts/control/iteration": trained_episodes})
				wandb.log({tracker_panel + "-charts/performance/test_success_rate": tests_passed / N_TESTS, tracker_panel + "-charts/control/iteration": trained_episodes})

			logger.info('Recording seed %d results' % seed)
			if record_seed_result(perf_file, perf_keys, seed, start_time, tests_passed / N_TESTS, np.mean(length)):
				logger.info('Updating best model')
				Path.mkdir(model_root.absolute() / 'best', parents=True, exist_ok=True)
				save_model(agent_dqn, name, model_root.absolute() / 'best', logger)

			del agent_dqn
			gc.collect()
			wandb_run.finish()

	except KeyboardInterrupt:
		logger.info('Caught keyboard interrupt, cleaning up and closing.')

	finally:
		wandb.finish()


if __name__ == '__main__':
	main()
