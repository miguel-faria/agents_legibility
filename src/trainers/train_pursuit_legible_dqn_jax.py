#! /usr/bin/env python
"""
JAX-native version of train_pursuit_legible_dqn.py: trains the first --n-leg-agents hunters to catch the target prey legibly in the pure-JAX
Pursuit environment (dl_envs.pursuit_jax), the other hunters following the frozen optimal model trained by train_pursuit_single_dqn_jax.py
for the same field, hunters, prey type and number of preys. The model is tested on N_TESTS episodes with random targets and kept as the
best model when it beats the recorded success rate.

Legible reward of a legible hunter taking action a, with Q_g the optimal model's Q-values on the observation the hunter would get if prey g
were the target and G the preys still alive (see pursuit_jax_common.legible_rewards):
	p = softmax_{g in G}(beta * (Q_g(a) - max_b Q_g(b)) / temp)[target]
	simple: p, reward: p * r, q_vals: p * Q_target(a), info: p + r
the environment reward r with a single prey; the other hunters keep r, and every reward is divided by (1 - gamma) when the target is caught.
When exploring all hunters take a joint random action, as the NumPy trainer. With VDN the joint Q-value adds the optimal model's Q-values for
the non-legible hunters and their targets bootstrap from it (the NumPy DDQN branch adds the optimal next-state value without reward or discount,
which is not reproduced); without VDN every hunter's transitions train the legible model, as in the NumPy trainer.

Models: models/pursuit_legible[_vdn]_dqn_jax/<field>/<n>-hunters/<prey>-prey/{<seed>/<time>,best}/<n>-preys_single_model.model; optimal models
from models/pursuit_single[_vdn]_dqn_jax/.../best (--use-opt-vdn for the VDN ones); success rates in
data/performances/pursuit/train_legible_performances_<prey>[_vdn]_jax.yaml.

Differences to train_pursuit_legible_dqn.py, besides those of train_pursuit_single_dqn_jax.py: the preys are of --prey-type (the NumPy
trainer always spawns random preys), only the preys still alive are candidate goals (PursuitJax lets hunters catch other preys), and the
--tracker option is the wandb flag as in the NumPy trainer.
"""

import argparse
import gc
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
import wandb

from dl_algos.dqn import DQNetwork, load_model_parameters
from dl_utilities.performance_records import read_seed_record, record_seed_result, seed_trained, seeds_to_train
from trainers.lb_jax_common import make_eps_fn, make_q_values, save_model, load_checkpoint, parse_field, load_architecture, setup_logging, configure_jax, init_q_params, MODEL_SUFFIX
from trainers.pursuit_jax_common import (make_envs, make_evaluate, log_tests, make_pursuit_legible_update, make_legible_train_chunk, make_legible_act,
                                         train_legible_model, model_name, models_root, performance_file, curriculum_model_path, add_common_args, check_args,
                                         network_shapes, obs_storage_dtype, LEGIBLE_REWARDS)
from pathlib import Path
from datetime import datetime


RNG_SEED = 3062025
TEST_RNG_SEED = 4072023
N_TESTS = 250
MIN_TRAIN_PERFORMANCE = 0.9


def args_parser() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description='Train a legible DQN for Pursuit with a vectorised pure-JAX training loop')
	add_common_args(parser)
	parser.add_argument('--n-leg-agents', dest='n_leg_agents', type=int, default=1, help='Number of legible agents in the environment')
	parser.add_argument('--beta', dest='beta', type=float, required=False, default=0.9, help='Constant that defines how close follow optimal')
	parser.add_argument('--tracker', dest='use_tracker', action='store_true', help='Flag the signals the use of the wandb performance tracker.')
	parser.add_argument('--reward', dest='leg_reward', type=str, required=True, choices=list(LEGIBLE_REWARDS),
	                    help='Type of legible reward signal to use from amongst:\n\t\'simple\' - use just the objective saliency as reward'
	                         '\n\t\'reward\' - weight environment reward with objective saliency\n\t\'q_vals\' - weight agent q_vals with objective saliency'
	                         '\n\t\'info\' - information based legibility by summing environment reward with objective saliency')
	parser.add_argument('--legibility-temp', dest='temp', type=float, required=False, default=0.5, help='Temperature parameter for legibility softmax')
	parser.add_argument('--use-opt-vdn', dest='opt_vdn', action='store_true', help='Signal the use of optimal models with a VDN architecture')
	parser.set_defaults(min_train_performance=MIN_TRAIN_PERFORMANCE)
	return parser.parse_args()


# noinspection DuplicatedCode
def main():
	args = args_parser()
	error = check_args(args)
	if not error and args.n_leg_agents < 1:
		error = '--n-leg-agents must be positive'
	if error:
		print(error)
		return

	n_agents = args.n_agents
	n_leg_agents = min(args.n_leg_agents, n_agents)
	use_vdn = args.use_vdn
	use_cnn = args.use_cnn
	use_tracker = args.use_tracker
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
	log_filename = ('train_pursuit_legible%s_%s-prey_dqn_jax_%dx%d-field_%d-hunters_%d-preys' % ('_vdn' if use_vdn else '', prey_type, field_size[0], field_size[1],
	                                                                                              n_hunters, n_preys)) + '_' + start_time
	model_root = models_root(models_dir, 'legible', use_vdn, field_size, n_hunters, prey_type)
	optim_file = models_root(models_dir, 'single', args.opt_vdn, field_size, n_hunters, prey_type) / 'best' / (model_name(n_preys) + MODEL_SUFFIX + '.model')
	perf_file = performance_file(data_dir, True, prey_type, use_vdn)
	perf_keys = ['%dx%d' % field_size, '%d-hunters' % n_hunters, '%d-preys' % n_preys]
	# Per-seed record of this number of preys (performance_records.record_seed_result)
	train_acc = read_seed_record(perf_file, perf_keys)

	architecture = load_architecture(data_dir, args.architecture)
	if architecture is None:
		print('Architecture %s not found in q_network_architectures.yaml' % args.architecture)
		return
	n_layers, layer_sizes, cnn_properties = architecture

	logger = setup_logging(log_dir / (log_filename + '_log.txt'))
	logger.info('######################################')
	logger.info('Starting Pursuit JAX Legible DQN Train')
	logger.info('######################################')
	if args.buffer_smart_add and args.buffer_method == 'weighted':
		logger.warning('--buffer-method weighted is not implemented in the JAX trainer, using uniform random replacement')
	gc.enable()

	env, test_env = make_envs(n_hunters, prey_type, n_preys, field_size, sight, args.require_catch, args.max_steps, args.catch_reward, use_cnn)
	obs_shape, cnn_shape, ckpt_obs_shape = network_shapes(env, use_cnn)
	obs_dtype = obs_storage_dtype(field_size)

	dqn_args = (env.n_actions, n_layers, nn.relu, layer_sizes, args.gamma, args.dueling_dqn, args.use_ddqn, use_cnn, cnn_properties)
	q_network = DQNetwork(*dqn_args).q_network
	q_values = make_q_values(q_network, obs_shape, cnn_shape)

	if not optim_file.is_file():
		logger.error('Optimal model %s not found, train it with train_pursuit_single_dqn_jax.py first. Exiting script' % optim_file)
		print('Optimal model %s not found, train it with train_pursuit_single_dqn_jax.py first' % optim_file)
		return
	try:
		opt_params = load_model_parameters(optim_file, init_q_params(q_network, jnp.zeros(obs_shape), cnn_shape))
	except ValueError as exc:
		logger.error('Could not load the optimal model %s: %s' % (optim_file, exc))
		print(exc)
		return
	logger.info('Loaded optimal model %s' % optim_file)

	tx = optax.adam(learning_rate=online_lr)
	update = make_pursuit_legible_update(q_values, args.gamma, use_vdn, args.use_ddqn, args.batch_size, n_agents, n_leg_agents)
	evaluate = make_evaluate(test_env, make_legible_act(q_values, n_agents, n_leg_agents), N_TESTS)
	logger.info('Observation shape per hunter: %s, %d parallel environments, %d steps per chunk, %d legible hunters' % (str(obs_shape), n_envs, args.chunk_steps,
	                                                                                                                    n_leg_agents))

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
					project='pursuit-legible', entity='miguel-faria',
					config={
							"field": "%dx%d" % field_size,
							"preys": n_preys,
							"prey_type": prey_type,
							"hunters": n_hunters,
							"legible_agents": n_leg_agents,
							"online_learing_rate": online_lr,
							"target_learning_rate": args.target_learn_rate,
							"discount": args.gamma,
							"eps_decay_type": eps_type,
							"eps_decay": args.eps_decay,
							"dqn_architecture": args.architecture,
							"iterations": n_iterations,
							"beta": args.beta,
							"softmax_temp": args.temp,
							"buffer_size": args.buffer_size,
							"buffer_add": "smart" if args.buffer_smart_add else "plain",
							"buffer_add_method": "uniform" if args.buffer_smart_add else "standard",
							"reward_type": args.leg_reward,
							"batch_size": args.batch_size,
							"curriculum_learning": 'no' if not (args.use_higher_model or args.use_lower_model) else ('lower_model' if args.use_lower_model else 'higher_model'),
							"seed": seed,
							"use_vdn": use_vdn,
							"n_envs": n_envs,
							"chunk_steps": args.chunk_steps,
							"grad_steps": args.grad_steps,
							"trainer": "jax",
					},
					dir=tracker_dir,
					name=('%slegible_jax-l%dx%d-%dh-%dp-%s-s%d-' % ('vdn-' if use_vdn else 'independent-', field_size[0], field_size[1], n_hunters, n_preys,
					                                              prey_type, seed) + start_time),
					tags=args.tags,
					sync_tensorboard=True,
					settings=wandb.Settings(init_timeout=120))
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
			initial_model, found = curriculum_model_path(model_root.absolute() / 'best', n_preys, args.max_preys, logger, args.use_general_model,
			                                             args.curriculum_path, args.improve_trained_model, args.use_lower_model, args.use_higher_model)
			# As the NumPy trainer: --init-eps only applies when starting from another model (and always with --use-higher-model)
			initial_eps = args.initial_eps if (found or args.use_higher_model) else 1.0
			eps_fn = make_eps_fn(eps_type, initial_eps, args.final_eps, args.eps_decay, n_iterations, args.max_steps, args.eps_steps)
			train_chunk = make_legible_train_chunk(env, q_values, update, n_envs, args.chunk_steps, args.grad_steps, args.warmup, args.train_freq,
			                                       args.target_freq, args.target_learn_rate, eps_fn, args.buffer_smart_add, n_leg_agents, args.beta, args.temp,
			                                       args.gamma, args.leg_reward)

			logger.info('Starting training')
			trained_episodes = train_legible_model(env, agent_dqn, q_network, train_chunk, opt_params, n_iterations, args.buffer_size, obs_dtype, online_lr, tx,
			                                       n_envs, seed, logger, cnn_shape, initial_model, use_tracker, tracker_panel, args.debug,
			                                       final_eps=args.final_eps)
			logger.info('Saving final model')
			save_model(agent_dqn, name, run_dir, logger)

			###################
			## Testing Model ##
			###################
			logger.info('Testing trained model')
			success, length, returns, targets = jax.device_get(evaluate((agent_dqn.online_state.params, opt_params), jax.random.PRNGKey(TEST_RNG_SEED)))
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
