#! /usr/bin/env python
"""
Trains optimal Overcooked models in JaxMARL's OvercookedV2 (through dl_envs.overcooked_v2_jax.OvercookedV2Jax): one (VDN or independent) DQN
shared by all agents, either one model per recipe (`--goals`, default every recipe of the layout; the recipe is kept at every reset) or one
model for all recipes (`--all-recipes`, a uniformly random recipe at every reset, so the agents must see the recipe). Each model is then
tested on N_TESTS episodes and kept as the best one when it beats the recorded success rate (a correct delivery before the timeout).

These models are the "optimal" per-recipe models of the legibility reward: OvercookedV2Jax.goal_obs gives the observations with each recipe,
and a legible agent is rewarded by how much its actions single out the true recipe. They should be trained with every agent informed (the
default), as goal_obs shows the recipe to every agent.

The training loop is the vectorised one of the LB-Foraging JAX trainers (see overcooked_jax_common.py): `--n-envs` environments stepped with
`vmap`, `--chunk-steps` steps per jitted `lax.scan` call, training stops after exactly `--iterations` episodes.

The agents' reward is the delivery reward plus a weight times OvercookedV2's shaped rewards; the weight goes linearly from --shaped-reward to
--shaped-reward-final over --shaped-reward-steps environment steps (constant by default), and is applied to the whole replay buffer when it is
sampled. Tests start from random agent positions (unless --fixed-test-positions), follow the greedy policy or an epsilon-greedy one with
--test-eps (whose success rate then picks the best model, the greedy one being logged too) and report returns with the final weight.

Models: models/overcooked_single[_vdn]_dqn_jax/<layout>[_r<recipes>][_view<k>]/<n>-agents/{<seed>/<time>,best}/<recipe-<i>|all-recipes>_single_model.model
(with the checkpoints next to them). Success rates: data/performances/overcooked/train_performances[_vdn]_jax.yaml
(<layout>[_r<recipes>][_view<k>] -> <n>-agents -> <recipe-<i>|all-recipes>). --recipes replaces the layout's recipes with a custom list
(e.g. --recipes 0,0,1 0,1,1 1,1,1; goal i is the i-th recipe), whose models and performances go under <layout>_r<recipes> (e.g. _r001-011-111).
"""

import argparse
import gc
import numpy as np
import flax.linen as nn
import optax
import wandb

from dl_algos.dqn import DQNetwork
from dl_utilities.performance_records import read_seed_record, record_seed_result, seed_trained, seeds_to_train
from trainers.lb_jax_common import make_eps_fn, make_loss, make_update, save_model, load_checkpoint, load_architecture, setup_logging, configure_jax
from trainers.overcooked_jax_common import (make_envs, make_train_chunk, make_shaped_weight_fn, make_evaluate, make_test_act, make_overcooked_q_values,
                                            train_optimal_model, run_tests, log_settings, run_config, goal_name, layout_key, models_root, performance_file,
                                            curriculum_model_path, add_common_args, add_goal_args, check_args, training_goals, network_shapes, check_cnn_fits)
from pathlib import Path
from datetime import datetime


RNG_SEED = 6102023
TEST_RNG_SEED = 4072023
N_TESTS = 250
MIN_TRAIN_PERFORMANCE = 0.9


def args_parser() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description='Train optimal DQNs for OvercookedV2 with a vectorised pure-JAX training loop')
	add_common_args(parser)
	add_goal_args(parser)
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

	use_vdn = args.use_vdn
	use_cnn = args.use_cnn
	use_tracker = args.use_tensorboard
	n_iterations = args.n_iterations
	online_lr = args.learn_rate
	n_envs = args.n_envs
	seeds = args.seeds if args.seeds is not None else [RNG_SEED]
	configure_jax(args.fraction, args.use_gpu)
	shaped_final = args.shaped_reward_scale if args.shaped_reward_final is None else args.shaped_reward_final

	try:
		env, test_env = make_envs(args.layout, args.max_steps, args.agent_view_size, args.informed_agents, args.shaped_reward_scale, args.negative_rewards,
		                          args.start_cooking_interaction, args.random_agent_positions, not args.fixed_test_positions, shaped_final,
		                          recipes=args.recipes)
	except ValueError as e:
		print(e)
		return
	n_agents = env.n_agents
	goals, error = training_goals(args, env)
	if error:
		print(error)
		return

	now = datetime.now()
	home_dir = Path(__file__).parent.parent.parent.absolute()
	log_dir = Path(args.logs_dir) if args.logs_dir != '' else home_dir / 'logs'
	data_dir = Path(args.data_dir) if args.data_dir != '' else home_dir / 'data'
	models_dir = Path(args.models_dir) if args.models_dir != '' else home_dir / 'models'
	for directory in (models_dir, log_dir, data_dir):
		Path.mkdir(directory, parents=True, exist_ok=True)
	tracker_dir = args.tracker_dir if args.tracker_dir != '' else log_dir
	start_time = now.strftime("%Y%m%d-%H%M%S")
	layout_dir = layout_key(args.layout, args.agent_view_size, args.recipes)
	log_filename = 'train_overcooked_single%s_dqn_jax_%s_%d-agents_%s' % ('_vdn' if use_vdn else '', layout_dir, n_agents, start_time)
	model_root = models_root(models_dir, 'single', use_vdn, args.layout, args.agent_view_size, n_agents, args.recipes)
	perf_file = performance_file(data_dir, False, use_vdn)

	architecture = load_architecture(data_dir, args.architecture)
	if architecture is None:
		print('Architecture %s not found in q_network_architectures.yaml' % args.architecture)
		return
	n_layers, layer_sizes, cnn_properties = architecture
	if use_cnn:
		error = check_cnn_fits(env.obs_shape, cnn_properties)
		if error:
			print(error)
			return

	logger = setup_logging(log_dir / (log_filename + '_log.txt'))
	logger.info('##################################')
	logger.info('Starting Overcooked JAX DQN Train')
	logger.info('##################################')
	if not env.informed_agents.all():
		logger.warning('Agents %s do not see the recipe: the legibility reward shows the recipe to every agent, so optimal models should be trained '
		               'with every agent informed' % np.nonzero(~env.informed_agents)[0].tolist())
	if args.all_recipes and not env.informed_agents.any():
		logger.warning('No agent sees the recipe: an all-recipes model cannot tell which recipe to cook')
	gc.enable()

	net_shape, cnn_shape, ckpt_obs_shape = network_shapes(env, use_cnn)
	dqn_args = (env.n_actions, n_layers, nn.relu, layer_sizes, args.gamma, args.dueling_dqn, args.use_ddqn, use_cnn, cnn_properties)
	q_network = DQNetwork(*dqn_args).q_network
	tx = optax.adam(learning_rate=online_lr)
	q_values = make_overcooked_q_values(q_network, env, use_cnn)
	update = make_update(make_loss(q_values, args.gamma, use_vdn, args.use_ddqn), args.batch_size, use_vdn, n_agents)
	eps_fn = make_eps_fn(args.eps_type, args.initial_eps, args.final_eps, args.eps_decay, n_iterations, args.max_steps, args.eps_steps)
	shaped_weight_fn = make_shaped_weight_fn(args.shaped_reward_scale, shaped_final, args.shaped_reward_steps)
	train_chunk = make_train_chunk(env, q_values, update, n_envs, args.chunk_steps, args.grad_steps, args.warmup, args.train_freq, args.target_freq,
	                               args.target_learn_rate, eps_fn, args.buffer_smart_add, shaped_weight_fn)
	evaluate = make_evaluate(test_env, make_test_act(q_values, args.test_eps), N_TESTS)
	greedy_evaluate = make_evaluate(test_env, make_test_act(q_values, 0.0), N_TESTS) if args.test_eps > 0 else None
	log_settings(logger, args, env, test_env, net_shape, shaped_final)

	try:
		for goal in goals:
			name = goal_name(goal)
			perf_keys = [layout_dir, '%d-agents' % n_agents, name]
			# Per-seed record of this recipe model (performance_records.record_seed_result)
			train_acc = read_seed_record(perf_file, perf_keys)
			if not seeds_to_train(train_acc, seeds, args.min_train_performance):
				logger.info('Every seed of %s already reached %.3f, skipping' % (name, args.min_train_performance))
				continue
			logger.info('Training model %s' % name)
			try:
				for seed in seeds:
					if seed_trained(train_acc, seed, args.min_train_performance):
						logger.info('Seed %d of %s already reached %.3f, skipping' % (seed, name, args.min_train_performance))
						continue
					logger.info('Starting training for seed: %d' % seed)
					wandb_run = wandb.init(
							project='overcooked-optimal', entity='miguel-faria',
							config=run_config(args, env, test_env, name, seed, shaped_final),
							dir=tracker_dir,
							name='%ssingle_jax-%s-%da-%s-s%d-%s' % ('vdn-' if use_vdn else 'independent-', layout_dir, n_agents, name, seed, start_time),
							tags=args.tags,
							sync_tensorboard=True)
					run_dir = model_root / str(seed) / start_time
					Path.mkdir(run_dir, parents=True, exist_ok=True)
					tracker_panel = '%s-%s' % (layout_dir, name)
					if use_tracker:
						wandb.define_metric(tracker_panel + "-charts/control/iteration")
						wandb.define_metric(tracker_panel + "-charts/*", step_metric=tracker_panel + "-charts/control/iteration")
					agent_dqn = DQNetwork(*dqn_args)
					if args.restart_train:
						logger.info('Load trained model')
						load_checkpoint(agent_dqn, args.restart_info[1], model_root.absolute() / args.restart_info[0], logger, ckpt_obs_shape, online_lr)
					initial_model = curriculum_model_path(model_root.absolute() / 'best', goal, logger, args.use_general_model, args.curriculum_path,
					                                      args.improve_trained_model, args.use_all_recipes_model)

					logger.info('Starting training')
					trained_episodes = train_optimal_model(env, agent_dqn, q_network, train_chunk, goal, n_iterations, args.buffer_size, online_lr, tx, n_envs,
					                                       seed, logger, use_cnn, initial_model, use_tracker, tracker_panel, args.debug, final_eps=args.final_eps)
					logger.info('Saving final model')
					save_model(agent_dqn, name, run_dir, logger)

					###################
					## Testing Model ##
					###################
					logger.info('Testing trained model')
					success_rate, test_metrics = run_tests(logger, test_env, evaluate, greedy_evaluate, agent_dqn.online_state.params, goal, TEST_RNG_SEED,
					                                       N_TESTS, args.test_eps)
					if use_tracker:
						wandb.log({tracker_panel + "-charts/performance/test_average_steps": np.mean(length), tracker_panel + "-charts/control/iteration": trained_episodes})
						wandb.log({tracker_panel + '-charts/performance/' + key: value for key, value in test_metrics.items()} |
						          {tracker_panel + '-charts/control/iteration': trained_episodes})

					logger.info('Recording seed %d results' % seed)
					if record_seed_result(perf_file, perf_keys, seed, start_time, success_rate):
						logger.info('Updating best model')
						Path.mkdir(model_root.absolute() / 'best', parents=True, exist_ok=True)
						save_model(agent_dqn, name, model_root.absolute() / 'best', logger)

					del agent_dqn
					gc.collect()
					wandb_run.finish()

			except KeyboardInterrupt:
				logger.info('Caught keyboard interrupt, cleaning up and closing.')
				raise

	except KeyboardInterrupt:
		pass

	finally:
		wandb.finish()


if __name__ == '__main__':
	main()
