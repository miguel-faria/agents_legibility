#! /usr/bin/env python
"""
Trains legible Overcooked models in JaxMARL's OvercookedV2 (through dl_envs.overcooked_v2_jax.OvercookedV2Jax): the first --n-leg-agents
agents share the (VDN or independent) DQN being trained and are rewarded by how much their actions single out the recipe of the episode, the
other agents follow the frozen optimal model of that recipe. Either one model per recipe (`--goals`, default every recipe of the layout)
or one for all recipes (`--all-recipes`, a uniformly random recipe at every reset).

The legibility reward (--reward, --beta, --legibility-temp; see overcooked_jax_legible_common.py) compares the optimal Q-values of the action
taken under every recipe of the layout. It needs the best optimal models (train_overcooked_single_dqn_jax.py) of the same layout, recipes, view size,
number of agents and architecture: the recipe-<i> models of every recipe, or the all-recipes one with --all-recipes; the trainer exits if
one is missing. The frozen agents know the recipe, so every agent is informed (--informed-agents cannot leave any out), and layouts with a
single recipe are refused, as they have no goal to communicate. In layouts where a legible agent cannot reach the ingredients
(grounded_coord_simple) its optimal actions depend little on the recipe and the reward says little.

The training loop, the schedule of the shaped rewards' weight and the tests are those of the optimal trainer. The tests are played by the
legible agents with the frozen optimal ones, and the best model is the one with the highest success rate, as in the LB-Foraging and
Pursuit legible trainers: they do not measure the legibility of the behaviour.

Models: models/overcooked_legible[_vdn]_dqn_jax/<layout>[_r<recipes>][_view<k>]/<n>-agents/{<seed>/<time>,best}/<recipe-<i>|all-recipes>_single_model.model
(with the checkpoints next to them). Success rates: data/performances/overcooked/train_legible_performances[_vdn]_jax.yaml
(<layout>[_r<recipes>][_view<k>] -> <n>-agents -> <recipe-<i>|all-recipes>). --recipes replaces the layout's recipes with a custom list
(e.g. --recipes 0,0,1 0,1,1 1,1,1; goal i is the i-th recipe), whose models and performances go under <layout>_r<recipes> (e.g. _r001-011-111).
"""

import argparse
import gc
import jax.numpy as jnp
import flax.linen as nn
import optax
import wandb

from dl_algos.dqn import DQNetwork
from dl_utilities.performance_records import read_seed_record, record_seed_result, seed_trained, seeds_to_train
from trainers.lb_jax_common import make_eps_fn, save_model, load_checkpoint, load_architecture, setup_logging, configure_jax, init_q_params
from trainers.overcooked_jax_common import (make_envs, make_shaped_weight_fn, make_evaluate, make_test_act, make_overcooked_q_values, run_tests,
                                            log_settings, run_config, goal_name, layout_key, models_root, performance_file, curriculum_model_path,
                                            add_common_args, add_goal_args, check_args, training_goals, network_shapes, check_cnn_fits)
from trainers.overcooked_jax_legible_common import (LEGIBLE_REWARDS, load_optimal_params, make_legible_train_chunk, make_team_q_values,
                                                    train_legible_model)
from pathlib import Path
from datetime import datetime


RNG_SEED = 3062025
TEST_RNG_SEED = 4072023
N_TESTS = 250
MIN_TRAIN_PERFORMANCE = 0.9


def args_parser() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description='Train legible DQNs for OvercookedV2 with a vectorised pure-JAX training loop')
	add_common_args(parser)
	add_goal_args(parser)
	parser.add_argument('--n-leg-agents', dest='n_leg_agents', type=int, default=1, help='Number of legible agents (the first ones)')
	parser.add_argument('--reward', dest='leg_reward', type=str, required=True, choices=list(LEGIBLE_REWARDS),
	                    help='Legible reward, with p the probability of the true recipe given the action: \'simple\' - p, \'reward\' - p times the '
	                         'environment reward, \'q_vals\' - p times the optimal Q-value of the action, \'info\' - p plus the environment reward')
	parser.add_argument('--beta', dest='beta', type=float, required=False, default=0.9, help='Constant that defines how close follow optimal')
	parser.add_argument('--legibility-temp', dest='temp', type=float, required=False, default=0.5, help='Temperature parameter for legibility softmax')
	parser.add_argument('--use-opt-vdn', dest='opt_vdn', action='store_true', help='Use the optimal models trained with VDN')
	parser.add_argument('--tracker', dest='use_tracker', action='store_true', help='Flag the signals the use of the wandb performance tracker')
	parser.set_defaults(min_train_performance=MIN_TRAIN_PERFORMANCE)
	return parser.parse_args()


# noinspection DuplicatedCode
def main():
	args = args_parser()
	error = check_args(args)
	if not error and args.n_leg_agents < 1:
		error = '--n-leg-agents must be positive'
	if not error and args.temp <= 0:
		error = '--legibility-temp must be positive'
	if error:
		print(error)
		return

	use_vdn = args.use_vdn
	use_cnn = args.use_cnn
	use_tracker = args.use_tracker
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
	n_leg_agents = min(args.n_leg_agents, n_agents)
	goals, error = training_goals(args, env)
	if not error and env.n_goals < 2:
		error = 'Layout %s has a single recipe: there is no goal to communicate' % args.layout
	if not error and not env.informed_agents.all():
		error = 'The legible trainer needs every agent informed: the others follow the optimal model of the recipe'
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
	log_filename = 'train_overcooked_legible%s_dqn_jax_%s_%d-agents_%s' % ('_vdn' if use_vdn else '', layout_dir, n_agents, start_time)
	model_root = models_root(models_dir, 'legible', use_vdn, args.layout, args.agent_view_size, n_agents, args.recipes)
	# the optimal models of the same recipes
	optim_dir = models_root(models_dir, 'single', args.opt_vdn, args.layout, args.agent_view_size, n_agents, args.recipes) / 'best'
	perf_file = performance_file(data_dir, True, use_vdn)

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
	logger.info('#########################################')
	logger.info('Starting Overcooked JAX Legible DQN Train')
	logger.info('#########################################')
	gc.enable()

	net_shape, cnn_shape, ckpt_obs_shape = network_shapes(env, use_cnn)
	dqn_args = (env.n_actions, n_layers, nn.relu, layer_sizes, args.gamma, args.dueling_dqn, args.use_ddqn, use_cnn, cnn_properties)
	q_network = DQNetwork(*dqn_args).q_network
	tx = optax.adam(learning_rate=online_lr)
	q_values = make_overcooked_q_values(q_network, env, use_cnn)
	team_q_values = make_team_q_values(q_values, n_agents, n_leg_agents)
	eps_fn = make_eps_fn(args.eps_type, args.initial_eps, args.final_eps, args.eps_decay, n_iterations, args.max_steps, args.eps_steps)
	shaped_weight_fn = make_shaped_weight_fn(args.shaped_reward_scale, shaped_final, args.shaped_reward_steps)
	train_chunk = make_legible_train_chunk(env, q_values, use_vdn, args.use_ddqn, args.batch_size, n_envs, args.chunk_steps, args.grad_steps, args.warmup,
	                                       args.train_freq, args.target_freq, args.target_learn_rate, eps_fn, args.buffer_smart_add, shaped_weight_fn,
	                                       n_leg_agents, args.beta, args.temp, args.gamma, args.leg_reward)
	evaluate = make_evaluate(test_env, make_test_act(team_q_values, args.test_eps), N_TESTS)
	greedy_evaluate = make_evaluate(test_env, make_test_act(team_q_values, 0.0), N_TESTS) if args.test_eps > 0 else None
	log_settings(logger, args, env, test_env, net_shape, shaped_final)
	logger.info('%d legible agents, reward %s, beta %g, temperature %g' % (n_leg_agents, args.leg_reward, args.beta, args.temp))

	# Every optimal model is loaded before training the first one, so that a missing model stops the run at once
	template = init_q_params(q_network, jnp.zeros(net_shape), cnn_shape)
	try:
		opt_params = {goal: load_optimal_params(optim_dir, goal, env.n_goals, template) for goal in goals}
	except (FileNotFoundError, ValueError) as exc:
		logger.error('Could not load the optimal models: %s. Exiting script' % exc)
		print(exc)
		return
	logger.info('Loaded the optimal models from %s' % optim_dir)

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
							project='overcooked-legible', entity='miguel-faria',
							config=run_config(args, env, test_env, name, seed, shaped_final) |
							       {"legible_agents": n_leg_agents, "reward_type": args.leg_reward, "beta": args.beta, "softmax_temp": args.temp,
							        "use_vdn": use_vdn, "optimal_vdn": args.opt_vdn},
							dir=tracker_dir,
							name='%slegible_jax-%s-%da-%s-s%d-%s' % ('vdn-' if use_vdn else 'independent-', layout_dir, n_agents, name, seed, start_time),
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
					trained_episodes = train_legible_model(env, agent_dqn, q_network, train_chunk, opt_params[goal], goal, n_iterations, args.buffer_size,
					                                       online_lr, tx, n_envs, seed, logger, use_cnn, initial_model, use_tracker, tracker_panel, args.debug,
					                                       final_eps=args.final_eps)
					logger.info('Saving final model')
					save_model(agent_dqn, name, run_dir, logger)

					###################
					## Testing Model ##
					###################
					logger.info('Testing trained model')
					success_rate, test_metrics = run_tests(logger, test_env, evaluate, greedy_evaluate,
					                                       (agent_dqn.online_state.params, opt_params[goal].true), goal, TEST_RNG_SEED, N_TESTS, args.test_eps)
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
