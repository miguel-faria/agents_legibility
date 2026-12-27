#! /usr/bin/env python

import os
import sys
import argparse
import numpy as np
import flax.linen as nn
import yaml
import jax
import logging
import time
import gc
import wandb

from dl_algos.single_model_mappo import LegibleSingleMAPPO
from dl_envs.lb_foraging.lb_foraging_coop import FoodCOOPLBForaging
from dl_envs.lb_foraging.lb_foraging import Action
from dl_utilities.performance_records import best_entry, is_new_best, recorded_rate
from pathlib import Path
from itertools import product
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from gymnasium.spaces import MultiBinary
from wandb.wandb_run import Run


RNG_SEED = 13042023
TEST_RNG_SEED = 4072023
N_TESTS = 100
MIN_TRAIN_PERFORMANCE = 0.9


def goal_key(position) -> str:
	return str(tuple(int(x) for x in position))


def load_performances(performance_file: Path, field_idx: str, food_idx: str, food_locs: list) -> Tuple[Dict, Dict]:
	"""Read the PPO performance record, creating the file and missing entries with 0.0."""
	data = {}
	if performance_file.exists():
		with open(performance_file, mode='r', encoding='utf-8') as train_file:
			data = yaml.safe_load(train_file) or {}
	train_acc = data.setdefault(field_idx, {}).setdefault(food_idx, {})
	for loc in food_locs:
		train_acc.setdefault('%s, %s' % (loc[0], loc[1]), 0.0)
	return data, train_acc


def save_performances(performance_file: Path, data: Dict) -> None:
	sorted_keys = [str(t[0]) + 'x' + str(t[1]) for t in sorted([tuple([int(x) for x in key.split('x')]) for key in data.keys()])]
	performance_file.parent.mkdir(parents=True, exist_ok=True)
	with open(performance_file, mode='w', encoding='utf-8') as train_file:
		yaml.safe_dump(dict([[key, data[key]] for key in sorted_keys]), train_file)


def lb_legible_rewards(ppo_model: LegibleSingleMAPPO, obs: np.ndarray, actions: np.ndarray, rewards: np.ndarray, live_goals: List[str], cnn_shape: Tuple,
					   reward_type: str, softmax_temp: float) -> np.ndarray:
	"""
	Legibility reward of the legible agents, computed as in train_lb_legible_dqn_v2: the saliency of the objective among the spawned foods,
	P(goal | obs, action) ~ exp(beta * (Q_g(obs, a) - mean Q_g(obs)) / temp), combined with the environment reward according to ``reward_type``.
	"""
	n_leg = ppo_model.n_leg_agents
	rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
	if len(live_goals) <= 1:
		return rewards[:n_leg].copy()
	formatted = ppo_model.format_obs(obs, cnn_shape)[:n_leg]
	leg_actions = np.asarray(actions).reshape(-1)[:n_leg].astype(int)
	agent_idx = np.arange(n_leg)
	act_q_vals = np.zeros((len(live_goals), n_leg))
	goal_action_q = np.zeros(n_leg)
	for g_idx, goal in enumerate(live_goals):
		q_vals = ppo_model.optimal_q_values(goal, formatted)
		action_q = q_vals[agent_idx, leg_actions]
		if goal == ppo_model.goal:
			goal_action_q = action_q
		act_q_vals[g_idx] = np.exp(ppo_model.beta * (action_q - q_vals.mean(axis=-1)) / softmax_temp)
	saliency = act_q_vals[live_goals.index(ppo_model.goal)] / act_q_vals.sum(axis=0)
	if reward_type == 'reward':
		return saliency * np.maximum(rewards[:n_leg], 1e-3)
	elif reward_type == 'q_vals':
		return saliency * goal_action_q
	elif reward_type == 'info':
		return saliency + rewards[:n_leg]
	return saliency


def train_lb_legible_ppo(env: FoodCOOPLBForaging, ppo_model: LegibleSingleMAPPO, num_iterations: int, n_foods_spawn: int, batch_size: int, online_lr: float,
						 reward_type: str, rng_seed: int, logger: logging.Logger, cnn_shape: Tuple[int], softmax_temp: float = 1.0, use_render: bool = False,
						 epoch_logging: bool = False, initial_model_path: str = '', use_tracker: bool = False, performance_tracker: Optional[Run] = None,
						 tracker_panel: str = '', debug: bool = False) -> None:

	rng_gen = np.random.default_rng(rng_seed)
	n_leg = ppo_model.n_leg_agents

	# Setup PPO for training
	env.spawn_players([env.max_player_level] * env.n_players)
	env.spawn_food(n_foods_spawn, env.max_food_level)
	obs, *_ = env.reset()
	if not ppo_model.agent_ppo.ppo_initialized:
		ppo_model.initialize_network(cnn_shape, logger, obs, online_lr, rng_seed, initial_model_path)
	ppo_model.reset_rollout()

	start_time = time.time()
	epoch = 0
	sys.stdout.flush()
	avg_episode_len = []

	for it in range(num_iterations):
		if use_render:
			env.render()
		done = False
		episode_rewards = 0
		episode_start = epoch
		episode_losses = []
		logger.info("Iteration %d out of %d" % (it + 1, num_iterations))
		logger.info('Agents: ' + ', '.join(['%s @ (%d, %d) with level %d' % (player.player_id, *player.position, player.level) for player in env.players]))
		logger.info('Number of food spawn:\t%d' % n_foods_spawn)
		logger.info('Food locations: ' + ', '.join(['(%d, %d)' % pos for pos in ([env.obj_food] + env.food_spawn_pos if n_foods_spawn < env.max_foods else env.food_pos)]))
		logger.info('Food objective: (%d, %d)' % env.obj_food)
		while not done:

			# legible agents follow the policy, the others the optimal model of the objective
			live_goals = [goal_key(food.position) for food in env.foods][:env.n_food_spawn]
			actions, log_probs, values = ppo_model.select_actions(obs, cnn_shape)
			if debug:
				logger.info(env.get_env_log() + 'Actions: ' + str([Action(act).name for act in actions]) + '\n')

			next_obs, rewards, terminated, timeout, infos = env.step(actions)
			if use_render:
				env.render()

			# Obtain the legible rewards
			train_rewards = np.zeros(ppo_model.num_agents, dtype=np.float32)
			train_rewards[:n_leg] = lb_legible_rewards(ppo_model, obs, actions, rewards, live_goals, cnn_shape, reward_type, softmax_temp)
			if terminated:
				train_rewards[:n_leg] /= (1 - ppo_model.agent_ppo.gamma)

			if use_tracker and epoch_logging:
				performance_tracker.log({
						tracker_panel + "-charts/performance/legible_reward": float(np.mean(train_rewards[:n_leg])),
						tracker_panel + "-charts/performance/reward": float(np.mean(np.asarray(rewards)[:n_leg]))}, step=epoch)

			# store new samples
			rollout_full = ppo_model.store_transition(obs, actions, log_probs, values, train_rewards, terminated, timeout, next_obs, cnn_shape)
			episode_rewards += float(np.mean(train_rewards[:n_leg]))
			obs = next_obs
			epoch += 1

			# Check if iteration is over
			if terminated or timeout:
				episode_len = epoch - episode_start
				avg_episode_len += [episode_len]
				logger.info("Episode over:\tLength: %d\tReward: %f\tElapsed: %.2fs" % (episode_len, episode_rewards, time.time() - start_time))
				# Reset params that determine how foods are spawn
				env.food_spawn_pos = None
				env.n_food_spawn = 0
				env.spawn_food(n_foods_spawn, env.max_food_level)
				obs, *_ = env.reset()
				if use_render:
					env.render()
				done = True

			# update the actor-critic when the rollout is full
			if rollout_full:
				metrics = ppo_model.update_model(obs, batch_size, cnn_shape, rng_gen)
				episode_losses += [metrics]
				if use_tracker and epoch_logging:
					performance_tracker.log({tracker_panel + "-charts/losses/" + key: val for key, val in metrics.items()}, step=epoch)
			sys.stdout.flush()

		if use_tracker:
			episode_len = epoch - episode_start
			log_data = {
					tracker_panel + "-charts/performance/mean_episode_return": episode_rewards / episode_len,
					tracker_panel + "-charts/performance/episodic_length": episode_len,
					tracker_panel + "-charts/performance/avg_episode_length": np.mean(avg_episode_len),
					tracker_panel + "-charts/control/iteration": it,
			}
			if episode_losses and not epoch_logging:
				log_data.update({tracker_panel + "-charts/losses/" + key: float(np.mean([m[key] for m in episode_losses])) for key in episode_losses[0]})
			performance_tracker.log(log_data, step=it)


def test_lb_legible_ppo(env: FoodCOOPLBForaging, ppo_model: LegibleSingleMAPPO, loc: Tuple[int, int], n_foods_spawn: int, n_foods: int, food_locs: list,
						player_level: int, cnn_shape: Tuple, logger: logging.Logger, greedy: bool = True) -> Tuple[float, float]:
	"""Success rate and average number of steps, timed out tests included, of the model."""
	tests_passed = 0
	env.seed(TEST_RNG_SEED)
	np.random.seed(TEST_RNG_SEED)
	avg_nr_epochs = []
	n_agents = ppo_model.num_agents
	for i in range(N_TESTS):
		env.set_objective(loc)
		env.spawn_players([player_level] * n_agents)
		env.spawn_food(n_foods_spawn, env.max_food_level)
		obs, *_ = env.reset()
		logger.info('Test number %d' % (i + 1))
		logger.info('Number of food spawn:\t%d' % n_foods_spawn)
		logger.info('Food locations: ' + ', '.join(['(%d, %d)' % pos for pos in ([loc] + env.food_spawn_pos if n_foods_spawn < n_foods else food_locs)]))
		logger.info('Agent positions: ' + ', '.join(['(%d, %d)' % p.position for p in env.players]))
		epoch = 0
		agent_reward = [0] * n_agents
		game_over = False
		finished = False
		while not game_over:
			actions, *_ = ppo_model.select_actions(obs, cnn_shape, greedy=greedy)
			logger.info(env.get_env_log() + 'Actions: ' + str([Action(act).name for act in actions]) + '\n')
			next_obs, rewards, finished, timeout, infos = env.step(actions)
			agent_reward = [agent_reward[idx] + rewards[idx] for idx in range(n_agents)]
			obs = next_obs
			if finished or timeout:
				game_over = True
				env.food_spawn_pos = None
				env.n_food_spawn = 0
			else:
				epoch += 1
			sys.stdout.flush()

		avg_nr_epochs += [epoch]
		if finished:
			tests_passed += 1
			logger.info('Test %d finished in success' % (i + 1))
			logger.info('Number of epochs: %d' % epoch)
			logger.info('Accumulated reward:\n\t' + '\n\t'.join(['- agent %d: %.2f' % (idx + 1, agent_reward[idx]) for idx in range(n_agents)]))
		else:
			logger.info('Test %d timed out' % (i + 1))

	logger.info('Passed %d tests out of %d for location %dx%d' % (tests_passed, N_TESTS, loc[0], loc[1]))
	logger.info('Average number of steps per test: %d' % np.mean(avg_nr_epochs))
	return tests_passed / N_TESTS, float(np.mean(avg_nr_epochs))


def args_parser() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description='Train legible PPO agents for LB Foraging with fixed foods in environment')

	# Multi-agent PPO params
	parser.add_argument('--n-agents', '--nagents', dest='n_agents', type=int, required=True, help='Number of agents in the environment')
	parser.add_argument('--n-leg-agents', dest='n_leg_agents', type=int, default=1, help='Number of legible agents in the environment')
	parser.add_argument('--architecture', dest='architecture', type=str, required=True, help='Network architecture to use from the architectures yaml')
	parser.add_argument('--gamma', dest='gamma', type=float, required=False, default=0.99, help='Discount factor for agent\'s future rewards')
	parser.add_argument('--beta', dest='beta', type=float, required=False, default=0.9, help='Constant that defines how close follow optimal')
	parser.add_argument('--gpu', dest='use_gpu', action='store_true', help='Flag that signals the use of gpu for the training')
	parser.add_argument('--cnn', dest='use_cnn', action='store_true', help='Flag that signals the use of a CNN as entry for the actor-critic architecture')
	parser.add_argument('--tracker', '--tensorboard', dest='use_tracker', action='store_true', help='Flag the signals the use of the wandb performance tracker.')
	parser.add_argument('--reward', dest='leg_reward', type=str, required=True, choices=['simple', 'reward', 'q_vals', 'info'],
	                    help='Type of legible reward signal to use from amongst:\n\t\'simple\' - use just the objective saliency as reward'
	                         '\n\t\'reward\' - weight environment reward with objective saliency\n\t\'q_vals\' - weight optimal q_vals with objective saliency'
	                         '\n\t\'info\' - information based legibility by summing environment reward with objective saliency')
	parser.add_argument('--legibility-temp', dest='temp', type=float, required=False, default=0.5, help='Temperature parameter for legibility softmax')
	parser.add_argument('--optimal-type', dest='optimal_type', type=str, default='dqn', choices=['dqn', 'ppo'],
	                    help='Algorithm of the optimal models: dqn (models from train_lb_single_dqn*.py) or ppo (models from train_lb_single_ppo.py)')
	parser.add_argument('--use-opt-vdn', dest='opt_vdn', action='store_true', help='Signal the use of optimal DQN models with a VDN architecture')
	parser.add_argument('--no-opt-dueling', dest='no_opt_dueling', action='store_true', help='Optimal DQN models do not use a dueling architecture')

	# PPO train parameters
	parser.add_argument('--iterations', dest='n_iterations', type=int, required=True, help='Number of iterations (episodes) to run training')
	parser.add_argument('--batch', dest='batch_size', type=int, required=True, help='Number of samples in each PPO minibatch')
	parser.add_argument('--alpha', dest='learn_rate', type=float, required=False, default=2.5e-4, help='Learn rate for the actor-critic')
	parser.add_argument('--rollout-length', dest='rollout_length', type=int, required=False, default=512, help='Number of environment steps between updates')
	parser.add_argument('--n-epochs', dest='n_epochs', type=int, required=False, default=4, help='Number of passes over each rollout')
	parser.add_argument('--gae-lambda', dest='gae_lambda', type=float, required=False, default=0.95, help='GAE lambda')
	parser.add_argument('--clip-eps', dest='clip_eps', type=float, required=False, default=0.2, help='PPO clipping range')
	parser.add_argument('--vf-coef', dest='vf_coef', type=float, required=False, default=0.5, help='Value loss weight')
	parser.add_argument('--ent-coef', dest='ent_coef', type=float, required=False, default=0.01, help='Entropy bonus weight')
	parser.add_argument('--max-grad-norm', dest='max_grad_norm', type=float, required=False, default=0.5, help='Maximum global gradient norm')
	parser.add_argument('--no-adv-norm', dest='no_adv_norm', action='store_true', help='Do not normalize the advantages of each minibatch')
	parser.add_argument('--stochastic-test', dest='stochastic_test', action='store_true', help='Sample actions when testing instead of acting greedily')
	parser.add_argument('--train-performance', dest='min_train_performance', type=float, default=MIN_TRAIN_PERFORMANCE, help='Minimum performance threshold to skip model train')
	parser.add_argument('--restart', dest='restart_train', action='store_true', help='Flag that signals that train is suppose to restart from a previously saved point.')
	parser.add_argument('--restart-info', dest='restart_info', type=str, nargs='+', required=False, default=None,
	                    help='List with the info required to recover previously saved model and restart from same point: '
	                         '<model_dirname: str> <model_filename: str> Use only in combination with --restart option')
	parser.add_argument('--debug', dest='debug', action='store_true', help='Flag signalling debug mode for model training')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
	parser.add_argument('--epoch-logging', dest='ep_log', action='store_true', help='Log rewards and losses at every step instead of every episode')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='',
	                    help='Directory to store trained models and load optimal models, if left blank stored in default location')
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
	parser.add_argument('--use-general-model', dest='use_general_model', action='store_true', help='Flag that signals using curriculum learning using a model as initial weights.')
	parser.add_argument('--curriculum-path', dest='curriculum_path', type=str, default='', help='Path to the curriculum model to use.')

	# Environment parameters
	parser.add_argument('--n-players', dest='n_players', type=int, default=None, help='Number of players in the foraging environment (defaults to --n-agents)')
	parser.add_argument('--player-level', dest='player_level', type=int, required=True, help='Level of the agents collecting food')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--n-food', dest='n_foods', type=int, required=True, help='Number of food items in the field')
	parser.add_argument('--food-level', dest='food_level', type=int, required=True, help='Level of the food items')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps an episode can to take')
	parser.add_argument('--render', dest='use_render', action='store_true', help='Flag that signals the use of the field render while training')
	parser.add_argument('--n-foods-spawn', dest='n_foods_spawn', type=int, required=True, help='Number of foods to be spawned for training.')
	parser.add_argument('--no-force-coop', dest='no_force_coop', action='store_true', help='Flag denoting that the agents do not need to pick all items in full cooperation')

	return parser.parse_args()


def curriculum_model(args: argparse.Namespace, model_path: Path, loc: Tuple[int, int], n_foods_spawn: int, n_foods: int, food_level: int, logger: logging.Logger) -> str:
	model_name = 'food_%dx%d_single_model.model' % (loc[0], loc[1])
	if args.use_general_model:
		return args.curriculum_path
	elif args.improve_trained_model:
		n_foods_model = n_foods_spawn
	elif args.use_lower_model and n_foods_spawn > 1:
		n_foods_model = n_foods_spawn - 1
	elif args.use_higher_model and n_foods_spawn < n_foods:
		n_foods_model = n_foods_spawn + 1
	else:
		logger.info('Training model from scratch')
		return ''
	curriculum_path = model_path.parent.parent.absolute() / ('%d-foods_%d-food-level' % (n_foods_model, food_level)) / 'best' / model_name
	if curriculum_path.exists():
		logger.info('Using model trained with %d foods spawned as a baseline' % n_foods_model)
		return str(curriculum_path)
	logger.info('Model trained with %d foods spawned not found, training from scratch' % n_foods_model)
	return ''


# noinspection DuplicatedCode
def main():
	args = args_parser()

	n_agents = args.n_agents
	n_players = args.n_players if args.n_players is not None else n_agents
	n_leg_agents = min(args.n_leg_agents, n_agents)
	architecture = args.architecture
	gamma = args.gamma
	beta = args.beta
	use_cnn = args.use_cnn
	use_tracker = args.use_tracker
	tracker_dir = args.tracker_dir
	leg_reward = args.leg_reward
	temp = args.temp
	optimal_type = args.optimal_type
	train_thresh = args.min_train_performance
	n_iterations = args.n_iterations
	batch_size = args.batch_size
	learn_rate = args.learn_rate
	restart_info = args.restart_info

	player_level = args.player_level
	field_lengths = args.field_lengths
	n_foods = args.n_foods
	food_level = args.food_level
	max_steps = args.max_steps
	n_foods_spawn = args.n_foods_spawn
	force_coop = not args.no_force_coop

	if args.use_higher_model and args.use_lower_model:
		print('Attempt at using curriculum learning using both model trained with one more and one less food item spawned')
		return
	if args.restart_train and (restart_info is None or len(restart_info) < 2):
		print('[ARGS ERROR] --restart requires --restart-info <model_dirname> <model_filename>')
		return
	if optimal_type == 'ppo' and leg_reward == 'q_vals':
		print('[ARGS ERROR] The q_vals legible reward requires optimal DQN models (--optimal-type dqn)')
		return

	os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = args.fraction
	if not args.use_gpu:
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
	if tracker_dir == '':
		tracker_dir = log_dir
	coop_tag = '_mixed' if not force_coop else ''
	log_filename = (('train_lb_coop%s_legible_ppo_%dx%d-field_%d-agents_%d-foods_%d-food-level' % (coop_tag, field_size[0], field_size[1], n_players, n_foods_spawn,
	                                                                                               food_level)) + '_' + now.strftime("%Y%m%d-%H%M%S"))
	config_dirs = Path('%dx%d-field' % (field_size[0], field_size[1])) / ('%d-agents' % n_players) / ('%d-foods_%d-food-level' % (n_foods_spawn, food_level))
	model_path = models_dir / ('lb_coop%s_legible_ppo' % coop_tag) / config_dirs / now.strftime("%Y%m%d-%H%M%S")
	if optimal_type == 'dqn':
		optim_dir = models_dir / ('lb_coop%s_single%s_dqn' % (coop_tag, '_vdn' if args.opt_vdn else '')) / config_dirs / 'best'
	else:
		optim_dir = models_dir / ('lb_coop%s_single_ppo' % coop_tag) / config_dirs / 'best'
	performance_file = data_dir / 'performances' / 'lb_foraging' / ('train_legible_ppo_performances_%sa%s.yaml' % (str(n_agents), coop_tag))
	field_idx = str(field_size[0]) + 'x' + str(field_size[1])

	with open(data_dir / 'configs' / 'layouts' / 'lb_foraging' / 'field_configs.yaml') as config_file:
		config_params = yaml.safe_load(config_file)
		if field_idx in config_params['food_locs'].keys():
			food_locs = [tuple(x) for x in config_params['food_locs'][field_idx]]
		else:
			food_locs = [tuple(x) for x in product(range(field_size[0]), range(field_size[1]))]
	performance_data, train_acc = load_performances(performance_file, field_idx, str(n_foods_spawn) + '-food', food_locs)
	locs_train = [loc for loc in food_locs if recorded_rate(train_acc['%s, %s' % (loc[0], loc[1])]) < train_thresh]

	with open(data_dir / 'configs' / 'q_network_architectures.yaml') as architecture_file:
		arch_data = yaml.safe_load(architecture_file)
		if architecture not in arch_data.keys():
			print('[ARGS ERROR] Architecture %s not found in the architectures yaml' % architecture)
			return
		n_layers = arch_data[architecture]['n_layers']
		layer_sizes = arch_data[architecture]['layer_sizes']
		cnn_properties = [arch_data[architecture]['n_cnn_layers'], arch_data[architecture]['cnn_size'],
		                  [tuple(elem) for elem in arch_data[architecture]['cnn_kernel']], [tuple(elem) for elem in arch_data[architecture]['pool_window']]]

	if len(logging.root.handlers) > 0:
		for handler in logging.root.handlers:
			logging.root.removeHandler(handler)
	Path.mkdir(log_dir, parents=True, exist_ok=True)
	logging.basicConfig(filename=(log_dir / (log_filename + '_log.txt')), filemode='w', format='%(name)s %(asctime)s %(levelname)s:\t%(message)s',
	                    level=logging.INFO)
	logger = logging.getLogger('INFO')
	err_logger = logging.getLogger('ERROR')
	handler = logging.StreamHandler(sys.stderr)
	handler.setFormatter(logging.Formatter('%(name)s - %(levelname)s - %(message)s'))
	err_logger.addHandler(handler)

	logger.info('#######################################')
	logger.info('Starting LB Foraging Legible PPO Train')
	logger.info('#######################################')

	# One optimal model per food location, named as saved by the optimal training scripts
	optim_models = {goal_key(loc): 'food_%dx%d_single_model.model' % (loc[0], loc[1]) for loc in food_locs}
	missing = [name for name in optim_models.values() if not (optim_dir / name).is_file()]
	if missing:
		err_logger.error('Optimal %s models missing in %s: %s' % (optimal_type.upper(), optim_dir, ', '.join(missing)))
		logger.error('Optimal %s models missing in %s: %s' % (optimal_type.upper(), optim_dir, ', '.join(missing)))
		return
	Path.mkdir(model_path, parents=True, exist_ok=True)
	gc.enable()

	####################
	## Training Model ##
	####################
	if len(locs_train) > 0:
		wandb_run = None
		try:
			if use_tracker:
				wandb_run = wandb.init(project='lb-foraging-legible', entity='miguel-faria',
				                       config={
						                       "algorithm": "ppo",
						                       "field": "%dx%d" % (field_size[0], field_size[1]),
						                       "agents": n_agents,
						                       "legible_agents": n_leg_agents,
						                       "foods": n_foods,
						                       "online_learing_rate": learn_rate,
						                       "discount": gamma,
						                       "gae_lambda": args.gae_lambda,
						                       "clip_eps": args.clip_eps,
						                       "vf_coef": args.vf_coef,
						                       "ent_coef": args.ent_coef,
						                       "rollout_length": args.rollout_length,
						                       "ppo_epochs": args.n_epochs,
						                       "architecture": architecture,
						                       "iterations": n_iterations,
						                       "beta": beta,
						                       "softmax_temp": temp,
						                       "reward_type": leg_reward,
						                       "optimal_models": optimal_type,
						                       "batch_size": batch_size,
						                       "curriculum_learning": 'no' if not (args.use_higher_model or args.use_lower_model) else ('lower_model' if args.use_lower_model else 'higher_model'),
						                       "full_cooperation": force_coop
				                       },
				                       dir=tracker_dir,
				                       name=('ppo-%slegible-l%dx%d-%df-' % ('mixed-' if not force_coop else '', field_size[0], field_size[1], n_foods_spawn) +
				                             now.strftime("%Y%m%d-%H%M%S")),
				                       sync_tensorboard=True)
			logger.info('Starting training for different food locations')
			for loc in locs_train:
				logger.info('Training for location: %dx%d' % (loc[0], loc[1]))
				logger.info('Environment setup')
				env = FoodCOOPLBForaging(n_players, player_level, field_size, n_foods, sight, max_steps, force_coop, food_level, RNG_SEED, food_locs,
				                         use_encoding=True, agent_center=True, grid_observation=use_cnn, use_render=args.use_render)
				env.seed(RNG_SEED)
				env.set_objective(loc)
				logger.info('Setup multi-agent PPO')
				n_actions = env.action_space[0].n
				if isinstance(env.observation_space, MultiBinary):
					obs_space = MultiBinary([*env.observation_space.shape[1:]])
				else:
					obs_space = env.observation_space[0]
				cnn_shape = (0,) if not use_cnn else (*obs_space.shape[1:], obs_space.shape[0])
				agent_obs_shape = (1, *cnn_shape) if use_cnn else obs_space.shape
				ppo_model = LegibleSingleMAPPO(n_agents, n_actions, n_layers, nn.relu, layer_sizes, gamma, beta, optim_dir, optim_models, goal_key(loc), agent_obs_shape,
				                               n_legible_agents=n_leg_agents, optimal_model_type=optimal_type, optimal_dueling=not args.no_opt_dueling,
				                               rollout_length=args.rollout_length, n_epochs=args.n_epochs, gae_lambda=args.gae_lambda, clip_eps=args.clip_eps,
				                               vf_coef=args.vf_coef, ent_coef=args.ent_coef, max_grad_norm=args.max_grad_norm,
				                               normalize_advantages=not args.no_adv_norm, use_cnn=use_cnn, cnn_properties=cnn_properties)
				if args.restart_train:
					logger.info('Load trained model')
					ppo_model.load_checkpoint(restart_info[1], model_path.parent.absolute() / restart_info[0], logger)

				curriculum_model_path = curriculum_model(args, model_path, loc, n_foods_spawn, n_foods, food_level, logger)
				logger.info('Starting train')
				tracker_panel = 'l%dx%d-%df-t%dx%d' % (field_size[0], field_size[1], n_foods_spawn, loc[0], loc[1])
				train_lb_legible_ppo(env, ppo_model, n_iterations, n_foods_spawn, batch_size, learn_rate, leg_reward, RNG_SEED, logger, cnn_shape, temp,
				                     args.use_render, args.ep_log, curriculum_model_path, use_tracker, wandb_run, tracker_panel, args.debug)
				env.close()
				logger.info('Saving final model')
				ppo_model.save_model(('food_%dx%d' % (loc[0], loc[1])), model_path, logger)
				ppo_model.save_checkpoint(('food_%dx%d' % (loc[0], loc[1])), model_path, logger)

				####################
				## Testing Model ##
				####################
				logger.info('Testing for location: %dx%d' % (loc[0], loc[1]))
				env = FoodCOOPLBForaging(n_players, player_level, field_size, n_foods, sight, max_steps, force_coop, food_level, TEST_RNG_SEED, food_locs,
				                         use_encoding=True, agent_center=True, grid_observation=use_cnn)
				performance, avg_steps = test_lb_legible_ppo(env, ppo_model, loc, n_foods_spawn, n_foods, food_locs, player_level, cnn_shape, logger, not args.stochastic_test)
				env.close()
				if is_new_best(train_acc['%s, %s' % (loc[0], loc[1])], performance, avg_steps):
					logger.info('Updating best model for current loc')
					Path.mkdir(model_path.parent.absolute() / 'best', parents=True, exist_ok=True)
					ppo_model.save_model(('food_%dx%d' % (loc[0], loc[1])), model_path.parent.absolute() / 'best', logger)
					ppo_model.save_checkpoint(('food_%dx%d' % (loc[0], loc[1])), model_path.parent.absolute() / 'best', logger)
					train_acc['%s, %s' % (loc[0], loc[1])] = best_entry(performance, avg_steps)

				logger.info('Updating best training performances record with %dx%d results' % (loc[0], loc[1]))
				save_performances(performance_file, performance_data)
				del env, ppo_model
				gc.collect()

		except KeyboardInterrupt:
			logger.info('Caught keyboard interrupt, cleaning up and closing.')
			save_performances(performance_file, performance_data)

		finally:
			if wandb_run is not None:
				wandb_run.finish()
	else:
		logger.info('All food locations are above the performance threshold, nothing to train')


if __name__ == '__main__':
	main()
