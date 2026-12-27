#! /usr/bin/env python

import os
import sys
import argparse
import numpy as np
import flax.linen as nn
import yaml
import jax
import math
import logging
import time
import gc
import threading
import wandb

from dl_algos.dqn import DQNetwork, EPS_TYPE
from dl_algos.single_model_madqn import LegibleSingleMADQN
from dl_envs.lb_foraging.lb_foraging_coop import FoodCOOPLBForaging
from dl_envs.lb_foraging.lb_foraging import Action
from dl_utilities.performance_records import best_entry, is_new_best, read_performance, recorded_rate, update_performance
from pathlib import Path
from itertools import product
from typing import List, Tuple, Optional
from datetime import datetime
from gymnasium.spaces import MultiBinary, MultiDiscrete
from wandb.wandb_run import Run


RNG_SEED = 13042023
TEST_RNG_SEED = 4072023
N_TESTS = 100
INTERACTIVE_SESSION = False
MIN_TRAIN_PERFORMANCE = 0.9


def input_callback(env: FoodCOOPLBForaging, stop_flag: threading.Event):
	try:
		while not stop_flag.is_set():
			command = input('Interactive commands:\n\trender - display renderization of the interaction\n\tstop_render - stops the renderization\nCommand: ')
			if command == 'render':
				env.use_render = True
			elif command == 'stop_render':
				if env.use_render:
					env.use_render = False
	
	except KeyboardInterrupt as ki:
		return


def number_food_combinations(max_foods: int, n_foods_spawn: int) -> int:
	n_combinations = math.factorial(max_foods) / (math.factorial(n_foods_spawn) * math.factorial(max_foods - n_foods_spawn))
	n_combinations = max(1,  int(n_combinations * 0.75))
	return n_combinations


def eps_cycle_schedule(cycle_nr: int, max_cycles: int, init_eps: float, final_eps: float, decay_rate: float, eps_type: str) -> float:
	if eps_type == 'linear':
		return max(((final_eps - init_eps) / max_cycles) * cycle_nr / decay_rate + init_eps, final_eps)
	else:
		return max(init_eps - decay_rate ** ((max_cycles - 1) / cycle_nr), final_eps)


def cycle_foods_spawn(max_foods_spawn: int, cycle: int, rng_gen: np.random.Generator) -> int:
	if cycle < 2:
		return max_foods_spawn
	else:
		return int(rng_gen.integers(1, max_foods_spawn + 1))


def get_history_entry(obs: np.ndarray, actions: List[int], n_agents: int) -> List:
	entry = []
	for a_idx in range(n_agents):
		state_str = ' '.join([str(int(x)) for x in obs[a_idx]])
		action = actions[a_idx]
		entry += [state_str, str(action)]
	
	return entry


def get_live_obs_goals(env: FoodCOOPLBForaging) -> Tuple[List, List]:
	
	live_goals = []
	goals_obs = []
	for food in env.foods:
		live_goals.append(str(food.position))
		goals_obs.append(env.make_target_grid_observations(food.position))
	
	return live_goals, goals_obs


def train_legible_dqn(env: FoodCOOPLBForaging, dqn_model: LegibleSingleMADQN, num_iterations: int, n_foods_spawn: int, batch_size: int, optim_learn_rate: float,
                      tau: float, initial_eps: float, final_eps: float, eps_type: str, reward_type: str, rng_seed: int, logger: logging.Logger, cnn_shape: Tuple[int],
                      exploration_decay: float = 0.99, warmup: int = 0, train_freq: int = 1, target_freq: int = 100, tensorboard_frequency: int = 1,
                      greedy_action: bool = True, sofmax_temp: float = 1.0, initial_model_path: str = '', use_tracker: bool = False, performance_tracker: Optional[Run] = None,
                      tracker_panel: str = '', debug: bool = False) -> None:
	
	# np.random.seed(rng_seed)
	rng_gen = np.random.default_rng(rng_seed)
	
	# Setup DQNs for training
	env.spawn_players([env.max_player_level] * env.n_players)
	env.spawn_food(n_foods_spawn, env.max_food_level)
	obs, *_ = env.reset()
	if not dqn_model.agent_dqn.dqn_initialized:
		if dqn_model.agent_dqn.cnn_layer:
			dqn_model.agent_dqn.init_network_states(rng_seed, obs[0].reshape((1, *cnn_shape)), optim_learn_rate, initial_model_path)
		else:
			dqn_model.agent_dqn.init_network_states(rng_seed, obs[0], optim_learn_rate, initial_model_path)
	
	start_time = time.time()
	sys.stdout.flush()
	epoch = 0
	start_record_it = 0
	start_record_epoch = 0
	avg_episode_len = []
	
	for it in range(num_iterations):
		if env.use_render:
			env.render()
		done = False
		episode_rewards = 0
		episode_q_vals = 0
		episode_start = epoch
		avg_loss = []
		logger.info("Iteration %d out of %d" % (it + 1, num_iterations))
		logger.info('Agents: ' + ', '.join(['%s @ (%d, %d) with level %d' % (player.player_id, *player.position, player.level) for player in env.players]))
		logger.info('Number of food spawn:\t%d' % n_foods_spawn)
		logger.info('Food locations: ' + ', '.join(['(%d, %d)' % pos for pos in ([env.obj_food] + env.food_spawn_pos if n_foods_spawn < env.max_foods else env.food_pos)]))
		logger.info('Food objective: (%d, %d)' % env.obj_food)
		# decay exploration
		eps = DQNetwork.eps_update(EPS_TYPE[eps_type], initial_eps, final_eps, exploration_decay, it, num_iterations)
		while not done:
			
			# interact with environment
			explore = rng_gen.random() < eps
			if explore:
				random_actions = env.action_space.sample()
				actions = random_actions[:dqn_model.n_leg_agents].tolist()
				for a_idx in range(dqn_model.n_leg_agents, env.n_players):
					if dqn_model.agent_dqn.cnn_layer:
						q_values = dqn_model.agent_dqn.q_network.apply(dqn_model.optimal_models[dqn_model.goal].params,
						                                               obs[a_idx].reshape((1, *cnn_shape)))[0]
					else:
						q_values = dqn_model.agent_dqn.q_network.apply(dqn_model.optimal_models[dqn_model.goal].params, obs[a_idx])

					if greedy_action:
						action = q_values.argmax(axis=-1)
					else:
						pol = np.isclose(q_values, q_values.max(), rtol=1e-10, atol=1e-10).astype(int)
						pol = pol / pol.sum()
						action = rng_gen.choice(range(env.action_space[0].n), p=pol)
					actions.append(action)
			else:
				actions = []
				for a_idx in range(env.n_players):
					if a_idx < dqn_model.n_leg_agents:
						online_params = dqn_model.agent_dqn.online_state.params
					else:
						online_params = dqn_model.optimal_models[dqn_model.goal].params
					
					if dqn_model.agent_dqn.cnn_layer:
						q_values = dqn_model.agent_dqn.q_network.apply(online_params, obs[a_idx].reshape((1, *cnn_shape)))[0]
					else:
						q_values = dqn_model.agent_dqn.q_network.apply(online_params, obs[a_idx])

					if greedy_action:
						action = q_values.argmax(axis=-1)
					else:
						pol = np.isclose(q_values, q_values.max(), rtol=1e-10, atol=1e-10).astype(int)
						pol = pol / pol.sum()
						action = rng_gen.choice(range(env.action_space[0].n), p=pol)
					# action = jax.device_get(action)
					episode_q_vals += (float(q_values[int(action)]) / dqn_model.num_agents)
					actions += [action]
			if debug:
				logger.info(env.get_env_log() + 'Actions: ' + str([Action(act).name for act in actions]) + ' Explored? %r' % explore + '\n')
			actions = np.array(actions)
			
			next_obs, rewards, terminated, timeout, infos = env.step(actions)
			if env.use_render:
				env.render()
			
			# Obtain the legible rewards
			legible_rewards = np.zeros(dqn_model.n_leg_agents)
			live_goals = [str(food.position) for food in env.foods]
			n_goals = env.n_food_spawn
			if n_goals > 1:
				for a_idx in range(dqn_model.n_leg_agents):
					act_q_vals = np.zeros(n_goals)
					action = actions[a_idx]
					goal_action_q = 0.0
					for g_idx in range(n_goals):
						if dqn_model.agent_dqn.cnn_layer:
							cnn_obs = obs[a_idx].reshape((1, *cnn_shape))
							q_vals = dqn_model.agent_dqn.q_network.apply(dqn_model.optimal_model(live_goals[g_idx]).params, cnn_obs)[0]
						else:
							q_vals = dqn_model.agent_dqn.q_network.apply(dqn_model.optimal_model(live_goals[g_idx]).params, obs[a_idx])
						if dqn_model.goal == live_goals[g_idx]:
							goal_action_q = q_vals[action]
						act_q_vals[g_idx] = np.exp(dqn_model.beta * (q_vals[action] - q_vals.mean()) / sofmax_temp)
					if reward_type == 'reward':
						legible_rewards[a_idx] = (act_q_vals[live_goals.index(dqn_model.goal)] / act_q_vals.sum()) * max(rewards[a_idx], 1e-3)
					elif reward_type == 'q_vals':
						legible_rewards[a_idx] = (act_q_vals[live_goals.index(dqn_model.goal)] / act_q_vals.sum()) * goal_action_q
					elif reward_type == 'info':
						legible_rewards[a_idx] = (act_q_vals[live_goals.index(dqn_model.goal)] / act_q_vals.sum()) + rewards[a_idx]
					else:
						legible_rewards[a_idx] = act_q_vals[live_goals.index(dqn_model.goal)] / act_q_vals.sum()
			
			else:
				for a_idx in range(dqn_model.n_leg_agents):
					legible_rewards[a_idx] = rewards[a_idx]
			
			if terminated:
				finished = np.ones(dqn_model.num_agents)
				legible_rewards = legible_rewards / (1 - dqn_model.agent_dqn.gamma)
			else:
				finished = np.zeros(dqn_model.num_agents)
			
			if use_tracker:
				performance_tracker.log({
						tracker_panel + "-charts/performance/legible_reward": 	sum(legible_rewards) / dqn_model.n_leg_agents,
						tracker_panel + "-charts/performance/reward": 			sum(rewards[:dqn_model.n_leg_agents]) / dqn_model.n_leg_agents},
						step=(epoch + start_record_epoch))
			# store new samples
			if dqn_model.use_vdn:
				dqn_model.replay_buffer.add(obs, next_obs, actions, np.hstack((legible_rewards[:dqn_model.n_leg_agents], rewards[dqn_model.n_leg_agents:])),
				                            finished[0], [infos])
			else:
				for a_idx in range(dqn_model.n_leg_agents):
					dqn_model.replay_buffer.add(obs[a_idx], next_obs[a_idx], actions[a_idx], legible_rewards[a_idx], finished[a_idx], [infos])
			episode_rewards += sum(legible_rewards) / dqn_model.n_leg_agents
			obs = next_obs
			
			# update Q-network and target network
			if epoch >= warmup:
				if epoch % train_freq == 0:
					loss = jax.device_get(dqn_model.update_model(batch_size, epoch, start_time, tensorboard_frequency, logger, cnn_shape))
					avg_loss += [loss]
				
				if epoch % target_freq == 0:
					dqn_model.agent_dqn.update_target_model(tau)
			
			epoch += 1
			sys.stdout.flush()
			
			# Check if iteration is over
			if terminated or timeout:
				episode_len = epoch - episode_start
				avg_episode_len += [episode_len]
				if use_tracker:
					performance_tracker.log({
							tracker_panel + "-charts/performance/mean_episode_q_vals": 	episode_q_vals / episode_len,
							tracker_panel + "-charts/performance/mean_episode_return": 	episode_rewards / episode_len,
							tracker_panel + "-charts/performance/episodic_length":     	episode_len,
							tracker_panel + "-charts/performance/avg_episode_length":  	np.mean(avg_episode_len),
							tracker_panel + "-charts/control/iteration":           		it,
							tracker_panel + "-charts/control/exploration": 				eps,
							tracker_panel + "-charts/losses/td_loss": 					sum(avg_loss) / max(len(avg_loss), 1)
					},
							step=(it + start_record_it))
				logger.info("Episode over:\tLength: %d\tEpsilon: %.5f\tReward: %f" % (epoch - episode_start, eps, episode_rewards))
				# Reset params that determine how foods are spawn
				env.food_spawn_pos = None
				env.n_food_spawn = 0
				env.spawn_food(n_foods_spawn, env.max_food_level)
				obs, *_ = env.reset()
				if env.use_render:
					env.render()
				else:
					env.close_render()
				done = True
				episode_rewards = 0
				episode_q_vals = 0
				episode_start = epoch
				avg_loss = []


def args_parser() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description='Train DQN for LB Foraging with fixed foods in environment')
		
	# Multi-agent DQN params
	parser.add_argument('--n-agents', dest='n_agents', type=int, required=True, help='Number of agents in the environment')
	parser.add_argument('--n-leg-agents', dest='n_leg_agents', type=int, default=1, help='Number of legible agents in the environment')
	parser.add_argument('--architecture', dest='architecture', type=str, required=True, help='DQN architecture to use from the architectures yaml')
	parser.add_argument('--buffer', dest='buffer_size', type=int, required=True, help='Size of the replay buffer in the DQN')
	parser.add_argument('--gamma', dest='gamma', type=float, required=False, default=0.99, help='Discount factor for agent\'s future rewards')
	parser.add_argument('--beta', dest='beta', type=float, required=False, default=0.9, help='Constant that defines how close follow optimal')
	parser.add_argument('--gpu', dest='use_gpu', action='store_true', help='Flag that signals the use of gpu for the training')
	parser.add_argument('--ddqn', dest='use_ddqn', action='store_true', help='Flag that signals the use of a Double DQN')
	parser.add_argument('--vdn', dest='use_vdn', action='store_true', help='Flag that signals the use of a VDN DQN architecture')
	parser.add_argument('--cnn', dest='use_cnn', action='store_true', help='Flag that signals the use of a CNN as entry for the DQN architecture')
	parser.add_argument('--dueling', dest='dueling_dqn', action='store_true', help='Flag that signals the use of a Dueling DQN architecture')
	parser.add_argument('--tracker', dest='use_tracker', action='store_true', help='Flag the signals the use of the wandb performance tracker.')
	parser.add_argument('--reward', dest='leg_reward', type=str, required=True, choices=['simple', 'reward', 'q_vals', 'info'],
						help='Type of legible reward signal to use from amongst:\n\t\'simple\' - use just the objective saliency as reward'
								'\n\t\'reward\' - weight environment reward with objective saliency\n\t\'q_vals\' - weight agent q_vals with objective saliency'
								'\n\t\'info\' - information based legibility by summing environment reward with objective saliency')
	
	# Train parameters
	parser.add_argument('--train-performance', dest='min_train_performance', type=float, default=MIN_TRAIN_PERFORMANCE,
						help='Minimum performance threshold to skip model train')
	parser.add_argument('--iterations', dest='n_iterations', type=int, required=True, help='Number of iterations to run training')
	parser.add_argument('--batch', dest='batch_size', type=int, required=True, help='Number of samples in each training batch')
	parser.add_argument('--train-freq', dest='train_freq', type=int, required=True, help='Number of epochs between each training update')
	parser.add_argument('--target-freq', dest='target_freq', type=int, required=True, help='Number of epochs between updates to target network')
	parser.add_argument('--alpha', dest='learn_rate', type=float, required=False, default=2.5e-4, help='Learn rate for DQN\'s Q network')
	parser.add_argument('--tau', dest='target_learn_rate', type=float, required=False, default=2.5e-6, help='Learn rate for the target network')
	parser.add_argument('--init-eps', dest='initial_eps', type=float, required=False, default=1., help='Exploration rate when training starts')
	parser.add_argument('--final-eps', dest='final_eps', type=float, required=False, default=0.05, help='Minimum exploration rate for training')
	parser.add_argument('--eps-decay', dest='eps_decay', type=float, required=False, default=0.5, help='Decay rate for the exploration update')
	parser.add_argument('--legibility-temp', dest='temp', type=float, required=False, default=0.5, help='Temperature parameter for legibility softmax')
	parser.add_argument('--eps-type', dest='eps_type', type=str, required=False, default='log', choices=['linear', 'exp', 'log', 'epoch'],
						help='Type of exploration rate update to use: linear, exponential (exp), logarithmic (log), epoch based (epoch)')
	parser.add_argument('--warmup-steps', dest='warmup', type=int, required=False, default=10000, help='Number of epochs to pass before training starts')
	parser.add_argument('--tensorboard-freq', dest='tensorboard_freq', type=int, required=False, default=1,
						help='Number of epochs between each log in tensorboard. Use only in combination with --tensorboard option')
	parser.add_argument('--restart', dest='restart_train', action='store_true',
						help='Flag that signals that train is suppose to restart from a previously saved point.')
	parser.add_argument('--restart-info', dest='restart_info', type=str, nargs='+', required=False, default=None,
						help='List with the info required to recover previously saved model and restart from same point: '
								'<model_dirname: str> <model_filename: str> <last_cycle: int> Use only in combination with --restart option')
	parser.add_argument('--debug', dest='debug', action='store_true', help='Flag signalling debug mode for model training')
	parser.add_argument('--use-opt-vdn', dest='opt_vdn', action='store_true', help='Signal the use of optimal models with a VDN architecture')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
	parser.add_argument('--train-tags', dest='tags', type=str, nargs='+', required=False, default=None,
						help='List of tags for grouping in weights and biases, empty by default signaling not to train under a specific set of tags')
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
	parser.add_argument('--use-general-model', dest='use_general_model', action='store_true',
						help='Flag that signals using curriculum learning using a model as initial weights.')
	parser.add_argument('--curriculum-path', dest='curriculum_path', type=str, default='', help='Path to the curriculum model to use.')
	parser.add_argument('--buffer-smart-add', dest='buffer_smart_add', action='store_true',
						help='Flag denoting the use of smart sample add to experience replay buffer instead of first-in first-out')
	parser.add_argument('--buffer-method', dest='buffer_method', type=str, required=False, default='uniform', choices=['uniform', 'weighted'],
						help='Method of deciding how to add new experience samples when replay buffer is full')
	parser.add_argument('--seeds', dest='seeds', nargs='+', type=int, required=False, default=None, help='List of seeds to run the training with.')
	
	# Environment parameters
	parser.add_argument('--n-players', dest='n_players', type=int, required=True, help='Number of players in the foraging environment')
	parser.add_argument('--player-level', dest='player_level', type=int, required=True, help='Level of the agents collecting food')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--n-food', dest='n_foods', type=int, required=True, help='Number of food items in the field')
	parser.add_argument('--food-level', dest='food_level', type=int, required=True, help='Level of the food items')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps an episode can to take')
	parser.add_argument('--render', dest='use_render', action='store_true', help='Flag that signals the use of the field render while training')
	parser.add_argument('--n-foods-spawn', dest='n_foods_spawn', type=int, required=True, help='Number of foods to be spawned for training.')
	parser.add_argument('--no-force-coop', dest='no_force_coop', action='store_true', help='Flag denoting that the agents do not need to pick all items in full cooperation')
	parser.add_argument('--obs-layout', dest='obs_layout', type=str, default='legacy', choices=['legacy', 'fixed'],
						help='legacy: original observation encoding (the one existing models were trained with); fixed: corrected encoding, '
						     'models and performances stored with a "_fixed-obs" suffix')
	args = parser.parse_args()

	return args


# noinspection DuplicatedCode
def main():
	args = args_parser()

	# DQN args
	n_agents = args.n_agents
	n_leg_agents = args.n_leg_agents
	architecture = args.architecture
	buffer_size = args.buffer_size
	gamma = args.gamma
	beta = args.beta
	use_gpu = args.use_gpu
	dueling_dqn = args.dueling_dqn
	use_ddqn = args.use_ddqn
	use_cnn = args.use_cnn
	use_vdn = args.use_vdn
	use_tracker  = args.use_tracker
	tracker_dir = args.tracker_dir
	leg_reward = args.leg_reward
	
	# Train args
	train_thresh = args.min_train_performance
	n_iterations = args.n_iterations
	batch_size = args.batch_size
	train_freq = args.train_freq
	target_freq = args.target_freq
	learn_rate = args.learn_rate
	target_update_rate = args.target_learn_rate
	initial_eps = args.initial_eps
	final_eps = args.final_eps
	eps_decay = args.eps_decay
	eps_type = args.eps_type
	warmup = args.warmup
	tensorboard_freq = args.tensorboard_freq
	restart_train = args.restart_train
	restart_info = args.restart_info
	debug = args.debug
	temp = args.temp
	optim_vdn = args.opt_vdn
	use_lower_model = args.use_lower_model
	use_higher_model = args.use_higher_model
	improve_trained_model = args.improve_trained_model
	use_general_model = args.use_general_model
	seeds = args.seeds if args.seeds is not None else [RNG_SEED]

	# LB-Foraging environment args
	n_players = args.n_players
	player_level = args.player_level
	field_lengths = args.field_lengths
	n_foods = args.n_foods
	food_level = args.food_level
	max_steps = args.max_steps
	use_render = args.use_render
	n_foods_spawn = args.n_foods_spawn
	force_coop = not args.no_force_coop
	obs_layout = args.obs_layout
	layout_suffix = '' if obs_layout == 'legacy' else '_fixed-obs'
	
	try:
		assert not (use_higher_model and use_lower_model)
	
	except AssertionError:
		print('Attempt at using curriculum learning using both model trained with one more and one less food item spawned')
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
		raise ValueError('[ARGS ERROR] Field size must either be composed of only 1 or 2 arguments; %d were given. Exiting program' % field_dims)
	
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
	log_filename = (('train_lb_coop_legible_v2%s_dqn_%dx%d-field_%d-agents_%d-foods_%d-food-level' % (('_vdn' if use_vdn else ''), field_size[0], field_size[1],
	                                                                                                  n_players, n_foods_spawn, food_level)) +
	                '_' + start_time)
	models_path = (models_dir / ('lb_coop%s_legible%s_dqn%s' % ('_mixed' if not force_coop else '', '_vdn' if use_vdn else '', layout_suffix)) / ('%dx%d-field' % (field_size[0], field_size[1])) /
	              ('%d-agents' % n_players) / ('%d-foods_%d-food-level' % (n_foods_spawn, food_level)))
	# the optimal models must have been trained with the same observation layout
	optim_dir = (models_dir / ('lb_coop%s_single%s_dqn%s' % ('_mixed' if not force_coop else '', '_vdn' if optim_vdn else '', layout_suffix)) / ('%dx%d-field' % (field_size[0], field_size[1])) /
	             ('%d-agents' % n_players) / ('%d-foods_%d-food-level' % (n_foods_spawn, food_level)) / 'best')
	
	perf_file = (data_dir / 'performances' / 'lb_foraging' /
	             ('train_legible%s_performances_%sa%s%s.yaml' % ('_vdn' if use_vdn else '', str(n_agents), '_mixed' if not force_coop else '', layout_suffix)))
	field_idx = str(field_size[0]) + 'x' + str(field_size[1])
	food_idx = str(n_foods_spawn) + '-food'
	train_acc = read_performance(perf_file, [field_idx, food_idx], {}) or {}

	with open(data_dir / 'configs' / 'layouts' / 'lb_foraging' / 'field_configs.yaml') as config_file:
		config_params = yaml.safe_load(config_file)
		dict_idx = str(field_size[0]) + 'x' + str(field_size[1])
		if dict_idx in config_params['food_locs'].keys():
			food_locs = [tuple(x) for x in config_params['food_locs'][dict_idx]]
		else:
			food_locs = [tuple(x) for x in product(range(field_size[0]), range(field_size[1]))]
		locs_train = []
		for loc in food_locs:
			key = '%s, %s' % (loc[0], loc[1])
			if recorded_rate(train_acc.get(key)) < train_thresh:
				locs_train += [loc]
	
	with open(data_dir / 'configs' / 'q_network_architectures.yaml') as architecture_file:
		arch_data = yaml.safe_load(architecture_file)
		if architecture in arch_data.keys():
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
	
	logger.info('##############################')
	logger.info('Starting LB Foraging DQN Train')
	logger.info('##############################')
	gc.enable()
	optim_models = {}
	model_names = [fname.name for fname in optim_dir.iterdir() if fname.is_file() and fname.suffix == '.model']
	for loc in food_locs:
		goal = ''
		for name in model_names:
			if name.find("%sx%s" % (loc[0], loc[1])) != -1:
				goal = name
				break
		optim_models[str(loc)] = goal
	
	####################
	## Training Model ##
	####################
	if len(locs_train) > 0:
		try:
			for seed in seeds:
				logger.info('Starting training for seed: %d' % seed)
				wandb_run = wandb.init(project='lb-foraging-legible', entity='miguel-faria',
									config={
											"field": "%dx%d" % (field_size[0], field_size[1]),
											"agents": n_agents,
											"legible_agents": n_leg_agents,
											"foods": n_foods,
											"online_learing_rate": learn_rate,
											"target_learning_rate": target_update_rate,
											"discount": gamma,
											"eps_decay_type": eps_type,
											"eps_decay": eps_decay,
											"dqn_architecture": architecture,
											"iterations": n_iterations,
											"cycles": 1,
											"beta": beta,
											"softmax_temp": temp,
											"buffer_size": buffer_size,
											"buffer_add": "smart" if args.buffer_smart_add else "plain",
											"buffer_add_method": args.buffer_method if args.buffer_smart_add else "standard",
											"reward_type": leg_reward,
											"batch_size": batch_size,
											"curriculum_learning": 'no' if not (use_higher_model or use_higher_model) else ('lower_model' if use_lower_model else 'higher_model'),
											"full_cooperation": force_coop,
											"obs_layout": obs_layout,
											"seed": seed,
											"use_vdn": use_vdn,
									},
									dir=tracker_dir,
									name=('%s%ssingle_v2-l%dx%d-%df-s%d-' % ('mixed-' if not force_coop else '', 'vdn-' if use_vdn else 'independent-', field_size[0], field_size[1],
																			n_foods_spawn, seed) + start_time),
									sync_tensorboard=True)
				Path.mkdir(models_path / str(seed) / start_time, parents=True, exist_ok=True)
				for loc in locs_train:
					logger.info('Training for location: %dx%d' % (loc[0], loc[1]))
					logger.info('Environment setup')
					env = FoodCOOPLBForaging(n_players, player_level, field_size, n_foods, sight, max_steps, force_coop, food_level, seed, food_locs,
											use_encoding=True, agent_center=True, grid_observation=use_cnn, obs_layout=obs_layout, use_render=use_render)
					env.seed(RNG_SEED)
					env.set_objective(loc)
					logger.info('Setup multi-agent DQN')
					agent_action_space = env.action_space[0]
					n_actions = agent_action_space.n
					if isinstance(env.observation_space, MultiBinary):
						obs_space = MultiBinary([*env.observation_space.shape[1:]])
					else:
						obs_space = env.observation_space[0]
					if use_vdn:
						action_space = MultiDiscrete([agent_action_space.n] * env.n_players)
						agent_madqn = LegibleSingleMADQN(n_agents, n_actions, n_layers, nn.relu, layer_sizes, buffer_size, gamma, beta, action_space, env.observation_space, use_gpu,
														False, optim_dir, optim_models, str(loc), dueling_dqn, use_ddqn, use_vdn, use_cnn,
														n_legible_agents=min(n_leg_agents, n_agents), cnn_properties=cnn_properties,
														buffer_data=(args.buffer_smart_add, args.buffer_method))
					else:
						agent_madqn = LegibleSingleMADQN(n_agents, n_actions, n_layers, nn.relu, layer_sizes, buffer_size, gamma, beta, agent_action_space, obs_space, use_gpu,
														False, optim_dir, optim_models, str(loc), dueling_dqn, use_ddqn, use_vdn, use_cnn,
														n_legible_agents=min(n_leg_agents, n_agents), cnn_properties=cnn_properties,
														buffer_data=(args.buffer_smart_add, args.buffer_method))
					
					if restart_train:
						logger.info('Load trained model')
						agent_madqn.load_checkpoint(restart_info[1], models_path.absolute() / restart_info[0], logger,
													obs_space.shape if not use_cnn else (1, *obs_space.shape[1:], obs_space.shape[0]), learn_rate)
					else:
						logger.info('Starting train')
					
					if use_general_model:
						curriculum_model_path = args.curriculum_path
					elif improve_trained_model:
						prev_model_path = models_path.parent.absolute() / ('%d-foods_%d-food-level' % (n_foods_spawn, food_level)) / 'best'
						if (prev_model_path / ('food_%dx%d_single_model.model' % (loc[0], loc[1]))).exists():
							logger.info('Improving model trained with %d foods spawned' % n_foods_spawn)
							curriculum_model_path = str(prev_model_path / ('food_%dx%d_single_model.model' % (loc[0], loc[1])))
						else:
							logger.info('Model with one less food item not found, training from scratch')
							curriculum_model_path = ''
					elif use_lower_model and n_foods_spawn > 1:
						prev_model_path = models_path.parent.absolute() / ('%d-foods_%d-food-level' % (max(n_foods_spawn - 1, 1), food_level)) / 'best'
						if (prev_model_path / ('food_%dx%d_single_model.model' % (loc[0], loc[1]))).exists():
							logger.info('Using model trained with %d foods spawned as a baseline' % (max(n_foods_spawn - 1, 1)))
							curriculum_model_path = str(prev_model_path / ('food_%dx%d_single_model.model' % (loc[0], loc[1])))
						else:
							logger.info('Model with one less food item not found, training from scratch')
							curriculum_model_path = ''
					elif use_higher_model and n_foods_spawn < n_foods:
						next_model_path = models_path.parent.absolute() / ('%d-foods_%d-food-level' % (min(n_foods_spawn + 1, n_foods), food_level)) / 'best'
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
					cnn_shape = (0,) if not agent_madqn.agent_dqn.cnn_layer else (*obs_space.shape[1:], obs_space.shape[0])
					tracker_panel = 'l%dx%d-%df-t%dx%d' % (field_size[0], field_size[1], n_foods_spawn, loc[0], loc[1])
					greedy_actions = False
					train_legible_dqn(env, agent_madqn, n_iterations, n_foods_spawn, batch_size, learn_rate, target_update_rate, initial_eps, final_eps, eps_type,
									leg_reward, seed, logger, cnn_shape, eps_decay, warmup, train_freq, target_freq, tensorboard_freq,
									greedy_actions, temp, curriculum_model_path, use_tracker, wandb_run, tracker_panel, debug)
					
					env.close()
					logger.info('Saving final model')
					agent_madqn.save_model(('food_%dx%d' % (loc[0], loc[1])), models_path / str(seed) / start_time, logger)
					agent_madqn.save_checkpoint(('food_%dx%d_final' % (loc[0], loc[1])), models_path / str(seed) / start_time, logger)
					
					####################
					## Testing Model ##
					####################
					logger.info('Testing for location: %dx%d' % (loc[0], loc[1]))
					env = FoodCOOPLBForaging(n_players, player_level, field_size, n_foods, sight, max_steps, force_coop, food_level, TEST_RNG_SEED, food_locs,
											use_encoding=True, agent_center=True, grid_observation=use_cnn, obs_layout=obs_layout)
					failed_history = []
					tests_passed = 0
					env.seed(TEST_RNG_SEED)
					np.random.seed(TEST_RNG_SEED)
					rng_gen = np.random.default_rng(TEST_RNG_SEED)
					avg_nr_epochs = []
					for i in range(N_TESTS):
						env.set_objective(loc)
						env.spawn_players([player_level] * n_players)
						env.spawn_food(n_foods_spawn, food_level)
						obs, *_ = env.reset()
						logger.info('Test number %d' % (i + 1))
						logger.info('Number of food spawn:\t%d' % n_foods_spawn)
						logger.info('Food locations: ' + ', '.join(['(%d, %d)' % pos for pos in ([loc] + env.food_spawn_pos if n_foods_spawn < n_foods else food_locs)]))
						logger.info('Agent positions: ' + ', '.join(['(%d, %d)' % p.position for p in env.players]))
						epoch = 0
						agent_reward = [0] * n_players
						test_history = []
						game_over = False
						finished = False
						timeout = False
						while not game_over:
							
							actions = []
							for a_idx in range(env.n_players):
								dqn = agent_madqn.agent_dqn
								if a_idx < agent_madqn.n_leg_agents:
									online_params = agent_madqn.agent_dqn.online_state.params
								else:
									online_params = agent_madqn.optimal_models[agent_madqn.goal].params
								
								if use_cnn:
									obs_shape = obs[a_idx].shape
									cnn_obs = obs[a_idx].reshape((1, *obs_shape[1:], obs_shape[0]))
									q_values = dqn.q_network.apply(online_params, cnn_obs)[0]
								else:
									q_values = dqn.q_network.apply(online_params, obs[a_idx])
								pol = np.isclose(q_values, q_values.max(), rtol=1e-10, atol=1e-10).astype(int)
								pol = pol / pol.sum()
								action = rng_gen.choice(range(env.action_space[0].n), p=pol)
								action = jax.device_get(action)
								actions += [action]
							actions = np.array(actions)
							logger.info(env.get_env_log() + 'Actions: ' + str([Action(act).name for act in actions]) + '\n')
							next_obs, rewards, finished, timeout, infos = env.step(actions)
							agent_reward = [agent_reward[idx] + rewards[idx] for idx in range(n_agents)]
							test_history += [get_history_entry(env.make_obs_array(), actions, agent_madqn.num_agents)]
							obs = next_obs
							
							if finished or timeout:
								game_over = True
								env.food_spawn_pos = None
								env.n_food_spawn = 0
							
							else:
								epoch += 1
							
							sys.stdout.flush()
						
						if finished:
							tests_passed += 1
							avg_nr_epochs += [epoch]
							logger.info('Test %d finished in success' % (i + 1))
							logger.info('Number of epochs: %d' % epoch)
							logger.info('Accumulated reward:\n\t' + '\n\t'.join(['- agent %d: %.2f' % (idx + 1, agent_reward[idx]) for idx in range(n_agents)]))
							logger.info('Average reward:\n\t' + '\n\t'.join(['- agent %d: %.2f' % (idx + 1, agent_reward[0] / epoch) for idx in range(n_agents)]))
						if timeout:
							# failed_history += [test_history]
							logger.info('Test %d timed out' % (i + 1))
							avg_nr_epochs += [epoch]
					
					env.close()
					logger.info('Passed %d tests out of %d for location %dx%d' % (tests_passed, N_TESTS, loc[0], loc[1]))
					logger.info('Average number of steps per test: %d' % np.mean(avg_nr_epochs))
					# logger.info('Failed tests history:')
					# logger.info(failed_history)
					
					if is_new_best(train_acc.get('%s, %s' % (loc[0], loc[1])), tests_passed / N_TESTS, np.mean(avg_nr_epochs)):
						logger.info('Updating best model for current loc')
						Path.mkdir(models_path.absolute() / 'best', parents=True, exist_ok=True)
						agent_madqn.save_model(('food_%dx%d' % (loc[0], loc[1])), models_path.absolute() / 'best', logger)
						agent_madqn.save_checkpoint(('food_%dx%d_final' % (loc[0], loc[1])), models_path.absolute() / 'best', logger)
						train_acc['%s, %s' % (loc[0], loc[1])] = best_entry(tests_passed / N_TESTS, np.mean(avg_nr_epochs))
					
					agent_madqn = None
					del env
					del agent_madqn
					gc.collect()
				
					logger.info('Updating best training performances record with %dx%d results' % (loc[0], loc[1]))
					update_performance(perf_file, [field_idx, food_idx], train_acc)

				wandb_run.finish()

		except KeyboardInterrupt as ks:
			logger.info('Caught keyboard interrupt, cleaning up and closing.')
			update_performance(perf_file, [field_idx, food_idx], train_acc)

		finally:
			wandb.finish()


if __name__ == '__main__':
	main()
