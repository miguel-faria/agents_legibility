#! /usr/bin/env python

import os
import sys
import argparse
import numpy as np
import flax.linen as nn
import jax
import time
import json

from dl_algos.dqn import DQNetwork, EPS_TYPE
from dl_algos.multi_model_madqn import MultiAgentDQN
from dl_envs.pursuit.pursuit_env import PursuitEnv, Action
from pathlib import Path
from gymnasium.spaces import Box, MultiDiscrete
from typing import List
from datetime import datetime

RNG_SEED = 13042023
TEST_RNG_SEED = 12072023
PREY_TYPES = {'idle': 0, 'greedy': 1, 'random': 2}


def get_history_entry(obs: np.ndarray, actions: List[int], hunter_ids: List[str]) -> List:
	entry = []
	for hunter in hunter_ids:
		a_idx = hunter_ids.index(hunter)
		state_str = ' '.join([str(x) for x in obs[a_idx]])
		action = actions[a_idx]
		entry += [state_str, str(action)]
	
	return entry


def get_prey_actions(pursuit_env: PursuitEnv) -> List[int]:
	# The env pairs actions with agents in order (hunters first, then every prey), so caught preys get a STAY action
	return [int(pursuit_env.agents[prey_id].act(pursuit_env)) if pursuit_env.agents[prey_id].alive else int(Action.STAY) for prey_id in pursuit_env.prey_ids]


def get_hunter_actions(pursuit_models: MultiAgentDQN, obs: np.ndarray) -> List[int]:
	actions = []
	for hunter_idx, hunter in enumerate(pursuit_models.agent_ids):
		agent_dqn = pursuit_models.agent_dqns[hunter]
		q_values = agent_dqn.q_network.apply(agent_dqn.online_state.params, obs[hunter_idx])
		actions += [int(jax.device_get(q_values.argmax(axis=-1)))]
	return actions


def train_dtde_pursuit_model(pursuit_env: PursuitEnv, pursuit_models: MultiAgentDQN, num_iterations: int, max_timesteps: int, batch_size: int,
							 optim_learn_rate: float, tau: float, initial_eps: float, final_eps: float, eps_type: str, rng_seed: int,
							 exploration_decay: float = 0.99, warmup: int = 0, train_freq: int = 10, target_freq: int = 1000, summary_freq: int = 1000) -> List:
	
	history = []
	rng_gen = np.random.default_rng(rng_seed)
	n_hunters = pursuit_models.num_agents
	n_actions = len(Action)
	
	obs, *_ = pursuit_env.reset(seed=rng_seed)
	for hunter in pursuit_models.agent_ids:
		pursuit_models.agent_dqns[hunter].init_network_states(rng_seed, obs[0], optim_learn_rate)
	
	start_time = time.time()
	epoch = 0
	for it in range(num_iterations):
		print("Iteration %d out of %d" % (it + 1, num_iterations))
		done = False
		episode_history = []
		episode_rewards = np.zeros(n_hunters)
		episode_start = epoch
		while not done:
			
			# interact with environment
			if eps_type == 'linear':
				eps = DQNetwork.eps_update(EPS_TYPE[eps_type], initial_eps, final_eps, exploration_decay, it, num_iterations)
			else:
				eps = DQNetwork.eps_update(EPS_TYPE[eps_type], initial_eps, final_eps, exploration_decay, epoch, max_timesteps)
			if rng_gen.random() < eps:
				hunter_actions = rng_gen.choice(n_actions, size=n_hunters).tolist()
			else:
				hunter_actions = get_hunter_actions(pursuit_models, obs)
			actions = np.array(hunter_actions + get_prey_actions(pursuit_env))
			next_obs, rewards, terminated, timeout, infos = pursuit_env.step(actions)
			episode_history += [get_history_entry(obs, hunter_actions, pursuit_models.agent_ids)]
			
			# store the joint hunter transition (rewards from the env cover hunters and preys; hunters come first)
			hunter_rewards = np.array(rewards[:n_hunters], dtype=np.float32)
			pursuit_models.replay_buffer.add(obs, next_obs, np.array(hunter_actions), hunter_rewards, float(terminated), [infos])
			episode_rewards += hunter_rewards
			obs = next_obs
			
			# update Q-networks and target networks
			pursuit_models.update_dqn_models(batch_size, epoch, target_freq, tau, summary_freq, train_freq, warmup)
			
			epoch += 1
			sys.stdout.flush()
			if terminated or timeout:
				print('Episode over: rewards %s\tlength %d\teps %f\telapsed %.1fs' % (str(episode_rewards.tolist()), epoch - episode_start, eps, time.time() - start_time))
				obs, *_ = pursuit_env.reset()
				history += [episode_history]
				done = True
	
	return history


def main():
	parser = argparse.ArgumentParser(description='Train DQN for Pursuit environment')
	
	# Multi-agent DQN params
	parser.add_argument('--nlayers', dest='n_layers', type=int, required=True, help='Number of layers for the neural net in the DQN')
	parser.add_argument('--buffer', dest='buffer_size', type=int, required=True, help='Size of the replay buffer in the DQN')
	parser.add_argument('--gamma', dest='gamma', type=float, required=False, default=0.99, help='Discount factor for agent\'s future rewards')
	parser.add_argument('--gpu', dest='use_gpu', action='store_true', help='Flag that signals the use of gpu for the training')
	parser.add_argument('--ddqn', dest='use_ddqn', action='store_true', help='Flag that signals the use of a Double DQN')
	parser.add_argument('--vdn', dest='use_vdn', action='store_true', help='Flag that signals the use of a VDN DQN architecture')
	parser.add_argument('--dueling', dest='dueling_dqn', action='store_true', help='Flag that signals the use of a Dueling DQN architecture')
	parser.add_argument('--tensorboard', dest='use_tensorboard', action='store_true',
						help='Flag the signals the use of a tensorboard summary writer. Expects argument --tensorboardDetails to be present')
	parser.add_argument('--tensorboardDetails', dest='tensorboard_details', nargs='+', required=False, default=None,
						help='List with the details for the tensorboard summary writer: <log_dirname: str>, <queue_size :int>, <flush_time: int>, <suffix: str>'
							 ' Use only in combination with --tensorboard option')
	parser.add_argument('--layer-sizes', dest='layer_sizes', type=int, required=True, nargs='+', help='Size of each layer of the DQN\'s neural net')
	
	# Train parameters
	parser.add_argument('--cycles', dest='n_cycles', type=int, required=True,
						help='Number of training cycles, each cycle spawns the field with a different configuration of hunters and preys.')
	parser.add_argument('--iterations', dest='n_iterations', type=int, required=True, help='Number of iterations to run training')
	parser.add_argument('--batch', dest='batch_size', type=int, required=True, help='Number of samples in each training batch')
	parser.add_argument('--train-freq', dest='train_freq', type=int, required=True, help='Number of epochs between each training update')
	parser.add_argument('--target-freq', dest='target_freq', type=int, required=True, help='Number of epochs between updates to target network')
	parser.add_argument('--alpha', dest='learn_rate', type=float, required=False, default=2.5e-4, help='Learn rate for DQN\'s Q network')
	parser.add_argument('--tau', dest='target_learn_rate', type=float, required=False, default=2.5e-6, help='Learn rate for the target network')
	parser.add_argument('--init-eps', dest='initial_eps', type=float, required=False, default=1., help='Exploration rate when training starts')
	parser.add_argument('--final-eps', dest='final_eps', type=float, required=False, default=0.05, help='Minimum exploration rate for training')
	parser.add_argument('--eps-decay', dest='eps_decay', type=float, required=False, default=0.95, help='Decay rate for the exploration update')
	parser.add_argument('--eps-type', dest='eps_type', type=str, required=False, default='log', choices=['linear', 'exp', 'log', 'epoch'],
						help='Type of exploration rate update to use: linear, exponential (exp), logarithmic (log), epoch based (epoch)')
	parser.add_argument('--warmup-steps', dest='warmup', type=int, required=False, default=10000, help='Number of epochs to pass before training starts')
	parser.add_argument('--tensorboard-freq', dest='tensorboard_freq', type=int, required=False, default=1,
						help='Number of epochs between each log in tensorboard. Use only in combination with --tensorboard option')
	
	# Environment parameters
	parser.add_argument('--hunters', dest='hunters', type=str, nargs='+', required=True, help='IDs of hunters in the environment (must contain "hunter")')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--preys', dest='preys', type=str, nargs='+', required=True, help='IDs of preys in the environment (must contain "prey")')
	parser.add_argument('--prey-type', dest='prey_type', type=str, required=False, default='idle', choices=['idle', 'greedy', 'random'],
						help='Type of prey in the environment, possible types: idle, greedy or random')
	parser.add_argument('--n-catch', dest='n_catch', type=int, required=True, help='Number of hunters that have to surround the prey to catch it')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps an episode can to take')
	
	# Directories
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='', help='Directory to store trained models, if left blank stored in default location')
	parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Directory to store logs, if left blank stored in default location')
	
	args = parser.parse_args()
	n_layers = args.n_layers
	buffer_size = args.buffer_size
	gamma = args.gamma
	use_gpu = args.use_gpu
	dueling_dqn = args.dueling_dqn
	use_ddqn = args.use_ddqn
	use_vdn = args.use_vdn
	use_tensorboard = args.use_tensorboard
	tensorboard_details = args.tensorboard_details
	layer_sizes = args.layer_sizes
	n_cycles = args.n_cycles
	n_iterations = args.n_iterations
	batch_size = args.batch_size
	train_freq = args.train_freq
	target_freq = args.target_freq
	learn_rate = args.learn_rate
	target_learn_rate = args.target_learn_rate
	initial_eps = args.initial_eps
	final_eps = args.final_eps
	eps_decay = args.eps_decay
	eps_type = args.eps_type
	warmup = args.warmup
	tensorboard_freq = args.tensorboard_freq
	hunters = args.hunters
	field_lengths = args.field_lengths
	preys = args.preys
	n_catch = args.n_catch
	max_steps = args.max_steps
	prey_type = args.prey_type
	
	os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
	if not use_gpu:
		jax.config.update('jax_platform_name', 'cpu')
	
	# print(gamma, initial_eps, final_eps, eps_decay, eps_type, warmup, learn_rate, target_learn_rate)
	field_dims = len(field_lengths)
	if 2 >= field_dims > 0:
		if field_dims == 1:
			field_size = (field_lengths[0], field_lengths[0])
			sight = field_lengths[0]
		else:
			field_size = (field_lengths[0], field_lengths[1])
			sight = max(field_lengths[0], field_lengths[1])
	else:
		print('[ARGS ERROR] Field size must either be composed of only 1 or 2 arguments; %d were given. Exiting program' % field_dims)
		return
	
	n_hunters = len(hunters)
	n_preys = len(preys)
	now = datetime.now()
	home_dir = Path(__file__).parent.parent.parent.absolute()
	log_dir = Path(args.logs_dir) if args.logs_dir != '' else home_dir / 'logs'
	models_dir = Path(args.models_dir) if args.models_dir != '' else home_dir / 'models'
	log_filename = ('train_pursuit_dqn_%dx%d-field_%d-hunters_%d-catch' % (field_size[0], field_size[1], n_hunters, n_catch)) + '_' + now.strftime("%Y%m%d-%H%M%S")
	model_path = (models_dir / 'pursuit_dqn' / ('%dx%d-field' % (field_size[0], field_size[1])) / ('%d-hunters' % n_hunters) / ('%s-prey' % prey_type) /
				  now.strftime("%Y%m%d-%H%M%S"))
	
	Path.mkdir(log_dir, parents=True, exist_ok=True)
	sys.stdout = open(log_dir / (log_filename + '_log.txt'), 'a')
	sys.stderr = open(log_dir / (log_filename + '_err.txt'), 'w')
	
	print('##########################')
	print('Starting Pursuit DQN Train')
	print('##########################')
	print('Environment setup')
	env = PursuitEnv([(hunter, 0) for hunter in hunters], [(prey, PREY_TYPES[prey_type]) for prey in preys], field_size, sight, n_catch, max_steps,
					 rng_seed=RNG_SEED)
	env.seed(RNG_SEED)
	obs, *_ = env.reset(seed=RNG_SEED)
	
	print('Setup multi-agent DQN')
	# the replay buffer stores joint hunter transitions: (n_hunters, obs_dim) observations and one action per hunter
	agents_dqns = MultiAgentDQN(n_hunters, hunters, len(Action), n_layers, nn.relu, layer_sizes, buffer_size, gamma, MultiDiscrete([len(Action)] * n_hunters),
								Box(-np.inf, np.inf, obs.shape, dtype=np.float32), use_gpu, dueling_dqn, use_ddqn, use_vdn)

	print('Starting train')
	sys.stdout.flush()
	history = train_dtde_pursuit_model(env, agents_dqns, n_iterations, n_iterations * max_steps, batch_size, learn_rate, target_learn_rate, initial_eps,
									   final_eps, eps_type, RNG_SEED, eps_decay, warmup, train_freq, target_freq, tensorboard_freq)

	Path.mkdir(model_path, parents=True, exist_ok=True)
	agents_dqns.save_models(('%d-catch' % n_catch), model_path)
	agents_dqns.save_checkpoints(('%d-catch' % n_catch), model_path)
	obs_path = model_path / ('%d-catch.json' % n_catch)
	with open(obs_path, "w") as of:
		of.write(json.dumps(history))
	sys.stdout.flush()
	
	print('Testing trained model')
	obs, *_ = env.reset(seed=TEST_RNG_SEED)
	epoch = 0
	history = []
	game_over = False
	print(env.field)
	while not game_over:
		
		hunter_actions = get_hunter_actions(agents_dqns, obs)
		actions = np.array(hunter_actions + get_prey_actions(env))
		print(' '.join([str(Action(action)) for action in actions]))
		next_obs, rewards, terminated, timeout, infos = env.step(actions)
		history += [get_history_entry(obs, hunter_actions, hunters)]
		obs = next_obs
		print(env.field)
		epoch += 1
		
		if terminated or timeout:
			game_over = True
		
		sys.stdout.flush()
	
	print('Epochs needed to finish: %d' % epoch)
	print('Test history:')
	print(history)


if __name__ == '__main__':
	main()
