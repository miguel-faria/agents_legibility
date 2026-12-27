#! /usr/bin/env python
import wandb
import os
import sys
import argparse
import numpy as np
import flax.linen as nn
import jax
import random
import time
import logging
import yaml
import gc

from dl_algos.single_model_mappo import SingleModelMAPPO
from dl_envs.pursuit.pursuit_env import TargetPursuitEnv, Action
from dl_utilities.performance_records import best_entry, is_new_best, recorded_rate
from pathlib import Path
from typing import Dict, Tuple, Optional, Union
from datetime import datetime
from wandb.wandb_run import Run
from gymnasium.spaces import MultiBinary

RNG_SEED = 6102023
TEST_RNG_SEED = 4072023
N_TESTS = 250
MIN_TRAIN_PERFORMANCE = 0.9
PREY_TYPES = {'idle': 0, 'greedy': 1, 'random': 2}


def load_performance(performance_file: Path, field_idx: str, hunter_idx: str, prey_idx: str) -> Tuple[Dict, Union[float, Dict]]:
	"""Read the PPO performance record, creating the file and the missing entry with 0.0."""
	data = {}
	if performance_file.exists():
		with open(performance_file, mode='r', encoding='utf-8') as train_file:
			data = yaml.safe_load(train_file) or {}
	return data, data.setdefault(field_idx, {}).setdefault(hunter_idx, {}).setdefault(prey_idx, 0.0)


def save_performance(performance_file: Path, data: Dict, field_idx: str, hunter_idx: str, prey_idx: str, train_acc: Union[float, Dict]) -> None:
	data.setdefault(field_idx, {}).setdefault(hunter_idx, {})[prey_idx] = train_acc
	sorted_keys = [str(t[0]) + 'x' + str(t[1]) for t in sorted([tuple([int(x) for x in key.split('x')]) for key in data.keys()])]
	performance_file.parent.mkdir(parents=True, exist_ok=True)
	with open(performance_file, mode='w', encoding='utf-8') as train_file:
		yaml.safe_dump(dict([[key, data[key]] for key in sorted_keys]), train_file)


def prey_actions(env: TargetPursuitEnv) -> list:
	return [env.agents[prey_id].act(env) for prey_id in env.prey_alive_ids]


def train_pursuit_ppo(ppo_model: SingleModelMAPPO, env: TargetPursuitEnv, num_iterations: int, batch_size: int, online_lr: float, rng_seed: int,
					  logger: logging.Logger, cnn_shape: Tuple[int], use_render: bool = False, epoch_logging: bool = False, initial_model_path: str = '',
					  use_tracker: bool = False, performance_tracker: Optional[Run] = None, tracker_panel: str = '', debug: bool = False) -> None:
	rng_gen = np.random.default_rng(rng_seed)
	n_hunters = env.n_hunters

	# Setup PPO for training
	obs, *_ = env.reset()
	if not ppo_model.agent_ppo.ppo_initialized:
		ppo_model.initialize_network(cnn_shape, logger, obs[:n_hunters], online_lr, rng_seed, initial_model_path)
	ppo_model.reset_rollout()

	start_time = time.time()
	sys.stdout.flush()
	epoch = 0
	avg_episode_len = []

	for it in range(num_iterations):
		if use_render:
			env.render()
		done = False
		episode_rewards = 0
		episode_start = epoch
		episode_losses = []
		logger.info("Iteration %d out of %d" % (it + 1, num_iterations))
		logger.info('Hunters: ' + ', '.join(['%s @ (%d, %d)' % (env.agents[hunter].agent_id, *env.agents[hunter].pos) for hunter in env.hunter_ids]))
		logger.info('Number of preys spawn:\t%d' % env.n_preys_alive)
		logger.info('Preys: ' + ', '.join(['%s @ (%d, %d)' % (env.agents[prey].agent_id, *env.agents[prey].pos) for prey in env.prey_alive_ids]))
		logger.info('Objective prey: %s @ (%d, %d)' % (env.target, *env.agents[env.target].pos))
		while not done:

			# interact with environment
			hunter_actions, log_probs, values = ppo_model.select_actions(obs[:n_hunters], cnn_shape)
			actions = np.array(hunter_actions.tolist() + prey_actions(env))
			if debug:
				logger.info(env.get_env_log() + 'Actions: ' + str([Action(act).name for act in actions]) + '\n')

			next_obs, rewards, terminated, timeout, infos = env.step(actions)
			if debug:
				logger.info(env.get_env_log() + 'Terminated? %r ' % terminated + 'Timedout? %r' % timeout + '\n')
			if use_render:
				env.render()

			# store new samples
			hunter_rewards = np.asarray(rewards, dtype=np.float32)[:n_hunters]
			train_rewards = ppo_model.compute_rewards(obs[:n_hunters], hunter_actions, hunter_rewards, terminated, cnn_shape)
			rollout_full = ppo_model.store_transition(obs[:n_hunters], hunter_actions, log_probs, values, train_rewards, terminated, timeout, next_obs[:n_hunters],
													  cnn_shape)
			episode_rewards += float(np.sum(hunter_rewards)) / n_hunters
			if use_tracker and epoch_logging:
				performance_tracker.log({tracker_panel + "-charts/performance/reward": float(np.sum(hunter_rewards))}, step=epoch)
			obs = next_obs
			epoch += 1

			# Check if iteration is over
			if terminated or timeout:
				episode_len = epoch - episode_start
				avg_episode_len += [episode_len]
				logger.info("Episode over:\tLength: %d\tReward: %f\tElapsed: %.2fs" % (episode_len, episode_rewards, time.time() - start_time))
				env.target = rng_gen.choice(env.prey_ids)
				obs, *_ = env.reset()
				done = True

			# update the actor-critic when the rollout is full
			if rollout_full:
				metrics = ppo_model.update_model(obs[:n_hunters], batch_size, cnn_shape, rng_gen)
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


def test_pursuit_ppo(ppo_model: SingleModelMAPPO, env: TargetPursuitEnv, prey_ids: list, cnn_shape: Tuple, logger: logging.Logger, greedy: bool = True) -> Tuple[float, float]:
	"""Success rate and average number of steps, timed out tests included, of the model."""
	env.seed(TEST_RNG_SEED)
	np.random.seed(TEST_RNG_SEED)
	random.seed(TEST_RNG_SEED)
	n_hunters = env.n_hunters
	tests_passed = 0
	testing_prey_lists = [random.choice(prey_ids) for _ in range(N_TESTS)]
	avg_nr_epochs = []
	for n_test in range(N_TESTS):
		env.reset_init_pos()
		env.target = testing_prey_lists[n_test]
		obs, *_ = env.reset()
		logger.info('Test number %d' % (n_test + 1))
		logger.info('Prey locations: ' + ', '.join(['(%d, %d)' % env.agents[prey_id].pos for prey_id in env.prey_alive_ids]))
		logger.info('Agent positions: ' + ', '.join(['(%d, %d)' % env.agents[hunter_id].pos for hunter_id in env.hunter_ids]))
		logger.info('Target prey: ' + testing_prey_lists[n_test])
		epoch = 0
		agent_reward = [0] * n_hunters
		game_over = False
		finished = False
		while not game_over:
			hunter_actions, *_ = ppo_model.select_actions(obs[:n_hunters], cnn_shape, greedy=greedy)
			actions = np.array(hunter_actions.tolist() + prey_actions(env))
			next_obs, rewards, finished, timeout, infos = env.step(actions)
			for h_idx in range(n_hunters):
				agent_reward[h_idx] += rewards[h_idx]
			obs = next_obs
			if finished or timeout:
				game_over = True
			else:
				epoch += 1
			sys.stdout.flush()

		avg_nr_epochs += [epoch]
		if finished:
			tests_passed += 1
			logger.info('Test %d finished in success' % (n_test + 1))
			logger.info('Number of epochs: %d' % epoch)
			logger.info('Accumulated reward:\n\t' + '\n\t'.join(['- agent %d: %.2f' % (idx + 1, agent_reward[idx]) for idx in range(n_hunters)]))
		else:
			logger.info('Test %d timed out' % (n_test + 1))

	logger.info('Passed %d tests out of %d' % (tests_passed, N_TESTS))
	logger.info('Average number of steps per test: %d' % np.mean(avg_nr_epochs))
	return tests_passed / N_TESTS, float(np.mean(avg_nr_epochs))


def args_parser() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description='Train optimal PPO agents for the Pursuit environment')

	# Multi-agent PPO params
	parser.add_argument('--n-agents', dest='n_agents', type=int, required=False, default=None, help='Number of hunters (defaults to the number of hunter ids)')
	parser.add_argument('--architecture', dest='architecture', type=str, required=True, help='Network architecture to use from the architectures yaml')
	parser.add_argument('--cnn', dest='use_cnn', action='store_true', help='Flag that signals the use of a CNN as entry for the actor-critic architecture')
	parser.add_argument('--gamma', dest='gamma', type=float, required=False, default=0.99, help='Discount factor for agent\'s future rewards')
	parser.add_argument('--gpu', dest='use_gpu', action='store_true', help='Flag that signals the use of gpu for the training')
	parser.add_argument('--shared-reward', dest='shared_reward', action='store_true', help='Train every hunter on the team\'s mean reward')
	parser.add_argument('--tracker', '--tensorboard', dest='use_tracker', action='store_true', help='Flag the signals the use of the wandb performance tracker.')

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
	parser.add_argument('--data-dir', dest='data_dir', type=str, default='',
	                    help='Directory to retrieve data regarding configs and model performances, if left blank using default location')
	parser.add_argument('--debug', dest='debug', action='store_true', help='Flag signalling debug mode for model training')
	parser.add_argument('--epoch-logging', dest='ep_log', action='store_true', help='Log rewards and losses at every step instead of every episode')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
	parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Directory to store logs, if left blank stored in default location')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='', help='Directory to store trained models, if left blank stored in default location')
	parser.add_argument('--restart', dest='restart_train', action='store_true', help='Flag that signals that train is suppose to restart from a previously saved point.')
	parser.add_argument('--restart-info', dest='restart_info', type=str, nargs='+', required=False, default=None,
	                    help='List with the info required to recover previously saved model and restart from same point: '
	                         '<model_dirname: str> <model_filename: str> Use only in combination with --restart option')
	parser.add_argument('--train-performance', dest='min_train_performance', type=float, default=MIN_TRAIN_PERFORMANCE,
	                    help='Minimum performance threshold to skip model train')
	parser.add_argument('--tracker-dir', dest='tracker_dir', type=str, default='', help='Path to the directory to store the tracker data')
	parser.add_argument('--use-lower-model', dest='use_lower_model', action='store_true',
	                    help='Flag that signals using curriculum learning using a model with one less prey spawned (when using with only 1 prey, defaults to false).')
	parser.add_argument('--use-higher-model', dest='use_higher_model', action='store_true',
	                    help='Flag that signals using curriculum learning using a model with one more prey spawned.')
	parser.add_argument('--improve-trained-model', dest='improve_trained_model', action='store_true',
	                    help='FLag that signals curriculum learning to continue improving previous trained model for the number of hunters and preys spawned.')
	parser.add_argument('--use-general-model', dest='use_general_model', action='store_true', help='Flag that signals using curriculum learning using a model as initial weights.')
	parser.add_argument('--curriculum-path', dest='curriculum_path', type=str, default='', help='Path to the curriculum model to use.')

	# Environment parameters
	parser.add_argument('--catch-reward', dest='catch_reward', type=float, required=False, default=5.0, help='Catch reward for catching a prey')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--hunter-classes', dest='hunter_class', type=int, required=True, help='Class of agent to use for the hunters')
	parser.add_argument('--hunter-ids', dest='hunter_ids', type=str, nargs='+', required=True, help='List with the hunter ids in the environment')
	parser.add_argument('--n-hunters-catch', dest='require_catch', type=int, required=True, help='Minimum number of hunters required to catch a prey')
	parser.add_argument('--prey-ids', dest='prey_ids', type=str, nargs='+', required=True, help='List with the prey ids in the environment')
	parser.add_argument('--prey-type', dest='prey_type', type=str, required=True, choices=['idle', 'greedy', 'random'],
	                    help='Type of prey in the environment, possible types: idle, greedy or random')
	parser.add_argument('--render', dest='use_render', action='store_true', help='Flag that signals the use of the field render while training')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps an episode can to take')
	return parser.parse_args()


def curriculum_model(args: argparse.Namespace, model_path: Path, n_preys: int, logger: logging.Logger) -> str:
	if args.use_general_model:
		return args.curriculum_path
	elif args.improve_trained_model:
		n_preys_model = n_preys
	elif args.use_lower_model and n_preys > 1:
		n_preys_model = n_preys - 1
	elif args.use_higher_model:
		n_preys_model = n_preys + 1
	else:
		logger.info('Training model from scratch')
		return ''
	curriculum_path = model_path.parent.absolute() / 'best' / ('%d-preys_single_model.model' % n_preys_model)
	if curriculum_path.exists():
		logger.info('Using model trained with %d preys spawned as a baseline' % n_preys_model)
		return str(curriculum_path)
	logger.info('Model trained with %d preys spawned not found, training from scratch' % n_preys_model)
	return ''


# noinspection DuplicatedCode
def main():
	args = args_parser()

	architecture = args.architecture
	gamma = args.gamma
	use_cnn = args.use_cnn
	use_tracker = args.use_tracker
	tracker_dir = args.tracker_dir
	n_iterations = args.n_iterations
	batch_size = args.batch_size
	learn_rate = args.learn_rate
	train_thresh = args.min_train_performance
	restart_info = args.restart_info

	hunter_ids = args.hunter_ids
	prey_ids = args.prey_ids
	field_lengths = args.field_lengths
	max_steps = args.max_steps
	require_catch = args.require_catch
	prey_type = args.prey_type
	n_hunters = len(hunter_ids)
	n_preys = len(prey_ids)
	hunters = [(hunter_id, args.hunter_class) for hunter_id in hunter_ids]
	preys = [(prey_id, PREY_TYPES[prey_type]) for prey_id in prey_ids]

	if args.n_agents is not None and args.n_agents != n_hunters:
		print('[ARGS ERROR] --n-agents (%d) must match the number of hunter ids (%d)' % (args.n_agents, n_hunters))
		return
	if args.use_higher_model and args.use_lower_model:
		print('Attempt at using curriculum learning using both model trained with one more and one less prey spawned')
		return
	if args.restart_train and (restart_info is None or len(restart_info) < 2):
		print('[ARGS ERROR] --restart requires --restart-info <model_dirname> <model_filename>')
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
		print('[ARGS ERROR] Field size must either be composed of only 1 or 2 arguments; %d were given. Exiting program' % field_dims)
		return

	now = datetime.now()
	home_dir = Path(__file__).parent.parent.parent.absolute()
	log_dir = Path(args.logs_dir) if args.logs_dir != '' else home_dir / 'logs'
	data_dir = Path(args.data_dir) if args.data_dir != '' else home_dir / 'data'
	models_dir = Path(args.models_dir) if args.models_dir != '' else home_dir / 'models'
	if tracker_dir == '':
		tracker_dir = log_dir
	log_filename = (('train_pursuit_single_%s-prey_ppo_%dx%d-field_%d-hunters_%d-preys' % (prey_type, field_size[0], field_size[1], n_hunters, n_preys)) +
	                '_' + now.strftime("%Y%m%d-%H%M%S"))
	model_path = (models_dir / 'pursuit_single_ppo' / ('%dx%d-field' % (field_size[0], field_size[1])) / ('%d-hunters' % n_hunters) / ('%s-prey' % prey_type) /
	              now.strftime("%Y%m%d-%H%M%S"))
	performance_file = data_dir / 'performances' / 'pursuit' / ('train_performances_%s_ppo.yaml' % prey_type)
	field_idx, hunter_idx, prey_idx = str(field_size[0]) + 'x' + str(field_size[1]), str(n_hunters) + '-hunters', str(n_preys) + '-preys'
	performance_data, train_acc = load_performance(performance_file, field_idx, hunter_idx, prey_idx)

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
	                    level=logging.INFO, encoding='utf-8')
	logger = logging.getLogger('INFO')
	err_logger = logging.getLogger('ERROR')
	handler = logging.StreamHandler(sys.stderr)
	handler.setFormatter(logging.Formatter('%(name)s %(asctime)s %(levelname)s:\t%(message)s'))
	err_logger.addHandler(handler)
	Path.mkdir(model_path, parents=True, exist_ok=True)

	logger.info('##########################')
	logger.info('Starting Pursuit PPO Train')
	logger.info('##########################')

	#####################
	## Training Models ##
	#####################
	if recorded_rate(train_acc) < train_thresh:
		wandb_run = None
		try:
			if use_tracker:
				wandb_run = wandb.init(
						project='pursuit-optimal', entity='miguel-faria',
						config={
								"algorithm": "ppo",
								"field": "%dx%d" % (field_size[0], field_size[1]),
								"max_preys": n_preys,
								"prey_type": prey_type,
								"hunters": n_hunters,
								"online_learing_rate": learn_rate,
								"discount": gamma,
								"gae_lambda": args.gae_lambda,
								"clip_eps": args.clip_eps,
								"vf_coef": args.vf_coef,
								"ent_coef": args.ent_coef,
								"rollout_length": args.rollout_length,
								"ppo_epochs": args.n_epochs,
								"shared_reward": args.shared_reward,
								"architecture": architecture,
								"iterations": n_iterations,
								"batch_size": batch_size,
								"curriculum_learning": 'no' if not (args.use_higher_model or args.use_lower_model) else ('lower_model' if args.use_lower_model else 'higher_model')
						},
						dir=tracker_dir,
						name=('ppo-single-l%dx%d-%dh-%dp-%s-' % (field_size[0], field_size[1], n_hunters, n_preys, prey_type) + now.strftime("%Y%m%d-%H%M%S")),
						sync_tensorboard=True)
			logger.info('Number of iterations: %d' % n_iterations)
			logger.info('Environment setup')
			env = TargetPursuitEnv(hunters, preys, field_size, sight, prey_ids[0], require_catch, max_steps, use_layer_obs=True, agent_centered=True,
			                       catch_reward=args.catch_reward)
			logger.info('Setup multi-agent PPO')
			if isinstance(env.observation_space, MultiBinary):
				obs_space = MultiBinary([*env.observation_space.shape[1:]])
			else:
				obs_space = env.observation_space[0]
			n_actions = env.action_space[0].n
			cnn_shape = (0,) if not use_cnn else (*obs_space.shape[1:], obs_space.shape[0])
			ppo_model = SingleModelMAPPO(n_hunters, n_actions, n_layers, nn.relu, layer_sizes, gamma, args.rollout_length, args.n_epochs, args.gae_lambda, args.clip_eps,
			                             args.vf_coef, args.ent_coef, args.max_grad_norm, not args.no_adv_norm, use_cnn, cnn_properties, args.shared_reward)
			if args.restart_train:
				logger.info('Load trained model')
				ppo_model.load_checkpoint(restart_info[1], model_path.parent.absolute() / restart_info[0], logger)
			curriculum_model_path = curriculum_model(args, model_path, n_preys, logger)

			random.seed(RNG_SEED)
			logger.info('Starting training')
			env.seed(RNG_SEED)
			sys.stdout.flush()
			tracker_panel = 'l%dx%d-%dp' % (field_size[0], field_size[1], n_preys)
			train_pursuit_ppo(ppo_model, env, n_iterations, batch_size, learn_rate, RNG_SEED, logger, cnn_shape, args.use_render, args.ep_log, curriculum_model_path,
			                  use_tracker, wandb_run, tracker_panel, args.debug)
			env.close()

			logger.info('Saving final model')
			ppo_model.save_model(('%d-preys' % n_preys), model_path, logger)
			ppo_model.save_checkpoint(('%d-preys' % n_preys), model_path, logger)
			sys.stdout.flush()

			####################
			## Testing Model ##
			####################
			env = TargetPursuitEnv(hunters, preys, field_size, sight, prey_ids[0], require_catch, max_steps, use_layer_obs=True, agent_centered=True,
			                       catch_reward=args.catch_reward)
			performance, avg_steps = test_pursuit_ppo(ppo_model, env, prey_ids, cnn_shape, logger, not args.stochastic_test)
			env.close()
			if is_new_best(train_acc, performance, avg_steps):
				logger.info('Updating best model')
				Path.mkdir(model_path.parent.absolute() / 'best', parents=True, exist_ok=True)
				ppo_model.save_model('%d-preys' % n_preys, model_path.parent.absolute() / 'best', logger)
				ppo_model.save_checkpoint('%d-preys' % n_preys, model_path.parent.absolute() / 'best', logger)
				train_acc = best_entry(performance, avg_steps)
			gc.collect()
			save_performance(performance_file, performance_data, field_idx, hunter_idx, prey_idx, train_acc)

		except KeyboardInterrupt:
			logger.info('Caught keyboard interrupt, cleaning up and closing.')
			save_performance(performance_file, performance_data, field_idx, hunter_idx, prey_idx, train_acc)

		finally:
			if wandb_run is not None:
				wandb_run.finish()
	else:
		logger.info('Model performance %.3f is above the threshold %.3f, nothing to train' % (train_acc, train_thresh))


if __name__ == '__main__':
	main()
