#! /usr/bin/env python
"""
Building blocks of the vectorised pure-JAX Pursuit DQN trainers (train_pursuit_single_dqn_jax.py, train_pursuit_legible_dqn_jax.py).

They use the training loop of the LB-Foraging JAX trainers (trainers.lb_jax_common): `--n-envs` copies of `dl_envs.pursuit_jax.PursuitJax`
stepped together with `jax.vmap`, environments that reset themselves when an episode ends (with a new uniformly random target prey, as the
NumPy trainers do), a replay buffer held in JAX arrays and `--chunk-steps` vectorised steps (acting, storing, gradient and target updates)
per jitted `jax.lax.scan` call. Training stops after exactly `--iterations` episodes.

PursuitJax fixes several bugs of the NumPy TargetPursuitEnv and returns channels-last grid observations, so its models are not compatible
with the NumPy pursuit models: they are stored under pursuit_{single,legible}[_vdn]_dqn_jax/ and their success rates in
train[_legible]_performances_<prey>[_vdn]_jax.yaml, next to the NumPy ones. With `--cnn` the hunters see grid observations, otherwise the
vector observations of PursuitJax (the NumPy trainers feed the grid to the MLP).
"""

import argparse
import logging
import numpy as np
import jax
import jax.numpy as jnp
import flax
import flax.linen as nn
import optax

from dl_algos.dqn import DQNetwork
from dl_envs.pursuit_jax import PursuitJax
from trainers.lb_jax_common import (TrainCarry, init_buffer, greedy_random_ties, make_learning_step, make_loss, make_update, counted_episodes,
                                    make_guarded_scan, run_train_chunks, init_train_state, MODEL_SUFFIX)
from trainers.lb_jax_legible_common import LegibleBuffer, init_legible_buffer, legible_buffer_add, make_legible_update
from flax import struct
from flax.training.train_state import TrainState
from functools import partial
from pathlib import Path
from typing import Callable, List, Optional, Tuple


LEGIBLE_REWARDS = ('simple', 'reward', 'q_vals', 'info')


###################
### ENVIRONMENT ###
###################
def make_envs(n_hunters: int, prey_type: str, n_preys: int, field_size: Tuple[int, int], sight: int, n_catch: int, max_steps: int, catch_reward: float,
              use_cnn: bool) -> Tuple[PursuitJax, PursuitJax]:
	"""Train and test environments; all preys are of prey_type."""
	return tuple(PursuitJax(n_hunters, [prey_type] * n_preys, field_size, sight, n_catch, max_steps, catch_reward, grid_observation=use_cnn)
	             for _ in range(2))


def reset_envs(env: PursuitJax, key: jax.Array, n_envs: int):
	"""Reset n_envs environments, each with a uniformly random target that is drawn again at every auto-reset."""
	return jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(key, n_envs), -1)


def obs_storage_dtype(field_size: Tuple[int, int]):
	return jnp.int8 if max(field_size) < 127 else jnp.int16


def greedy_argmax(q: jax.Array) -> jax.Array:
	"""Greedy test action (first maximum, as the NumPy trainers' tests)."""
	return jnp.argmax(q, axis=-1).astype(jnp.int32)


##################
### EVALUATION ###
##################
def make_evaluate(test_env: PursuitJax, act_fn: Callable, n_tests: int) -> Callable:
	"""
	evaluate(params, key) -> (success, length, returns, targets): n_tests episodes in parallel, each with a uniformly random target, until all
	have ended. act_fn(params, key, obs) -> hunter actions (n_tests, n_hunters); preys follow their policies.
	"""

	@jax.jit
	def evaluate(params, key: jax.Array):
		key_reset, key_run = jax.random.split(key)
		obs, states = reset_envs(test_env, key_reset, n_tests)

		def body(carry, k):
			obs, states, alive, success, length, returns = carry
			k_act, k_env = jax.random.split(k)
			actions = act_fn(params, k_act, obs)
			next_obs, next_states, rewards, terminated, timeout = jax.vmap(test_env.step)(jax.random.split(k_env, n_tests), states, actions)
			keep = lambda new, old: jnp.where(alive.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)
			states = jax.tree_util.tree_map(keep, next_states, states)
			obs = keep(next_obs, obs)
			success = success | (alive & terminated)
			length = length + alive
			returns = returns + jnp.where(alive[:, None], rewards, 0.0)
			alive = alive & ~(terminated | timeout)
			return (obs, states, alive, success, length, returns), None

		init = (obs, states, jnp.ones(n_tests, jnp.bool_), jnp.zeros(n_tests, jnp.bool_), jnp.zeros(n_tests, jnp.int32),
		        jnp.zeros((n_tests, test_env.n_hunters), jnp.float32))
		(_, _, _, success, length, returns), _ = jax.lax.scan(body, init, jax.random.split(key_run, test_env.max_steps + 1))
		return success, length, returns, states.target

	return evaluate


def log_tests(logger: logging.Logger, success, length, returns, targets) -> int:
	for i in range(len(success)):
		logger.info('Test %d (target prey %d) %s in %d steps, accumulated reward: %s' % (i + 1, int(targets[i]), 'finished in success' if success[i] else 'timed out',
		                                                                                length[i], ', '.join('%.2f' % r for r in returns[i])))
	return int(np.sum(success))


######################
### OPTIMAL TRAIN ###
######################
def train_optimal_model(env: PursuitJax, agent_dqn: DQNetwork, q_network: nn.Module, train_chunk: Callable, num_iterations: int, buffer_size: int, obs_dtype,
                        online_lr: float, tx: optax.GradientTransformation, n_envs: int, rng_seed: int, logger: logging.Logger, cnn_shape: Optional[Tuple[int, ...]],
                        initial_model_path: str = '', use_tracker: bool = False, tracker_panel: str = '', debug: bool = False,
                        final_eps: Optional[float] = None) -> int:
	"""Train agent_dqn (shared by all hunters) for num_iterations episodes with trainers.lb_jax_common.make_train_chunk; returns the episodes done."""
	key = jax.random.PRNGKey(rng_seed)
	key, key_reset = jax.random.split(key)
	obs, env_states = reset_envs(env, key_reset, n_envs)
	q_state, target_params = init_train_state(agent_dqn, q_network, tx, obs[0, 0], online_lr, rng_seed, initial_model_path, logger, cnn_shape)
	carry = TrainCarry(
			q_state=q_state, target_params=target_params, buffer=init_buffer(buffer_size, env.n_hunters, env.obs_shape, obs_dtype),
			env_states=env_states, obs=obs, ep_return=jnp.zeros(n_envs, jnp.float32), ep_len=jnp.zeros(n_envs, jnp.int32),
			ep_q=jnp.zeros(n_envs, jnp.float32), vec_step=jnp.int32(0), env_steps=jnp.int32(0), episodes=jnp.int32(0))
	# train_chunk donates the carry: give every leaf its own buffer (the target starts as the same arrays as the online params)
	carry = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), carry)
	carry = run_train_chunks(train_chunk, carry, key, num_iterations, logger, use_tracker, tracker_panel, make_debug_fn(env, debug), final_eps)
	agent_dqn.online_state = carry.q_state
	agent_dqn.target_params = flax.core.freeze(carry.target_params)
	return int(carry.episodes)


def make_debug_fn(env: PursuitJax, debug: bool) -> Optional[Callable]:
	return (lambda c: 'Environment 0 state:\n' + env.render_text(jax.tree_util.tree_map(lambda x: x[0], c.env_states))) if debug else None


######################
### LEGIBLE TRAIN ###
######################
@struct.dataclass
class LegibleCarry:
	q_state: TrainState
	target_params: flax.core.FrozenDict
	buffer: LegibleBuffer
	env_states: object
	obs: jax.Array
	ep_return: jax.Array		# per env, sum over steps of the legible agents' mean legible reward
	ep_env_return: jax.Array	# per env, sum over steps of the legible agents' mean environment reward
	ep_len: jax.Array
	ep_q: jax.Array
	vec_step: jax.Array
	env_steps: jax.Array
	episodes: jax.Array


def legible_rewards(goal_q: jax.Array, actions: jax.Array, target: jax.Array, candidates: jax.Array, rewards: jax.Array, terminated: jax.Array,
                    n_leg_agents: int, beta: float, temp: float, gamma: float, reward_type: str, use_legibility: bool) -> jax.Array:
	"""
	Rewards stored for all hunters of one environment (train_pursuit_legible_dqn.py). goal_q: (n_preys, n_hunters, n_actions) optimal Q-values with
	each prey as the target, candidates: preys still alive before the step. For a legible hunter taking action a:
		p = softmax_{g in candidates}(beta * (Q_g(a) - max_b Q_g(b)) / temp)[target]
		simple: p, reward: p * r, q_vals: p * Q_target(a), info: p + r
	(the environment reward r with a single prey); the other hunters keep r. Every reward is divided by (1 - gamma) when the target is caught.
	"""
	n_leg = n_leg_agents
	if use_legibility:
		leg_q = goal_q[:, :n_leg]
		q_action = jnp.take_along_axis(leg_q, actions[None, :n_leg, None], axis=-1)[..., 0]	# (n_preys, n_leg)
		logits = jnp.where(candidates[:, None], beta * (q_action - leg_q.max(axis=-1)) / temp, -jnp.inf)
		goal_prob = jax.nn.softmax(logits, axis=0)[target]
		env_rewards = rewards[:n_leg]
		if reward_type == 'reward':
			leg = goal_prob * env_rewards
		elif reward_type == 'q_vals':
			leg = goal_prob * q_action[target]
		elif reward_type == 'info':
			leg = goal_prob + env_rewards
		else:
			leg = goal_prob
		rewards = jnp.concatenate([leg, rewards[n_leg:]])
	return jnp.where(terminated, rewards / (1 - gamma), rewards)


def make_pursuit_legible_update(q_values: Callable, gamma: float, use_vdn: bool, use_ddqn: bool, batch_size: int, n_agents: int, n_leg_agents: int) -> Callable:
	"""
	VDN: trainers.lb_jax_legible_common.make_legible_update (the frozen optimal model's Q-values for the non-legible hunters). Independent agents:
	every hunter's transitions train the legible model, as LegibleSingleMADQN does in the NumPy trainer.
	"""
	if use_vdn:
		return make_legible_update(q_values, gamma, True, use_ddqn, batch_size, n_agents, n_leg_agents)
	base_update = make_update(make_loss(q_values, gamma, False, use_ddqn), batch_size, False, n_agents)
	return lambda q_state, target_params, buffer, key: base_update(q_state, target_params, buffer.base, key)


def make_legible_train_chunk(env: PursuitJax, q_values: Callable, update: Callable, n_envs: int, chunk_steps: int, grad_steps: int, warmup: int,
                             train_freq: int, target_freq: int, target_lr: float, eps_fn: Callable, smart_add: bool, n_leg_agents: int, beta: float,
                             temp: float, gamma: float, reward_type: str) -> Callable:
	"""Jitted train_chunk(carry, key, target, opt_params), stopping once carry.episodes reaches target."""
	n_actions, n_agents = env.n_actions, env.n_hunters
	leg_mask = jnp.arange(n_agents) < n_leg_agents
	learning_step = make_learning_step(update, grad_steps, warmup, train_freq, target_freq, target_lr)
	rewards_fn = partial(legible_rewards, n_leg_agents=n_leg_agents, beta=beta, temp=temp, gamma=gamma, reward_type=reward_type,
	                     use_legibility=env.n_preys > 1)

	def train_step(carry: LegibleCarry, key: jax.Array, target: jax.Array, opt_params):
		k_explore, k_random, k_greedy, k_env, k_buffer, k_update = jax.random.split(key, 6)
		states = carry.env_states

		# Act: one exploration draw per environment (joint random action of all hunters, as the NumPy trainer), otherwise the legible hunters follow
		# the online model and the others the optimal model, greedy with random ties
		eps = eps_fn(carry.episodes, carry.env_steps)
		goal_q = q_values(opt_params, jax.vmap(env.all_goals_obs)(states))							# (n_envs, n_preys, n_hunters, n_actions)
		opt_true_q = jnp.take_along_axis(goal_q, states.target[:, None, None, None], axis=1)[:, 0]	# (n_envs, n_hunters, n_actions)
		q = jnp.where(leg_mask[None, :, None], q_values(carry.q_state.params, carry.obs), opt_true_q)
		greedy = greedy_random_ties(k_greedy, q)
		random_actions = jax.random.randint(k_random, (n_envs, n_agents), 0, n_actions, dtype=jnp.int32)
		explore = jax.random.uniform(k_explore, (n_envs,)) < eps
		actions = jnp.where(explore[:, None], random_actions, greedy)
		q_taken = jnp.take_along_axis(q, actions[..., None], axis=-1)[..., 0]
		ep_q = carry.ep_q + jnp.where(explore, 0.0, q_taken.mean(axis=-1))

		# Environment step with auto-reset, legible rewards and the optimal values used by the VDN loss for the non-legible hunters
		obs, env_states, next_obs, rewards, terminated, timeout = jax.vmap(env.step_autoreset)(jax.random.split(k_env, n_envs), states, actions)
		buffer_rewards = jax.vmap(rewards_fn)(goal_q, actions, states.target, states.prey_alive, rewards, terminated)
		opt_q = jnp.take_along_axis(opt_true_q, actions[..., None], axis=-1)[..., 0]
		opt_next_v = q_values(opt_params, next_obs).max(axis=-1)
		buffer = legible_buffer_add(carry.buffer, k_buffer, carry.obs, next_obs, actions, buffer_rewards, terminated, opt_q, opt_next_v, smart_add)

		q_state, target_params, loss = learning_step(carry.q_state, carry.target_params, buffer, carry.vec_step, carry.env_steps, k_update)

		# Episode statistics
		ep_return = carry.ep_return + buffer_rewards[:, :n_leg_agents].mean(axis=-1)
		ep_env_return = carry.ep_env_return + rewards[:, :n_leg_agents].mean(axis=-1)
		ep_len = carry.ep_len + 1
		done = terminated | timeout
		counted = counted_episodes(done, carry.episodes, target)
		metrics = {
				'episodes_done': counted.sum(),
				'successes': (counted & terminated).sum(),
				'return_per_step': jnp.where(counted, ep_return / ep_len, 0.0).sum(),
				'env_return_per_step': jnp.where(counted, ep_env_return / ep_len, 0.0).sum(),
				'q_per_step': jnp.where(counted, ep_q / ep_len, 0.0).sum(),
				'length': jnp.where(counted, ep_len, 0).sum(),
				'loss': loss,
				'eps': eps,
		}
		new_carry = carry.replace(
				q_state=q_state, target_params=target_params, buffer=buffer, env_states=env_states, obs=obs,
				ep_return=jnp.where(done, 0.0, ep_return), ep_env_return=jnp.where(done, 0.0, ep_env_return), ep_len=jnp.where(done, 0, ep_len),
				ep_q=jnp.where(done, 0.0, ep_q), vec_step=carry.vec_step + 1, env_steps=carry.env_steps + n_envs, episodes=carry.episodes + counted.sum())
		return new_carry, metrics

	@partial(jax.jit, donate_argnums=(0,))
	def train_chunk(carry: LegibleCarry, key: jax.Array, target: jax.Array, opt_params):
		return make_guarded_scan(lambda c, k, t: train_step(c, k, t, opt_params), chunk_steps)(carry, key, target)

	return train_chunk


def make_legible_act(q_values: Callable, n_agents: int, n_leg_agents: int) -> Callable:
	"""Test policy: greedy online model for the legible hunters, optimal model for the others. params = (online, optimal)."""
	leg_mask = jnp.arange(n_agents) < n_leg_agents

	def act(params, key, obs):
		online_params, opt_params = params
		return greedy_argmax(jnp.where(leg_mask[None, :, None], q_values(online_params, obs), q_values(opt_params, obs)))

	return act


def train_legible_model(env: PursuitJax, agent_dqn: DQNetwork, q_network: nn.Module, train_chunk: Callable, opt_params, num_iterations: int, buffer_size: int,
                        obs_dtype, online_lr: float, tx: optax.GradientTransformation, n_envs: int, rng_seed: int, logger: logging.Logger,
                        cnn_shape: Optional[Tuple[int, ...]], initial_model_path: str = '', use_tracker: bool = False, tracker_panel: str = '',
                        debug: bool = False, final_eps: Optional[float] = None) -> int:
	"""Train the legible hunters for num_iterations episodes; returns the episodes done."""
	key = jax.random.PRNGKey(rng_seed)
	key, key_reset = jax.random.split(key)
	obs, env_states = reset_envs(env, key_reset, n_envs)
	q_state, target_params = init_train_state(agent_dqn, q_network, tx, obs[0, 0], online_lr, rng_seed, initial_model_path, logger, cnn_shape)
	zeros = jnp.zeros(n_envs, jnp.float32)
	carry = LegibleCarry(
			q_state=q_state, target_params=target_params, buffer=init_legible_buffer(buffer_size, env.n_hunters, env.obs_shape, obs_dtype),
			env_states=env_states, obs=obs, ep_return=zeros, ep_env_return=zeros, ep_len=jnp.zeros(n_envs, jnp.int32), ep_q=zeros,
			vec_step=jnp.int32(0), env_steps=jnp.int32(0), episodes=jnp.int32(0))
	carry = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), carry)
	carry = run_train_chunks(partial(train_chunk, opt_params=opt_params), carry, key, num_iterations, logger, use_tracker, tracker_panel,
	                         make_debug_fn(env, debug), final_eps)
	agent_dqn.online_state = carry.q_state
	agent_dqn.target_params = flax.core.freeze(carry.target_params)
	return int(carry.episodes)


#############################
### PATHS AND CURRICULUM ###
#############################
def model_name(n_preys: int) -> str:
	"""Base name of the models and checkpoints (as the NumPy trainers): <n>-preys[_single_model.model|_single_model.checkpoints]."""
	return '%d-preys' % n_preys


def models_root(models_dir: Path, agent_type: str, use_vdn: bool, field_size: Tuple[int, int], n_hunters: int, prey_type: str) -> Path:
	"""models/pursuit_<single|legible>[_vdn]_dqn_jax/<rows>x<cols>-field/<n>-hunters/<prey>-prey (runs in <seed>/<time>/, best models in best/)."""
	return (models_dir / ('pursuit_%s%s_dqn_jax' % (agent_type, '_vdn' if use_vdn else '')) / ('%dx%d-field' % field_size) / ('%d-hunters' % n_hunters) /
	        ('%s-prey' % prey_type))


def performance_file(data_dir: Path, legible: bool, prey_type: str, use_vdn: bool) -> Path:
	"""NumPy trainers' performance file name with a _jax suffix."""
	return data_dir / 'performances' / 'pursuit' / ('train%s_performances_%s%s_jax.yaml' % ('_legible' if legible else '', prey_type, '_vdn' if use_vdn else ''))


def curriculum_model_path(best_dir: Path, n_preys: int, max_preys: int, logger: logging.Logger, use_general_model: bool = False, general_path: str = '',
                          improve_trained_model: bool = False, use_lower_model: bool = False, use_higher_model: bool = False) -> Tuple[str, bool]:
	"""
	Initial weights: --curriculum-path, or the best model of the same agent type with the same (--improve-trained-model), one less (--use-lower-model)
	or one more (--use-higher-model, up to --max-preys) prey. Returns (path, found); path is '' to train from scratch.
	"""
	if use_general_model:
		return general_path, True
	if improve_trained_model:
		n, found, missing = n_preys, 'Improving model trained with %d preys spawned', 'Previously trained model not found, training from scratch'
	elif use_lower_model and n_preys > 1:
		n, found, missing = n_preys - 1, 'Using model trained with %d preys spawned as a baseline', 'Model with one less prey not found, training from scratch'
	elif use_higher_model and n_preys < max_preys:
		n, found, missing = n_preys + 1, 'Using model trained with %d preys spawned as a baseline', 'Model with one more prey not found, training from scratch'
	else:
		logger.info('Training model from scratch')
		return '', False
	path = best_dir / (model_name(n) + MODEL_SUFFIX + '.model')
	if path.exists():
		logger.info(found % n)
		return str(path), True
	logger.info(missing)
	return '', False


###########
### CLI ###
###########
def add_common_args(parser: argparse.ArgumentParser, default_iterations_help: str = 'Number of episodes to run training') -> None:
	"""Arguments shared by both trainers (names of the NumPy pursuit trainers, plus the vectorised training options)."""
	# Multi-agent DQN params
	parser.add_argument('--n-agents', dest='n_agents', type=int, required=True, help='Number of agents in the environment (must equal the number of hunters)')
	parser.add_argument('--architecture', dest='architecture', type=str, required=True, help='DQN architecture to use from the architectures yaml')
	parser.add_argument('--buffer', dest='buffer_size', type=int, required=True, help='Size of the replay buffer in the DQN')
	parser.add_argument('--cnn', dest='use_cnn', action='store_true', help='Grid observations and a CNN as entry for the DQN (vector observations otherwise)')
	parser.add_argument('--ddqn', dest='use_ddqn', action='store_true', help='Flag that signals the use of a Double DQN')
	parser.add_argument('--dueling', dest='dueling_dqn', action='store_true', help='Flag that signals the use of a Dueling DQN architecture')
	parser.add_argument('--gamma', dest='gamma', type=float, required=False, default=0.99, help='Discount factor for agent\'s future rewards')
	parser.add_argument('--gpu', dest='use_gpu', action='store_true', help='Flag that signals the use of gpu for the training')
	parser.add_argument('--vdn', dest='use_vdn', action='store_true', help='Flag that signals the use of a VDN DQN architecture')

	# Train parameters
	parser.add_argument('--alpha', dest='learn_rate', type=float, required=False, default=2.5e-4, help='Learn rate for DQN\'s Q network')
	parser.add_argument('--batch', dest='batch_size', type=int, required=True, help='Number of samples in each training batch')
	parser.add_argument('--buffer-smart-add', dest='buffer_smart_add', action='store_true',
	                    help='Flag denoting the use of random replacement of samples once the replay buffer is full instead of first-in first-out')
	parser.add_argument('--buffer-method', dest='buffer_method', type=str, required=False, default='uniform', choices=['uniform', 'weighted'],
	                    help='Method of deciding how to add new experience samples when replay buffer is full (only uniform is implemented)')
	parser.add_argument('--data-dir', dest='data_dir', type=str, default='',
	                    help='Directory to retrieve data regarding configs and model performances, if left blank using default location')
	parser.add_argument('--debug', dest='debug', action='store_true', help='Log the state of the first environment after each chunk')
	parser.add_argument('--eps-decay', dest='eps_decay', type=float, required=False, default=0.5, help='Decay rate for the exploration update')
	parser.add_argument('--eps-type', dest='eps_type', type=str, required=False, default='log', choices=['linear', 'exp', 'log', 'epoch'],
	                    help='Type of exploration rate update to use: linear, exponential (exp), logarithmic (log), epoch based (epoch)')
	parser.add_argument('--final-eps', dest='final_eps', type=float, required=False, default=0.05, help='Minimum exploration rate for training')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
	parser.add_argument('--init-eps', dest='initial_eps', type=float, required=False, default=1., help='Exploration rate when training starts')
	parser.add_argument('--iterations', dest='n_iterations', type=int, required=True, help=default_iterations_help)
	parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Directory to store logs, if left blank stored in default location')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='', help='Directory to store trained models, if left blank stored in default location')
	parser.add_argument('--restart', dest='restart_train', action='store_true',
	                    help='Flag that signals that train is suppose to restart from a previously saved point.')
	parser.add_argument('--restart-info', dest='restart_info', type=str, nargs='+', required=False, default=None,
	                    help='List with the info required to recover previously saved model and restart from same point: '
	                         '<model_dirname: str> <model_filename: str> Use only in combination with --restart option')
	parser.add_argument('--target-freq', dest='target_freq', type=int, required=True, help='Number of (vectorised) steps between updates to target network')
	parser.add_argument('--tau', dest='target_learn_rate', type=float, required=False, default=2.5e-6, help='Learn rate for the target network')
	parser.add_argument('--train-freq', dest='train_freq', type=int, required=True, help='Number of (vectorised) steps between each training update')
	parser.add_argument('--train-performance', dest='min_train_performance', type=float, default=0.9, help='Minimum performance threshold to skip model train')
	parser.add_argument('--train-tags', dest='tags', type=str, nargs='+', required=False, default=None,
	                    help='List of tags for grouping in weights and biases, empty by default signaling not to train under a specific set of tags')
	parser.add_argument('--tracker-dir', dest='tracker_dir', type=str, default='', help='Path to the directory to store the tracker data')
	parser.add_argument('--use-lower-model', dest='use_lower_model', action='store_true',
	                    help='Curriculum learning from the best model with one less prey spawned (ignored with only 1 prey)')
	parser.add_argument('--use-higher-model', dest='use_higher_model', action='store_true',
	                    help='Curriculum learning from the best model with one more prey spawned (up to --max-preys)')
	parser.add_argument('--improve-trained-model', dest='improve_trained_model', action='store_true',
	                    help='Curriculum learning to continue improving the best model for the number of hunters and preys spawned')
	parser.add_argument('--use-general-model', dest='use_general_model', action='store_true', help='Curriculum learning using --curriculum-path as initial weights')
	parser.add_argument('--curriculum-path', dest='curriculum_path', type=str, default='', help='Path to the curriculum model to use.')
	parser.add_argument('--warmup-steps', dest='warmup', type=int, required=False, default=10000, help='Number of transitions to collect before training starts')
	parser.add_argument('--seeds', dest='seeds', nargs='+', type=int, required=False, default=None, help='List of seeds to run the training with.')

	# Vectorised training parameters
	parser.add_argument('--n-envs', dest='n_envs', type=int, default=16, help='Number of environments stepped in parallel with vmap')
	parser.add_argument('--chunk-steps', dest='chunk_steps', type=int, default=1000,
	                    help='Number of vectorised steps run by lax.scan in each jitted call (logging happens between chunks)')
	parser.add_argument('--grad-steps', dest='grad_steps', type=int, default=1, help='Number of gradient updates at each training step')
	parser.add_argument('--eps-steps', dest='eps_steps', type=int, default=None,
	                    help='Follow the number of environment steps in the exploration schedule: every --eps-type (but epoch) reaches --final-eps '
	                         'after eps-decay * eps-steps steps. Default: the schedule follows completed episodes as the NumPy trainers')

	# Environment parameters
	parser.add_argument('--catch-reward', dest='catch_reward', type=float, required=False, default=5.0, help='Catch reward for catching the target prey')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--hunter-classes', dest='hunter_class', type=int, required=False, default=0,
	                    help='Accepted for compatibility with the NumPy trainers, unused (all hunters are the same in PursuitJax)')
	parser.add_argument('--hunter-ids', dest='hunter_ids', type=str, nargs='+', required=True, help='List with the hunter ids in the environment')
	parser.add_argument('--max-preys', dest='max_preys', type=int, required=False, default=8, help='Maximum number of preys (limit of --use-higher-model)')
	parser.add_argument('--n-hunters-catch', dest='require_catch', type=int, required=True, help='Minimum number of hunters required to catch a prey')
	parser.add_argument('--prey-ids', dest='prey_ids', type=str, nargs='+', required=True, help='List with the prey ids in the environment')
	parser.add_argument('--prey-type', dest='prey_type', type=str, required=True, choices=['idle', 'greedy', 'random'],
	                    help='Type of prey in the environment, possible types: idle, greedy or random')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps an episode can to take')


def check_args(args: argparse.Namespace) -> Optional[str]:
	"""Error message for invalid argument combinations, None if they are valid."""
	n_hunters = len(args.hunter_ids)
	if args.use_higher_model and args.use_lower_model:
		return 'Attempt at using curriculum learning using both model trained with one more and one less prey spawned'
	if args.n_agents != n_hunters:
		return '--n-agents (%d) must be equal to the number of --hunter-ids (%d)' % (args.n_agents, n_hunters)
	if not 1 <= args.require_catch <= 4:
		return '--n-hunters-catch must be between 1 and 4'
	values = dict(n_envs=args.n_envs, chunk_steps=args.chunk_steps, grad_steps=args.grad_steps, train_freq=args.train_freq, target_freq=args.target_freq,
	              batch=args.batch_size, buffer=args.buffer_size, iterations=args.n_iterations, steps_episode=args.max_steps)
	if args.eps_steps is not None:
		values['eps_steps'] = args.eps_steps
	bad = [name for name, value in values.items() if value < 1]
	if bad:
		return '%s must be positive' % ', '.join(bad)
	if args.eps_steps is not None and args.eps_decay <= 0:
		return '--eps-decay must be positive with --eps-steps'
	if args.restart_train and (args.restart_info is None or len(args.restart_info) < 2):
		return '--restart needs --restart-info <model_dirname> <model_filename>'
	if len(args.field_lengths) not in (1, 2):
		return '[ARGS ERROR] Field size must either be composed of only 1 or 2 arguments; %d were given.' % len(args.field_lengths)
	return None


def network_shapes(env: PursuitJax, use_cnn: bool) -> Tuple[Tuple[int, ...], Optional[Tuple[int, ...]], Tuple[int, ...]]:
	"""(obs_shape, cnn_shape, checkpoint obs shape). Grid observations are already channels-last, so cnn_shape is the observation shape."""
	obs_shape = env.obs_shape
	cnn_shape = obs_shape if use_cnn else None
	return obs_shape, cnn_shape, ((1, *obs_shape) if use_cnn else obs_shape)
