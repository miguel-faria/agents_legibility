#! /usr/bin/env python
"""
Legible DQN training with the vectorised pure-JAX LB-Foraging loop (see lb_jax_common.py), shared by train_lb_legible_dqn_jax.py
(one model per target food location, JAX version of train_lb_legible_dqn_v2.py) and train_lb_legible_dqn_v3_jax.py (one
location-agnostic model, legible counterpart of train_lb_single_dqn_v3.py).

The first --n-leg-agents agents are trained; the others follow the optimal model of the true target (greedy, random tie-breaking),
also while the legible agents explore. Legible reward of a legible agent i taking action a (as train_lb_legible_dqn_v2.py), with
Q_g the optimal Q-values for target g and G the foods spawned in the episode:
	p(goal | a) = softmax_{g in G}(beta * (Q_g(o_i, a) - mean_b Q_g(o_i, b)) / temp)[goal]
	simple: p, reward: p * max(r_i, 1e-3), q_vals: p * Q_goal(o_i, a), info: p + r_i
the environment reward r_i when only one food is spawned, and divided by (1 - gamma) when the target is picked. The other agents keep
the environment reward.

Optimal Q-values per target:
	- per-location models (v2): the model of food g applied to the agent's observation (as v2);
	- location-agnostic model (v3): the all_foods model applied to the observation the agent would get if g were the target.

With VDN, the joint Q-value adds the frozen optimal model's Q-values for the non-legible agents, and their targets bootstrap from it
(train_lb_legible_dqn_v2.py does this for DQN; its DDQN branch adds the optimal next-state value without reward or discount, which is
not reproduced: both use r + gamma * (1 - done) * max_a Q_opt(o', a) here). Without VDN only the legible agents' transitions are used.
"""

import argparse
import gc
import numpy as np
import jax
import jax.numpy as jnp
import flax
import flax.linen as nn
import optax
import wandb

from dl_algos.dqn import DQNetwork, EPS_TYPE, load_model_parameters
from dl_envs.lb_foraging.food_layouts import add_food_layout_argument, food_layout_suffix, load_food_locs
from dl_envs.lb_foraging_jax import LBForagingJax
from dl_utilities.performance_records import read_seed_record, record_seed_result, seed_trained, seeds_to_train
from trainers.lb_jax_common import (BufferState, init_buffer, buffer_indices, buffer_add, eps_schedule, make_q_values, greedy_random_ties, make_loss,
                                    make_update, make_next_state_values, make_learning_step, make_autoreset_step, reset_envs, make_evaluate_policy,
                                    init_train_state, init_q_params, run_train_chunks, save_model, load_checkpoint, log_tests, add_jax_args, check_positive,
                                    parse_field, load_architecture, setup_logging, obs_storage_dtype, make_envs, curriculum_model_path,
                                    configure_jax, counted_episodes, make_guarded_scan, make_eps_fn, MODEL_SUFFIX)
from flax import struct
from flax.training.train_state import TrainState
from functools import partial
from pathlib import Path
from datetime import datetime
from typing import Callable, List, Optional, Tuple


RNG_SEED = 13042023
TEST_RNG_SEED = 4072023
N_TESTS = 100
MIN_TRAIN_PERFORMANCE = 0.9
ALL_FOODS_MODEL = 'all_foods'
LEGIBLE_REWARDS = ('simple', 'reward', 'q_vals', 'info')


#######################
### REPLAY BUFFER ###
#######################
@struct.dataclass
class LegibleBuffer:
	base: BufferState
	opt_q: jax.Array		# (capacity, n_agents) optimal Q-value of the true target for the action taken
	opt_next_v: jax.Array	# (capacity, n_agents) max_a optimal Q-value of the true target at the next observation


def init_legible_buffer(capacity: int, n_agents: int, obs_shape: Tuple[int, ...], obs_dtype) -> LegibleBuffer:
	return LegibleBuffer(base=init_buffer(capacity, n_agents, obs_shape, obs_dtype), opt_q=jnp.zeros((capacity, n_agents), jnp.float32),
	                     opt_next_v=jnp.zeros((capacity, n_agents), jnp.float32))


def legible_buffer_add(buffer: LegibleBuffer, key: jax.Array, obs, next_obs, actions, rewards, dones, opt_q, opt_next_v, smart_add: bool) -> LegibleBuffer:
	idx = buffer_indices(buffer.base, key, dones.shape[0], smart_add)
	return LegibleBuffer(base=buffer_add(buffer.base, key, obs, next_obs, actions, rewards, dones, smart_add, idx=idx),
	                     opt_q=buffer.opt_q.at[idx].set(opt_q), opt_next_v=buffer.opt_next_v.at[idx].set(opt_next_v))


@struct.dataclass
class LegibleCarry:
	q_state: TrainState
	target_params: flax.core.FrozenDict
	buffer: LegibleBuffer
	env_states: object
	obs: jax.Array
	spawned: jax.Array		# (n_envs, n_foods) foods spawned in the current episode (the candidate goals, also once picked)
	ep_return: jax.Array	# per env, sum over steps of the legible agents' mean legible reward
	ep_env_return: jax.Array	# per env, sum over steps of the legible agents' mean environment reward
	ep_len: jax.Array
	ep_q: jax.Array
	vec_step: jax.Array
	env_steps: jax.Array
	episodes: jax.Array


###########################
### OPTIMAL Q-VALUES ###
###########################
def make_goal_observations(env: LBForagingJax) -> Callable:
	"""Observations of all agents for every food location as the target: (n_foods, n_agents, *obs_shape), for one environment."""
	plain_on_reset = env.obs_layout == 'legacy' and not env.grid_observation

	def goal_observations(state):
		def for_goal(goal):
			goal_state = state.replace(objective=goal)
			obs = env.get_obs(goal_state)
			if plain_on_reset:
				# the legacy layout returns the plain observation at reset (timestep 0)
				obs = jnp.where(state.timestep == 0, env.get_obs(goal_state, on_reset=True), obs)
			return obs
		return jax.vmap(for_goal)(jnp.arange(env.n_foods, dtype=jnp.int32))

	return goal_observations


def make_optimal_q_fns(env: LBForagingJax, q_values: Callable, all_foods: bool) -> Tuple[Callable, Callable]:
	"""
	goal_q(opt_params, state, obs) -> (n_foods, n_agents, n_actions): optimal Q-values with each food location as the target.
	true_goal_q(opt_params, obs, objective) -> (n_agents, n_actions): optimal Q-values for the actual target.
	Both for one environment. opt_params are the all_foods model (all_foods) or the per-location models stacked on a leading axis.
	"""
	if all_foods:
		goal_observations = make_goal_observations(env)

		def goal_q(opt_params, state, obs):
			return q_values(opt_params, goal_observations(state))

		def true_goal_q(opt_params, obs, objective):
			return q_values(opt_params, obs)
	else:
		def goal_q(opt_params, state, obs):
			return jax.vmap(lambda params: q_values(params, obs))(opt_params)

		def true_goal_q(opt_params, obs, objective):
			return q_values(jax.tree_util.tree_map(lambda x: x[objective], opt_params), obs)

	return goal_q, true_goal_q


def legible_rewards(goal_q: jax.Array, actions: jax.Array, objective: jax.Array, spawned: jax.Array, rewards: jax.Array, terminated: jax.Array,
                    n_leg_agents: int, beta: float, temp: float, gamma: float, reward_type: str, use_legibility: bool) -> jax.Array:
	"""Legible rewards of the first n_leg_agents for one environment. goal_q: (n_foods, n_agents, n_actions)."""
	leg_q = goal_q[:, :n_leg_agents]											# (n_foods, n_leg, n_actions)
	leg_actions = actions[:n_leg_agents]
	env_rewards = rewards[:n_leg_agents]
	if use_legibility:
		q_action = jnp.take_along_axis(leg_q, leg_actions[None, :, None], axis=-1)[..., 0]	# (n_foods, n_leg)
		logits = beta * (q_action - leg_q.mean(axis=-1)) / temp
		logits = jnp.where(spawned[:, None], logits, -jnp.inf)
		goal_prob = jax.nn.softmax(logits, axis=0)[objective]						# (n_leg,)
		if reward_type == 'reward':
			leg_rewards = goal_prob * jnp.maximum(env_rewards, 1e-3)
		elif reward_type == 'q_vals':
			leg_rewards = goal_prob * q_action[objective]
		elif reward_type == 'info':
			leg_rewards = goal_prob + env_rewards
		else:
			leg_rewards = goal_prob
	else:
		leg_rewards = env_rewards
	return jnp.where(terminated, leg_rewards / (1 - gamma), leg_rewards)


#######################
### LEGIBLE UPDATES ###
#######################
def make_legible_update(q_values: Callable, gamma: float, use_vdn: bool, use_ddqn: bool, batch_size: int, n_agents: int, n_leg_agents: int) -> Callable:
	if not use_vdn:
		base_update = make_update(make_loss(q_values, gamma, False, use_ddqn), batch_size, False, n_leg_agents)
		return lambda q_state, target_params, buffer, key: base_update(q_state, target_params, buffer.base, key)

	next_state_values = make_next_state_values(q_values, use_ddqn)

	def loss_fn(params, target_params, obs, actions, next_obs, rewards, dones, opt_q, opt_next_v):
		leg_next_v = jax.lax.stop_gradient(next_state_values(params, target_params, next_obs[:, :n_leg_agents]))
		next_v = jnp.concatenate([leg_next_v, opt_next_v[:, n_leg_agents:]], axis=-1)
		leg_q = jnp.take_along_axis(q_values(params, obs[:, :n_leg_agents]), actions[:, :n_leg_agents, None], axis=-1)[..., 0]
		q = leg_q.sum(axis=-1) + opt_q[:, n_leg_agents:].sum(axis=-1)
		targets = (rewards + gamma * (1 - dones[:, None]) * next_v).sum(axis=-1)
		return ((q - targets) ** 2).mean()

	def update(q_state: TrainState, target_params, buffer: LegibleBuffer, key: jax.Array):
		base = buffer.base
		idx = jax.random.randint(key, (batch_size,), 0, jnp.maximum(base.size, 1))
		loss, grads = jax.value_and_grad(loss_fn)(q_state.params, target_params, base.observations[idx].astype(jnp.float32), base.actions[idx],
		                                          base.next_observations[idx].astype(jnp.float32), base.rewards[idx], base.dones[idx], buffer.opt_q[idx],
		                                          buffer.opt_next_v[idx])
		return q_state.apply_gradients(grads=grads), loss

	return update


def make_legible_train_chunk(env: LBForagingJax, q_values: Callable, goal_q_fn: Callable, true_goal_q_fn: Callable, update: Callable, n_envs: int,
                             chunk_steps: int, grad_steps: int, warmup: int, train_freq: int, target_freq: int, target_lr: float, eps_fn: Callable,
                             smart_add: bool, n_leg_agents: int, beta: float, temp: float, gamma: float, reward_type: str, use_legibility: bool,
                             random_objective: bool) -> Callable:
	"""Jitted train_chunk(carry, key, target, opt_params), stopping once carry.episodes reaches target (see make_guarded_scan)."""
	n_actions = env.n_actions
	n_agents = env.n_agents
	leg_mask = jnp.arange(n_agents) < n_leg_agents
	step_autoreset = make_autoreset_step(env, random_objective)
	learning_step = make_learning_step(update, grad_steps, warmup, train_freq, target_freq, target_lr)
	rewards_fn = partial(legible_rewards, n_leg_agents=n_leg_agents, beta=beta, temp=temp, gamma=gamma, reward_type=reward_type, use_legibility=use_legibility)

	def train_step(carry: LegibleCarry, key: jax.Array, target: jax.Array, opt_params):
		k_explore, k_random, k_greedy, k_env, k_buffer, k_update = jax.random.split(key, 6)
		objectives = carry.env_states.objective

		# Act: legible agents explore (joint random action) or follow the online model; the others follow the optimal model of the target
		eps = eps_fn(carry.episodes, carry.env_steps)
		goal_q = jax.vmap(goal_q_fn, in_axes=(None, 0, 0))(opt_params, carry.env_states, carry.obs)	# (n_envs, n_foods, n_agents, n_actions)
		opt_true_q = jnp.take_along_axis(goal_q, objectives[:, None, None, None], axis=1)[:, 0]			# (n_envs, n_agents, n_actions)
		q = jnp.where(leg_mask[None, :, None], q_values(carry.q_state.params, carry.obs), opt_true_q)
		greedy = greedy_random_ties(k_greedy, q)
		random_actions = jax.random.randint(k_random, (n_envs, n_agents), 0, n_actions, dtype=jnp.int32)
		explore = jax.random.uniform(k_explore, (n_envs,)) < eps
		actions = jnp.where(explore[:, None] & leg_mask[None, :], random_actions, greedy)
		q_taken = jnp.take_along_axis(q, actions[..., None], axis=-1)[..., 0]
		ep_q = carry.ep_q + jnp.where(explore, 0.0, q_taken.mean(axis=-1))

		# Environment step with auto-reset
		obs, env_states, next_obs, rewards, terminated, timeout = jax.vmap(step_autoreset)(jax.random.split(k_env, n_envs), carry.env_states, actions)
		leg_rewards = jax.vmap(rewards_fn)(goal_q, actions, objectives, carry.spawned, rewards, terminated)
		buffer_rewards = jnp.concatenate([leg_rewards, rewards[:, n_leg_agents:]], axis=-1)
		opt_q = jnp.take_along_axis(opt_true_q, actions[..., None], axis=-1)[..., 0]
		opt_next_v = jax.vmap(true_goal_q_fn, in_axes=(None, 0, 0))(opt_params, next_obs, objectives).max(axis=-1)
		buffer = legible_buffer_add(carry.buffer, k_buffer, carry.obs, next_obs, actions, buffer_rewards, terminated, opt_q, opt_next_v, smart_add)

		q_state, target_params, loss = learning_step(carry.q_state, carry.target_params, buffer, carry.vec_step, carry.env_steps, k_update)

		# Episode statistics
		ep_return = carry.ep_return + leg_rewards.mean(axis=-1)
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
				spawned=jnp.where(done[:, None], env_states.food_active, carry.spawned),
				ep_return=jnp.where(done, 0.0, ep_return), ep_env_return=jnp.where(done, 0.0, ep_env_return), ep_len=jnp.where(done, 0, ep_len),
				ep_q=jnp.where(done, 0.0, ep_q), vec_step=carry.vec_step + 1, env_steps=carry.env_steps + n_envs, episodes=carry.episodes + counted.sum())
		return new_carry, metrics

	@partial(jax.jit, donate_argnums=(0,))
	def train_chunk(carry: LegibleCarry, key: jax.Array, target: jax.Array, opt_params):
		return make_guarded_scan(lambda c, k, t: train_step(c, k, t, opt_params), chunk_steps)(carry, key, target)

	return train_chunk


def make_legible_act(q_values: Callable, true_goal_q_fn: Callable, n_agents: int, n_leg_agents: int) -> Callable:
	"""Test policy: greedy (random ties) online model for the legible agents, optimal model of the target for the others. params = (online, optimal)."""
	leg_mask = jnp.arange(n_agents) < n_leg_agents

	def act(params, key, obs, objectives):
		online_params, opt_params = params
		opt_q = jax.vmap(true_goal_q_fn, in_axes=(None, 0, 0))(opt_params, obs, objectives)
		q = jnp.where(leg_mask[None, :, None], q_values(online_params, obs), opt_q)
		return greedy_random_ties(key, q)

	return act


def train_legible_model(env: LBForagingJax, agent_dqn: DQNetwork, q_network: nn.Module, train_chunk: Callable, opt_params, objective: int,
                        n_foods_spawn: int, num_iterations: int, buffer_size: int, obs_dtype, online_lr: float, tx: optax.GradientTransformation, n_envs: int,
                        rng_seed: int, logger, cnn_shape: Optional[Tuple[int, ...]], initial_model_path: str = '', use_tracker: bool = False,
                        tracker_panel: str = '', debug: bool = False, random_objective: bool = False,
                        final_eps: Optional[float] = None) -> int:
	"""Train the legible agent for num_iterations episodes; returns the number of episodes completed (num_iterations)."""
	key = jax.random.PRNGKey(rng_seed)
	key, key_reset = jax.random.split(key)
	obs, env_states = reset_envs(env, key_reset, n_envs, objective, n_foods_spawn, random_objective)
	q_state, target_params = init_train_state(agent_dqn, q_network, tx, obs[0, 0], online_lr, rng_seed, initial_model_path, logger, cnn_shape)

	zeros = jnp.zeros(n_envs, jnp.float32)
	carry = LegibleCarry(
			q_state=q_state, target_params=target_params, buffer=init_legible_buffer(buffer_size, env.n_agents, env.obs_shape, obs_dtype),
			env_states=env_states, obs=obs, spawned=env_states.food_active, ep_return=zeros, ep_env_return=zeros, ep_len=jnp.zeros(n_envs, jnp.int32),
			ep_q=zeros, vec_step=jnp.int32(0), env_steps=jnp.int32(0), episodes=jnp.int32(0))
	carry = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), carry)

	debug_fn = (lambda c: 'Environment 0 state:\n' + env.render_text(jax.tree_util.tree_map(lambda x: x[0], c.env_states))) if debug else None
	carry = run_train_chunks(partial(train_chunk, opt_params=opt_params), carry, key, num_iterations, logger, use_tracker, tracker_panel, debug_fn,
	                         final_eps)

	agent_dqn.online_state = carry.q_state
	agent_dqn.target_params = flax.core.freeze(carry.target_params)
	return int(carry.episodes)


#########################
### OPTIMAL MODELS ###
#########################
def optimal_model_file(optim_dir: Path, loc: Tuple[int, int]) -> Optional[Path]:
	"""food_<r>x<c>_single_model.model, else the first .model whose name contains '<r>x<c>' (as train_lb_legible_dqn_v2.py)."""
	exact = optim_dir / ('food_%dx%d%s.model' % (loc[0], loc[1], MODEL_SUFFIX))
	if exact.is_file():
		return exact
	for path in sorted(optim_dir.glob('*.model')):
		if path.name.find('%sx%s' % (loc[0], loc[1])) != -1:
			return path
	return None


def load_optimal_params(optim_dir: Path, food_locs: List[Tuple[int, int]], template, all_foods: bool):
	"""all_foods model, or the per-location models stacked on a leading axis in food_locs order."""
	if all_foods:
		path = optim_dir / (ALL_FOODS_MODEL + MODEL_SUFFIX + '.model')
		if not path.is_file():
			raise FileNotFoundError('Optimal model %s not found, train it with train_lb_single_dqn_v3_jax.py first' % path)
		return load_model_parameters(path, template)
	paths = [optimal_model_file(optim_dir, loc) for loc in food_locs]
	missing = [loc for loc, path in zip(food_locs, paths) if path is None]
	if missing:
		raise FileNotFoundError('Optimal models missing in %s for locations %s, train them with train_lb_single_dqn_v2_jax.py first'
		                        % (optim_dir, ', '.join('%dx%d' % loc for loc in missing)))
	params = [load_model_parameters(path, template) for path in paths]
	return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *params)


##################
### ENTRY POINT ###
##################
def legible_args_parser(description: str) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=description)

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
	parser.add_argument('--reward', dest='leg_reward', type=str, required=True, choices=list(LEGIBLE_REWARDS),
						help='Type of legible reward signal to use from amongst:\n\t\'simple\' - use just the objective saliency as reward'
								'\n\t\'reward\' - weight environment reward with objective saliency\n\t\'q_vals\' - weight agent q_vals with objective saliency'
								'\n\t\'info\' - information based legibility by summing environment reward with objective saliency')

	# Train parameters
	parser.add_argument('--train-performance', dest='min_train_performance', type=float, default=MIN_TRAIN_PERFORMANCE,
						help='Minimum performance threshold to skip model train')
	parser.add_argument('--iterations', dest='n_iterations', type=int, required=True, help='Number of episodes to run training')
	parser.add_argument('--batch', dest='batch_size', type=int, required=True, help='Number of samples in each training batch')
	parser.add_argument('--train-freq', dest='train_freq', type=int, required=True, help='Number of (vectorised) steps between each training update')
	parser.add_argument('--target-freq', dest='target_freq', type=int, required=True, help='Number of (vectorised) steps between updates to target network')
	parser.add_argument('--alpha', dest='learn_rate', type=float, required=False, default=2.5e-4, help='Learn rate for DQN\'s Q network')
	parser.add_argument('--tau', dest='target_learn_rate', type=float, required=False, default=2.5e-6, help='Learn rate for the target network')
	parser.add_argument('--init-eps', dest='initial_eps', type=float, required=False, default=1., help='Exploration rate when training starts')
	parser.add_argument('--final-eps', dest='final_eps', type=float, required=False, default=0.05, help='Minimum exploration rate for training')
	parser.add_argument('--eps-decay', dest='eps_decay', type=float, required=False, default=0.5, help='Decay rate for the exploration update')
	parser.add_argument('--legibility-temp', dest='temp', type=float, required=False, default=0.5, help='Temperature parameter for legibility softmax')
	parser.add_argument('--eps-type', dest='eps_type', type=str, required=False, default='log', choices=['linear', 'exp', 'log', 'epoch'],
						help='Type of exploration rate update to use, indexed by the number of completed episodes as in train_lb_legible_dqn_v2.py')
	parser.add_argument('--warmup-steps', dest='warmup', type=int, required=False, default=10000, help='Number of transitions to collect before training starts')
	parser.add_argument('--restart', dest='restart_train', action='store_true',
						help='Flag that signals that train is suppose to restart from a previously saved point.')
	parser.add_argument('--restart-info', dest='restart_info', type=str, nargs='+', required=False, default=None,
						help='List with the info required to recover previously saved model and restart from same point: '
								'<model_dirname: str> <model_filename: str> <last_cycle: int> Use only in combination with --restart option')
	parser.add_argument('--debug', dest='debug', action='store_true', help='Log the state of the first environment after each chunk')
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
						help='Flag denoting the use of random replacement of samples once the replay buffer is full instead of first-in first-out')
	parser.add_argument('--buffer-method', dest='buffer_method', type=str, required=False, default='uniform', choices=['uniform', 'weighted'],
						help='Method of deciding how to add new experience samples when replay buffer is full (only uniform is implemented)')
	parser.add_argument('--seeds', dest='seeds', nargs='+', type=int, required=False, default=None, help='List of seeds to run the training with.')

	# Vectorised training parameters
	add_jax_args(parser)

	# Environment parameters
	parser.add_argument('--n-players', dest='n_players', type=int, required=True, help='Number of players in the foraging environment (must equal --n-agents)')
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
def run_legible_training(args: argparse.Namespace, all_foods: bool) -> None:
	"""
	all_foods=False: one legible model per food location, trained with that location as the target (train_lb_legible_dqn_jax.py).
	all_foods=True: one location-agnostic legible model, random target at each reset (train_lb_legible_dqn_v3_jax.py).
	"""
	version = 'v3_jax' if all_foods else 'jax'
	n_agents = args.n_agents
	n_leg_agents = min(args.n_leg_agents, n_agents)
	use_vdn = args.use_vdn
	use_cnn = args.use_cnn
	use_tracker = args.use_tracker
	n_iterations = args.n_iterations
	online_lr = args.learn_rate
	seeds = args.seeds if args.seeds is not None else [RNG_SEED]
	n_envs = args.n_envs
	obs_layout = args.obs_layout
	food_level = args.food_level
	n_foods = args.n_foods
	n_foods_spawn = args.n_foods_spawn
	force_coop = not args.no_force_coop

	if args.use_higher_model and args.use_lower_model:
		print('Attempt at using curriculum learning using both model trained with one more and one less food item spawned')
		return
	if args.n_players != n_agents:
		print('--n-players (%d) must be equal to --n-agents (%d)' % (args.n_players, n_agents))
		return
	error = check_positive(n_leg_agents=n_leg_agents, n_envs=n_envs, chunk_steps=args.chunk_steps, grad_steps=args.grad_steps, train_freq=args.train_freq,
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
	mixed = '_mixed' if not force_coop else ''
	log_filename = ('train_lb_coop_legible_%s%s_dqn_%dx%d-field_%d-agents_%d-foods_%d-food-level' % (version, '_vdn' if use_vdn else '', field_size[0], field_size[1],
	                                                                                                  n_agents, n_foods_spawn, food_level)) + food_layout_suffix(args.food_layout) + '_' + start_time
	config_dirs = Path('%dx%d-field' % field_size) / ('%d-agents' % n_agents) / ('%d-foods_%d-food-level' % (n_foods_spawn, food_level))
	models_path = models_dir / ('lb_coop%s_legible_jax%s_dqn%s' % (mixed, '_vdn' if use_vdn else '', layout_suffix)) / config_dirs
	# the optimal models must have been trained by the JAX trainers with the same observation layout
	optim_dir = models_dir / ('lb_coop%s_single_jax%s_dqn%s' % (mixed, '_vdn' if args.opt_vdn else '', layout_suffix)) / config_dirs / 'best'
	perf_file = (data_dir / 'performances' / 'lb_foraging' /
	             ('train_legible%s_performances_%sa%s%s%s_jax.yaml' % ('_vdn' if use_vdn else '', str(n_agents), mixed, layout_suffix, '_all_foods' if all_foods else '')))
	field_idx = '%dx%d' % field_size
	food_idx = str(n_foods_spawn) + '-food'

	def record_keys(loc) -> List[str]:
		"""Keys of the per-seed record of a target: one record for the all-foods model, one per location otherwise."""
		return [field_idx, food_idx] if all_foods else [field_idx, food_idx, '%s, %s' % (loc[0], loc[1])]

	food_locs = load_food_locs(data_dir, field_size, args.food_layout)
	if len(food_locs) != n_foods:
		print('The JAX environment needs one observation slot per food location: --n-food is %d but the %s layout has %d locations'
		      % (n_foods, field_idx, len(food_locs)))
		return
	# Per-seed records (performance_records.record_seed_result) of the targets with a seed still below the threshold
	train_acc = {loc: read_seed_record(perf_file, record_keys(loc)) for loc in ([None] if all_foods else food_locs)}
	targets = [loc for loc, record in train_acc.items() if seeds_to_train(record, seeds, args.min_train_performance)]
	architecture = load_architecture(data_dir, args.architecture)
	if architecture is None:
		print('Architecture %s not found in q_network_architectures.yaml' % args.architecture)
		return
	n_layers, layer_sizes, cnn_properties = architecture

	logger = setup_logging(log_dir / (log_filename + '_log.txt'))
	logger.info('##########################################')
	logger.info('Starting LB Foraging JAX legible DQN Train')
	logger.info('##########################################')
	if args.buffer_smart_add and args.buffer_method == 'weighted':
		logger.warning('--buffer-method weighted is not implemented in the JAX trainer, using uniform random replacement')
	gc.enable()

	env, test_env = make_envs(n_agents, args.player_level, field_size, food_locs, sight, args.max_steps, force_coop, food_level, use_cnn, obs_layout)
	obs_shape = env.obs_shape
	cnn_shape = (*obs_shape[1:], obs_shape[0]) if use_cnn else None
	ckpt_obs_shape = (1, *cnn_shape) if use_cnn else obs_shape
	obs_dtype = obs_storage_dtype(field_size, food_level, args.player_level)

	dqn_args = (env.n_actions, n_layers, nn.relu, layer_sizes, args.gamma, args.dueling_dqn, args.use_ddqn, use_cnn, cnn_properties)
	q_network = DQNetwork(*dqn_args).q_network
	q_values = make_q_values(q_network, obs_shape, cnn_shape)

	if not optim_dir.is_dir():
		print('Optimal models directory %s not found, train the optimal models first' % optim_dir)
		return
	template = init_q_params(q_network, jnp.zeros(obs_shape), cnn_shape)
	try:
		opt_params = load_optimal_params(optim_dir, food_locs, template, all_foods)
	except (FileNotFoundError, ValueError) as exc:
		print(exc)
		return
	logger.info('Loaded optimal models from %s' % optim_dir)

	tx = optax.adam(learning_rate=online_lr)
	goal_q_fn, true_goal_q_fn = make_optimal_q_fns(env, q_values, all_foods)
	update = make_legible_update(q_values, args.gamma, use_vdn, args.use_ddqn, args.batch_size, n_agents, n_leg_agents)
	eps_type = args.eps_type
	eps_fn = make_eps_fn(eps_type, args.initial_eps, args.final_eps, args.eps_decay, n_iterations, args.max_steps, args.eps_steps)
	train_chunk = make_legible_train_chunk(env, q_values, goal_q_fn, true_goal_q_fn, update, n_envs, args.chunk_steps, args.grad_steps, args.warmup,
	                                       args.train_freq, args.target_freq, args.target_learn_rate, eps_fn, args.buffer_smart_add, n_leg_agents, args.beta,
	                                       args.temp, args.gamma, args.leg_reward, n_foods_spawn > 1, all_foods)
	evaluate = make_evaluate_policy(test_env, make_legible_act(q_values, true_goal_q_fn, n_agents, n_leg_agents), N_TESTS, random_objective=all_foods)
	logger.info('Observation shape per agent: %s, %d parallel environments, %d steps per chunk, %d legible agents' % (str(obs_shape), n_envs, args.chunk_steps,
	                                                                                                                  n_leg_agents))
	if len(targets) == 0:
		logger.info('Recorded performances are already above %.3f, nothing to train' % args.min_train_performance)
		return

	try:
		for seed in seeds:
			if all(seed_trained(train_acc[loc], seed, args.min_train_performance) for loc in targets):
				logger.info('Seed %d already reached %.3f for every target, skipping' % (seed, args.min_train_performance))
				continue
			logger.info('Starting training for seed: %d' % seed)
			wandb_run = wandb.init(
					project='lb-foraging-legible', entity='miguel-faria',
					config={
							"field": "%dx%d" % field_size,
							"agents": n_agents,
							"legible_agents": n_leg_agents,
							"foods": n_foods,
							"online_learing_rate": online_lr,
							"target_learning_rate": args.target_learn_rate,
							"discount": args.gamma,
							"eps_decay_type": eps_type,
							"eps_decay": args.eps_decay,
							"dqn_architecture": args.architecture,
							"iterations": n_iterations,
							"cycles": 1,
							"beta": args.beta,
							"softmax_temp": args.temp,
							"buffer_size": args.buffer_size,
							"buffer_add": "smart" if args.buffer_smart_add else "plain",
							"buffer_add_method": "uniform" if args.buffer_smart_add else "standard",
							"reward_type": args.leg_reward,
							"batch_size": args.batch_size,
							"curriculum_learning": 'no' if not (args.use_higher_model or args.use_lower_model) else ('lower_model' if args.use_lower_model else 'higher_model'),
							"full_cooperation": force_coop,
							"obs_layout": obs_layout, "food_layout": args.food_layout,
							"seed": seed,
							"use_vdn": use_vdn,
							"n_envs": n_envs,
							"chunk_steps": args.chunk_steps,
							"grad_steps": args.grad_steps,
							"trainer": version,
					},
					dir=tracker_dir,
					name=('%s%slegible_%s-l%dx%d-%df-s%d-' % ('mixed-' if not force_coop else '', 'vdn-' if use_vdn else 'independent-', version, field_size[0],
					                                         field_size[1], n_foods_spawn, seed) + start_time),
					tags=args.tags,
					sync_tensorboard=True)
			Path.mkdir(models_path / str(seed) / start_time, parents=True, exist_ok=True)
			for loc in targets:
				if seed_trained(train_acc[loc], seed, args.min_train_performance):
					logger.info('Seed %d already reached %.3f for %s, skipping' % (seed, args.min_train_performance,
					                                                             'the all-foods model' if all_foods else 'location %dx%d' % (loc[0], loc[1])))
					continue
				if all_foods:
					logger.info('Training location agnostic model')
					model_name, objective = ALL_FOODS_MODEL, 0
					tracker_panel = 'l%dx%d-%df' % (field_size[0], field_size[1], n_foods_spawn)
				else:
					logger.info('Training for location: %dx%d' % (loc[0], loc[1]))
					model_name, objective = 'food_%dx%d' % (loc[0], loc[1]), env.objective_index(loc)
					tracker_panel = 'l%dx%d-%df-t%dx%d' % (field_size[0], field_size[1], n_foods_spawn, loc[0], loc[1])
				if use_tracker:
					wandb.define_metric(tracker_panel + "-charts/control/iteration")
					wandb.define_metric(tracker_panel + "-charts/*", step_metric=tracker_panel + "-charts/control/iteration")
				agent_dqn = DQNetwork(*dqn_args)
				if args.restart_train:
					logger.info('Load trained model')
					load_checkpoint(agent_dqn, args.restart_info[1], models_path.absolute() / args.restart_info[0], logger, ckpt_obs_shape, online_lr)
				initial_model = curriculum_model_path(models_path.parent.absolute(), model_name + MODEL_SUFFIX + '.model', n_foods_spawn, n_foods, food_level,
				                                      logger, args.use_general_model, args.curriculum_path, args.improve_trained_model, args.use_lower_model,
				                                      args.use_higher_model)

				logger.info('Starting train')
				trained_episodes = train_legible_model(env, agent_dqn, q_network, train_chunk, opt_params, objective, n_foods_spawn, n_iterations, args.buffer_size, obs_dtype,
				                                       online_lr, tx, n_envs, seed, logger, cnn_shape, initial_model, use_tracker, tracker_panel, args.debug, all_foods,
				                                       final_eps=args.final_eps)
				logger.info('Saving final model')
				save_model(agent_dqn, model_name, models_path / str(seed) / start_time, logger, checkpoint_name=model_name + '_final')

				###################
				## Testing Model ##
				###################
				logger.info('Testing %s' % ('trained model' if all_foods else 'for location: %dx%d' % (loc[0], loc[1])))
				success, length, returns, objectives = jax.device_get(evaluate((agent_dqn.online_state.params, opt_params), jax.random.PRNGKey(TEST_RNG_SEED),
				                                                                jnp.int32(objective), jnp.int32(n_foods_spawn)))
				tests_passed = log_tests(logger, success, length, returns, objectives if all_foods else None, food_locs)
				logger.info('Passed %d tests out of %d%s' % (tests_passed, N_TESTS, '' if all_foods else ' for location %dx%d' % (loc[0], loc[1])))
				logger.info('Average number of steps per test: %d' % np.mean(length))
				if use_tracker:
					wandb.log({tracker_panel + "-charts/performance/test_average_steps": np.mean(length), tracker_panel + "-charts/control/iteration": trained_episodes})
					wandb.log({tracker_panel + "-charts/performance/test_success_rate": tests_passed / N_TESTS, tracker_panel + "-charts/control/iteration": trained_episodes})

				logger.info('Recording seed %d results' % seed)
				if record_seed_result(perf_file, record_keys(loc), seed, start_time, tests_passed / N_TESTS, np.mean(length)):
					logger.info('Updating best model')
					Path.mkdir(models_path.absolute() / 'best', parents=True, exist_ok=True)
					save_model(agent_dqn, model_name, models_path.absolute() / 'best', logger, checkpoint_name=model_name + '_final')

				del agent_dqn
				gc.collect()

			wandb_run.finish()

	except KeyboardInterrupt:
		logger.info('Caught keyboard interrupt, cleaning up and closing.')

	finally:
		wandb.finish()
