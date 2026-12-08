#! /usr/bin/env python
"""
Building blocks shared by the vectorised pure-JAX LB-Foraging DQN trainers (train_lb_single_dqn_v2_jax.py,
train_lb_single_dqn_v3_jax.py, train_lb_legible_dqn_jax.py, train_lb_legible_dqn_v3_jax.py).

`--n-envs` copies of the pure-JAX environment (dl_envs.lb_foraging_jax) are stepped together with `jax.vmap`, the environments
reset themselves when an episode ends, transitions go to a replay buffer held in JAX arrays, and `jax.lax.scan` iterates
`--chunk-steps` vectorised steps (acting, storing, gradient and target updates) inside one jitted call. The Python loop only runs
between chunks, to log and to check whether the requested number of episodes has been completed. Training stops at exactly that
number of episodes: once it is reached the remaining steps of the chunk do nothing, and when several environments end an episode
in the step that reaches it, only the first ones (in environment order) are counted.

Environments either keep their target food when they reset (fixed objective, one model per food location as in v2) or draw a new
target uniformly among the food locations (random objective, one location-agnostic model as in v3; drawing the target uniformly and
then the other spawned foods is the same distribution as v3's "random spawned food" target).
"""

import argparse
import logging
import sys
import time
import yaml
import numpy as np
import jax
import jax.numpy as jnp
import flax
import flax.linen as nn
import optax
import wandb

from dl_algos.dqn import DQNetwork, EPS_TYPE
from dl_envs.lb_foraging_jax import LBForagingJax
from flax import struct
from flax.training.train_state import TrainState
from functools import partial
from itertools import product
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple


MODEL_SUFFIX = '_single_model'


#######################
### REPLAY BUFFER ###
#######################
@struct.dataclass
class BufferState:
	observations: jax.Array			# (capacity, n_agents, *obs_shape)
	next_observations: jax.Array	# (capacity, n_agents, *obs_shape)
	actions: jax.Array				# (capacity, n_agents)
	rewards: jax.Array				# (capacity, n_agents)
	dones: jax.Array				# (capacity,) 1 if the episode terminated (timeouts are bootstrapped)
	pos: jax.Array
	size: jax.Array


def init_buffer(capacity: int, n_agents: int, obs_shape: Tuple[int, ...], obs_dtype) -> BufferState:
	return BufferState(
			observations=jnp.zeros((capacity, n_agents, *obs_shape), dtype=obs_dtype),
			next_observations=jnp.zeros((capacity, n_agents, *obs_shape), dtype=obs_dtype),
			actions=jnp.zeros((capacity, n_agents), dtype=jnp.int32),
			rewards=jnp.zeros((capacity, n_agents), dtype=jnp.float32),
			dones=jnp.zeros((capacity,), dtype=jnp.float32),
			pos=jnp.int32(0),
			size=jnp.int32(0))


def buffer_indices(buffer: BufferState, key: jax.Array, n_new: int, smart_add: bool) -> jax.Array:
	"""Rows written by the next add of n_new transitions: FIFO, or random replacement once full when smart_add is set."""
	capacity = buffer.dones.shape[0]
	idx = (buffer.pos + jnp.arange(n_new)) % capacity
	if smart_add:
		full = buffer.size >= capacity
		idx = jnp.where(full, jax.random.randint(key, (n_new,), 0, capacity), idx)
	return idx


def buffer_add(buffer: BufferState, key: jax.Array, obs, next_obs, actions, rewards, dones, smart_add: bool, idx: Optional[jax.Array] = None) -> BufferState:
	"""Add a batch of transitions (one per environment) to the rows idx (default: buffer_indices)."""
	capacity = buffer.dones.shape[0]
	n_new = dones.shape[0]
	if idx is None:
		idx = buffer_indices(buffer, key, n_new, smart_add)
	dtype = buffer.observations.dtype
	return buffer.replace(
			observations=buffer.observations.at[idx].set(obs.astype(dtype)),
			next_observations=buffer.next_observations.at[idx].set(next_obs.astype(dtype)),
			actions=buffer.actions.at[idx].set(actions),
			rewards=buffer.rewards.at[idx].set(rewards),
			dones=buffer.dones.at[idx].set(dones.astype(jnp.float32)),
			pos=(buffer.pos + n_new) % capacity,
			size=jnp.minimum(buffer.size + n_new, capacity))


#######################
### TRAINING STATE ###
#######################
@struct.dataclass
class TrainCarry:
	q_state: TrainState
	target_params: flax.core.FrozenDict
	buffer: BufferState
	env_states: object
	obs: jax.Array
	ep_return: jax.Array	# per env, sum over steps of the agents' mean reward
	ep_len: jax.Array
	ep_q: jax.Array			# per env, sum of the agents' mean Q-value of the greedy actions taken
	vec_step: jax.Array		# number of vectorised steps
	env_steps: jax.Array	# number of transitions collected
	episodes: jax.Array		# number of completed episodes


def eps_schedule(eps_type: str, init_eps: float, final_eps: float, decay: float, step: jax.Array, max_steps: int) -> jax.Array:
	"""jnp version of DQNetwork.eps_update."""
	t = jnp.asarray(step, dtype=jnp.float32)
	update_type = EPS_TYPE[eps_type]
	if update_type == 1:
		eps = ((final_eps - init_eps) / max_steps) * t / decay + init_eps
	elif update_type == 2:
		eps = decay ** t * init_eps
	elif update_type == 4:
		eps = (decay * jnp.sqrt(t)) * init_eps
	else:
		eps = (1 / (1 + decay * t)) * init_eps
	return jnp.maximum(eps, final_eps)


def make_eps_fn(eps_type: str, init_eps: float, final_eps: float, decay: float, n_iterations: int, max_steps: int,
                eps_steps: Optional[int] = None) -> Callable:
	"""
	eps_fn(episodes, env_steps).

	With eps_steps, the schedule follows the number of environment steps (so it does not speed up when episodes get shorter) and
	every type reaches final_eps after decay * eps_steps steps (decay is the fraction of eps_steps over which epsilon decays), with
	its own shape over that horizon, for p = env_steps / (decay * eps_steps):
		linear: init + (final - init) * p
		log:    init / (1 + (init / final - 1) * p)	(the 1 / (1 + k * t) shape of v2's log type)
		exp:    init * (final / init) ** p			(the decay ** t shape of v2's exp type)
	and stays at final_eps afterwards. Linear is the same schedule as v2's with eps_steps steps in place of n_iterations episodes.

	Without eps_steps, it follows the number of completed episodes as v2 (decay keeps v2's meaning for each type). The epoch type always
	uses v2's formula on environment steps.
	"""
	update_type = EPS_TYPE[eps_type]
	if update_type == 4:
		return lambda episodes, env_steps: eps_schedule(eps_type, init_eps, final_eps, decay, env_steps, max_steps * n_iterations)
	if not eps_steps:
		return lambda episodes, env_steps: eps_schedule(eps_type, init_eps, final_eps, decay, episodes, n_iterations)

	horizon = float(decay * eps_steps)
	# log and exp never reach 0: with final_eps <= 0 shape them to reach 0.1% of init_eps at the horizon
	shape_final = final_eps if final_eps > 0 else 1e-3 * init_eps

	def eps_fn(episodes, env_steps):
		p = jnp.asarray(env_steps, dtype=jnp.float32) / horizon
		if update_type == 1:
			eps = init_eps + (final_eps - init_eps) * p
		elif update_type == 3:
			eps = init_eps / (1 + (init_eps / shape_final - 1) * p)
		else:
			eps = init_eps * (shape_final / init_eps) ** p
		return jnp.maximum(eps, final_eps)

	return eps_fn


def make_q_values(q_network: nn.Module, obs_shape: Tuple[int, ...], cnn_shape: Optional[Tuple[int, ...]]) -> Callable:
	"""Q-values for observations with any leading batch dims: (..., *obs_shape) -> (..., n_actions). Applied per sample."""
	n_obs_dims = len(obs_shape)

	def single(params, obs):
		if cnn_shape is not None:
			# Same (reshape, not transpose) conversion of the (layers, rows, cols) grid as the original trainers
			return q_network.apply(params, obs.reshape((1, *cnn_shape)))[0]
		return q_network.apply(params, obs)

	def q_values(params, obs):
		obs = jnp.asarray(obs, dtype=jnp.float32)
		lead = obs.shape[:obs.ndim - n_obs_dims]
		flat = obs.reshape((-1, *obs_shape))
		q = jax.vmap(single, in_axes=(None, 0))(params, flat)
		return q.reshape((*lead, q.shape[-1]))

	return q_values


def greedy_random_ties(key: jax.Array, q: jax.Array) -> jax.Array:
	"""argmax with uniformly random tie-breaking (np.isclose(q, q.max(), rtol=1e-10, atol=1e-10) as in v2)."""
	q_max = q.max(axis=-1, keepdims=True)
	ties = jnp.abs(q - q_max) <= 1e-10 + 1e-10 * jnp.abs(q_max)
	noise = jax.random.uniform(key, q.shape)
	return jnp.argmax(jnp.where(ties, noise, -1.0), axis=-1).astype(jnp.int32)


def make_next_state_values(q_values: Callable, use_ddqn: bool) -> Callable:

	def next_state_values(params, target_params, next_obs):
		q_next_target = q_values(target_params, next_obs)
		if use_ddqn:
			best = jnp.argmax(q_values(params, next_obs), axis=-1)
			return jnp.take_along_axis(q_next_target, best[..., None], axis=-1)[..., 0]
		return q_next_target.max(axis=-1)

	return next_state_values


def make_loss(q_values: Callable, gamma: float, use_vdn: bool, use_ddqn: bool) -> Callable:
	next_state_values = make_next_state_values(q_values, use_ddqn)

	def loss_fn(params, target_params, obs, actions, next_obs, rewards, dones):
		# obs: (batch, n_agents, *obs_shape) with VDN, (batch, *obs_shape) for independent agents
		next_v = jax.lax.stop_gradient(next_state_values(params, target_params, next_obs))
		q = jnp.take_along_axis(q_values(params, obs), actions[..., None], axis=-1)[..., 0]
		if use_vdn:
			targets = (rewards + gamma * (1 - dones[:, None]) * next_v).sum(axis=-1)
			q = q.sum(axis=-1)
		else:
			targets = rewards + gamma * (1 - dones) * next_v
		return ((q - targets) ** 2).mean()

	return loss_fn


def make_update(loss_fn: Callable, batch_size: int, use_vdn: bool, n_agents: int) -> Callable:
	"""
	One gradient step on a uniformly sampled batch. Without VDN each sample is one agent's transition, the agent drawn uniformly
	from the first n_agents of each stored transition (as v2's per-agent buffer).
	"""

	def update(q_state: TrainState, target_params, buffer: BufferState, key: jax.Array):
		key_idx, key_agent = jax.random.split(key)
		idx = jax.random.randint(key_idx, (batch_size,), 0, jnp.maximum(buffer.size, 1))
		if use_vdn:
			obs, next_obs = buffer.observations[idx], buffer.next_observations[idx]
			actions, rewards = buffer.actions[idx], buffer.rewards[idx]
		else:
			agent = jax.random.randint(key_agent, (batch_size,), 0, n_agents)
			obs, next_obs = buffer.observations[idx, agent], buffer.next_observations[idx, agent]
			actions, rewards = buffer.actions[idx, agent], buffer.rewards[idx, agent]
		dones = buffer.dones[idx]
		loss, grads = jax.value_and_grad(loss_fn)(q_state.params, target_params, obs.astype(jnp.float32), actions, next_obs.astype(jnp.float32),
		                                          rewards, dones)
		return q_state.apply_gradients(grads=grads), loss

	return update


def make_learning_step(update: Callable, grad_steps: int, warmup: int, train_freq: int, target_freq: int, target_lr: float) -> Callable:
	"""Online updates every train_freq vectorised steps and soft target updates every target_freq, once warmup transitions are stored."""

	def learning_step(q_state: TrainState, target_params, buffer, vec_step: jax.Array, env_steps: jax.Array, key: jax.Array):
		learning = env_steps >= warmup

		def do_updates(state):
			def body(state_loss, k):
				state, loss_sum = state_loss
				state, loss = update(state, target_params, buffer, k)
				return (state, loss_sum + loss), None
			(state, loss_sum), _ = jax.lax.scan(body, (state, jnp.float32(0.0)), jax.random.split(key, grad_steps))
			return state, loss_sum / grad_steps

		do_train = learning & (vec_step % train_freq == 0)
		q_state, loss = jax.lax.cond(do_train, do_updates, lambda s: (s, jnp.float32(jnp.nan)), q_state)
		do_target = learning & (vec_step % target_freq == 0)
		target_params = jax.lax.cond(do_target, lambda t: optax.incremental_update(q_state.params, t, target_lr), lambda t: t, target_params)
		return q_state, target_params, loss

	return learning_step


###################
### ENVIRONMENT ###
###################
def random_objectives(env: LBForagingJax, key: jax.Array, shape: Tuple[int, ...] = ()) -> jax.Array:
	return jax.random.randint(key, shape, 0, env.n_foods, dtype=jnp.int32)


def reset_envs(env: LBForagingJax, key: jax.Array, n_envs: int, objective, n_spawn, random_objective: bool):
	"""Reset n_envs environments with the given objective, or a uniformly random one per environment."""
	key_obj, key_reset = jax.random.split(key)
	objectives = random_objectives(env, key_obj, (n_envs,)) if random_objective else jnp.full((n_envs,), objective, dtype=jnp.int32)
	return jax.vmap(env.reset, in_axes=(0, 0, None))(jax.random.split(key_reset, n_envs), objectives, n_spawn)


def make_autoreset_step(env: LBForagingJax, random_objective: bool) -> Callable:
	"""LBForagingJax.step_autoreset, drawing a new uniformly random objective at each reset when random_objective is set."""
	if not random_objective:
		return env.step_autoreset

	def step_autoreset(key: jax.Array, state, actions: jax.Array):
		key_step, key_reset, key_obj = jax.random.split(key, 3)
		next_obs, next_state, rewards, terminated, timeout = env.step(key_step, state, actions)
		reset_obs, reset_state = env.reset(key_reset, random_objectives(env, key_obj), state.n_spawn)
		done = terminated | timeout
		obs = jnp.where(done, reset_obs, next_obs)
		new_state = jax.tree_util.tree_map(lambda r, s: jnp.where(done, r, s), reset_state, next_state)
		return obs, new_state, next_obs, rewards, terminated, timeout

	return step_autoreset


######################
### OPTIMAL TRAIN ###
######################
def counted_episodes(done: jax.Array, episodes: jax.Array, target: jax.Array) -> jax.Array:
	"""Episodes ending at this step that count towards target: the first (target - episodes) of them, in environment order."""
	return done & (jnp.cumsum(done) <= target - episodes)


def make_guarded_scan(step_fn: Callable, chunk_steps: int) -> Callable:
	"""
	run(carry, key, target): lax.scan of step_fn(carry, key, target) -> (carry, metrics) over chunk_steps keys, where the steps after
	carry.episodes reached target leave the carry unchanged (no acting, storing or updates) and report no episodes, with NaN loss and eps.
	"""

	def guarded_step(carry, key: jax.Array, target: jax.Array):
		def skip(c):
			shapes = jax.eval_shape(step_fn, c, key, target)[1]
			return c, {k: jnp.full(v.shape, jnp.nan if k in ('loss', 'eps') else 0, v.dtype) for k, v in shapes.items()}

		return jax.lax.cond(carry.episodes < target, lambda c: step_fn(c, key, target), skip, carry)

	def run(carry, key: jax.Array, target: jax.Array):
		return jax.lax.scan(lambda c, k: guarded_step(c, k, target), carry, jax.random.split(key, chunk_steps))

	return run


def make_train_chunk(env: LBForagingJax, q_values: Callable, update: Callable, n_envs: int, chunk_steps: int, grad_steps: int, warmup: int, train_freq: int,
                     target_freq: int, target_lr: float, eps_fn: Callable, smart_add: bool, random_objective: bool = False) -> Callable:
	n_actions = env.n_actions
	n_agents = env.n_agents
	step_autoreset = make_autoreset_step(env, random_objective)
	learning_step = make_learning_step(update, grad_steps, warmup, train_freq, target_freq, target_lr)

	def train_step(carry: TrainCarry, key: jax.Array, target: jax.Array):
		k_explore, k_random, k_greedy, k_env, k_buffer, k_update = jax.random.split(key, 6)

		# Act: one exploration draw per environment (joint random action), greedy with random ties otherwise
		eps = eps_fn(carry.episodes, carry.env_steps)
		q = q_values(carry.q_state.params, carry.obs)
		greedy = greedy_random_ties(k_greedy, q)
		random_actions = jax.random.randint(k_random, (n_envs, n_agents), 0, n_actions, dtype=jnp.int32)
		explore = jax.random.uniform(k_explore, (n_envs,)) < eps
		actions = jnp.where(explore[:, None], random_actions, greedy)
		q_taken = jnp.take_along_axis(q, actions[..., None], axis=-1)[..., 0].mean(axis=-1)
		ep_q = carry.ep_q + jnp.where(explore, 0.0, q_taken)

		# Environment step with auto-reset, store the true next observation
		obs, env_states, next_obs, rewards, terminated, timeout = jax.vmap(step_autoreset)(jax.random.split(k_env, n_envs), carry.env_states, actions)
		buffer = buffer_add(carry.buffer, k_buffer, carry.obs, next_obs, actions, rewards, terminated, smart_add)

		# Online and target network updates
		q_state, target_params, loss = learning_step(carry.q_state, carry.target_params, buffer, carry.vec_step, carry.env_steps, k_update)

		# Episode statistics
		ep_return = carry.ep_return + rewards.mean(axis=-1)
		ep_len = carry.ep_len + 1
		done = terminated | timeout
		counted = counted_episodes(done, carry.episodes, target)
		metrics = {
				'episodes_done': counted.sum(),
				'successes': (counted & terminated).sum(),
				'return_per_step': jnp.where(counted, ep_return / ep_len, 0.0).sum(),
				'q_per_step': jnp.where(counted, ep_q / ep_len, 0.0).sum(),
				'length': jnp.where(counted, ep_len, 0).sum(),
				'loss': loss,
				'eps': eps,
		}
		new_carry = carry.replace(
				q_state=q_state, target_params=target_params, buffer=buffer, env_states=env_states, obs=obs,
				ep_return=jnp.where(done, 0.0, ep_return), ep_len=jnp.where(done, 0, ep_len), ep_q=jnp.where(done, 0.0, ep_q),
				vec_step=carry.vec_step + 1, env_steps=carry.env_steps + n_envs, episodes=carry.episodes + counted.sum())
		return new_carry, metrics

	scan_steps = make_guarded_scan(train_step, chunk_steps)

	@partial(jax.jit, donate_argnums=(0,))
	def train_chunk(carry: TrainCarry, key: jax.Array, target: jax.Array):
		"""Run chunk_steps vectorised steps, stopping once carry.episodes reaches target."""
		return scan_steps(carry, key, target)

	return train_chunk


##################
### EVALUATION ###
##################
def make_evaluate_policy(test_env: LBForagingJax, act_fn: Callable, n_tests: int, random_objective: bool = False) -> Callable:
	"""
	Run n_tests episodes in parallel until all have ended. act_fn(params, key, obs, objectives) -> actions (n_tests, n_agents), with
	params any pytree. Every test uses `objective`, or a uniformly random objective per test when random_objective is set.
	"""

	@jax.jit
	def evaluate(params, key: jax.Array, objective: jax.Array, n_spawn: jax.Array):
		key_reset, key_run = jax.random.split(key)
		obs, states = reset_envs(test_env, key_reset, n_tests, objective, n_spawn, random_objective)

		def body(carry, k):
			obs, states, alive, success, length, returns = carry
			k_act, k_env = jax.random.split(k)
			actions = act_fn(params, k_act, obs, states.objective)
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
		        jnp.zeros((n_tests, test_env.n_agents), jnp.float32))
		(_, final_states, _, success, length, returns), _ = jax.lax.scan(body, init, jax.random.split(key_run, test_env.max_steps + 1))
		return success, length, returns, final_states.objective

	return evaluate


def make_evaluate(test_env: LBForagingJax, q_values: Callable, n_tests: int, random_objective: bool = False) -> Callable:
	"""Greedy policy (random tie-breaking) of one model for all agents. Returns (success, length, returns)."""
	evaluate = make_evaluate_policy(test_env, lambda params, key, obs, objectives: greedy_random_ties(key, q_values(params, obs)), n_tests,
	                                random_objective)

	def run(params, key: jax.Array, objective: jax.Array, n_spawn: jax.Array):
		success, length, returns, _ = evaluate(params, key, objective, n_spawn)
		return success, length, returns

	return run


def log_tests(logger: logging.Logger, success, length, returns, objectives=None, food_locs=None) -> int:
	for i in range(len(success)):
		target = (' (target %dx%d)' % tuple(food_locs[int(objectives[i])])) if objectives is not None else ''
		logger.info('Test %d%s %s in %d steps, accumulated reward: %s' % (i + 1, target, 'finished in success' if success[i] else 'timed out', length[i],
		                                                                  ', '.join('%.2f' % r for r in returns[i])))
	return int(np.sum(success))


#########################
### MODEL PERSISTENCE ###
#########################
def save_model(agent_dqn: DQNetwork, filename: str, model_dir: Path, logger: logging.Logger, checkpoint_name: Optional[str] = None) -> None:
	"""Same files as SingleModelMADQN.save_model / save_checkpoint (the checkpoint may use another name, as the legible trainers do)."""
	agent_dqn.save_model(filename + MODEL_SUFFIX, model_dir, logger)
	checkpoint_dir = model_dir / ((checkpoint_name or filename) + MODEL_SUFFIX + '.checkpoints')
	agent_dqn.save_checkpoint(checkpoint_dir, int(agent_dqn.online_state.step))
	logger.info('Saved DQN training checkpoint to %s', checkpoint_dir)


def load_checkpoint(agent_dqn: DQNetwork, filename: str, model_dir: Path, logger: logging.Logger, obs_shape: Tuple, learning_rate: float) -> None:
	"""Same lookup as SingleModelMADQN.load_checkpoint."""
	name = filename.removesuffix('.model')
	names = [name] if name.endswith(MODEL_SUFFIX) else [name, name + MODEL_SUFFIX]
	for candidate in names:
		checkpoint_dir = model_dir / (candidate + '.checkpoints')
		if checkpoint_dir.is_dir():
			agent_dqn.load_checkpoint(checkpoint_dir, logger, obs_shape)
			return
	for candidate in names:
		legacy_file = model_dir / (candidate + '.model')
		if legacy_file.is_file():
			agent_dqn.load_checkpoint(legacy_file, logger, obs_shape, learning_rate=learning_rate)
			return
	raise FileNotFoundError('No DQN checkpoint or legacy model found for %s in %s' % (filename, model_dir))


def init_train_state(agent_dqn: DQNetwork, q_network: nn.Module, tx: optax.GradientTransformation, sample_obs: jax.Array, online_lr: float, rng_seed: int,
                     initial_model_path: str, logger: logging.Logger, cnn_shape: Optional[Tuple[int, ...]]) -> Tuple[TrainState, flax.core.FrozenDict]:
	"""
	Network setup (also loads curriculum models), then a TrainState with shared apply_fn/tx so that the jitted train chunk is not
	recompiled for each model.
	"""
	if not agent_dqn.dqn_initialized:
		obs = sample_obs if cnn_shape is None else sample_obs.reshape((1, *cnn_shape))
		logger.info('Initializing network')
		agent_dqn.init_network_states(rng_seed, np.asarray(obs), online_lr, initial_model_path)
	loaded_state = agent_dqn.online_state
	q_state = TrainState.create(apply_fn=q_network.apply, params=loaded_state.params, tx=tx)
	q_state = q_state.replace(step=loaded_state.step, opt_state=loaded_state.opt_state)
	target_params = jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(q_state.params), jax.tree_util.tree_leaves(agent_dqn.target_params))
	return q_state, target_params


def init_q_params(q_network: nn.Module, sample_obs: jax.Array, cnn_shape: Optional[Tuple[int, ...]]):
	"""Parameter template for loading inference models with the given observation."""
	obs = jnp.asarray(sample_obs, jnp.float32)
	return q_network.init(jax.random.PRNGKey(201), obs if cnn_shape is None else obs.reshape((1, *cnn_shape)))


######################
### TRAINING LOOP ###
######################
def run_train_chunks(train_chunk: Callable, carry, key: jax.Array, num_iterations: int, logger: logging.Logger, use_tracker: bool = False,
                     tracker_panel: str = '', debug_fn: Optional[Callable] = None, final_eps: Optional[float] = None):
	"""
	Call train_chunk(carry, key, target) until exactly num_iterations episodes have been completed, logging the chunk statistics. Metrics with the keys of
	make_train_chunk are expected; 'env_return_per_step' (legible trainers) is logged when present. Warns when training ends with the
	exploration rate still above final_eps (step-based schedule longer than the training).
	"""
	start_time = time.time()
	total_episodes = 0
	total_length = 0
	chunk_idx = 0
	while total_episodes < num_iterations:
		key, key_chunk = jax.random.split(key)
		carry, metrics = train_chunk(carry, key_chunk, jnp.int32(num_iterations))
		metrics = jax.device_get(metrics)
		chunk_idx += 1
		n_done = int(metrics['episodes_done'].sum())
		total_episodes = int(carry.episodes)
		total_length += int(metrics['length'].sum())
		losses = metrics['loss'][~np.isnan(metrics['loss'])]
		mean_loss = float(losses.mean()) if len(losses) > 0 else float('nan')
		eps_steps = metrics['eps'][~np.isnan(metrics['eps'])]
		eps = float(eps_steps[-1]) if len(eps_steps) > 0 else float('nan')
		has_env_return = 'env_return_per_step' in metrics
		if n_done > 0:
			mean_return = float(metrics['return_per_step'].sum()) / n_done
			mean_q = float(metrics['q_per_step'].sum()) / n_done
			mean_len = float(metrics['length'].sum()) / n_done
			success = float(metrics['successes'].sum()) / n_done
			mean_env_return = float(metrics['env_return_per_step'].sum()) / n_done if has_env_return else float('nan')
		else:
			mean_return = mean_q = mean_len = success = mean_env_return = float('nan')
		logger.info('Chunk %d: episodes %d/%d (+%d)\tenv steps: %d\tepsilon: %.5f\tmean return: %f%s\tmean length: %.1f\ttrain success: %.3f\t'
		            'td loss: %f\telapsed: %.1fs' % (chunk_idx, total_episodes, num_iterations, n_done, int(carry.env_steps), eps, mean_return,
		                                            ('\tmean env return: %f' % mean_env_return) if has_env_return else '', mean_len, success, mean_loss,
		                                            time.time() - start_time))
		if debug_fn is not None:
			logger.info(debug_fn(carry))
		if use_tracker and n_done > 0:
			data = {
					tracker_panel + "-charts/control/iteration":               total_episodes,
					tracker_panel + "-charts/control/episodes_in_chunk":       n_done,
					tracker_panel + "-charts/control/exploration":             eps,
					tracker_panel + "-charts/control/env_steps":               int(carry.env_steps),
					tracker_panel + "-charts/performance/mean_episode_q_vals": mean_q,
					tracker_panel + "-charts/performance/mean_episode_return": mean_return,
					tracker_panel + "-charts/performance/episodic_length":     mean_len,
					tracker_panel + "-charts/performance/avg_episode_length":  total_length / max(total_episodes, 1),
					tracker_panel + "-charts/performance/train_success_rate":  success,
					tracker_panel + "-charts/losses/td_loss":                  mean_loss,
			}
			if has_env_return:
				data[tracker_panel + "-charts/performance/mean_episode_env_return"] = mean_env_return
			wandb.log(data)
		sys.stdout.flush()

	logger.info('Training finished: %d episodes, %d environment steps in %.1fs' % (total_episodes, int(carry.env_steps), time.time() - start_time))
	if final_eps is not None and eps > final_eps + 1e-6:
		logger.warning('Training ended with epsilon %.4f above the final value %.4f: the exploration schedule (--eps-steps) is longer than the '
		               '%d environment steps the %d episodes took' % (eps, final_eps, int(carry.env_steps), total_episodes))
	return carry


def train_lb_model(env: LBForagingJax, agent_dqn: DQNetwork, q_network: nn.Module, train_chunk: Callable, objective: int, n_foods_spawn: int, num_iterations: int,
                   buffer_size: int, obs_dtype, online_lr: float, tx: optax.GradientTransformation, n_envs: int, rng_seed: int, logger: logging.Logger,
                   cnn_shape: Optional[Tuple[int, ...]], initial_model_path: str = '', use_tracker: bool = False, tracker_panel: str = '',
                   debug: bool = False, random_objective: bool = False, final_eps: Optional[float] = None) -> int:
	"""
	Train agent_dqn (all agents share it) for num_iterations episodes; objective is ignored with random_objective.
	Returns the number of episodes completed (num_iterations).
	"""

	key = jax.random.PRNGKey(rng_seed)
	key, key_reset = jax.random.split(key)
	obs, env_states = reset_envs(env, key_reset, n_envs, objective, n_foods_spawn, random_objective)
	q_state, target_params = init_train_state(agent_dqn, q_network, tx, obs[0, 0], online_lr, rng_seed, initial_model_path, logger, cnn_shape)

	carry = TrainCarry(
			q_state=q_state, target_params=target_params, buffer=init_buffer(buffer_size, env.n_agents, env.obs_shape, obs_dtype),
			env_states=env_states, obs=obs, ep_return=jnp.zeros(n_envs, jnp.float32), ep_len=jnp.zeros(n_envs, jnp.int32),
			ep_q=jnp.zeros(n_envs, jnp.float32), vec_step=jnp.int32(0), env_steps=jnp.int32(0), episodes=jnp.int32(0))
	# train_chunk donates the carry: give every leaf its own buffer (the target starts as the same arrays as the online params)
	carry = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), carry)

	debug_fn = (lambda c: 'Environment 0 state:\n' + env.render_text(jax.tree_util.tree_map(lambda x: x[0], c.env_states))) if debug else None
	carry = run_train_chunks(train_chunk, carry, key, num_iterations, logger, use_tracker, tracker_panel, debug_fn, final_eps)

	agent_dqn.online_state = carry.q_state
	agent_dqn.target_params = flax.core.freeze(carry.target_params)
	return int(carry.episodes)


#####################
### MAIN HELPERS ###
#####################
def add_jax_args(parser: argparse.ArgumentParser) -> None:
	parser.add_argument('--n-envs', dest='n_envs', type=int, default=16, help='Number of environments stepped in parallel with vmap')
	parser.add_argument('--chunk-steps', dest='chunk_steps', type=int, default=1000,
						help='Number of vectorised steps run by lax.scan in each jitted call (logging happens between chunks)')
	parser.add_argument('--grad-steps', dest='grad_steps', type=int, default=1, help='Number of gradient updates at each training step')
	parser.add_argument('--eps-steps', dest='eps_steps', type=int, default=None,
						help='Follow the number of environment steps in the exploration schedule: every --eps-type (but epoch) reaches --final-eps '
						     'after eps-decay * eps-steps steps, eps-decay being the fraction of eps-steps over which it decays. Default: the schedule '
						     'follows completed episodes as v2')
	parser.add_argument('--obs-layout', dest='obs_layout', type=str, default='legacy', choices=['legacy', 'fixed'],
						help='legacy: observations identical to FoodCOOPLBForaging (models usable by the other scripts); fixed: corrected encoding, '
						     'models and performances stored with a "_fixed-obs" suffix')


def check_positive(**values) -> Optional[str]:
	bad = [name for name, value in values.items() if value < 1]
	return ('%s must be positive' % ', '.join(bad)) if bad else None


def parse_field(field_lengths: List[int]) -> Tuple[Tuple[int, int], int]:
	"""(field_size, sight) from --field-size."""
	if len(field_lengths) == 1:
		return (field_lengths[0], field_lengths[0]), field_lengths[0]
	if len(field_lengths) == 2:
		return (field_lengths[0], field_lengths[1]), max(field_lengths[0], field_lengths[1])
	raise ValueError('[ARGS ERROR] Field size must either be composed of only 1 or 2 arguments; %d were given. Exiting program' % len(field_lengths))


def load_food_locs(data_dir: Path, field_size: Tuple[int, int]) -> List[Tuple[int, int]]:
	with open(data_dir / 'configs' / 'layouts' / 'lb_foraging' / 'field_configs.yaml') as file:
		config_params = yaml.safe_load(file)
	dict_idx = '%dx%d' % field_size
	if dict_idx in config_params['food_locs'].keys():
		return [tuple(x) for x in config_params['food_locs'][dict_idx]]
	return [tuple(x) for x in product(range(field_size[0]), range(field_size[1]))]


def load_architecture(data_dir: Path, architecture: str) -> Optional[Tuple[int, List[int], List]]:
	"""(n_layers, layer_sizes, cnn_properties) of an architecture of q_network_architectures.yaml, None if it does not exist."""
	with open(data_dir / 'configs' / 'q_network_architectures.yaml') as architecture_file:
		arch_data = yaml.safe_load(architecture_file)
	if architecture not in arch_data.keys():
		return None
	arch = arch_data[architecture]
	cnn_properties = [arch['n_cnn_layers'], arch['cnn_size'], [tuple(elem) for elem in arch['cnn_kernel']], [tuple(elem) for elem in arch['pool_window']]]
	return arch['n_layers'], arch['layer_sizes'], cnn_properties


def setup_logging(log_file: Path) -> logging.Logger:
	if len(logging.root.handlers) > 0:
		for handler in list(logging.root.handlers):
			logging.root.removeHandler(handler)
	logging.basicConfig(filename=log_file, filemode='w', format='%(name)s %(asctime)s %(levelname)s:\t%(message)s', level=logging.INFO)
	logger = logging.getLogger('INFO')
	err_logger = logging.getLogger('ERROR')
	handler = logging.StreamHandler(sys.stderr)
	handler.setFormatter(logging.Formatter('%(name)s - %(levelname)s - %(message)s'))
	err_logger.addHandler(handler)
	return logger


def obs_storage_dtype(field_size: Tuple[int, int], food_level: int, player_level: int):
	return jnp.int8 if max(field_size) + 1 < 127 and food_level < 127 and player_level < 127 else jnp.int16


def make_envs(n_agents: int, player_level: int, field_size: Tuple[int, int], food_locs, sight: int, max_steps: int, force_coop: bool, food_level: int,
              use_cnn: bool, obs_layout: str) -> Tuple[LBForagingJax, LBForagingJax]:
	"""Train and test environments (the test env uses the same cooperation mode as the train env)."""
	return tuple(LBForagingJax(n_agents, player_level, field_size, food_locs, sight, max_steps, force_coop, food_level, agent_center=True,
	                           grid_observation=use_cnn, obs_layout=obs_layout) for _ in range(2))


def curriculum_model_path(models_parent: Path, model_file: str, n_foods_spawn: int, n_foods: int, food_level: int, logger: logging.Logger,
                          use_general_model: bool = False, general_path: str = '', improve_trained_model: bool = False, use_lower_model: bool = False,
                          use_higher_model: bool = False) -> str:
	"""
	Initial weights for a model: --curriculum-path, the best model of the same configuration (--improve-trained-model), or of the
	configuration with one less (--use-lower-model) or one more (--use-higher-model) food spawned. models_parent is the directory
	holding the '<n>-foods_<lvl>-food-level' directories.
	"""
	if use_general_model:
		return general_path
	if improve_trained_model:
		n_spawn, found, missing = n_foods_spawn, 'Improving model trained with %d foods spawned', 'Previously trained model not found, training from scratch'
	elif use_lower_model and n_foods_spawn > 1:
		n_spawn, found, missing = n_foods_spawn - 1, 'Using model trained with %d foods spawned as a baseline', 'Model with one less food item not found, training from scratch'
	elif use_higher_model and n_foods_spawn < n_foods:
		n_spawn, found, missing = n_foods_spawn + 1, 'Using model trained with %d foods spawned as a baseline', 'Model with one more food item not found, training from scratch'
	else:
		logger.info('Training model from scratch')
		return ''
	path = models_parent / ('%d-foods_%d-food-level' % (n_spawn, food_level)) / 'best' / model_file
	if path.exists():
		logger.info(found % n_spawn)
		return str(path)
	logger.info(missing)
	return ''


def configure_jax(fraction: str, use_gpu: bool) -> None:
	import os
	os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = fraction
	if not use_gpu:
		jax.config.update('jax_platform_name', 'cpu')
