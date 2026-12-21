#! /usr/bin/env python
"""
Building blocks of the vectorised pure-JAX Overcooked legible DQN trainer (train_overcooked_legible_dqn_jax.py), on top of
trainers.overcooked_jax_common (environments, networks, shaped-reward schedule, tests, paths) and of the legible buffer and loss of the
LB-Foraging trainers (trainers.lb_jax_legible_common).

The goals are the recipes of the layout. The first n_leg_agents (the legible agents) follow the model being trained and the other agents the
frozen optimal model of the true recipe. The optimal models give Q_g, the Q-values with recipe g shown to every agent: either one model per
recipe, each queried with its own recipe in the observations, or one all-recipes model queried with every recipe. For a legible agent
that takes action a when the recipe is g*, with r = team reward + w * its shaped reward (w: weight of the shaped-reward schedule):

	p = softmax_g(beta * (Q_g(a) - max_b Q_g(b)) / temp)[g*]
	simple: p, reward: p * r, q_vals: p * Q_g*(a), info: p + r

divided by (1 - gamma) at the correct delivery, as in the LB-Foraging and Pursuit trainers. The other agents keep r. Every one of these
rewards is linear in w, so the buffer keeps the two parts apart and, as in the optimal trainer, the current w is applied to the sampled
transitions.

With VDN, the joint Q-value adds the optimal model's Q-values for the non-legible agents; without it, only the legible agents' transitions
train the model (trainers.lb_jax_legible_common.make_legible_update).
"""

import logging
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax

from dl_algos.dqn import DQNetwork, load_model_parameters
from dl_envs.overcooked_v2_jax import OvercookedV2Jax
from flax import struct
from trainers.lb_jax_common import buffer_indices, greedy_random_ties, make_learning_step, counted_episodes, make_guarded_scan, MODEL_SUFFIX
from trainers.lb_jax_legible_common import LegibleBuffer, init_legible_buffer, legible_buffer_add, make_legible_update
from trainers.overcooked_jax_common import ALL_RECIPES, ShapedCarry, goal_name, train_optimal_model
from functools import partial
from pathlib import Path
from typing import Callable, Optional, Tuple


LEGIBLE_REWARDS = ('simple', 'reward', 'q_vals', 'info')


#######################
### OPTIMAL MODELS ###
#######################
@struct.dataclass
class OptimalParams:
	goals: object		# parameters to query each recipe with: stacked on a leading axis (one model per recipe) or the all-recipes ones
	true: object		# parameters for the recipe of the episode: those of the trained recipe or the all-recipes ones
	per_recipe: bool = struct.field(pytree_node=False)


def load_optimal_params(optim_dir: Path, goal: int, n_goals: int, template) -> OptimalParams:
	"""
	Frozen optimal models from optim_dir to train a legible model of `goal`: the all-recipes model for ALL_RECIPES, otherwise the models of
	every recipe of the layout (the candidate goals).
	"""
	names = [goal_name(goal)] if goal == ALL_RECIPES else [goal_name(g) for g in range(n_goals)]
	paths = [optim_dir / (name + MODEL_SUFFIX + '.model') for name in names]
	missing = [path.name for path in paths if not path.is_file()]
	if missing:
		raise FileNotFoundError('Optimal models %s not found in %s, train them with train_overcooked_single_dqn_jax.py first' % (', '.join(missing), optim_dir))
	params = [load_model_parameters(path, template) for path in paths]
	if goal == ALL_RECIPES:
		return OptimalParams(goals=params[0], true=params[0], per_recipe=False)
	return OptimalParams(goals=jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *params), true=params[goal], per_recipe=True)


def make_goal_q(env: OvercookedV2Jax, q_values: Callable) -> Callable:
	"""goal_q(opt_params, states) -> (n_envs, n_goals, n_agents, n_actions): optimal Q-values with each recipe shown to every agent."""

	def goal_q(opt_params: OptimalParams, states):
		obs = jax.vmap(env.all_goals_obs)(states)											# (n_envs, n_goals, n_agents, *obs_shape)
		if opt_params.per_recipe:
			return jax.vmap(q_values, in_axes=(0, 1), out_axes=1)(opt_params.goals, obs)
		return q_values(opt_params.goals, obs)

	return goal_q


########################
### LEGIBLE REWARDS ###
########################
def legible_reward_parts(goal_q: jax.Array, actions: jax.Array, goal: jax.Array, team_rewards: jax.Array, shaped: jax.Array, terminated: jax.Array,
                         n_leg_agents: int, beta: float, temp: float, gamma: float, reward_type: str) -> Tuple[jax.Array, jax.Array]:
	"""
	(base, shaped part), each (n_agents,), of the rewards stored for all agents of one environment: the reward is base + w * shaped part (see the
	module docstring). goal_q: (n_goals, n_agents, n_actions); shaped: unweighted shaped rewards.
	"""
	n_leg = n_leg_agents
	leg_q = goal_q[:, :n_leg]
	q_action = jnp.take_along_axis(leg_q, actions[None, :n_leg, None], axis=-1)[..., 0]		# (n_goals, n_leg)
	goal_prob = jax.nn.softmax(beta * (q_action - leg_q.max(axis=-1)) / temp, axis=0)[goal]		# (n_leg,)
	leg_team, leg_shaped = team_rewards[:n_leg], shaped[:n_leg]
	if reward_type == 'reward':
		leg_base, leg_shaped = goal_prob * leg_team, goal_prob * leg_shaped
	elif reward_type == 'info':
		leg_base = goal_prob + leg_team
	else:
		leg_base, leg_shaped = goal_prob * (q_action[goal] if reward_type == 'q_vals' else 1.0), jnp.zeros_like(leg_shaped)
	scale = jnp.where(terminated, 1 / (1 - gamma), 1.0)
	return jnp.concatenate([scale * leg_base, team_rewards[n_leg:]]), jnp.concatenate([scale * leg_shaped, shaped[n_leg:]])


######################
### REPLAY BUFFER ###
######################
@struct.dataclass
class LegibleShapedBuffer:
	legible: LegibleBuffer	# base.rewards holds the base part of the rewards
	shaped: jax.Array		# (capacity, n_agents) part multiplied by the shaped-reward weight


def init_legible_shaped_buffer(capacity: int, n_agents: int, obs_shape: Tuple[int, ...], obs_dtype) -> LegibleShapedBuffer:
	return LegibleShapedBuffer(legible=init_legible_buffer(capacity, n_agents, obs_shape, obs_dtype), shaped=jnp.zeros((capacity, n_agents), jnp.float32))


def legible_shaped_buffer_add(buffer: LegibleShapedBuffer, key: jax.Array, obs, next_obs, actions, base_rewards, shaped, dones, opt_q, opt_next_v,
                              smart_add: bool) -> LegibleShapedBuffer:
	idx = buffer_indices(buffer.legible.base, key, dones.shape[0], smart_add)		# the indices legible_buffer_add draws from the same key
	return LegibleShapedBuffer(legible=legible_buffer_add(buffer.legible, key, obs, next_obs, actions, base_rewards, dones, opt_q, opt_next_v, smart_add),
	                           shaped=buffer.shaped.at[idx].set(shaped))


def weighted_legible_buffer(buffer: LegibleShapedBuffer, weight: jax.Array) -> LegibleBuffer:
	"""The legible buffer with rewards = base + weight * shaped part, for the loss."""
	base = buffer.legible.base
	return buffer.legible.replace(base=base.replace(rewards=base.rewards + weight * buffer.shaped))


######################
### LEGIBLE TRAIN ###
######################
def make_team_q_values(q_values: Callable, n_agents: int, n_leg_agents: int) -> Callable:
	"""
	team_q(params, obs) -> (..., n_agents, n_actions), params = (online, optimal model of the true recipe): the online model for the legible agents
	and the optimal one for the others. Usable as the q_values of trainers.overcooked_jax_common.make_test_act.
	"""
	leg_mask = (jnp.arange(n_agents) < n_leg_agents)[:, None]

	def team_q(params, obs):
		online_params, true_params = params
		return jnp.where(leg_mask, q_values(online_params, obs), q_values(true_params, obs))

	return team_q


def make_legible_train_chunk(env: OvercookedV2Jax, q_values: Callable, use_vdn: bool, use_ddqn: bool, batch_size: int, n_envs: int, chunk_steps: int,
                             grad_steps: int, warmup: int, train_freq: int, target_freq: int, target_lr: float, eps_fn: Callable, smart_add: bool,
                             shaped_weight_fn: Callable, n_leg_agents: int, beta: float, temp: float, gamma: float, reward_type: str) -> Callable:
	"""
	Jitted train_chunk(carry, key, target, opt_params), stopping once carry.episodes reaches target. Every agent of env must be informed, so that
	the observations are also those of the optimal models. The logged 'mean return' is the legible agents' mean weighted legible reward and
	'mean env return' the team (delivery) reward, per step.
	"""
	n_actions, n_agents = env.n_actions, env.n_agents
	leg_mask = jnp.arange(n_agents) < n_leg_agents
	update = make_legible_update(q_values, gamma, use_vdn, use_ddqn, batch_size, n_agents, n_leg_agents)
	learning_step = make_learning_step(update, grad_steps, warmup, train_freq, target_freq, target_lr)
	goal_q_fn = make_goal_q(env, q_values)
	rewards_fn = jax.vmap(partial(legible_reward_parts, n_leg_agents=n_leg_agents, beta=beta, temp=temp, gamma=gamma, reward_type=reward_type))

	def train_step(carry: ShapedCarry, key: jax.Array, target: jax.Array, opt_params: OptimalParams):
		k_explore, k_random, k_greedy, k_env, k_buffer, k_update = jax.random.split(key, 6)
		states = carry.env_states

		# Act: one exploration draw per environment (joint random action, as the optimal trainer), otherwise the legible agents follow the online
		# model and the others the optimal model of the recipe, greedy with random ties
		eps = eps_fn(carry.episodes, carry.env_steps)
		goal_q = goal_q_fn(opt_params, states)
		opt_true_q = jnp.take_along_axis(goal_q, states.goal[:, None, None, None], axis=1)[:, 0]	# (n_envs, n_agents, n_actions)
		q = jnp.where(leg_mask[None, :, None], q_values(carry.q_state.params, carry.obs), opt_true_q)
		greedy = greedy_random_ties(k_greedy, q)
		random_actions = jax.random.randint(k_random, (n_envs, n_agents), 0, n_actions, dtype=jnp.int32)
		explore = jax.random.uniform(k_explore, (n_envs,)) < eps
		actions = jnp.where(explore[:, None], random_actions, greedy)
		q_taken = jnp.take_along_axis(q, actions[..., None], axis=-1)[..., 0]
		ep_q = carry.ep_q + jnp.where(explore, 0.0, q_taken[:, :n_leg_agents].mean(axis=-1))

		# Environment step with auto-reset, legible rewards and the optimal values used by the VDN loss for the non-legible agents
		obs, env_states, next_obs, team_rewards, shaped, terminated, timeout = jax.vmap(env.step_autoreset_split)(jax.random.split(k_env, n_envs), states, actions)
		base_rewards, shaped_rewards = rewards_fn(goal_q, actions, states.goal, team_rewards, shaped, terminated)
		opt_q = jnp.take_along_axis(opt_true_q, actions[..., None], axis=-1)[..., 0]
		opt_next_v = q_values(opt_params.true, next_obs).max(axis=-1)
		buffer = legible_shaped_buffer_add(carry.buffer, k_buffer, carry.obs, next_obs, actions, base_rewards, shaped_rewards, terminated, opt_q,
		                                   opt_next_v, smart_add)

		# Online and target network updates, with the current shaped weight on every stored transition
		weight = shaped_weight_fn(carry.env_steps)
		q_state, target_params, loss = learning_step(carry.q_state, carry.target_params, weighted_legible_buffer(buffer, weight), carry.vec_step,
		                                             carry.env_steps, k_update)

		# Episode statistics
		ep_return = carry.ep_return + (base_rewards + weight * shaped_rewards)[:, :n_leg_agents].mean(axis=-1)
		ep_env_return = carry.ep_env_return + team_rewards.mean(axis=-1)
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
	def train_chunk(carry: ShapedCarry, key: jax.Array, target: jax.Array, opt_params: OptimalParams):
		return make_guarded_scan(lambda c, k, t: train_step(c, k, t, opt_params), chunk_steps)(carry, key, target)

	return train_chunk


def train_legible_model(env: OvercookedV2Jax, agent_dqn: DQNetwork, q_network: nn.Module, train_chunk: Callable, opt_params: OptimalParams, goal: int,
                        num_iterations: int, buffer_size: int, online_lr: float, tx: optax.GradientTransformation, n_envs: int, rng_seed: int,
                        logger: logging.Logger, use_cnn: bool, initial_model_path: str = '', use_tracker: bool = False, tracker_panel: str = '',
                        debug: bool = False, final_eps: Optional[float] = None) -> int:
	"""
	Train agent_dqn (the legible agents' model) for num_iterations episodes with recipe `goal` (ALL_RECIPES: random recipe at each reset), with
	make_legible_train_chunk; returns the episodes done. Same loop as the optimal models, with the legible buffer.
	"""
	return train_optimal_model(env, agent_dqn, q_network, partial(train_chunk, opt_params=opt_params), goal, num_iterations, buffer_size, online_lr, tx,
	                           n_envs, rng_seed, logger, use_cnn, initial_model_path, use_tracker, tracker_panel, debug, final_eps,
	                           make_buffer=init_legible_shaped_buffer)
