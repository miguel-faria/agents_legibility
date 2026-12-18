#! /usr/bin/env python
"""
Building blocks of the end-to-end MAPPO baseline for LB-Foraging (train_lb_mappo_jax.py), on the pure-JAX environment.

The baseline asks whether agents trained together on the task reward, with no legibility objective and no hand-coded goal
inference, learn to signal and read the target. Agent 0 is the leader and agents 1..n-1 the followers:
	- leader actor: one goal-conditioned policy for every target, fed the environment's observation, which marks the current target
	  (the target layer of the grid observation, or the target position of the vector one); feed-forward by default;
	- follower actor: one policy for every target, recurrent (GRU) by default, fed a goal-free observation (the same observation
	  with the target layer zeroed / target position masked and the foods in index order, so nothing in it depends on the target);
	  followers share their parameters;
	- centralised critic (training only): the goal-aware observations of all agents, plus the one-hot target, the elapsed fraction
	  of the episode and the fraction of objectives completed.
No parameters are shared between leader, followers and critic. `goal_access` gives the variants of the plan: 'leader' (the baseline),
'both' (the follower also sees the target: MAPPO's full-information ceiling) and 'none' (no actor sees it: lower bound).

Episodes follow the legible-collaboration evaluation (tests/test_lb_legible_collaboration.py): n_spawn foods are spawned, the target
is drawn uniformly among them and, each time it is picked, a new one is drawn among the foods left, until n_objectives targets have
been picked (success) or the episode times out (max_steps over the whole episode). Rewards are the environment's own (summed over
the agents: shared team reward), with no shaping.

Training is recurrent PPO: n_envs environments stepped with vmap for rollout_steps steps, GAE (timeouts are terminal: the critic sees
the elapsed time), returns normalised with running statistics, then epochs of minibatches made of whole environment sequences (BPTT
over the rollout, the GRU starting from the hidden state stored at the rollout start).

Legible leader (LegibilityReward, train_lb_mappo_jax.py --legible): the leader is trained on a legibility reward instead of the task
reward, the followers still learn from the task reward without seeing the target. The reward is the one of the legible DQN trainers
(lb_jax_legible_common.py) with the log-probabilities of a frozen goal-conditioned reference leader pi in place of the Q-values and the
foods still on the field as the candidate targets G:
	p(target | a) = softmax_{g in G}(beta * log pi(a | o_g) / temp)[target], o_g the leader's observation if g were the target;
	simple: p, reward: p * max(r, 1e-3), info: p + r, with r the team reward, divided by (1 - gamma) when the target is picked.
As the two roles then maximise different returns, the leader has its own centralised critic ('leader_critic', same inputs and
architecture), advantages and value normalisation.
"""

import logging
import yaml
import numpy as np
import jax
import jax.numpy as jnp
import flax
import flax.linen as nn
import optax

from dl_algos.policy_networks import RecurrentActorNetwork, CentralCriticNetwork
from dl_envs.lb_foraging_jax import LBForagingJax
from dl_envs.lb_foraging_jax.lb_foraging_jax import LBForagingState
from trainers.lb_jax_legible_common import make_goal_observations
from flax import struct
from flax.training.train_state import TrainState
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple


GOAL_ACCESS = ('leader', 'both', 'none')
ROLES = ('leader', 'follower', 'critic')
LEADER_CRITIC = 'leader_critic'		# critic of the legibility return, only in the parameters of legible runs
LEGIBLE_REWARDS = ('simple', 'reward', 'info')
MODEL_NAME = 'mappo'


###################
### ENVIRONMENT ###
###################
@struct.dataclass
class SeqState:
	env: LBForagingState
	objectives_done: jax.Array		# () int32, targets picked in this episode


@struct.dataclass
class MAPPOObs:
	actors: jax.Array		# (n_agents, *obs_shape) actor inputs, leader first
	state: jax.Array		# (*state_shape) critic input
	extras: jax.Array		# (n_extras,) critic input: one-hot target, elapsed fraction, fraction of objectives done


class SequentialObjectivesEnv(object):
	"""
	LBForagingJax with consecutive targets in one episode (see module docstring) and the actor/critic observations of MAPPO.

	:param env:				the pure-JAX environment
	:param n_objectives:	targets to pick for a successful episode (must not exceed the number of foods spawned)
	:param goal_access:		'leader', 'both' or 'none': which actors see the target
	"""

	def __init__(self, env: LBForagingJax, n_objectives: int, goal_access: str = 'leader'):
		if goal_access not in GOAL_ACCESS:
			raise ValueError('goal_access must be one of %s, got %s' % (', '.join(GOAL_ACCESS), goal_access))
		if env.n_agents < 2:
			raise ValueError('MAPPO needs a leader and at least one follower')
		if n_objectives < 1:
			raise ValueError('n_objectives must be positive')
		self._env = env
		self._n_objectives = int(n_objectives)
		self._goal_access = goal_access
		self._absent = -(env.sight + 1)

	@property
	def env(self) -> LBForagingJax:
		return self._env

	@property
	def n_agents(self) -> int:
		return self._env.n_agents

	@property
	def n_actions(self) -> int:
		return self._env.n_actions

	@property
	def n_objectives(self) -> int:
		return self._n_objectives

	@property
	def goal_access(self) -> str:
		return self._goal_access

	@property
	def max_steps(self) -> int:
		return self._env.max_steps

	@property
	def obs_shape(self) -> Tuple[int, ...]:
		return self._env.obs_shape

	@property
	def state_shape(self) -> Tuple[int, ...]:
		obs_shape = self._env.obs_shape
		if self._env.grid_observation:
			return (obs_shape[0] * self.n_agents, *obs_shape[1:])
		return (obs_shape[0] * self.n_agents,)

	@property
	def n_extras(self) -> int:
		return self._env.n_foods + 2

	def informed_obs(self, env_state: LBForagingState, on_reset: bool = False) -> jax.Array:
		"""The environment's observations (n_agents, *obs_shape), which mark the current target."""
		return self._env.get_obs(env_state, on_reset)

	def blind_obs(self, env_state: LBForagingState, on_reset: bool = False) -> jax.Array:
		"""
		Goal-free observations: those of the same state with target 0 (which keeps the foods in index order in every layout), with the
		target layer zeroed (grid) or the target position set to the 'not visible' value (vector).
		"""
		obs = self._env.get_obs(env_state.replace(objective=jnp.int32(0)), on_reset)
		if self._env.grid_observation:
			return obs.at[:, 3].set(0.0)
		return obs.at[:, -2:].set(float(self._absent))

	def observe(self, state: SeqState, on_reset: bool = False) -> MAPPOObs:
		informed = self.informed_obs(state.env, on_reset)
		blind = informed if self._goal_access == 'both' else self.blind_obs(state.env, on_reset)
		leader = blind[:1] if self._goal_access == 'none' else informed[:1]
		followers = informed[1:] if self._goal_access == 'both' else blind[1:]
		extras = jnp.concatenate([jax.nn.one_hot(state.env.objective, self._env.n_foods),
		                          jnp.stack([state.env.timestep / self._env.max_steps, state.objectives_done / self._n_objectives]).astype(jnp.float32)])
		return MAPPOObs(actors=jnp.concatenate([leader, followers]), state=informed.reshape(self.state_shape), extras=extras)

	@staticmethod
	def random_active(key: jax.Array, active: jax.Array) -> jax.Array:
		"""Uniformly random index among the active foods."""
		return jnp.argmax(jnp.where(active, jax.random.gumbel(key, active.shape), -jnp.inf)).astype(jnp.int32)

	def reset(self, key: jax.Array, n_spawn) -> Tuple[MAPPOObs, SeqState]:
		"""Spawn n_spawn foods with a uniformly random target among the food locations (it is always spawned)."""
		key_obj, key_reset = jax.random.split(key)
		objective = jax.random.randint(key_obj, (), 0, self._env.n_foods, dtype=jnp.int32)
		_, env_state = self._env.reset(key_reset, objective, n_spawn)
		state = SeqState(env=env_state, objectives_done=jnp.int32(0))
		return self.observe(state, on_reset=True), state

	def step(self, key: jax.Array, state: SeqState, actions: jax.Array):
		"""
		:return: observations, new state, team reward (sum of the agents' rewards), done (episode over), success (all objectives
		         picked), target picked at this step
		"""
		key_step, key_obj = jax.random.split(key)
		_, env_state, rewards, obj_picked, timeout = self._env.step(key_step, state.env, actions)
		objectives_done = state.objectives_done + obj_picked.astype(jnp.int32)
		success = (objectives_done >= self._n_objectives) | ~jnp.any(env_state.food_active)
		new_target = obj_picked & ~success
		env_state = env_state.replace(objective=jnp.where(new_target, self.random_active(key_obj, env_state.food_active), env_state.objective))
		new_state = SeqState(env=env_state, objectives_done=objectives_done)
		return self.observe(new_state), new_state, rewards.sum(), success | timeout, success, obj_picked

	def step_autoreset(self, key: jax.Array, state: SeqState, actions: jax.Array):
		"""step, then a reset (same number of foods spawned) when the episode is over. Same outputs as step."""
		key_step, key_reset = jax.random.split(key)
		obs, new_state, reward, done, success, picked = self.step(key_step, state, actions)
		reset_obs, reset_state = self.reset(key_reset, state.env.n_spawn)
		select = lambda r, s: jnp.where(done, r, s)
		return (jax.tree_util.tree_map(select, reset_obs, obs), jax.tree_util.tree_map(select, reset_state, new_state), reward, done, success,
		        picked)


################
### NETWORKS ###
################
class MAPPONetworks(object):
	"""
	The leader actor, the follower actor (shared by all followers) and the centralised critic. With legible=True the parameters also
	have a second critic of the same architecture, LEADER_CRITIC, for the leader's legibility return.
	"""

	def __init__(self, n_actions: int, num_layers: int, layer_sizes, critic_num_layers: int, critic_layer_sizes, leader_gru: int, follower_gru: int,
	             cnn_properties: Optional[Tuple] = None, activation: Callable = nn.relu, legible: bool = False):
		self.legible = legible
		cnn = None if cnn_properties is None else (cnn_properties[0], tuple(cnn_properties[1]), tuple(tuple(k) for k in cnn_properties[2]),
		                                           tuple(tuple(p) for p in cnn_properties[3]))
		self.leader = RecurrentActorNetwork(n_actions, num_layers, tuple(layer_sizes), activation, leader_gru, cnn)
		self.follower = RecurrentActorNetwork(n_actions, num_layers, tuple(layer_sizes), activation, follower_gru, cnn)
		self.critic = CentralCriticNetwork(critic_num_layers, tuple(critic_layer_sizes), activation, cnn)

	def init_hidden(self, n_envs: int, n_agents: int) -> Tuple[jax.Array, jax.Array]:
		return (jnp.zeros((n_envs, self.leader.hidden_size), jnp.float32),
		        jnp.zeros((n_envs * (n_agents - 1), self.follower.hidden_size), jnp.float32))

	def init_params(self, key: jax.Array, obs: MAPPOObs) -> Dict:
		"""Parameters for the observations of one (non-batched) environment."""
		k_leader, k_follower, k_critic = jax.random.split(key, 3)
		resets = jnp.zeros((1, 1), jnp.bool_)
		h_leader, h_follower = self.init_hidden(1, 2)
		actors = jnp.asarray(obs.actors, jnp.float32)
		params = {
				'leader': self.leader.init(k_leader, h_leader, actors[0][None, None], resets),
				'follower': self.follower.init(k_follower, h_follower, actors[1][None, None], resets),
				'critic': self.critic.init(k_critic, jnp.asarray(obs.state, jnp.float32)[None], jnp.asarray(obs.extras, jnp.float32)[None]),
		}
		if self.legible:
			params[LEADER_CRITIC] = self.critic.init(jax.random.fold_in(key, 3), jnp.asarray(obs.state, jnp.float32)[None],
			                                         jnp.asarray(obs.extras, jnp.float32)[None])
		return params

	def policy_logits(self, params: Dict, h_leader: jax.Array, h_follower: jax.Array, actor_obs: jax.Array, resets: jax.Array):
		"""
		actor_obs (time, n_envs, n_agents, *obs_shape), resets (time, n_envs) -> final hidden states and logits (time, n_envs, n_agents,
		n_actions). Follower f of environment e is row e * (n_agents - 1) + f of h_follower.
		"""
		n_time, n_envs, n_agents = actor_obs.shape[:3]
		actor_obs = jnp.asarray(actor_obs, jnp.float32)
		h_leader, logits_leader = self.leader.apply(params['leader'], h_leader, actor_obs[:, :, 0], resets)
		follower_obs = actor_obs[:, :, 1:].reshape((n_time, n_envs * (n_agents - 1), *actor_obs.shape[3:]))
		h_follower, logits_follower = self.follower.apply(params['follower'], h_follower, follower_obs, jnp.repeat(resets, n_agents - 1, axis=1))
		logits = jnp.concatenate([logits_leader[:, :, None], logits_follower.reshape((n_time, n_envs, n_agents - 1, -1))], axis=2)
		return h_leader, h_follower, logits

	def value(self, params: Dict, state: jax.Array, extras: jax.Array, critic: str = 'critic') -> jax.Array:
		"""Output of a critic ('critic' or LEADER_CRITIC) for any leading batch dims: (..., *state_shape), (..., n_extras) -> (...)."""
		lead = extras.shape[:-1]
		state = jnp.asarray(state, jnp.float32).reshape((-1, *state.shape[len(lead):]))
		return self.critic.apply(params[critic], state, extras.reshape((-1, extras.shape[-1]))).reshape(lead)


#########################
### LEGIBILITY REWARD ###
#########################
class LegibilityReward(object):
	"""
	The legible leader's reward (see module docstring).

	:param env:			the pure-JAX environment
	:param reference:	feed-forward goal-conditioned actor of the reference leader (its parameters are an argument of the calls)
	:param reward_type:	'simple', 'reward' or 'info'
	"""

	def __init__(self, env: LBForagingJax, reference: RecurrentActorNetwork, reward_type: str, beta: float, temp: float, gamma: float):
		if reward_type not in LEGIBLE_REWARDS:
			raise ValueError('reward_type must be one of %s, got %s' % (', '.join(LEGIBLE_REWARDS), reward_type))
		if reference.gru_size > 0:
			raise ValueError('The reference leader must be feed-forward: a recurrent one has a different hidden state per candidate target')
		if temp <= 0:
			raise ValueError('temp must be positive')
		self._n_foods = env.n_foods
		self._goal_observations = make_goal_observations(env)
		self._reference = reference
		self._reward_type = reward_type
		self._scale = beta / temp
		self._gamma = gamma

	def goal_log_probs(self, ref_params, env_states: LBForagingState) -> jax.Array:
		"""Reference leader's action log-probabilities with each food location as the target: (n_envs, n_foods, n_actions)."""
		obs = jax.vmap(lambda s: self._goal_observations(s)[:, 0])(env_states)
		n_envs = obs.shape[0]
		flat = jnp.asarray(obs, jnp.float32).reshape((1, n_envs * self._n_foods, *obs.shape[2:]))
		hidden = jnp.zeros((flat.shape[1], self._reference.hidden_size), jnp.float32)
		_, logits = self._reference.apply(ref_params, hidden, flat, jnp.zeros(flat.shape[:2], jnp.bool_))
		return jax.nn.log_softmax(logits[0], axis=-1).reshape((n_envs, self._n_foods, -1))

	def target_posterior(self, ref_params, env_states: LBForagingState, leader_actions: jax.Array) -> jax.Array:
		"""p(target | leader's action) among the foods on the field, (n_envs,). env_states: the states the actions were taken in."""
		log_probs = jnp.take_along_axis(self.goal_log_probs(ref_params, env_states), leader_actions[:, None, None], axis=-1)[..., 0]
		scores = jnp.where(env_states.food_active, self._scale * log_probs, -jnp.inf)
		return jnp.take_along_axis(jax.nn.softmax(scores, axis=-1), env_states.objective[:, None], axis=-1)[:, 0]

	def rewards(self, posterior: jax.Array, team_rewards: jax.Array, picked: jax.Array) -> jax.Array:
		if self._reward_type == 'reward':
			rewards = posterior * jnp.maximum(team_rewards, 1e-3)
		elif self._reward_type == 'info':
			rewards = posterior + team_rewards
		else:
			rewards = posterior
		return jnp.where(picked, rewards / (1.0 - self._gamma), rewards)


##########################
### VALUE NORMALISATION ###
##########################
@struct.dataclass
class ValueNorm:
	mean: jax.Array
	var: jax.Array
	count: jax.Array


def init_value_norm() -> ValueNorm:
	return ValueNorm(mean=jnp.float32(0.0), var=jnp.float32(1.0), count=jnp.float32(1e-4))


def update_value_norm(norm: ValueNorm, x: jax.Array) -> ValueNorm:
	"""Running mean and variance of all the values seen (parallel combination of the batch statistics)."""
	x = x.reshape(-1)
	batch_mean, batch_var, batch_count = x.mean(), x.var(), jnp.float32(x.shape[0])
	delta = batch_mean - norm.mean
	total = norm.count + batch_count
	mean = norm.mean + delta * batch_count / total
	m2 = norm.var * norm.count + batch_var * batch_count + delta ** 2 * norm.count * batch_count / total
	return ValueNorm(mean=mean, var=m2 / total, count=total)


def normalize(norm: ValueNorm, x: jax.Array) -> jax.Array:
	return (x - norm.mean) / jnp.sqrt(norm.var + 1e-8)


def denormalize(norm: ValueNorm, x: jax.Array) -> jax.Array:
	return x * jnp.sqrt(norm.var + 1e-8) + norm.mean


################
### TRAINING ###
################
@struct.dataclass
class MAPPOConfig:
	n_envs: int = struct.field(pytree_node=False)
	rollout_steps: int = struct.field(pytree_node=False)
	n_updates: int = struct.field(pytree_node=False)
	epochs: int = struct.field(pytree_node=False)
	minibatches: int = struct.field(pytree_node=False)
	gamma: float = struct.field(pytree_node=False)
	gae_lambda: float = struct.field(pytree_node=False)
	clip_eps: float = struct.field(pytree_node=False)
	vf_coef: float = struct.field(pytree_node=False)
	ent_coef: float = struct.field(pytree_node=False)
	ent_coef_final: float = struct.field(pytree_node=False)
	value_norm: bool = struct.field(pytree_node=False)
	greedy_tests: bool = struct.field(pytree_node=False, default=True)


@struct.dataclass
class Transition:
	actor_obs: jax.Array	# (n_envs, n_agents, *obs_shape)
	state: jax.Array		# (n_envs, *state_shape)
	extras: jax.Array		# (n_envs, n_extras)
	resets: jax.Array		# (n_envs,) the observation starts an episode
	actions: jax.Array		# (n_envs, n_agents)
	log_probs: jax.Array	# (n_envs, n_agents)
	values: jax.Array		# (n_envs,) denormalised
	rewards: jax.Array		# (n_envs,) team reward
	dones: jax.Array		# (n_envs,)
	# Legible leader only
	leader_values: Any = None		# (n_envs,) denormalised
	leader_rewards: Any = None		# (n_envs,) legibility reward
	posterior: Any = None			# (n_envs,) p(target | leader's action)


@struct.dataclass
class RunnerState:
	train_state: TrainState
	value_norm: ValueNorm
	env_states: SeqState
	obs: MAPPOObs
	resets: jax.Array
	h_leader: jax.Array
	h_follower: jax.Array
	ep_return: jax.Array
	ep_len: jax.Array
	ep_objectives: jax.Array
	env_steps: jax.Array
	episodes: jax.Array
	update_idx: jax.Array
	# Legible leader only
	leader_value_norm: Any = None
	ref_params: Any = None			# frozen reference leader


def make_optimizer(learning_rate: float, max_grad_norm: float, anneal_steps: Optional[int] = None) -> optax.GradientTransformation:
	"""Adam with global gradient clipping, the learning rate decaying linearly to 0 over anneal_steps gradient steps if given."""
	lr = optax.linear_schedule(learning_rate, 0.0, anneal_steps) if anneal_steps else learning_rate
	return optax.chain(optax.clip_by_global_norm(max_grad_norm), optax.adam(lr, eps=1e-5))


def compute_gae(values: jax.Array, rewards: jax.Array, dones: jax.Array, last_value: jax.Array, gamma: float, gae_lambda: float):
	"""(time, n_envs) arrays; dones[t] ends the episode after step t (no bootstrap). Returns advantages and returns."""

	def body(carry, inputs):
		next_adv, next_value = carry
		value, reward, done = inputs
		not_done = 1.0 - done
		delta = reward + gamma * next_value * not_done - value
		adv = delta + gamma * gae_lambda * not_done * next_adv
		return (adv, value), adv

	_, advantages = jax.lax.scan(body, (jnp.zeros_like(last_value), last_value), (values, rewards, dones.astype(jnp.float32)), reverse=True)
	return advantages, advantages + values


def categorical_log_probs(logits: jax.Array, actions: jax.Array) -> Tuple[jax.Array, jax.Array]:
	"""Log-probabilities of the actions and entropies of the categorical distributions."""
	log_p = jax.nn.log_softmax(logits, axis=-1)
	taken = jnp.take_along_axis(log_p, actions[..., None], axis=-1)[..., 0]
	entropy = -(jnp.exp(log_p) * log_p).sum(axis=-1)
	return taken, entropy


def make_update(seq_env: SequentialObjectivesEnv, nets: MAPPONetworks, config: MAPPOConfig, obs_dtype,
                legibility: Optional[LegibilityReward] = None) -> Callable:
	"""
	update(runner, key) -> (runner, metrics): one rollout and the PPO epochs on it. With legibility the leader's advantages come from the
	legibility reward and its own critic (nets.legible), the followers' from the team reward.
	"""
	if nets.legible != (legibility is not None):
		raise ValueError('A legibility reward needs networks with legible=True, and the other way around')
	n_envs, n_agents = config.n_envs, seq_env.n_agents
	if n_envs % config.minibatches != 0:
		raise ValueError('n_envs (%d) must be a multiple of the number of minibatches (%d)' % (n_envs, config.minibatches))
	envs_per_mb = n_envs // config.minibatches
	step_envs = jax.vmap(seq_env.step_autoreset)

	def to_value(norm, raw):
		return denormalize(norm, raw) if config.value_norm else raw

	def env_step(runner: RunnerState, key: jax.Array):
		k_act, k_env = jax.random.split(key)
		params = runner.train_state.params
		h_leader, h_follower, logits = nets.policy_logits(params, runner.h_leader, runner.h_follower, runner.obs.actors[None], runner.resets[None])
		logits = logits[0]
		actions = jax.random.categorical(k_act, logits).astype(jnp.int32)
		log_probs, _ = categorical_log_probs(logits, actions)
		values = to_value(runner.value_norm, nets.value(params, runner.obs.state, runner.obs.extras))
		obs, env_states, rewards, dones, success, picked = step_envs(jax.random.split(k_env, n_envs), runner.env_states, actions)
		leader = {}
		if legibility is not None:
			posterior = legibility.target_posterior(runner.ref_params, runner.env_states.env, actions[:, 0])
			leader = {'leader_values': to_value(runner.leader_value_norm, nets.value(params, runner.obs.state, runner.obs.extras, LEADER_CRITIC)),
			          'leader_rewards': legibility.rewards(posterior, rewards, picked), 'posterior': posterior}
		transition = Transition(actor_obs=runner.obs.actors.astype(obs_dtype), state=runner.obs.state.astype(obs_dtype), extras=runner.obs.extras,
		                        resets=runner.resets, actions=actions, log_probs=log_probs, values=values, rewards=rewards, dones=dones, **leader)

		ep_return = runner.ep_return + rewards
		ep_len = runner.ep_len + 1
		ep_objectives = runner.ep_objectives + picked.astype(jnp.int32)
		stats = {
				'episodes_done': dones.sum(),
				'successes': (dones & success).sum(),
				'return': jnp.where(dones, ep_return, 0.0).sum(),
				'length': jnp.where(dones, ep_len, 0).sum(),
				'objectives': jnp.where(dones, ep_objectives, 0).sum(),
		}
		runner = runner.replace(env_states=env_states, obs=obs, resets=dones, h_leader=h_leader, h_follower=h_follower,
		                        ep_return=jnp.where(dones, 0.0, ep_return), ep_len=jnp.where(dones, 0, ep_len),
		                        ep_objectives=jnp.where(dones, 0, ep_objectives), env_steps=runner.env_steps + n_envs,
		                        episodes=runner.episodes + dones.sum())
		return runner, (transition, stats)

	def normalize_adv(advantages):
		return (advantages - advantages.mean()) / (advantages.std() + 1e-8)

	def loss_fn(params, batch: Transition, h_leader, h_follower, advantages, targets, leader_advantages, leader_targets, ent_coef):
		_, _, logits = nets.policy_logits(params, h_leader, h_follower, batch.actor_obs, batch.resets)
		log_probs, entropy = categorical_log_probs(logits, batch.actions)
		ratio = jnp.exp(log_probs - batch.log_probs)
		adv = normalize_adv(advantages)[..., None]
		if legibility is not None:
			adv = jnp.concatenate([normalize_adv(leader_advantages)[..., None], jnp.repeat(adv, n_agents - 1, axis=-1)], axis=-1)
		pg_loss = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps) * adv).mean()
		value_loss = 0.5 * ((nets.value(params, batch.state, batch.extras) - targets) ** 2).mean()
		entropy = entropy.mean()
		total = pg_loss + config.vf_coef * value_loss - ent_coef * entropy
		approx_kl = ((ratio - 1.0) - jnp.log(ratio)).mean()
		clip_frac = (jnp.abs(ratio - 1.0) > config.clip_eps).mean()
		info = {'pg_loss': pg_loss, 'value_loss': value_loss, 'entropy': entropy, 'approx_kl': approx_kl, 'clip_frac': clip_frac}
		if legibility is not None:
			info['leader_value_loss'] = 0.5 * ((nets.value(params, batch.state, batch.extras, LEADER_CRITIC) - leader_targets) ** 2).mean()
			total = total + config.vf_coef * info['leader_value_loss']
		return total, info

	grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

	def update(runner: RunnerState, key: jax.Array):
		k_roll, k_epochs = jax.random.split(key)
		h_leader0, h_follower0 = runner.h_leader, runner.h_follower
		runner, (traj, stats) = jax.lax.scan(env_step, runner, jax.random.split(k_roll, config.rollout_steps))

		params = runner.train_state.params
		def advantages_and_targets(values, rewards, norm, critic):
			last_value = to_value(norm, nets.value(params, runner.obs.state, runner.obs.extras, critic))
			advantages, returns = compute_gae(values, rewards, traj.dones, last_value, config.gamma, config.gae_lambda)
			norm = update_value_norm(norm, returns) if config.value_norm else norm
			return advantages, normalize(norm, returns) if config.value_norm else returns, norm

		advantages, targets, value_norm = advantages_and_targets(traj.values, traj.rewards, runner.value_norm, 'critic')
		leader_advantages = leader_targets = leader_value_norm = None
		if legibility is not None:
			leader_advantages, leader_targets, leader_value_norm = advantages_and_targets(traj.leader_values, traj.leader_rewards,
			                                                                              runner.leader_value_norm, LEADER_CRITIC)
		progress = runner.update_idx / max(config.n_updates - 1, 1)
		ent_coef = config.ent_coef + (config.ent_coef_final - config.ent_coef) * jnp.minimum(progress, 1.0)
		h_follower0 = h_follower0.reshape((n_envs, n_agents - 1, -1))

		def minibatch(train_state, idx):
			batch, adv, target, leader_adv, leader_target = jax.tree_util.tree_map(lambda x: x[:, idx], (traj, advantages, targets, leader_advantages,
			                                                                                             leader_targets))
			(_, info), grads = grad_fn(train_state.params, batch, h_leader0[idx], h_follower0[idx].reshape((envs_per_mb * (n_agents - 1), -1)),
			                           adv, target, leader_adv, leader_target, ent_coef)
			return train_state.apply_gradients(grads=grads), info

		def epoch(train_state, k):
			perm = jax.random.permutation(k, n_envs).reshape((config.minibatches, envs_per_mb))
			return jax.lax.scan(minibatch, train_state, perm)

		train_state, infos = jax.lax.scan(epoch, runner.train_state, jax.random.split(k_epochs, config.epochs))
		metrics = {key: value.sum() for key, value in stats.items()}
		metrics.update({key: value.mean() for key, value in infos.items()})
		metrics['ent_coef'] = ent_coef
		metrics['value_mean'] = traj.values.mean()
		if legibility is not None:
			metrics.update({'posterior': traj.posterior.mean(), 'leader_reward': traj.leader_rewards.mean(), 'leader_value_mean': traj.leader_values.mean()})
		runner = runner.replace(train_state=train_state, value_norm=value_norm, leader_value_norm=leader_value_norm, update_idx=runner.update_idx + 1)
		return runner, metrics

	return update


def make_train_chunk(update: Callable, updates_per_chunk: int, n_updates: int) -> Callable:
	"""train_chunk(runner, key): updates_per_chunk updates in one jitted lax.scan; those past n_updates leave the runner unchanged."""

	def guarded(runner, key):
		def skip(r):
			shapes = jax.eval_shape(update, r, key)[1]
			return r, {k: jnp.full(v.shape, jnp.nan, v.dtype) if jnp.issubdtype(v.dtype, jnp.floating) else jnp.zeros(v.shape, v.dtype)
			           for k, v in shapes.items()}

		return jax.lax.cond(runner.update_idx < n_updates, lambda r: update(r, key), skip, runner)

	@partial(jax.jit, donate_argnums=(0,))
	def train_chunk(runner: RunnerState, key: jax.Array):
		return jax.lax.scan(guarded, runner, jax.random.split(key, updates_per_chunk))

	return train_chunk


def init_runner(seq_env: SequentialObjectivesEnv, nets: MAPPONetworks, tx: optax.GradientTransformation, n_envs: int, n_spawn: int, key: jax.Array,
                params: Optional[Dict] = None, ref_params=None) -> RunnerState:
	"""Reset n_envs environments and build the runner (new parameters unless params are given). ref_params: reference of a legible leader."""
	key_reset, key_params = jax.random.split(key)
	obs, env_states = jax.vmap(seq_env.reset, in_axes=(0, None))(jax.random.split(key_reset, n_envs), jnp.int32(n_spawn))
	if params is None:
		params = nets.init_params(key_params, jax.tree_util.tree_map(lambda x: x[0], obs))
	h_leader, h_follower = nets.init_hidden(n_envs, seq_env.n_agents)
	runner = RunnerState(
			train_state=TrainState.create(apply_fn=None, params=params, tx=tx), value_norm=init_value_norm(), env_states=env_states, obs=obs,
			resets=jnp.ones(n_envs, jnp.bool_), h_leader=h_leader, h_follower=h_follower, ep_return=jnp.zeros(n_envs, jnp.float32),
			ep_len=jnp.zeros(n_envs, jnp.int32), ep_objectives=jnp.zeros(n_envs, jnp.int32), env_steps=jnp.int32(0), episodes=jnp.int32(0),
			update_idx=jnp.int32(0), leader_value_norm=init_value_norm() if nets.legible else None, ref_params=ref_params)
	# train_chunk donates the runner: give every leaf its own buffer
	return jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), runner)


##################
### EVALUATION ###
##################
def make_evaluate(seq_env: SequentialObjectivesEnv, nets: MAPPONetworks, n_tests: int, greedy: bool = True) -> Callable:
	"""
	evaluate(params, key, n_spawn): n_tests episodes in parallel until all have ended, GRUs reset at the start, greedy (argmax) or
	sampled actions. Returns success, length, objectives picked, team return and first target of each test.
	"""
	n_agents = seq_env.n_agents

	@jax.jit
	def evaluate(params, key: jax.Array, n_spawn: jax.Array):
		key_reset, key_run = jax.random.split(key)
		obs, states = jax.vmap(seq_env.reset, in_axes=(0, None))(jax.random.split(key_reset, n_tests), n_spawn)
		first_target = states.env.objective
		h_leader, h_follower = nets.init_hidden(n_tests, n_agents)

		def body(carry, k):
			obs, states, h_leader, h_follower, first, alive, success, length, objectives, returns = carry
			k_act, k_env = jax.random.split(k)
			h_leader, h_follower, logits = nets.policy_logits(params, h_leader, h_follower, obs.actors[None], jnp.full((1, n_tests), first))
			logits = logits[0]
			actions = (jnp.argmax(logits, axis=-1) if greedy else jax.random.categorical(k_act, logits)).astype(jnp.int32)
			next_obs, next_states, rewards, done, succ, picked = jax.vmap(seq_env.step)(jax.random.split(k_env, n_tests), states, actions)
			keep = lambda new, old: jnp.where(alive.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)
			states = jax.tree_util.tree_map(keep, next_states, states)
			obs = jax.tree_util.tree_map(keep, next_obs, obs)
			success = success | (alive & succ)
			length = length + alive
			objectives = objectives + (alive & picked)
			returns = returns + jnp.where(alive, rewards, 0.0)
			alive = alive & ~done
			return (obs, states, h_leader, h_follower, jnp.bool_(False), alive, success, length, objectives, returns), None

		init = (obs, states, h_leader, h_follower, jnp.bool_(True), jnp.ones(n_tests, jnp.bool_), jnp.zeros(n_tests, jnp.bool_), jnp.zeros(n_tests, jnp.int32),
		        jnp.zeros(n_tests, jnp.int32), jnp.zeros(n_tests, jnp.float32))
		(*_, success, length, objectives, returns), _ = jax.lax.scan(body, init, jax.random.split(key_run, seq_env.max_steps + 1))
		return success, length, objectives, returns, first_target

	return evaluate


#########################
### MODEL PERSISTENCE ###
#########################
def save_models(params: Dict, model_dir: Path, model_config: Dict, logger: Optional[logging.Logger] = None, name: str = MODEL_NAME) -> None:
	"""<name>_<role>.model for every role in params (inference parameters, flax msgpack) and <name>_config.yaml (what rebuilds the networks)."""
	model_dir = Path(model_dir)
	model_dir.mkdir(parents=True, exist_ok=True)
	for role in params:
		(model_dir / ('%s_%s.model' % (name, role))).write_bytes(flax.serialization.to_bytes(params[role]))
	with open(model_dir / ('%s_config.yaml' % name), 'w') as file:
		yaml.safe_dump(model_config, file, sort_keys=False)
	if logger is not None:
		logger.info('Saved MAPPO models to %s' % model_dir)


def load_models(model_dir: Path, template: Dict, name: str = MODEL_NAME, roles=ROLES) -> Dict:
	"""Parameters saved by save_models, restored into the structure of template (e.g. MAPPONetworks.init_params)."""
	return {role: flax.serialization.from_bytes(template[role], (Path(model_dir) / ('%s_%s.model' % (name, role))).read_bytes()) for role in roles}


def load_model_config(model_dir: Path, name: str = MODEL_NAME) -> Dict:
	with open(Path(model_dir) / ('%s_config.yaml' % name)) as file:
		return yaml.safe_load(file)


def checkpoint_data(runner: RunnerState) -> Dict:
	data = {'train_state': runner.train_state, 'value_norm': runner.value_norm, 'update_idx': runner.update_idx}
	if runner.leader_value_norm is not None:
		data['leader_value_norm'] = runner.leader_value_norm
	return data


def save_checkpoint(runner: RunnerState, model_dir: Path, name: str = MODEL_NAME) -> Path:
	"""<name>.checkpoint: parameters, optimiser state, step, value normalisation and number of updates (not the environments or RNG)."""
	path = Path(model_dir) / ('%s.checkpoint' % name)
	data = checkpoint_data(runner)
	path.write_bytes(flax.serialization.to_bytes(jax.device_get(data)))
	return path


def load_checkpoint(runner: RunnerState, path: Path) -> RunnerState:
	"""Restore save_checkpoint's data into a runner of the same configuration (the update counter restarts at 0)."""
	data = flax.serialization.from_bytes(checkpoint_data(runner), Path(path).read_bytes())
	restored = runner.replace(train_state=data['train_state'], value_norm=data['value_norm'], leader_value_norm=data.get('leader_value_norm'))
	return jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), restored)


def summarize_tests(success, length, objectives, returns) -> Dict[str, float]:
	return {'success_rate': float(np.mean(success)), 'mean_length': float(np.mean(length)), 'mean_objectives': float(np.mean(objectives)),
	        'mean_return': float(np.mean(returns))}
