#! /usr/bin/env python
"""
LB-Foraging side of the end-to-end MAPPO trainer (train_lb_mappo_jax.py): the goals, observations and episodes of the pure-JAX environment.
The algorithm, networks and legibility reward are in mappo_jax_common.py (its names are also importable from here).

	- leader actor: fed the environment's observation, which marks the current target (the target layer of the grid observation, or the
	  target position of the vector one);
	- follower actor: fed the same observation with the target layer zeroed / target position masked and the foods in index order, so
	  nothing in it depends on the target.

Episodes follow the legible-collaboration evaluation (tests/test_lb_legible_collaboration.py): n_spawn foods are spawned, the target
is drawn uniformly among them and, each time it is picked, a new one is drawn among the foods left, until n_objectives targets have
been picked (success) or the episode times out (max_steps over the whole episode). Rewards are the environment's own (summed over
the agents: shared team reward), with no shaping. The legible leader's candidate targets are the foods still on the field.
"""

import jax
import jax.numpy as jnp

from dl_algos.policy_networks import RecurrentActorNetwork
from dl_envs.lb_foraging_jax import LBForagingJax
from dl_envs.lb_foraging_jax.lb_foraging_jax import LBForagingState
from trainers.lb_jax_legible_common import make_goal_observations
# noinspection PyUnresolvedReferences
from trainers.mappo_jax_common import (GOAL_ACCESS, ROLES, LEADER_CRITIC, LEGIBLE_REWARDS, MODEL_NAME, SeqState, MAPPOObs, GoalSequenceEnv,
                                       MAPPONetworks, GoalLegibilityReward, ValueNorm, init_value_norm, update_value_norm, normalize, denormalize,
                                       MAPPOConfig, Transition, RunnerState, make_optimizer, compute_gae, categorical_log_probs, make_update,
                                       make_train_chunk, init_runner, make_evaluate, save_models, load_models, load_model_config, save_checkpoint,
                                       load_checkpoint, summarize_tests)
from typing import Tuple


class SequentialObjectivesEnv(GoalSequenceEnv):
	"""LBForagingJax with consecutive targets in one episode; reset_arg is the number of foods spawned (at least n_objectives)."""

	def __init__(self, env: LBForagingJax, n_objectives: int, goal_access: str = 'leader'):
		super().__init__(env, n_objectives, goal_access)
		self._absent = -(env.sight + 1)
		self._goal_observations = make_goal_observations(env)

	@property
	def n_goals(self) -> int:
		return self._env.n_foods

	@property
	def obs_shape(self) -> Tuple[int, ...]:
		return self._env.obs_shape

	def goal(self, env_state: LBForagingState) -> jax.Array:
		return env_state.objective

	def with_goal(self, env_state: LBForagingState, goal: jax.Array) -> LBForagingState:
		return env_state.replace(objective=goal)

	def candidates(self, env_state: LBForagingState) -> jax.Array:
		return env_state.food_active

	def timestep(self, env_state: LBForagingState) -> jax.Array:
		return env_state.timestep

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

	def leader_goal_obs(self, env_state: LBForagingState) -> jax.Array:
		return self._goal_observations(env_state)[:, 0]

	def reset_env(self, key: jax.Array, reset_arg) -> LBForagingState:
		"""Spawn reset_arg foods with a uniformly random target among the food locations (it is always spawned)."""
		key_obj, key_reset = jax.random.split(key)
		objective = jax.random.randint(key_obj, (), 0, self._env.n_foods, dtype=jnp.int32)
		return self._env.reset(key_reset, objective, reset_arg)[1]

	def reset_arg(self, env_state: LBForagingState) -> jax.Array:
		return env_state.n_spawn

	def transition(self, key: jax.Array, state: SeqState, actions: jax.Array):
		_, env_state, rewards, obj_picked, timeout = self._env.step(key, state.env, actions)
		return env_state, rewards.sum(), obj_picked, timeout


class LegibilityReward(GoalLegibilityReward):
	"""GoalLegibilityReward for the targets of an LBForagingJax environment."""

	def __init__(self, env: LBForagingJax, reference: RecurrentActorNetwork, reward_type: str, beta: float, temp: float, gamma: float):
		super().__init__(SequentialObjectivesEnv(env, 1), reference, reward_type, beta, temp, gamma)
