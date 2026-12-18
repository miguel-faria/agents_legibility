#! /usr/bin/env python
"""
Pursuit side of the end-to-end MAPPO trainer (train_pursuit_mappo_jax.py): the goals, observations and episodes of the pure-JAX environment
(dl_envs.pursuit_jax.PursuitJax). The algorithm, networks and legibility reward are in mappo_jax_common.py.

	- leader actor (hunter 0): fed the environment's observation, which marks the target prey (the target layer of the grid observation, or
	  the target position of the vector one);
	- follower actor (the other hunters): fed the same observation with the target layer zeroed / target position set to -1.

Episodes follow the legible-collaboration evaluation (tests/test_pursuit_legible_collaboration.py --jax): every prey is alive at the
start, the target is drawn uniformly among them and, each time it is caught, a new one is drawn among the preys left, until n_objectives
targets have been caught (success) or the episode times out (max_steps over the whole episode). Other preys can be caught too, which keeps
the target and does not count. Rewards are the environment's own, summed over the hunters. The legible leader's candidate targets are the
preys still alive.
"""

import jax
import jax.numpy as jnp

from dl_envs.pursuit_jax import PursuitJax, PursuitState
from trainers.mappo_jax_common import GoalSequenceEnv, SeqState
from typing import Tuple


class SequentialPreysEnv(GoalSequenceEnv):
	"""PursuitJax with consecutive target preys in one episode."""

	def __init__(self, env: PursuitJax, n_objectives: int, goal_access: str = 'leader'):
		super().__init__(env, n_objectives, goal_access)
		if n_objectives > env.n_preys:
			raise ValueError('n_objectives (%d) cannot exceed the number of preys (%d)' % (n_objectives, env.n_preys))

	@property
	def n_goals(self) -> int:
		return self._env.n_preys

	@property
	def obs_shape(self) -> Tuple[int, ...]:
		shape = self._env.obs_shape
		return (shape[-1], *shape[:-1]) if self._env.grid_observation else shape

	def goal(self, env_state: PursuitState) -> jax.Array:
		return env_state.target

	def with_goal(self, env_state: PursuitState, goal: jax.Array) -> PursuitState:
		return env_state.replace(target=goal)

	def candidates(self, env_state: PursuitState) -> jax.Array:
		return env_state.prey_alive

	def timestep(self, env_state: PursuitState) -> jax.Array:
		return env_state.timestep

	def informed_obs(self, env_state: PursuitState, on_reset: bool = False) -> jax.Array:
		obs = self._env.get_obs(env_state)
		return jnp.moveaxis(obs, -1, 1) if self._env.grid_observation else obs

	def blind_obs(self, env_state: PursuitState, on_reset: bool = False) -> jax.Array:
		obs = self.informed_obs(env_state)
		return obs.at[:, 3].set(0.0) if self._env.grid_observation else obs.at[:, -2:].set(-1.0)

	def reset_env(self, key: jax.Array, reset_arg=None) -> PursuitState:
		return self._env.reset(key, -1)[1]

	def transition(self, key: jax.Array, state: SeqState, actions: jax.Array):
		_, env_state, rewards, caught, timeout = self._env.step(key, state.env, actions)
		return env_state, rewards.sum(), caught, timeout
