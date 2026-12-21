#! /usr/bin/env python
"""
Overcooked side of the end-to-end MAPPO trainer (train_overcooked_mappo_jax.py): the goals, observations and episodes of OvercookedV2
(dl_envs.overcooked_v2_jax.OvercookedV2Jax). The algorithm, networks and legibility reward are in mappo_jax_common.py.

The goal is the recipe, an index into the layout's possible recipes:
	- leader actor (agent 0): fed the environment's observation, with the recipe layers;
	- follower actor (the other agents): fed the same observation with the recipe layers zeroed.
Agent 0 starts on the side of the recipe indicator in grounded_coord_{simple,ring}, test_time_simple and demo_cook_simple (not in the *_wide layouts).

The recipe is drawn uniformly at reset and an episode ends in success at the n_objectives-th correct delivery (1 by default, as
OvercookedV2Jax) or times out. With more than one, a new recipe is drawn uniformly after each delivery and the kitchen is left as it is.

The team reward is the delivery reward plus a weight times OvercookedV2's shaped rewards summed over the agents. The weight goes linearly
from shaped_weight to shaped_final over shaped_steps environment steps (over all the parallel environments, counted by SeqState.clock).
The legible leader's candidates are all the recipes, at every step.
"""

import jax
import jax.numpy as jnp

from dl_envs.overcooked_v2_jax import OvercookedV2Jax, OvercookedV2JaxState
from trainers.mappo_jax_common import GoalSequenceEnv, SeqState
from trainers.overcooked_jax_common import make_shaped_weight_fn
from typing import Optional, Tuple


class SequentialRecipesEnv(GoalSequenceEnv):
	"""
	OvercookedV2Jax with one recipe per delivery.

	:param env:				environment with every agent informed (the recipe is hidden here) and terminate_on_delivery
	:param shaped_weight:	initial weight of the shaped rewards
	:param shaped_final:	weight after shaped_steps environment steps (default: shaped_weight)
	:param shaped_steps:	0 for a constant weight
	:param n_envs:			number of parallel environments, each advancing the schedule by one step at a time
	"""

	def __init__(self, env: OvercookedV2Jax, n_objectives: int = 1, goal_access: str = 'leader', shaped_weight: float = 1.0,
	             shaped_final: Optional[float] = None, shaped_steps: int = 0, n_envs: int = 1):
		super().__init__(env, n_objectives, goal_access)
		if not env.informed_agents.all():
			raise ValueError('The environment must inform every agent: goal_access decides who sees the recipe')
		self._scheduled = shaped_steps > 0
		self._shaped_weight = float(shaped_weight)
		self._shaped_weight_fn = make_shaped_weight_fn(shaped_weight, shaped_final, shaped_steps)
		self._n_envs = int(n_envs)

	@property
	def n_goals(self) -> int:
		return self._env.n_goals

	@property
	def obs_shape(self) -> Tuple[int, ...]:
		height, width, channels = self._env.obs_shape
		return channels, height, width

	def goal(self, env_state: OvercookedV2JaxState) -> jax.Array:
		return env_state.goal

	def with_goal(self, env_state: OvercookedV2JaxState, goal: jax.Array) -> OvercookedV2JaxState:
		return self._env.with_goal(env_state, goal)

	def candidates(self, env_state: OvercookedV2JaxState) -> jax.Array:
		return jnp.ones((*env_state.goal.shape, self._env.n_goals), jnp.bool_)

	def timestep(self, env_state: OvercookedV2JaxState) -> jax.Array:
		return env_state.timestep

	def informed_obs(self, env_state: OvercookedV2JaxState, on_reset: bool = False) -> jax.Array:
		return jnp.moveaxis(self._env.get_obs(env_state), -1, 1)

	def blind_obs(self, env_state: OvercookedV2JaxState, on_reset: bool = False) -> jax.Array:
		first, n_channels = self._env.recipe_channels
		return self.informed_obs(env_state).at[:, first:first + n_channels].set(0.0)

	def reset_env(self, key: jax.Array, reset_arg=None) -> OvercookedV2JaxState:
		return self._env.reset(key, -1)[1]

	def initial_clock(self):
		return jnp.int32(0) if self._scheduled else None

	def shaped_weight(self, state: SeqState) -> jax.Array:
		return self._shaped_weight_fn(state.clock * self._n_envs) if self._scheduled else jnp.float32(self._shaped_weight)

	def transition(self, key: jax.Array, state: SeqState, actions: jax.Array):
		_, env_state, team_rewards, shaped, delivered, timeout = self._env.step_split(key, state.env, actions)
		return env_state, team_rewards[0] + self.shaped_weight(state) * shaped.sum(), delivered, timeout
