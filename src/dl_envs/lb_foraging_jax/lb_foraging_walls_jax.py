#! /usr/bin/env python
"""
Pure-JAX version of LBForagingWalls (`dl_envs.lb_foraging.lb_foraging_walls`): LBForagingJax on a field with walls.

Same rules as the NumPy env: walls take full cells, moving into one is the same as staying in place, agents and foods never spawn on
walls, and walls are zeros in the occupancy layer of the grid observations (the only ones supported). The state and the interface are
those of LBForagingJax; the walls are static configuration, not part of the state.
"""

import jax
import jax.numpy as jnp

from dl_envs.lb_foraging.wall_layouts import validate_walls, wall_mask
from dl_envs.lb_foraging_jax.lb_foraging_jax import Action, LBForagingJax, LBForagingState
from typing import List, Sequence, Tuple

OCCUPANCY_LAYER = 2


class LBForagingWallsJax(LBForagingJax):
	"""
	:param walls:	(row, col) cells that are walls; layouts where some food could not be reached or loaded are rejected (see validate_walls)
	The other parameters are those of LBForagingJax.
	"""

	def __init__(self, n_agents: int, max_player_level: int, field_size: Tuple[int, int], food_locs: Sequence[Tuple[int, int]],
	             walls: Sequence[Tuple[int, int]], sight: int, max_steps: int, force_coop: bool, food_level: int, agent_center: bool = True,
	             grid_observation: bool = True, obs_layout: str = 'legacy'):
		if not grid_observation:
			raise ValueError('LBForagingWallsJax needs grid_observation=True: vector observations have no information about walls')
		super().__init__(n_agents, max_player_level, field_size, food_locs, sight, max_steps, force_coop, food_level, agent_center=agent_center,
		                 grid_observation=grid_observation, obs_layout=obs_layout)
		self._walls = validate_walls(self._field_size, walls, self._food_locs, self._n_agents, self._food_level)
		self._wall_mask = jnp.asarray(wall_mask(self._field_size, self._walls))
		self._padded_walls = jnp.asarray(wall_mask(self._field_size, self._walls, self._sight))

	@property
	def walls(self) -> List[Tuple[int, int]]:
		return sorted(self._walls)

	def _spawn_blocked(self, food_active: jax.Array) -> jax.Array:
		return super()._spawn_blocked(food_active) | self._wall_mask.ravel()

	def _grid_obs(self, state: LBForagingState) -> jax.Array:
		window = 2 * self._sight + 1
		walls = jax.vmap(lambda pos: jax.lax.dynamic_slice(self._padded_walls, (pos[0], pos[1]), (window, window)))(state.agent_pos)
		obs = super()._grid_obs(state)
		return obs.at[:, OCCUPANCY_LAYER].set(jnp.where(walls, 0.0, obs[:, OCCUPANCY_LAYER]))

	def step(self, key: jax.Array, state: LBForagingState, actions: jax.Array) -> Tuple[jax.Array, LBForagingState, jax.Array, jax.Array, jax.Array]:
		# Moving into a wall is the same as staying in place
		actions = jnp.asarray(actions, dtype=jnp.int32)
		target = state.agent_pos + self._action_deltas[actions]
		rows, cols = self._field_size
		hits_wall = self._wall_mask[jnp.clip(target[:, 0], 0, rows - 1), jnp.clip(target[:, 1], 0, cols - 1)]
		return super().step(key, state, jnp.where(hits_wall, int(Action.NONE), actions))

	def render_text(self, state: LBForagingState) -> str:
		"""LBForagingJax.render_text with the walls as '#'."""
		lines = super().render_text(state).split('\n')
		grid = [line.split(' ') for line in lines[:self._field_size[0]]]
		for row, col in self._walls:
			grid[row][col] = '#'
		return '\n'.join([' '.join(row) for row in grid] + lines[self._field_size[0]:])
