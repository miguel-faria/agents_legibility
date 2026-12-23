#! /usr/bin/env python
"""
Cooperative Level-Based Foraging with a target food and walls: FoodCOOPLBForaging on a field made of agents, foods and walls.

A wall takes a full cell. An agent that tries to move into a wall stays in place, as when it moves into a food or out of the field;
agents and foods never spawn on walls. Everything else (loading, rewards, termination) is unchanged.

Only grid observations are supported, since the vector ones have no information about walls. Walls are zeros in the occupancy layer,
like the cells outside the field, so observations have the shape of FoodCOOPLBForaging's and are equal to them without walls.
"""

import numpy as np

from dl_envs.lb_foraging.lb_foraging import Action, CellEntity, Direction
from dl_envs.lb_foraging.lb_foraging_coop import FoodCOOPLBForaging
from dl_envs.lb_foraging.wall_layouts import validate_walls, wall_mask
from typing import Any, List, Sequence, Set, Tuple

OCCUPANCY_LAYER = 2


class LBForagingWalls(FoodCOOPLBForaging):

	_walls: Set[Tuple[int, int]]

	def __init__(self, players: int, max_player_level: int, field_size: Tuple[int, int], max_food: int, sight: int, max_episode_steps: int,
	             force_coop: bool, food_level: int, rng_seed: int, foods_pos: List[Tuple[int, int]], walls: Sequence[Tuple[int, int]],
	             objective: Tuple = None, render_mode: List = None, use_encoding: bool = False, agent_center: bool = False,
	             grid_observation: bool = True, use_render: bool = False, obs_layout: str = 'legacy'):
		"""
		:param foods_pos: possible food locations (required, unlike in FoodCOOPLBForaging)
		:param walls: (row, col) cells that are walls; layouts where some food could not be reached or loaded are rejected (see validate_walls)
		The other parameters are those of FoodCOOPLBForaging.
		"""
		if not grid_observation:
			raise ValueError('LBForagingWalls needs grid_observation=True: vector observations have no information about walls')
		self._walls = validate_walls(field_size, walls, foods_pos, players, food_level)
		self._padded_walls = wall_mask(field_size, self._walls, sight)
		super().__init__(players, max_player_level, field_size, max_food, sight, max_episode_steps, force_coop, food_level, rng_seed, foods_pos,
		                 objective, render_mode, use_encoding, agent_center=agent_center, grid_observation=grid_observation, use_render=use_render,
		                 obs_layout=obs_layout)
		self.field = self._field

	###########################
	### GETTERS AND SETTERS ###
	###########################
	@property
	def walls(self) -> List[Tuple[int, int]]:
		return sorted(self._walls)

	@property
	def field(self) -> np.ndarray:
		return self._field

	@field.setter
	def field(self, new_field: np.ndarray) -> None:
		# reset and spawn_food start from an empty field, so the walls are written in every new field
		self._field = new_field
		for wall in self._walls:
			self._field[wall] = CellEntity.WALL

	@property
	def food_pos(self) -> List[Tuple[int, int]]:
		return self._foods_pos

	@food_pos.setter
	def food_pos(self, new_pos: List[Tuple[int, int]]) -> None:
		validate_walls(self._field_size, self._walls, new_pos, self.n_players, self._max_food_lvl)
		self._foods_pos = new_pos.copy()

	####################
	### MAIN METHODS ###
	####################
	def spawn_players(self, player_levels: List = None, player_pos: List = None):
		if player_pos is not None and any(tuple(pos) in self._walls for pos in player_pos):
			raise ValueError('Players cannot be placed on walls: %s' % str(player_pos))
		super().spawn_players(player_levels, player_pos)

	def _hits_wall(self, position: Tuple[int, int], action: int) -> bool:
		row_delta, col_delta = Direction[Action(action).name].value
		return (position[0] + row_delta, position[1] + col_delta) in self._walls

	def step(self, actions: List[int]) -> Tuple[np.ndarray, np.ndarray, bool, bool, dict[str, Any]]:
		# Moving into a wall is the same as staying in place
		return super().step([Action.NONE if self._hits_wall(player.position, act) else act for player, act in zip(self.players, actions)])

	def _add_walls(self, obs: np.ndarray) -> np.ndarray:
		window = 2 * self._sight + 1
		for agent_obs, player in zip(obs, self.players):
			row, col = player.position
			agent_obs[OCCUPANCY_LAYER][self._padded_walls[row:row + window, col:col + window]] = 0
		return obs

	def make_grid_observations(self) -> np.ndarray:
		return self._add_walls(super().make_grid_observations())

	def make_target_grid_observations(self, obj_pos: Tuple) -> np.ndarray:
		return self._add_walls(super().make_target_grid_observations(obj_pos))
