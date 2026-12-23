#! /usr/bin/env python
"""
Pure-JAX re-implementation of the cooperative Level-Based Foraging environment with a target food
(`dl_envs.lb_foraging.lb_foraging_coop.FoodCOOPLBForaging`).

The environment is a stateless object holding only static configuration. All the dynamic data lives in an
`LBForagingState` pytree, and `reset` / `step` / `step_autoreset` are pure functions of (key, state, actions),
so they can be wrapped in `jax.jit`, batched with `jax.vmap` over many environments and iterated with `jax.lax.scan`.

Dynamics, rewards and observations reproduce `FoodCOOPLBForaging` (with `use_encoding=True`), including the quirks of the
original observation encoding when `obs_layout='legacy'` (the default), so models trained with this environment can be
evaluated with the original one and vice-versa:
	- the observation returned by `reset` uses the plain (non one-hot) layout of `FoodCOOPLBForaging.make_obs_array`,
	  while `step` returns the one-hot layout of `FoodCOOPLBForaging.make_obs_dqn_array`;
	- in the one-hot layout, entries are written with a stride of 3 although each food/agent block is (3 + max level) long,
	  so consecutive blocks overwrite each other's level encoding;
	- the target food is written in its own slot (not in slot 0) and overwrites the food just before it.
`obs_layout='fixed'` uses the intended layout instead (same observation size): one-hot blocks with the right stride, target
food in slot 0 and the same one-hot layout on reset and step. Models trained with it are not compatible with the original env.

Grid observations (`grid_observation=True`, for CNN models) reproduce `FoodCOOPLBForaging.make_grid_observations`.
"""

import jax
import jax.numpy as jnp
import numpy as np

from enum import IntEnum
from flax import struct
from typing import List, Optional, Sequence, Tuple


MOVE_REWARD = 0.0
REWARD_PICK = 5.0
ADJ_FOOD_REWARD = 0.002
WRONG_PICK = 0.0


class Action(IntEnum):
	NONE = 0
	NORTH = 1
	SOUTH = 2
	WEST = 3
	EAST = 4
	LOAD = 5


# (row, col) displacement for each action, indexed by Action value
ACTION_DELTAS = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]], dtype=np.int32)


@struct.dataclass
class LBForagingState:
	agent_pos: jax.Array		# (n_agents, 2) int32
	agent_lvl: jax.Array		# (n_agents,) int32
	food_lvl: jax.Array			# (n_foods,) int32, level of each food location (only meaningful if spawned)
	food_active: jax.Array		# (n_foods,) bool, food spawned and not yet picked
	objective: jax.Array		# () int32, index of the target food in food_locs
	n_spawn: jax.Array			# () int32, number of foods spawned at each reset (kept for auto-reset)
	timestep: jax.Array			# () int32


class LBForagingJax(object):
	"""
	Cooperative LB-Foraging with a target food, written in pure JAX.

	:param n_agents:			number of agents
	:param max_player_level:	agents get a random level in [1, max_player_level] at each reset
	:param field_size:			(rows, cols)
	:param food_locs:			fixed list of possible food locations; the observation has one slot per location
	:param sight:				agents' sight radius (Chebyshev distance)
	:param max_steps:			an episode times out when the timestep goes over max_steps (as in the original env)
	:param force_coop:			if True every food has level food_level, else a random level in [1, food_level]
	:param food_level:			maximum food level
	:param agent_center:		positions in the vector observation are relative to the observing agent
	:param grid_observation:	return (n_agents, 4, 2*sight+1, 2*sight+1) grids instead of vectors
	:param obs_layout:			'legacy' (bit-compatible with FoodCOOPLBForaging) or 'fixed' (see module docstring)
	"""

	def __init__(self, n_agents: int, max_player_level: int, field_size: Tuple[int, int], food_locs: Sequence[Tuple[int, int]], sight: int, max_steps: int,
	             force_coop: bool, food_level: int, agent_center: bool = True, grid_observation: bool = False, obs_layout: str = 'legacy'):

		if obs_layout not in ('legacy', 'fixed'):
			raise ValueError("obs_layout must be 'legacy' or 'fixed', got %s" % obs_layout)
		self._n_agents = int(n_agents)
		self._max_player_level = int(max_player_level)
		self._field_size = (int(field_size[0]), int(field_size[1]))
		self._food_locs = np.array(food_locs, dtype=np.int32).reshape(-1, 2)
		self._n_foods = len(self._food_locs)
		self._sight = int(sight)
		self._max_steps = int(max_steps)
		self._force_coop = bool(force_coop)
		self._food_level = int(food_level)
		self._agent_center = bool(agent_center)
		self._grid_observation = bool(grid_observation)
		self._obs_layout = obs_layout

		rows, cols = self._field_size
		if np.any(self._food_locs < 0) or np.any(self._food_locs[:, 0] >= rows) or np.any(self._food_locs[:, 1] >= cols):
			raise ValueError('All food locations must be inside the field')
		if len({tuple(loc) for loc in self._food_locs.tolist()}) != self._n_foods:
			raise ValueError('Food locations must be unique')
		if rows * cols - self._n_foods < self._n_agents:
			raise ValueError('Not enough free cells to spawn the agents')

		self._food_block = 3 + self._food_level
		self._agent_block = 3 + self._max_player_level
		self._encoded_len = self._n_foods * self._food_block + self._n_agents * self._agent_block + 2
		# Size of FoodCOOPLBForaging.observation_space[0] (used by the plain layout returned on reset)
		self._plain_len = self._n_foods * (3 + self._max_player_level * self._n_agents) + self._n_agents * self._agent_block + 2
		if not self._grid_observation and self._obs_layout == 'legacy' and self._plain_len != self._encoded_len:
			raise ValueError('With obs_layout="legacy" the original env returns observations of different sizes on reset (%d) and step (%d), '
			                 'which only works when food_level == max_player_level * n_agents. Use obs_layout="fixed".'
			                 % (self._plain_len, self._encoded_len))

		self._food_locs_jnp = jnp.asarray(self._food_locs)
		self._action_deltas = jnp.asarray(ACTION_DELTAS)

	###########################
	### GETTERS AND SETTERS ###
	###########################
	@property
	def n_agents(self) -> int:
		return self._n_agents

	@property
	def n_foods(self) -> int:
		return self._n_foods

	@property
	def n_actions(self) -> int:
		return len(Action)

	@property
	def field_size(self) -> Tuple[int, int]:
		return self._field_size

	@property
	def food_locs(self) -> np.ndarray:
		return self._food_locs.copy()

	@property
	def sight(self) -> int:
		return self._sight

	@property
	def max_steps(self) -> int:
		return self._max_steps

	@property
	def force_coop(self) -> bool:
		return self._force_coop

	@property
	def obs_layout(self) -> str:
		return self._obs_layout

	@property
	def grid_observation(self) -> bool:
		return self._grid_observation

	@property
	def obs_shape(self) -> Tuple[int, ...]:
		"""Shape of each agent's observation."""
		if self._grid_observation:
			return 4, 2 * self._sight + 1, 2 * self._sight + 1
		return self._encoded_len,

	def objective_index(self, objective: Tuple[int, int]) -> int:
		"""Index in food_locs of a target food given by its (row, col) position."""
		matches = np.nonzero(np.all(self._food_locs == np.array(objective, dtype=np.int32), axis=1))[0]
		if len(matches) == 0:
			raise ValueError('Objective %s is not one of the food locations' % str(objective))
		return int(matches[0])

	#####################
	### OBSERVATIONS ###
	#####################
	def _relative(self, center: jax.Array, position: jax.Array) -> Tuple[jax.Array, jax.Array]:
		"""Position as seen from center and whether it is inside the sight window."""
		rel = position - center
		visible = jnp.max(jnp.abs(rel), axis=-1) <= self._sight
		return (rel if self._agent_center else position), visible

	def _vector_obs_plain(self, state: LBForagingState) -> jax.Array:
		"""FoodCOOPLBForaging.make_obs_array: compacted list of seen foods and agents, -1 sentinels, no one-hot levels."""
		n_agents, n_foods = self._n_agents, self._n_foods
		agent_offset = 3 * n_foods
		all_obs = []
		for i in range(n_agents):
			obs = jnp.zeros(self._plain_len, dtype=jnp.int32)
			center = state.agent_pos[i]
			food_rel, food_vis = self._relative(center, self._food_locs_jnp)
			food_vis = food_vis & state.food_active
			food_rank = jnp.cumsum(food_vis) - 1
			for f in range(n_foods):
				obs = obs.at[3 * f].set(-1).at[3 * f + 1].set(-1).at[3 * f + 2].set(0)
			for f in range(n_foods):
				base = 3 * food_rank[f]
				vis = food_vis[f]
				obs = obs.at[base].set(jnp.where(vis, food_rel[f, 0], obs[base]))
				obs = obs.at[base + 1].set(jnp.where(vis, food_rel[f, 1], obs[base + 1]))
				obs = obs.at[base + 2].set(jnp.where(vis, state.food_lvl[f], obs[base + 2]))

			agent_rel, agent_vis = self._relative(center, state.agent_pos)
			for k in range(n_agents):
				obs = obs.at[agent_offset + 3 * k].set(-1).at[agent_offset + 3 * k + 1].set(-1).at[agent_offset + 3 * k + 2].set(0)
			order = [i] + [j for j in range(n_agents) if j != i]
			rank = jnp.int32(0)
			for j in order:
				vis = agent_vis[j] if j != i else jnp.bool_(True)
				base = agent_offset + 3 * rank
				obs = obs.at[base].set(jnp.where(vis, agent_rel[j, 0], obs[base]))
				obs = obs.at[base + 1].set(jnp.where(vis, agent_rel[j, 1], obs[base + 1]))
				obs = obs.at[base + 2].set(jnp.where(vis, state.agent_lvl[j], obs[base + 2]))
				rank = rank + vis.astype(jnp.int32)

			obj_pos = self._food_locs_jnp[state.objective]
			obj_rel, obj_vis = self._relative(center, obj_pos)
			if self._agent_center:
				target = jnp.where(obj_vis, obj_rel, -1)
			else:
				target = obj_pos
			obs = obs.at[-2].set(target[0]).at[-1].set(target[1])
			all_obs.append(obs)

		return jnp.stack(all_obs).astype(jnp.float32)

	def _vector_obs_encoded(self, state: LBForagingState) -> jax.Array:
		"""FoodCOOPLBForaging.make_obs_dqn_array (legacy layout) or its intended version (fixed layout)."""
		n_agents, n_foods = self._n_agents, self._n_foods
		legacy = self._obs_layout == 'legacy'
		food_stride = 3 if legacy else self._food_block
		agent_stride = 3 if legacy else self._agent_block
		agent_offset = n_foods * self._food_block
		absent = -(self._sight + 1)
		food_idx = jnp.arange(n_foods)
		obj = state.objective
		food_slot = jnp.where(food_idx < obj, food_idx + 1, food_idx)
		if not legacy:
			food_slot = jnp.where(food_idx == obj, 0, food_slot)

		default_food = np.array(([absent, absent, 1] + [0] * self._food_level) * n_foods, dtype=np.int32)
		default_agent = np.array(([absent, absent, 1] + [0] * self._max_player_level) * n_agents, dtype=np.int32)
		default_obs = jnp.asarray(np.concatenate([default_food, default_agent, np.zeros(2, dtype=np.int32)]))

		all_obs = []
		for i in range(n_agents):
			obs = default_obs
			center = state.agent_pos[i]

			# Foods are written in index order: with the legacy layout later writes overwrite earlier ones
			food_rel, food_vis = self._relative(center, self._food_locs_jnp)
			food_vis = food_vis & state.food_active
			for f in range(n_foods):
				vis = food_vis[f]
				base = food_stride * food_slot[f]
				lvl_idx = base + state.food_lvl[f] + 2
				obs = obs.at[base].set(jnp.where(vis, food_rel[f, 0], obs[base]))
				obs = obs.at[base + 1].set(jnp.where(vis, food_rel[f, 1], obs[base + 1]))
				obs = obs.at[base + 2].set(jnp.where(vis, 0, obs[base + 2]))
				obs = obs.at[lvl_idx].set(jnp.where(vis, 1, obs[lvl_idx]))

			# Agents: self first, then the other visible agents in index order
			agent_rel, agent_vis = self._relative(center, state.agent_pos)
			order = [i] + [j for j in range(n_agents) if j != i]
			rank = jnp.int32(0)
			for j in order:
				vis = agent_vis[j] if j != i else jnp.bool_(True)
				base = agent_offset + agent_stride * rank
				lvl_idx = base + state.agent_lvl[j] + 2
				obs = obs.at[base].set(jnp.where(vis, agent_rel[j, 0], obs[base]))
				obs = obs.at[base + 1].set(jnp.where(vis, agent_rel[j, 1], obs[base + 1]))
				obs = obs.at[base + 2].set(jnp.where(vis, 0, obs[base + 2]))
				obs = obs.at[lvl_idx].set(jnp.where(vis, 1, obs[lvl_idx]))
				rank = rank + vis.astype(jnp.int32)

			obj_pos = self._food_locs_jnp[obj]
			obj_rel, obj_vis = self._relative(center, obj_pos)
			if self._agent_center:
				target = jnp.where(obj_vis, obj_rel, absent)
			else:
				target = obj_pos
			obs = obs.at[-2].set(target[0]).at[-1].set(target[1])
			all_obs.append(obs)

		return jnp.stack(all_obs).astype(jnp.float32)

	def _grid_obs(self, state: LBForagingState) -> jax.Array:
		"""FoodCOOPLBForaging.make_grid_observations: (agents, foods, free cells, target) layers around each agent."""
		s = self._sight
		rows, cols = self._field_size
		padded = (rows + 2 * s, cols + 2 * s)
		agent_layer = jnp.zeros(padded, dtype=jnp.float32)
		food_layer = jnp.zeros(padded, dtype=jnp.float32)
		target_layer = jnp.zeros(padded, dtype=jnp.float32)
		occupancy = jnp.zeros(padded, dtype=jnp.float32).at[s:s + rows, s:s + cols].set(1.0)

		agent_layer = agent_layer.at[state.agent_pos[:, 0] + s, state.agent_pos[:, 1] + s].set(1.0)
		occupancy = occupancy.at[state.agent_pos[:, 0] + s, state.agent_pos[:, 1] + s].set(0.0)
		food_rows = self._food_locs_jnp[:, 0] + s
		food_cols = self._food_locs_jnp[:, 1] + s
		food_vals = jnp.ones(self._n_foods, jnp.float32) if self._force_coop else state.food_lvl.astype(jnp.float32)
		active = state.food_active
		food_layer = food_layer.at[food_rows, food_cols].max(jnp.where(active, food_vals, 0.0))
		occupancy = occupancy.at[food_rows, food_cols].min(jnp.where(active, 0.0, 1.0))
		obj_pos = self._food_locs_jnp[state.objective]
		target_layer = target_layer.at[obj_pos[0] + s, obj_pos[1] + s].set(jnp.where(active[state.objective], 1.0, 0.0))

		layers = jnp.stack([agent_layer, food_layer, occupancy, target_layer])
		window = 2 * s + 1

		def crop(pos):
			return jax.lax.dynamic_slice(layers, (0, pos[0], pos[1]), (4, window, window))

		return jax.vmap(crop)(state.agent_pos)

	def get_obs(self, state: LBForagingState, on_reset: bool = False) -> jax.Array:
		"""Observations of all agents, shape (n_agents, *obs_shape)."""
		if self._grid_observation:
			return self._grid_obs(state)
		if on_reset and self._obs_layout == 'legacy':
			return self._vector_obs_plain(state)
		return self._vector_obs_encoded(state)

	#####################
	### MAIN METHODS ###
	#####################
	def make_state(self, agent_pos, agent_lvl, food_lvl, food_active, objective, n_spawn: Optional[int] = None, timestep: int = 0) -> LBForagingState:
		"""Build a state from explicit values (e.g. to mirror a state of the original environment)."""
		food_active = jnp.asarray(food_active, dtype=jnp.bool_)
		return LBForagingState(
				agent_pos=jnp.asarray(agent_pos, dtype=jnp.int32).reshape(self._n_agents, 2),
				agent_lvl=jnp.asarray(agent_lvl, dtype=jnp.int32).reshape(self._n_agents),
				food_lvl=jnp.asarray(food_lvl, dtype=jnp.int32).reshape(self._n_foods),
				food_active=food_active,
				objective=jnp.asarray(objective, dtype=jnp.int32),
				n_spawn=jnp.asarray(n_spawn if n_spawn is not None else int(np.asarray(food_active).sum()), dtype=jnp.int32),
				timestep=jnp.asarray(timestep, dtype=jnp.int32))

	def _spawn_blocked(self, food_active: jax.Array) -> jax.Array:
		"""Cells (row-major order) where agents cannot spawn."""
		rows, cols = self._field_size
		food_cells = self._food_locs_jnp[:, 0] * cols + self._food_locs_jnp[:, 1]
		return jnp.zeros(rows * cols, dtype=jnp.bool_).at[food_cells].max(food_active)

	def reset(self, key: jax.Array, objective, n_spawn) -> Tuple[jax.Array, LBForagingState]:
		"""
		Spawn the target food plus (n_spawn - 1) other random foods from food_locs (all of them if n_spawn >= n_foods),
		then the agents with random levels on random free cells.
		`objective` (index into food_locs) and `n_spawn` can be traced values.
		"""
		key_foods, key_food_lvl, key_agent_lvl, key_agent_pos = jax.random.split(key, 4)
		n_foods, n_agents = self._n_foods, self._n_agents
		objective = jnp.asarray(objective, dtype=jnp.int32)
		n_spawn = jnp.asarray(n_spawn, dtype=jnp.int32)
		food_idx = jnp.arange(n_foods)

		# Random subset of the non-target foods
		scores = jnp.where(food_idx == objective, jnp.inf, jax.random.uniform(key_foods, (n_foods,)))
		ranks = jnp.argsort(jnp.argsort(scores))
		food_active = (food_idx == objective) | (ranks < n_spawn - 1) | (n_spawn >= n_foods)

		if self._force_coop:
			food_lvl = jnp.full((n_foods,), self._food_level, dtype=jnp.int32)
		else:
			food_lvl = jax.random.randint(key_food_lvl, (n_foods,), 1, self._food_level + 1, dtype=jnp.int32)
		agent_lvl = jax.random.randint(key_agent_lvl, (n_agents,), 1, self._max_player_level + 1, dtype=jnp.int32)

		# Agents on distinct cells without food (uniform sampling without replacement via Gumbel top-k)
		rows, cols = self._field_size
		blocked = self._spawn_blocked(food_active)
		gumbel = jax.random.gumbel(key_agent_pos, (rows * cols,))
		_, cells = jax.lax.top_k(jnp.where(blocked, -jnp.inf, gumbel), n_agents)
		agent_pos = jnp.stack([cells // cols, cells % cols], axis=-1).astype(jnp.int32)

		state = LBForagingState(agent_pos=agent_pos, agent_lvl=agent_lvl, food_lvl=food_lvl, food_active=food_active,
		                        objective=objective, n_spawn=n_spawn, timestep=jnp.int32(0))
		return self.get_obs(state, on_reset=True), state

	def step(self, key: jax.Array, state: LBForagingState, actions: jax.Array) -> Tuple[jax.Array, LBForagingState, jax.Array, jax.Array, jax.Array]:
		"""
		Advance one timestep.

		:return: observations (n_agents, *obs_shape), new state, rewards (n_agents,), terminated (target food picked), timeout
		"""
		del key		# dynamics are deterministic, kept for API uniformity
		rows, cols = self._field_size
		actions = jnp.asarray(actions, dtype=jnp.int32)
		food_locs = self._food_locs_jnp
		active = state.food_active

		# Movement: agents cannot enter cells with food; agents targeting the same cell all stay in place
		target = state.agent_pos + self._action_deltas[actions]
		target = jnp.stack([jnp.clip(target[:, 0], 0, rows - 1), jnp.clip(target[:, 1], 0, cols - 1)], axis=-1)
		hits_food = jnp.any(jnp.all(target[:, None, :] == food_locs[None, :, :], axis=-1) & active[None, :], axis=-1)
		target = jnp.where(hits_food[:, None], state.agent_pos, target)
		same_target = jnp.all(target[:, None, :] == target[None, :, :], axis=-1).sum(axis=-1)
		agent_pos = jnp.where((same_target == 1)[:, None], target, state.agent_pos)

		# Loading: foods are resolved in index order, each loading agent can help pick only one food
		available = actions == Action.LOAD
		picked = jnp.zeros(self._n_foods, dtype=jnp.bool_)
		participated = jnp.zeros(self._n_agents, dtype=jnp.bool_)
		for f in range(self._n_foods):
			adjacent = available & (jnp.abs(agent_pos - food_locs[f]).sum(axis=-1) == 1)
			lvl_sum = jnp.sum(jnp.where(adjacent, state.agent_lvl, 0))
			pick = active[f] & (lvl_sum >= state.food_lvl[f])
			picked = picked.at[f].set(pick)
			participated = participated | (adjacent & pick)
			available = available & ~(adjacent & pick)
		food_active = active & ~picked

		# Rewards and termination (FoodCOOPLBForaging.step)
		obj_picked = picked[state.objective]
		any_picked = jnp.any(picked)
		obj_adjacent = jnp.abs(agent_pos - food_locs[state.objective]).sum(axis=-1) == 1
		n_adjacent = obj_adjacent.sum()
		adj_rewards = jnp.where(obj_adjacent, ADJ_FOOD_REWARD * n_adjacent / self._n_agents, MOVE_REWARD)
		pick_rewards = jnp.where(participated, jnp.where(obj_picked, REWARD_PICK, WRONG_PICK), 0.0)
		rewards = jnp.where(any_picked, pick_rewards, adj_rewards).astype(jnp.float32)

		timestep = state.timestep + 1
		new_state = state.replace(agent_pos=agent_pos, food_active=food_active, timestep=timestep)
		terminated = obj_picked
		timeout = timestep > self._max_steps
		return self.get_obs(new_state), new_state, rewards, terminated, timeout

	def step_autoreset(self, key: jax.Array, state: LBForagingState, actions: jax.Array):
		"""
		Step and, if the episode ended (terminated or timed out), reset with the same objective and number of foods.

		:return: obs (next policy input, from the new episode if it ended), new state, next_obs (true next observation, for
		         replay buffers), rewards, terminated, timeout
		"""
		key_step, key_reset = jax.random.split(key)
		next_obs, next_state, rewards, terminated, timeout = self.step(key_step, state, actions)
		reset_obs, reset_state = self.reset(key_reset, state.objective, state.n_spawn)
		done = terminated | timeout
		obs = jnp.where(done, reset_obs, next_obs)
		new_state = jax.tree_util.tree_map(lambda r, s: jnp.where(done, r, s), reset_state, next_state)
		return obs, new_state, next_obs, rewards, terminated, timeout

	def sample_actions(self, key: jax.Array) -> jax.Array:
		return jax.random.randint(key, (self._n_agents,), 0, self.n_actions, dtype=jnp.int32)

	def render_text(self, state: LBForagingState) -> str:
		"""ASCII view of a (single, non-batched) state: A/a agents, T target food, F other foods."""
		rows, cols = self._field_size
		grid = [['.' for _ in range(cols)] for _ in range(rows)]
		active = np.asarray(state.food_active)
		obj = int(state.objective)
		for f, (r, c) in enumerate(self._food_locs.tolist()):
			if active[f]:
				grid[r][c] = 'T' if f == obj else 'F'
		for a, (r, c) in enumerate(np.asarray(state.agent_pos).tolist()):
			grid[r][c] = str(a)
		return '\n'.join(' '.join(row) for row in grid) + '\nTimestep: %d' % int(state.timestep)
