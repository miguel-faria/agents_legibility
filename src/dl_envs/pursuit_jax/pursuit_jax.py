#! /usr/bin/env python
"""
Pure-JAX target Pursuit environment, based on `dl_envs.pursuit.pursuit_env.TargetPursuitEnv` with the bugs of the original
fixed. Models trained with it are NOT compatible with the NumPy environment.

The environment is a stateless object holding only static configuration. All the dynamic data lives in a `PursuitState`
pytree, and `reset` / `step` / `step_autoreset` are pure functions of (key, state, actions), so they can be wrapped in
`jax.jit`, batched with `jax.vmap` over many environments and iterated with `jax.lax.scan`.

Rules:
	- every hunter and live prey moves at the same time; agents whose next cells collide stay in place, repeatedly until no
	  collisions are left (agents can swap cells, caught preys take no part);
	- after moving, a live prey with at least `n_catch` hunters on its 4 neighbouring cells inside the field is caught. The target is
	  checked first, then the other preys in index order; a hunter helps catch at most one prey per step. Caught preys leave the
	  field and the episode ends when the target is caught;
	- hunter rewards: `catch_reward` for the hunters that caught the target, else `catch_reward / max_steps` for the hunters next to
	  the live target, 0 otherwise (0 for all hunters on a timeout step in which the target was not caught);
	- spawning: hunters, then preys, one at a time on uniformly random free cells whose neighbouring cells are free; preys also need
	  at least `n_catch` neighbouring cells inside the field (so they can be caught where they spawn);
	- preys: idle ones stay, random ones take a uniformly random action, greedy ones a uniformly random action that does not
	  decrease their Euclidean distance to the closest hunter (moves clipped to the field).

Observations of each hunter:
	- grid (default, for CNN models): channels-last (2*sight+1, 2*sight+1, 4) window centred on the hunter over the layers hunters,
	  live preys, free cells inside the field and live target;
	- vector: [own row, col, other hunters' row, col in index order, each prey's row, col, alive (-1, -1, 0 once caught),
	  target row, col (-1, -1 once caught)].
`goal_obs` gives the same observations with another prey as the target (for the legibility reward).

Fixes with respect to the NumPy environment: vector observations work; the free-cells layer only marks cells inside the field;
observations are channels-last as Flax convolutions expect (the NumPy trainers reshape (4, W, W) into (W, W, 4), scrambling the
channels); preys other than the target can be caught; adjacency only counts cells inside the field (the NumPy env counts the
prey's own cell at the borders) and catches use the positions after moving; a target caught on the timeout step is rewarded; the
target layer is empty once the target is caught; greedy preys clip their moves to the field; every prey's spawn cell is checked;
`step` takes one action per hunter and per prey, so actions never shift when a prey is caught.
"""

import jax
import jax.numpy as jnp
import numpy as np

from enum import IntEnum
from flax import struct
from typing import Sequence, Tuple, Union


class Action(IntEnum):
	UP = 0
	DOWN = 1
	LEFT = 2
	RIGHT = 3
	STAY = 4


class PreyType(IntEnum):
	IDLE = 0
	GREEDY = 1
	RANDOM = 2


PREY_TYPES = {'idle': PreyType.IDLE, 'greedy': PreyType.GREEDY, 'random': PreyType.RANDOM}

# (row, col) displacement for each action, indexed by Action value
ACTION_DELTAS = np.array([[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]], dtype=np.int32)
# The four neighbouring cells
ADJ_DELTAS = ACTION_DELTAS[:4]


@struct.dataclass
class PursuitState:
	hunter_pos: jax.Array		# (n_hunters, 2) int32
	prey_pos: jax.Array			# (n_preys, 2) int32, a caught prey keeps its last position
	prey_alive: jax.Array		# (n_preys,) bool
	target: jax.Array			# () int32, index of the target prey
	reset_target: jax.Array		# () int32, target used by auto-reset (-1 draws a random one at each reset)
	timestep: jax.Array			# () int32


class PursuitJax(object):
	"""
	Target Pursuit in pure JAX.

	:param n_hunters:			number of hunters
	:param prey_types:			type of each prey: PreyType values or 'idle' / 'greedy' / 'random'
	:param field_size:			(rows, cols)
	:param sight:				radius of the grid observation window (the trainers use the field length)
	:param n_catch:				number of neighbouring hunters needed to catch a prey (1 to 4)
	:param max_steps:			an episode times out when the timestep goes over max_steps (as in the original env)
	:param catch_reward:		reward for catching the target (the trainers default to 5.0, the original env to 1.0)
	:param grid_observation:	grid observations (default) or vector observations
	"""

	def __init__(self, n_hunters: int, prey_types: Sequence[Union[int, str]], field_size: Tuple[int, int], sight: int, n_catch: int = 4,
	             max_steps: int = 250, catch_reward: float = 1.0, grid_observation: bool = True):

		self._n_hunters = int(n_hunters)
		self._prey_types = np.array([PREY_TYPES[t] if isinstance(t, str) else PreyType(t) for t in prey_types], dtype=np.int32)
		self._n_preys = len(self._prey_types)
		self._field_size = (int(field_size[0]), int(field_size[1]))
		self._sight = int(sight)
		self._n_catch = int(n_catch)
		self._max_steps = int(max_steps)
		self._catch_reward = float(catch_reward)
		self._touch_reward = float(catch_reward) / self._max_steps
		self._grid_observation = bool(grid_observation)

		rows, cols = self._field_size
		if self._n_hunters < 1 or self._n_preys < 1:
			raise ValueError('There must be at least one hunter and one prey')
		if self._sight < 1:
			raise ValueError('Sight must be at least 1')
		if not 1 <= self._n_catch <= 4:
			raise ValueError('n_catch must be between 1 and 4, got %d' % self._n_catch)
		if rows * cols < self._n_hunters + self._n_preys:
			raise ValueError('Not enough cells to spawn the hunters and preys')

		cells = np.stack(np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij'), axis=-1).reshape(-1, 2)
		neighbours = cells[:, None, :] + ADJ_DELTAS[None, :, :]
		inside = (neighbours[..., 0] >= 0) & (neighbours[..., 0] < rows) & (neighbours[..., 1] >= 0) & (neighbours[..., 1] < cols)
		if not np.any(inside.sum(axis=-1) >= self._n_catch):
			raise ValueError('No cell of the field has %d neighbouring cells' % self._n_catch)
		self._cells = jnp.asarray(cells, dtype=jnp.int32)
		self._cell_neighbours = jnp.asarray(np.where(inside, neighbours[..., 0] * cols + neighbours[..., 1], -1), dtype=jnp.int32)
		self._prey_cell_ok = jnp.asarray(inside.sum(axis=-1) >= self._n_catch)
		self._action_deltas = jnp.asarray(ACTION_DELTAS)
		self._adj_deltas = jnp.asarray(ADJ_DELTAS)
		self._prey_types_jnp = jnp.asarray(self._prey_types)

	###########################
	### GETTERS AND SETTERS ###
	###########################
	@property
	def n_hunters(self) -> int:
		return self._n_hunters

	@property
	def n_agents(self) -> int:
		"""Number of learning agents (the hunters), as the shared JAX trainers expect."""
		return self._n_hunters

	@property
	def n_preys(self) -> int:
		return self._n_preys

	@property
	def n_actions(self) -> int:
		return len(Action)

	@property
	def prey_types(self) -> np.ndarray:
		return self._prey_types.copy()

	@property
	def field_size(self) -> Tuple[int, int]:
		return self._field_size

	@property
	def sight(self) -> int:
		return self._sight

	@property
	def n_catch(self) -> int:
		return self._n_catch

	@property
	def max_steps(self) -> int:
		return self._max_steps

	@property
	def grid_observation(self) -> bool:
		return self._grid_observation

	@property
	def obs_shape(self) -> Tuple[int, ...]:
		"""Shape of each hunter's observation."""
		if self._grid_observation:
			return 2 * self._sight + 1, 2 * self._sight + 1, 4
		return 2 * self._n_hunters + 3 * self._n_preys + 2,

	#######################
	### UTILITY METHODS ###
	#######################
	def _clip(self, pos: jax.Array) -> jax.Array:
		rows, cols = self._field_size
		return jnp.stack([jnp.clip(pos[..., 0], 0, rows - 1), jnp.clip(pos[..., 1], 0, cols - 1)], axis=-1)

	def _adjacent(self, positions: jax.Array, centers: jax.Array) -> jax.Array:
		"""(n_centers, n_positions) mask of the positions on a neighbouring cell of each center (Manhattan distance 1)."""
		return jnp.abs(positions[None, :, :] - centers[:, None, :]).sum(axis=-1) == 1

	def _occupied_mask(self, positions: jax.Array, valid: jax.Array) -> jax.Array:
		"""(rows * cols,) mask of the cells holding a valid position."""
		cols = self._field_size[1]
		idx = positions[:, 0] * cols + positions[:, 1]
		return jnp.zeros(self._field_size[0] * cols, dtype=jnp.bool_).at[idx].max(valid)

	#####################
	### OBSERVATIONS ###
	#####################
	def _grid_obs(self, state: PursuitState, goal: jax.Array) -> jax.Array:
		s = self._sight
		rows, cols = self._field_size
		padded = (rows + 2 * s, cols + 2 * s)
		alive = state.prey_alive.astype(jnp.float32)
		hunter_layer = jnp.zeros(padded, dtype=jnp.float32).at[state.hunter_pos[:, 0] + s, state.hunter_pos[:, 1] + s].set(1.0)
		prey_layer = jnp.zeros(padded, dtype=jnp.float32).at[state.prey_pos[:, 0] + s, state.prey_pos[:, 1] + s].max(alive)
		free_layer = jnp.zeros(padded, dtype=jnp.float32).at[s:s + rows, s:s + cols].set(1.0)
		free_layer = free_layer.at[state.hunter_pos[:, 0] + s, state.hunter_pos[:, 1] + s].set(0.0)
		free_layer = free_layer.at[state.prey_pos[:, 0] + s, state.prey_pos[:, 1] + s].min(1.0 - alive)
		goal_pos = state.prey_pos[goal]
		target_layer = jnp.zeros(padded, dtype=jnp.float32).at[goal_pos[0] + s, goal_pos[1] + s].set(alive[goal])
		layers = jnp.stack([hunter_layer, prey_layer, free_layer, target_layer], axis=-1)
		window = 2 * s + 1
		return jax.vmap(lambda pos: jax.lax.dynamic_slice(layers, (pos[0], pos[1], 0), (window, window, 4)))(state.hunter_pos)

	def _vector_obs(self, state: PursuitState, goal: jax.Array) -> jax.Array:
		alive = state.prey_alive
		preys = jnp.concatenate([jnp.where(alive[:, None], state.prey_pos, -1), alive[:, None].astype(jnp.int32)], axis=-1).reshape(-1)
		goal_pos = jnp.where(alive[goal], state.prey_pos[goal], -1)
		all_obs = []
		for i in range(self._n_hunters):
			order = [i] + [j for j in range(self._n_hunters) if j != i]
			all_obs.append(jnp.concatenate([state.hunter_pos[jnp.array(order)].reshape(-1), preys, goal_pos]))
		return jnp.stack(all_obs).astype(jnp.float32)

	def goal_obs(self, state: PursuitState, goal) -> jax.Array:
		"""Observations of all hunters as if `goal` was the target, shape (n_hunters, *obs_shape)."""
		goal = jnp.asarray(goal, dtype=jnp.int32)
		return self._grid_obs(state, goal) if self._grid_observation else self._vector_obs(state, goal)

	def get_obs(self, state: PursuitState) -> jax.Array:
		"""Observations of all hunters for the current target, shape (n_hunters, *obs_shape)."""
		return self.goal_obs(state, state.target)

	def all_goals_obs(self, state: PursuitState) -> jax.Array:
		"""goal_obs for every prey, shape (n_preys, n_hunters, *obs_shape)."""
		return jax.vmap(lambda g: self.goal_obs(state, g))(jnp.arange(self._n_preys))

	#####################
	### PREY POLICIES ###
	#####################
	def greedy_candidates(self, state: PursuitState) -> jax.Array:
		"""(n_preys, n_actions) mask of the actions a greedy prey chooses from (never empty, STAY always qualifies)."""
		d2 = jnp.sum((state.prey_pos[:, None, :] - state.hunter_pos[None, :, :]) ** 2, axis=-1)
		closest_pos = state.hunter_pos[jnp.argmin(d2, axis=-1)]
		nxt = self._clip(state.prey_pos[:, None, :] + self._action_deltas[None, :, :])
		return jnp.sum((nxt - closest_pos[:, None, :]) ** 2, axis=-1) >= jnp.min(d2, axis=-1)[:, None]

	def prey_actions(self, key: jax.Array, state: PursuitState) -> jax.Array:
		"""Actions of all preys following their policies, shape (n_preys,)."""
		key_greedy, key_random = jax.random.split(key)
		gumbel = jax.random.gumbel(key_greedy, (self._n_preys, self.n_actions))
		greedy = jnp.argmax(jnp.where(self.greedy_candidates(state), gumbel, -jnp.inf), axis=-1).astype(jnp.int32)
		random = jax.random.randint(key_random, (self._n_preys,), 0, self.n_actions, dtype=jnp.int32)
		types = self._prey_types_jnp
		return jnp.where(types == PreyType.GREEDY, greedy, jnp.where(types == PreyType.RANDOM, random, jnp.int32(Action.STAY)))

	#####################
	### MAIN METHODS ###
	#####################
	def make_state(self, hunter_pos, prey_pos, target, prey_alive=None, timestep: int = 0, reset_target: int = -1) -> PursuitState:
		"""Build a state from explicit values."""
		prey_alive = np.ones(self._n_preys, dtype=bool) if prey_alive is None else prey_alive
		return PursuitState(hunter_pos=jnp.asarray(hunter_pos, dtype=jnp.int32).reshape(self._n_hunters, 2),
		                    prey_pos=jnp.asarray(prey_pos, dtype=jnp.int32).reshape(self._n_preys, 2),
		                    prey_alive=jnp.asarray(prey_alive, dtype=jnp.bool_).reshape(self._n_preys),
		                    target=jnp.asarray(target, dtype=jnp.int32), reset_target=jnp.asarray(reset_target, dtype=jnp.int32),
		                    timestep=jnp.asarray(timestep, dtype=jnp.int32))

	def reset(self, key: jax.Array, target=-1) -> Tuple[jax.Array, PursuitState]:
		"""
		Spawn the hunters, then the preys (see the module docstring; if no cell satisfies the rules, any free cell is used).
		`target` is the index of the target prey, -1 for a uniformly random one; it can be a traced value and is kept for auto-reset.
		"""
		n_hunters, n_preys = self._n_hunters, self._n_preys
		n_agents = n_hunters + n_preys
		key_target, key_pos = jax.random.split(key)
		keys = jax.random.split(key_pos, n_agents)
		reset_target = jnp.asarray(target, dtype=jnp.int32)
		target = jnp.where(reset_target < 0, jax.random.randint(key_target, (), 0, n_preys, dtype=jnp.int32), reset_target)

		positions = jnp.zeros((n_agents, 2), dtype=jnp.int32)
		placed = jnp.zeros(n_agents, dtype=jnp.bool_)
		for idx in range(n_agents):
			occupied = self._occupied_mask(positions, placed)
			neighbour_taken = jnp.any((self._cell_neighbours >= 0) & occupied[jnp.maximum(self._cell_neighbours, 0)], axis=-1)
			valid = ~occupied & ~neighbour_taken
			if idx >= n_hunters:
				valid = valid & self._prey_cell_ok
			gumbel = jax.random.gumbel(keys[idx], (self._cells.shape[0],))
			scores = jnp.where(valid, gumbel, jnp.where(occupied, -jnp.inf, gumbel - 1e6))
			positions = positions.at[idx].set(self._cells[jnp.argmax(scores)])
			placed = placed.at[idx].set(True)

		state = PursuitState(hunter_pos=positions[:n_hunters], prey_pos=positions[n_hunters:], prey_alive=jnp.ones(n_preys, dtype=jnp.bool_),
		                     target=target, reset_target=reset_target, timestep=jnp.int32(0))
		return self.get_obs(state), state

	def step(self, key: jax.Array, state: PursuitState, actions: jax.Array) -> Tuple[jax.Array, PursuitState, jax.Array, jax.Array, jax.Array]:
		"""
		Advance one timestep.

		:param actions:	(n_hunters,) hunter actions (preys follow their policies, drawn with key) or (n_hunters + n_preys,) actions of
		                hunters then preys (actions of caught preys are ignored)
		:return: observations (n_hunters, *obs_shape), new state, hunter rewards (n_hunters,), terminated (target caught), timeout
		"""
		n_hunters, n_preys = self._n_hunters, self._n_preys
		actions = jnp.asarray(actions, dtype=jnp.int32)
		if actions.shape[0] == n_hunters:
			actions = jnp.concatenate([actions, self.prey_actions(key, state)])
		elif actions.shape[0] != n_hunters + n_preys:
			raise ValueError('Expected %d or %d actions, got %d' % (n_hunters, n_hunters + n_preys, actions.shape[0]))

		# Simultaneous moves; colliding agents stay in place until no collision is left
		pos = jnp.concatenate([state.hunter_pos, state.prey_pos])
		alive = jnp.concatenate([jnp.ones(n_hunters, dtype=jnp.bool_), state.prey_alive])
		nxt = jnp.where(alive[:, None], self._clip(pos + self._action_deltas[actions]), pos)

		def resolve(_, nxt_pos):
			same = jnp.all(nxt_pos[:, None, :] == nxt_pos[None, :, :], axis=-1) & alive[None, :]
			collided = alive & (same.sum(axis=-1) > 1)
			return jnp.where(collided[:, None], pos, nxt_pos)

		nxt = jax.lax.fori_loop(0, pos.shape[0], resolve, nxt)
		hunter_pos, prey_pos = nxt[:n_hunters], nxt[n_hunters:]

		# Catches after moving: target first, then the other preys; each hunter catches at most one prey
		target = state.target
		adjacent = self._adjacent(hunter_pos, prey_pos)
		order = jnp.concatenate([target[None], jnp.arange(n_preys)])

		def catch(carry, p):
			prey_alive, free_hunters, caught_by = carry
			catching = adjacent[p] & free_hunters
			caught = prey_alive[p] & (catching.sum() >= self._n_catch)
			return (prey_alive.at[p].set(prey_alive[p] & ~caught), free_hunters & ~(catching & caught),
			        jnp.where((p == target) & caught, catching, caught_by)), None

		(prey_alive, _, target_catchers), _ = jax.lax.scan(catch, (state.prey_alive, jnp.ones(n_hunters, dtype=jnp.bool_),
		                                                           jnp.zeros(n_hunters, dtype=jnp.bool_)), order)

		# Rewards
		timestep = state.timestep + 1
		timeout = timestep > self._max_steps
		target_caught = state.prey_alive[target] & ~prey_alive[target]
		touch = jnp.where(adjacent[target] & prey_alive[target] & ~timeout, self._touch_reward, 0.0)
		rewards = jnp.where(target_caught, jnp.where(target_catchers, self._catch_reward, 0.0), touch).astype(jnp.float32)

		new_state = state.replace(hunter_pos=hunter_pos, prey_pos=prey_pos, prey_alive=prey_alive, timestep=timestep)
		terminated = ~prey_alive[target]
		return self.get_obs(new_state), new_state, rewards, terminated, timeout

	def step_autoreset(self, key: jax.Array, state: PursuitState, actions: jax.Array):
		"""
		Step and, if the episode ended (terminated or timed out), reset with state.reset_target (-1: new random target).

		:return: obs (next policy input, from the new episode if it ended), new state, next_obs (true next observation, for
		         replay buffers), rewards, terminated, timeout
		"""
		key_step, key_reset = jax.random.split(key)
		next_obs, next_state, rewards, terminated, timeout = self.step(key_step, state, actions)
		reset_obs, reset_state = self.reset(key_reset, state.reset_target)
		done = terminated | timeout
		obs = jnp.where(done, reset_obs, next_obs)
		new_state = jax.tree_util.tree_map(lambda r, s: jnp.where(done, r, s), reset_state, next_state)
		return obs, new_state, next_obs, rewards, terminated, timeout

	def sample_actions(self, key: jax.Array) -> jax.Array:
		"""Uniformly random hunter actions."""
		return jax.random.randint(key, (self._n_hunters,), 0, self.n_actions, dtype=jnp.int32)

	def render_text(self, state: PursuitState) -> str:
		"""ASCII view of a (single, non-batched) state: digits hunters, T target prey, p other live preys."""
		rows, cols = self._field_size
		grid = [['.' for _ in range(cols)] for _ in range(rows)]
		alive = np.asarray(state.prey_alive)
		target = int(state.target)
		for p, (r, c) in enumerate(np.asarray(state.prey_pos).tolist()):
			if alive[p]:
				grid[r][c] = 'T' if p == target else 'p'
		for h, (r, c) in enumerate(np.asarray(state.hunter_pos).tolist()):
			grid[r][c] = str(h)
		return '\n'.join(' '.join(row) for row in grid) + '\nTimestep: %d' % int(state.timestep)
