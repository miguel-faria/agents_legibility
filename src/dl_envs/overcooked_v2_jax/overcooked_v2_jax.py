#! /usr/bin/env python
"""
Wrapper of JaxMARL's OvercookedV2 (jaxmarl.environments.overcooked_v2) with the interface of the repo's pure-JAX environments
(`dl_envs.pursuit_jax.PursuitJax`, `dl_envs.lb_foraging_jax.LBForagingJax`), so it can be used by the vectorised DQN trainers and the
legibility reward.

The goal of an episode is the recipe, given as an index into the environment's recipes: the layout's `possible_recipes` (e.g.
[[0, 0, 0], [1, 1, 1]] in the grounded-coordination layouts) or the custom list given as `recipes`, which replaces them in the wrapped
OvercookedV2 too (its random resets then only place dishes of those recipes). `reset(key, goal)` fixes it (-1 draws a uniformly random
one) and it does not change during the episode.

The environment is a stateless object holding only static configuration. The dynamic data lives in an `OvercookedV2JaxState` pytree,
and `reset` / `step` / `step_autoreset` are pure functions, so they can be wrapped in `jax.jit`, batched with `jax.vmap` and iterated
with `jax.lax.scan`.

Rules (those of OvercookedV2, see its source), with these choices:
	- the recipe is never resampled on delivery;
	- with `terminate_on_delivery` (default) the episode terminates at the first correct delivery, which is the success criterion;
	  otherwise it only ends by timeout, as in OvercookedV2;
	- the episode times out after `max_steps` steps;
	- agent rewards: the team reward of OvercookedV2 (DELIVERY_REWARD for a correct delivery, minus the cost of activating a button
	  recipe indicator) plus `shaped_reward_scale` times each agent's shaped reward (0 disables reward shaping). `step_split` and
	  `step_autoreset_split` return the team and the unweighted shaped rewards apart, for trainers that change the weight during training.

Observations (channels-last grids, OvercookedV2's default observation, (H, W, 25 + 5 * n_ingredients) or the agent's
(2 * view + 1, 2 * view + 1, ...) window with `agent_view_size`):
	- `informed_agents` lists the agents that can see the recipe. The recipe layers (the recipe indicators' contents) of the other
	  agents' observations are zeroed, so the only way they can learn the recipe is by watching their teammates. None (default)
	  keeps OvercookedV2's observations, where the recipe is hidden only by a limited `agent_view_size`.
	- `goal_obs(state, goal)` gives the observations as if `goal` was the recipe. By default it is not masked: the legibility reward
	  queries frozen per-recipe optimal models, which must see the recipe they are conditioned on (`masked=True` masks it).
"""

import dataclasses
import jax
import jax.numpy as jnp
import numpy as np

from flax import struct
from jaxmarl.environments.overcooked_v2 import OvercookedV2, overcooked_v2_layouts, Layout
from jaxmarl.environments.overcooked_v2.common import DynamicObject, OvercookedActionsEnum, StaticObject
from jaxmarl.environments.overcooked_v2.overcooked import State as OvercookedV2State
from typing import Optional, Sequence, Tuple, Union, List


Action = OvercookedActionsEnum		# right, down, left, up, stay, interact


def layout_ingredients(layout: Layout) -> List[int]:
	"""Ingredients with a pile in the layout (some layouts skip indices, e.g. demo_cook_wide has no ingredient 2)."""
	static = np.asarray(layout.static_objects)
	return sorted(set((static[static >= StaticObject.INGREDIENT_PILE_BASE] - StaticObject.INGREDIENT_PILE_BASE).tolist()))


def check_recipes(recipes: Sequence[Sequence[int]], ingredients: Sequence[int]) -> np.ndarray:
	"""
	Custom recipes as an (n_recipes, 3) int32 array. Raises ValueError if the list is empty, a recipe does not have 3 ingredients, an
	ingredient is not an integer in `ingredients` (those with a pile in the layout, layout_ingredients) or a recipe is repeated (the same
	ingredients in any order are the same dish).
	"""
	values = np.asarray(recipes)
	if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != 3:
		raise ValueError('Recipes must be a non-empty list of 3 ingredient indices each, got %s' % str(np.asarray(recipes).tolist()))
	if not np.issubdtype(values.dtype, np.integer) and not (np.issubdtype(values.dtype, np.floating) and np.all(values == np.round(values))):
		raise ValueError('Recipe ingredients must be integer indices, got %s' % str(values.tolist()))
	values = values.astype(np.int32)
	missing = sorted(set(values.flatten().tolist()) - set(int(i) for i in ingredients))
	if missing:
		raise ValueError('Recipes %s use ingredients %s, which have no pile in the layout (ingredients %s)'
		                 % (str(values.tolist()), missing, [int(i) for i in ingredients]))
	dishes = [tuple(sorted(recipe)) for recipe in values.tolist()]
	if len(set(dishes)) != len(dishes):
		raise ValueError('Recipes must be different dishes (the order of the ingredients does not matter), got %s' % str(values.tolist()))
	return values


@struct.dataclass
class OvercookedV2JaxState:
	env_state: OvercookedV2State	# OvercookedV2 state (its `recipe` is the encoding of recipes[goal], `step` the timestep)
	goal: jax.Array					# () int32, index of the recipe in the environment's recipes
	reset_goal: jax.Array			# () int32, goal used by auto-reset (-1 draws a random one at each reset)

	@property
	def timestep(self) -> jax.Array:
		return self.env_state.step


class OvercookedV2Jax(object):
	"""
	OvercookedV2 with recipes as goals, in the interface of the repo's pure-JAX environments.

	:param layout:						OvercookedV2 layout name (key of overcooked_v2_layouts) or Layout
	:param max_steps:					an episode times out after max_steps steps
	:param agent_view_size:				radius of each agent's observation window, None for the full grid
	:param informed_agents:				indices of the agents that see the recipe, None for all of them (OvercookedV2's observations)
	:param terminate_on_delivery:		terminate the episode at the first correct delivery
	:param shaped_reward_scale:			weight of OvercookedV2's shaped rewards in the agents' rewards (0 for sparse rewards)
	:param negative_rewards:			OvercookedV2's negative rewards for wrong deliveries and useless pot placements
	:param start_cooking_interaction:	pots start cooking only when an agent interacts with them (otherwise once full)
	:param random_agent_positions:		random agent positions (inside their room) and directions at reset
	:param random_reset:				random agent positions, inventories, pots and counters at reset
	:param recipes:						custom recipes replacing the layout's possible_recipes, a sequence of 3 ingredient indices each (each
										index below the layout's number of ingredients); None keeps the layout's
	"""

	def __init__(self, layout: Union[str, Layout], recipes: List[List[int]] = None, max_steps: int = 400, agent_view_size: Optional[int] = None,
	             informed_agents: Optional[Sequence[int]] = None, terminate_on_delivery: bool = True, shaped_reward_scale: float = 1.0,
	             negative_rewards: bool = False, start_cooking_interaction: bool = False, random_agent_positions: bool = False,
	             random_reset: bool = False):

		self._layout_name = layout if isinstance(layout, str) else 'custom'
		layout = overcooked_v2_layouts[layout] if isinstance(layout, str) else layout
		if recipes is not None:
			recipes = check_recipes(recipes, layout_ingredients(layout))
			# the wrapped environment gets the same recipes (OvercookedV2's random resets place dishes of its possible recipes)
			layout = dataclasses.replace(layout, possible_recipes=recipes.tolist())
		self._env = OvercookedV2(layout=layout, max_steps=max_steps, agent_view_size=agent_view_size, random_reset=random_reset,
		                         random_agent_positions=random_agent_positions, start_cooking_interaction=start_cooking_interaction,
		                         negative_rewards=negative_rewards, sample_recipe_on_delivery=False)
		self._layout = self._env.layout
		self._n_agents = self._env.num_agents
		self._max_steps = int(max_steps)
		self._agent_view_size = agent_view_size
		self._terminate_on_delivery = bool(terminate_on_delivery)
		self._shaped_reward_scale = float(shaped_reward_scale)

		self._recipes = np.array(self._layout.possible_recipes, dtype=np.int32)
		self._n_goals = self._recipes.shape[0]
		self._recipe_codes = jnp.asarray([int(DynamicObject.get_recipe_encoding(jnp.asarray(r))) for r in self._recipes], dtype=jnp.int32)

		if informed_agents is None:
			informed = np.ones(self._n_agents, dtype=bool)
		else:
			informed = np.zeros(self._n_agents, dtype=bool)
			for idx in informed_agents:
				if not 0 <= int(idx) < self._n_agents:
					raise ValueError('Informed agent %d does not exist, the layout has %d agents' % (int(idx), self._n_agents))
				informed[int(idx)] = True
		self._informed = informed
		self._informed_jnp = jnp.asarray(informed)

		# Channels of the default observation: agent (5 + n_ing + 2), other agents (5 + n_ing + 2), 6 static, n_ing ingredient piles,
		# n_ing + 2 ingredients on the grid, n_ing + 2 recipe, pot timer
		n_ing = self._layout.num_ingredients
		self._recipe_channels = (2 * (7 + n_ing) + 6 + n_ing + (n_ing + 2), n_ing + 2)
		recipe_mask = np.zeros(self.obs_shape[-1], dtype=bool)
		recipe_mask[self._recipe_channels[0]:self._recipe_channels[0] + self._recipe_channels[1]] = True
		self._recipe_channel_mask = jnp.asarray(recipe_mask)

	###########################
	### GETTERS AND SETTERS ###
	###########################
	@property
	def env(self) -> OvercookedV2:
		"""The wrapped OvercookedV2 environment."""
		return self._env

	@property
	def layout_name(self) -> str:
		return self._layout_name

	@property
	def n_agents(self) -> int:
		return self._n_agents

	@property
	def n_actions(self) -> int:
		return len(Action)

	@property
	def n_goals(self) -> int:
		"""Number of possible recipes."""
		return self._n_goals

	@property
	def recipes(self) -> np.ndarray:
		"""(n_goals, 3) ingredient indices of each recipe."""
		return self._recipes.copy()

	@property
	def informed_agents(self) -> np.ndarray:
		"""(n_agents,) mask of the agents that see the recipe."""
		return self._informed.copy()

	@property
	def recipe_channels(self) -> Tuple[int, int]:
		"""(first channel, number of channels) of the recipe layers in the observations."""
		return self._recipe_channels

	@property
	def max_steps(self) -> int:
		return self._max_steps

	@property
	def agent_view_size(self) -> Optional[int]:
		return self._agent_view_size

	@property
	def shaped_reward_scale(self) -> float:
		return self._shaped_reward_scale

	@property
	def random_agent_positions(self) -> bool:
		"""Whether resets draw random agent positions (inside their room) and directions."""
		return bool(self._env.random_agent_positions)

	@property
	def obs_shape(self) -> Tuple[int, ...]:
		"""Shape of each agent's observation."""
		return tuple(self._env.obs_shape)

	#####################
	### OBSERVATIONS ###
	#####################
	def _obs(self, env_state: OvercookedV2State, mask: jax.Array) -> jax.Array:
		obs_dict = self._env.get_obs(env_state)
		obs = jnp.stack([obs_dict['agent_%d' % i] for i in range(self._n_agents)]).astype(jnp.float32)
		hide = mask[:, None] & self._recipe_channel_mask[None, :]				# (n_agents, n_channels)
		return jnp.where(hide[:, None, None, :], 0.0, obs)

	def with_goal(self, state: OvercookedV2JaxState, goal) -> OvercookedV2JaxState:
		"""The same state with `goal` as the recipe (auto-resets still use state.reset_goal)."""
		goal = jnp.asarray(goal, dtype=jnp.int32)
		return state.replace(env_state=state.env_state.replace(recipe=self._recipe_codes[goal]), goal=goal)

	def goal_obs(self, state: OvercookedV2JaxState, goal, masked: bool = False) -> jax.Array:
		"""Observations of all agents as if `goal` was the recipe, shape (n_agents, *obs_shape); unmasked unless masked=True."""
		goal = jnp.asarray(goal, dtype=jnp.int32)
		mask = ~self._informed_jnp if masked else jnp.zeros(self._n_agents, dtype=jnp.bool_)
		return self._obs(state.env_state.replace(recipe=self._recipe_codes[goal]), mask)

	def get_obs(self, state: OvercookedV2JaxState) -> jax.Array:
		"""Policy observations of all agents (recipe hidden from the uninformed ones), shape (n_agents, *obs_shape)."""
		return self._obs(state.env_state, ~self._informed_jnp)

	def all_goals_obs(self, state: OvercookedV2JaxState, masked: bool = False) -> jax.Array:
		"""goal_obs for every recipe, shape (n_goals, n_agents, *obs_shape)."""
		return jax.vmap(lambda g: self.goal_obs(state, g, masked))(jnp.arange(self._n_goals))

	#####################
	### MAIN METHODS ###
	#####################
	def reset(self, key: jax.Array, goal=-1) -> Tuple[jax.Array, OvercookedV2JaxState]:
		"""
		Reset OvercookedV2 and set the recipe to possible_recipes[goal]; -1 draws a uniformly random one. `goal` can be a traced value and
		is kept for auto-reset.
		"""
		key_goal, key_env = jax.random.split(key)
		reset_goal = jnp.asarray(goal, dtype=jnp.int32)
		goal = jnp.where(reset_goal < 0, jax.random.randint(key_goal, (), 0, self._n_goals, dtype=jnp.int32), reset_goal)
		_, env_state = self._env.reset(key_env)
		state = OvercookedV2JaxState(env_state=env_state.replace(recipe=self._recipe_codes[goal]), goal=goal, reset_goal=reset_goal)
		return self.get_obs(state), state

	def step_split(self, key: jax.Array, state: OvercookedV2JaxState,
	               actions: jax.Array) -> Tuple[jax.Array, OvercookedV2JaxState, jax.Array, jax.Array, jax.Array, jax.Array]:
		"""
		Advance one timestep, with the team and shaped rewards apart (for trainers that weigh the shaped rewards themselves).

		:param actions:	(n_agents,) actions (OvercookedActionsEnum values)
		:return: observations (n_agents, *obs_shape), new state, team rewards (n_agents,) (delivery reward minus button indicator costs, the
		         same for every agent), unweighted shaped rewards (n_agents,), terminated (correct delivery, with terminate_on_delivery), timeout
		"""
		actions = jnp.asarray(actions, dtype=jnp.int32)
		if actions.shape != (self._n_agents,):
			raise ValueError('Expected %d actions, got shape %s' % (self._n_agents, actions.shape))
		_, env_state, rewards, dones, infos = self._env.step_env(key, state.env_state, {'agent_%d' % i: actions[i] for i in range(self._n_agents)})
		team_rewards = jnp.full((self._n_agents,), rewards['agent_0'], dtype=jnp.float32)
		shaped = jnp.stack([infos['shaped_reward']['agent_%d' % i] for i in range(self._n_agents)]).astype(jnp.float32)
		terminated = env_state.new_correct_delivery & self._terminate_on_delivery
		timeout = env_state.step >= self._max_steps
		new_state = state.replace(env_state=env_state)
		return self.get_obs(new_state), new_state, team_rewards, shaped, terminated, timeout

	def step(self, key: jax.Array, state: OvercookedV2JaxState,
	         actions: jax.Array) -> Tuple[jax.Array, OvercookedV2JaxState, jax.Array, jax.Array, jax.Array]:
		"""
		Advance one timestep.

		:param actions:	(n_agents,) actions (OvercookedActionsEnum values)
		:return: observations (n_agents, *obs_shape), new state, agent rewards (n_agents,) (team reward + shaped_reward_scale * shaped
		         reward), terminated (correct delivery, with terminate_on_delivery), timeout
		"""
		obs, new_state, team_rewards, shaped, terminated, timeout = self.step_split(key, state, actions)
		return obs, new_state, team_rewards + self._shaped_reward_scale * shaped, terminated, timeout

	def _autoreset(self, key_reset: jax.Array, state: OvercookedV2JaxState, next_obs: jax.Array, next_state: OvercookedV2JaxState, done: jax.Array):
		reset_obs, reset_state = self.reset(key_reset, state.reset_goal)
		obs = jnp.where(done, reset_obs, next_obs)
		new_state = jax.tree_util.tree_map(lambda r, s: jnp.where(done, r, s), reset_state, next_state)
		return obs, new_state

	def step_autoreset(self, key: jax.Array, state: OvercookedV2JaxState, actions: jax.Array):
		"""
		Step and, if the episode ended (terminated or timed out), reset with state.reset_goal (-1: new random recipe).

		:return: obs (next policy input, from the new episode if it ended), new state, next_obs (true next observation, for replay
		         buffers), rewards, terminated, timeout
		"""
		key_step, key_reset = jax.random.split(key)
		next_obs, next_state, rewards, terminated, timeout = self.step(key_step, state, actions)
		obs, new_state = self._autoreset(key_reset, state, next_obs, next_state, terminated | timeout)
		return obs, new_state, next_obs, rewards, terminated, timeout

	def step_autoreset_split(self, key: jax.Array, state: OvercookedV2JaxState, actions: jax.Array):
		"""step_autoreset with the team and shaped rewards apart: obs, new state, next_obs, team rewards, shaped rewards, terminated, timeout."""
		key_step, key_reset = jax.random.split(key)
		next_obs, next_state, team_rewards, shaped, terminated, timeout = self.step_split(key_step, state, actions)
		obs, new_state = self._autoreset(key_reset, state, next_obs, next_state, terminated | timeout)
		return obs, new_state, next_obs, team_rewards, shaped, terminated, timeout

	def sample_actions(self, key: jax.Array) -> jax.Array:
		"""Uniformly random actions."""
		return jax.random.randint(key, (self._n_agents,), 0, self.n_actions, dtype=jnp.int32)

	def render_text(self, state: OvercookedV2JaxState) -> str:
		"""ASCII view of a (single, non-batched) state: the layout symbols, agents as their facing arrow (<, >, ^, v) and their index."""
		static = np.asarray(state.env_state.grid[:, :, 0])
		symbols = {StaticObject.EMPTY: ' ', StaticObject.WALL: 'W', StaticObject.GOAL: 'X', StaticObject.POT: 'P',
		           StaticObject.RECIPE_INDICATOR: 'R', StaticObject.BUTTON_RECIPE_INDICATOR: 'L', StaticObject.PLATE_PILE: 'B'}
		rows = [[symbols.get(int(c), str(int(c) - StaticObject.INGREDIENT_PILE_BASE)) for c in row] for row in static]
		rows = [[c + ' ' for c in row] for row in rows]
		dir_chars = ['^', 'v', '>', '<']
		agents = state.env_state.agents
		for i, (x, y, d) in enumerate(zip(np.asarray(agents.pos.x).tolist(), np.asarray(agents.pos.y).tolist(), np.asarray(agents.dir).tolist())):
			rows[y][x] = dir_chars[d] + str(i)
		recipe = self._recipes[int(state.goal)].tolist()
		return '\n'.join(''.join(row) for row in rows) + '\nRecipe %d %s, timestep: %d' % (int(state.goal), recipe, int(state.timestep))
