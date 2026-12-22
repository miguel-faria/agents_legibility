#! /usr/bin/env python
"""Unit tests for OvercookedV2Jax, the wrapper of JaxMARL's OvercookedV2 with recipes as goals: equivalence with OvercookedV2, recipe
masking, goal observations, delivery termination, timeouts, auto-reset and vmap/scan usage."""

import unittest
import numpy as np
import jax
import jax.numpy as jnp

from dl_envs.overcooked_v2_jax import OvercookedV2Jax, Action, check_recipes, layout_ingredients
from jaxmarl.environments.overcooked_v2.common import Direction, DynamicObject, StaticObject

LAYOUT = 'grounded_coord_simple'	# 2 agents, 3 ingredients, recipes [0, 0, 0] and [1, 1, 1], recipe indicators on both sides
DIR_VECS = {Direction.UP: (0, -1), Direction.DOWN: (0, 1), Direction.RIGHT: (1, 0), Direction.LEFT: (-1, 0)}


def inner_obs(env: OvercookedV2Jax, state) -> np.ndarray:
	obs = env.env.get_obs(state.env_state)
	return np.stack([np.asarray(obs['agent_%d' % i]) for i in range(env.n_agents)]).astype(np.float32)


def delivery_state(env: OvercookedV2Jax, state, agent: int, dish_goal: int):
	"""State with `agent` facing a delivery cell from an empty cell, holding the cooked, plated dish of recipe dish_goal."""
	static = np.asarray(state.env_state.grid[:, :, 0])
	h, w = static.shape
	others = {(int(x), int(y)) for i, (x, y) in enumerate(zip(np.asarray(state.env_state.agents.pos.x), np.asarray(state.env_state.agents.pos.y)))
	          if i != agent}
	for gy, gx in zip(*np.nonzero(static == StaticObject.GOAL)):
		for d, (dx, dy) in DIR_VECS.items():
			x, y = gx - dx, gy - dy
			if 0 <= x < w and 0 <= y < h and static[y, x] == StaticObject.EMPTY and (x, y) not in others:
				agents = state.env_state.agents
				dish = env._recipe_codes[dish_goal] | DynamicObject.PLATE | DynamicObject.COOKED
				agents = agents.replace(pos=agents.pos.replace(x=agents.pos.x.at[agent].set(x), y=agents.pos.y.at[agent].set(y)),
				                        dir=agents.dir.at[agent].set(int(d)), inventory=agents.inventory.at[agent].set(dish))
				return state.replace(env_state=state.env_state.replace(agents=agents))
	raise RuntimeError('No empty cell next to a delivery cell')


class OvercookedV2JaxTest(unittest.TestCase):

	def setUp(self):
		self.key = jax.random.PRNGKey(0)

	def test_shapes_and_goals(self):
		env = OvercookedV2Jax(LAYOUT)
		self.assertEqual(env.n_agents, 2)
		self.assertEqual(env.n_actions, 6)
		self.assertEqual(env.n_goals, 2)
		np.testing.assert_array_equal(env.recipes, [[0, 0, 0], [1, 1, 1]])
		self.assertEqual(env.obs_shape, (5, 8, 40))		# 25 + 5 * 3 ingredients
		self.assertEqual(env.recipe_channels, (34, 5))
		obs, state = env.reset(self.key, 0)
		self.assertEqual(obs.shape, (2, 5, 8, 40))
		self.assertEqual(env.all_goals_obs(state).shape, (2, 2, 5, 8, 40))
		view_env = OvercookedV2Jax(LAYOUT, agent_view_size=2)
		self.assertEqual(view_env.reset(self.key, 0)[0].shape, (2, 5, 5, 40))

	def test_reset_goal(self):
		env = OvercookedV2Jax(LAYOUT)
		for goal in range(env.n_goals):
			_, state = env.reset(self.key, goal)
			self.assertEqual(int(state.goal), goal)
			self.assertEqual(int(state.reset_goal), goal)
			self.assertEqual(int(state.env_state.recipe), int(DynamicObject.get_recipe_encoding(jnp.asarray(env.recipes[goal]))))
		goals = {int(env.reset(k, -1)[1].goal) for k in jax.random.split(self.key, 32)}
		self.assertEqual(goals, {0, 1})
		self.assertEqual(int(env.reset(self.key, -1)[1].reset_goal), -1)

	def test_obs_match_overcooked_when_all_informed(self):
		env = OvercookedV2Jax(LAYOUT)
		obs, state = env.reset(self.key, 1)
		np.testing.assert_array_equal(np.asarray(obs), inner_obs(env, state))

	def test_recipe_masking(self):
		env = OvercookedV2Jax(LAYOUT, informed_agents=[0])
		np.testing.assert_array_equal(env.informed_agents, [True, False])
		start, n = env.recipe_channels
		obs, state = env.reset(self.key, 1)
		full = inner_obs(env, state)
		obs = np.asarray(obs)
		np.testing.assert_array_equal(obs[0], full[0])
		self.assertGreater(np.abs(full[1, ..., start:start + n]).sum(), 0)		# the full grid shows the recipe indicators
		np.testing.assert_array_equal(obs[1, ..., start:start + n], 0)
		np.testing.assert_array_equal(np.delete(obs[1], np.s_[start:start + n], axis=-1), np.delete(full[1], np.s_[start:start + n], axis=-1))

	def test_goal_obs(self):
		env = OvercookedV2Jax(LAYOUT, informed_agents=[0])
		start, n = env.recipe_channels
		_, state = env.reset(self.key, 0)
		all_obs = np.asarray(env.all_goals_obs(state))
		for goal in range(env.n_goals):
			np.testing.assert_array_equal(all_obs[goal], np.asarray(env.goal_obs(state, goal)))
		# unmasked goal observations differ only in the recipe layers, for every agent (the optimal models must see the recipe)
		diff = np.abs(all_obs[0] - all_obs[1])
		self.assertGreater(diff[0, ..., start:start + n].sum(), 0)
		self.assertGreater(diff[1, ..., start:start + n].sum(), 0)
		np.testing.assert_array_equal(np.delete(diff, np.s_[start:start + n], axis=-1), 0)
		# the true goal's unmasked observations are OvercookedV2's
		np.testing.assert_array_equal(all_obs[0], inner_obs(env, state))
		# masked goal observations hide the recipe from the uninformed agent only
		masked = np.asarray(env.all_goals_obs(state, masked=True))
		np.testing.assert_array_equal(masked[0, 1], masked[1, 1])
		np.testing.assert_array_equal(masked[0, 0], all_obs[0, 0])
		np.testing.assert_array_equal(masked[0], np.asarray(env.get_obs(state)))

	def test_step_matches_overcooked(self):
		# random resets fill pots, counters and inventories, so random play gets shaped rewards
		env = OvercookedV2Jax(LAYOUT, informed_agents=[0], shaped_reward_scale=0.5, terminate_on_delivery=False, random_reset=True)
		_, state = env.reset(self.key, 1)
		step = jax.jit(env.step)
		inner_step = jax.jit(env.env.step_env)
		key = jax.random.PRNGKey(3)
		total_shaped = 0.0
		for _ in range(300):
			key, key_act, key_step = jax.random.split(key, 3)
			actions = env.sample_actions(key_act)
			obs, new_state, rewards, terminated, timeout = step(key_step, state, actions)
			_, inner_state, inner_rewards, _, infos = inner_step(key_step, state.env_state, {'agent_%d' % i: actions[i] for i in range(2)})
			jax.tree_util.tree_map(np.testing.assert_array_equal, new_state.env_state, inner_state)
			shaped = np.array([infos['shaped_reward']['agent_%d' % i] for i in range(2)])
			np.testing.assert_allclose(np.asarray(rewards), float(inner_rewards['agent_0']) + 0.5 * shaped, rtol=1e-6)
			np.testing.assert_array_equal(np.asarray(obs), np.asarray(env.get_obs(new_state)))
			self.assertFalse(bool(terminated))
			self.assertEqual(int(new_state.goal), 1)
			total_shaped += shaped.sum()
			state = new_state
		self.assertGreater(total_shaped, 0)		# random play gets some shaped reward, so the comparison is not trivial

	def test_step_split(self):
		"""step_split / step_autoreset_split return the team and unweighted shaped rewards whose weighted sum step / step_autoreset return."""
		env = OvercookedV2Jax(LAYOUT, shaped_reward_scale=0.25, random_reset=True, max_steps=30)
		self.assertEqual(env.shaped_reward_scale, 0.25)
		_, state = env.reset(self.key, 0)
		step, step_split = jax.jit(env.step), jax.jit(env.step_split)
		autoreset, autoreset_split = jax.jit(env.step_autoreset), jax.jit(env.step_autoreset_split)
		key = jax.random.PRNGKey(5)
		total_shaped, episodes_ended = 0.0, 0
		for _ in range(3000):		# until a shaped reward and an episode end have been seen
			key, key_act, key_step = jax.random.split(key, 3)
			actions = env.sample_actions(key_act)
			obs, new_state, rewards, terminated, timeout = step(key_step, state, actions)
			s_obs, s_state, team, shaped, s_terminated, s_timeout = step_split(key_step, state, actions)
			np.testing.assert_allclose(np.asarray(rewards), np.asarray(team + 0.25 * shaped), rtol=1e-6)
			np.testing.assert_array_equal(np.asarray(team), float(team[0]))		# the team reward is the same for every agent
			np.testing.assert_array_equal(np.asarray(obs), np.asarray(s_obs))
			self.assertEqual((bool(terminated), bool(timeout)), (bool(s_terminated), bool(s_timeout)))
			a_out, s_out = autoreset(key_step, state, actions), autoreset_split(key_step, state, actions)
			np.testing.assert_allclose(np.asarray(a_out[3]), np.asarray(s_out[3] + 0.25 * s_out[4]), rtol=1e-6)
			jax.tree_util.tree_map(np.testing.assert_array_equal, a_out[1], s_out[1])
			np.testing.assert_array_equal(np.asarray(a_out[2]), np.asarray(s_out[2]))
			total_shaped += float(shaped.sum())
			episodes_ended += int(terminated | timeout)
			state = a_out[1]
			if total_shaped > 0 and episodes_ended > 0:
				break
		self.assertGreater(total_shaped, 0)
		self.assertGreater(episodes_ended, 0)

	def test_correct_delivery_terminates(self):
		env = OvercookedV2Jax(LAYOUT, shaped_reward_scale=0.0)
		for goal in range(env.n_goals):
			_, state = env.reset(self.key, goal)
			state = delivery_state(env, state, 1, goal)
			_, new_state, rewards, terminated, timeout = env.step(self.key, state, jnp.array([Action.stay, Action.interact]))
			self.assertTrue(bool(terminated))
			self.assertFalse(bool(timeout))
			np.testing.assert_allclose(np.asarray(rewards), [20.0, 20.0])
			self.assertEqual(int(new_state.env_state.agents.inventory[1]), 0)
			self.assertEqual(int(new_state.goal), goal)			# the recipe is never resampled

	def test_wrong_delivery_does_not_terminate(self):
		env = OvercookedV2Jax(LAYOUT, shaped_reward_scale=0.0)
		_, state = env.reset(self.key, 0)
		state = delivery_state(env, state, 1, 1)
		_, _, rewards, terminated, _ = env.step(self.key, state, jnp.array([Action.stay, Action.interact]))
		self.assertFalse(bool(terminated))
		np.testing.assert_allclose(np.asarray(rewards), [0.0, 0.0])
		neg_env = OvercookedV2Jax(LAYOUT, shaped_reward_scale=0.0, negative_rewards=True)
		_, state = neg_env.reset(self.key, 0)
		state = delivery_state(neg_env, state, 1, 1)
		np.testing.assert_allclose(np.asarray(neg_env.step(self.key, state, jnp.array([Action.stay, Action.interact]))[2]), [-20.0, -20.0])

	def test_no_termination_without_terminate_on_delivery(self):
		env = OvercookedV2Jax(LAYOUT, terminate_on_delivery=False, shaped_reward_scale=0.0)
		_, state = env.reset(self.key, 0)
		state = delivery_state(env, state, 1, 0)
		_, _, rewards, terminated, _ = env.step(self.key, state, jnp.array([Action.stay, Action.interact]))
		self.assertFalse(bool(terminated))
		np.testing.assert_allclose(np.asarray(rewards), [20.0, 20.0])

	def test_timeout(self):
		env = OvercookedV2Jax(LAYOUT, max_steps=5)
		_, state = env.reset(self.key, 0)
		stay = jnp.array([Action.stay, Action.stay])
		for t in range(1, 6):
			_, state, _, terminated, timeout = env.step(self.key, state, stay)
			self.assertEqual(int(state.timestep), t)
			self.assertEqual(bool(timeout), t == 5)
			self.assertFalse(bool(terminated))

	def test_step_autoreset(self):
		env = OvercookedV2Jax(LAYOUT, informed_agents=[0])
		_, state = env.reset(self.key, 1)
		state = delivery_state(env, state, 1, 1)
		actions = jnp.array([Action.stay, Action.interact])
		next_obs_ref, *_ = env.step(jax.random.split(self.key)[0], state, actions)
		obs, new_state, next_obs, rewards, terminated, timeout = env.step_autoreset(self.key, state, actions)
		self.assertTrue(bool(terminated))
		np.testing.assert_array_equal(np.asarray(next_obs), np.asarray(next_obs_ref))
		self.assertEqual(int(new_state.timestep), 0)
		self.assertEqual(int(new_state.goal), 1)				# fixed reset goal is kept
		self.assertEqual(int(new_state.env_state.agents.inventory[1]), 0)
		np.testing.assert_array_equal(np.asarray(obs), np.asarray(env.get_obs(new_state)))
		# a random reset goal draws a new recipe at each reset
		_, state = env.reset(self.key, -1)
		goals = set()
		for k in jax.random.split(jax.random.PRNGKey(7), 16):
			goals.add(int(env.step_autoreset(k, delivery_state(env, state, 1, int(state.goal)), actions)[1].goal))
		self.assertEqual(goals, {0, 1})

	def test_vmap_scan(self):
		env = OvercookedV2Jax(LAYOUT, informed_agents=[0], max_steps=20)
		n_envs, n_steps = 4, 45
		obs, states = jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(self.key, n_envs), -1)
		self.assertEqual(obs.shape, (n_envs, 2) + env.obs_shape)

		def body(carry, key):
			states = carry
			key_act, key_step = jax.random.split(key)
			actions = jax.vmap(env.sample_actions)(jax.random.split(key_act, n_envs))
			obs, states, next_obs, rewards, terminated, timeout = jax.vmap(env.step_autoreset)(jax.random.split(key_step, n_envs), states, actions)
			return states, (rewards, terminated | timeout, states.timestep)

		states, (rewards, dones, timesteps) = jax.jit(lambda s, k: jax.lax.scan(body, s, jax.random.split(k, n_steps)))(states, self.key)
		self.assertEqual(rewards.shape, (n_steps, n_envs, 2))
		self.assertEqual(int(dones.sum()), 2 * n_envs)		# no delivery by chance in 45 random steps, so 2 timeouts per env
		self.assertTrue(np.all(np.asarray(timesteps) <= 20))

	def test_custom_recipes(self):
		"""Custom recipes are the goals, the recipe of the episode and the possible recipes of the wrapped OvercookedV2."""
		recipes = [[0, 0, 1], [0, 1, 2], [1, 1, 2]]
		env = OvercookedV2Jax(LAYOUT, recipes=recipes, shaped_reward_scale=0.0)
		self.assertEqual(env.n_goals, 3)
		np.testing.assert_array_equal(env.recipes, recipes)
		self.assertEqual(env.recipes.dtype, np.int32)
		np.testing.assert_array_equal(np.asarray(env.env.possible_recipes), recipes)
		self.assertEqual(env.obs_shape, OvercookedV2Jax(LAYOUT).obs_shape)
		for goal in range(env.n_goals):
			_, state = env.reset(self.key, goal)
			self.assertEqual(int(state.env_state.recipe), int(DynamicObject.get_recipe_encoding(jnp.asarray(recipes[goal]))))
			_, new_state, rewards, terminated, _ = env.step(self.key, delivery_state(env, state, 1, goal), jnp.array([Action.stay, Action.interact]))
			self.assertTrue(bool(terminated))
			np.testing.assert_allclose(np.asarray(rewards), [20.0, 20.0])
			self.assertEqual(int(new_state.goal), goal)
			# another recipe's dish is a wrong delivery
			_, _, _, terminated, _ = env.step(self.key, delivery_state(env, state, 1, (goal + 1) % 3), jnp.array([Action.stay, Action.interact]))
			self.assertFalse(bool(terminated))
		self.assertEqual({int(env.reset(k, -1)[1].goal) for k in jax.random.split(self.key, 48)}, {0, 1, 2})
		# random resets only place (plated) dishes of the custom recipes; pots get random ingredients
		random_env = OvercookedV2Jax(LAYOUT, recipes=recipes, random_reset=True)
		codes = {int(DynamicObject.get_recipe_encoding(jnp.asarray(r))) for r in recipes}
		ingredients_mask = ~(DynamicObject.PLATE | DynamicObject.COOKED)
		for k in jax.random.split(self.key, 16):
			env_state = random_env.reset(k, 0)[1].env_state
			for obj in np.concatenate([np.asarray(env_state.agents.inventory), np.asarray(env_state.grid[:, :, 1]).flatten()]):
				if int(obj) & DynamicObject.PLATE and int(obj) & DynamicObject.COOKED:
					self.assertIn(int(obj) & int(ingredients_mask), codes)
		# lists, tuples and integral floats are accepted; the default recipes are kept without the argument
		np.testing.assert_array_equal(OvercookedV2Jax(LAYOUT, recipes=((0, 0, 1), (1, 1, 1.0))).recipes, [[0, 0, 1], [1, 1, 1]])
		np.testing.assert_array_equal(np.asarray(OvercookedV2Jax(LAYOUT).env.possible_recipes), [[0, 0, 0], [1, 1, 1]])

	def test_invalid_custom_recipes(self):
		self.assertEqual(layout_ingredients(OvercookedV2Jax(LAYOUT).env.layout), [0, 1, 2])
		self.assertEqual(layout_ingredients(OvercookedV2Jax('demo_cook_wide').env.layout), [0, 1, 3])		# no pile of ingredient 2
		for recipes, message in (([], 'non-empty'), ([[0, 0]], 'non-empty'), ([[0, 0, 1, 1]], 'non-empty'), ([0, 0, 1], 'non-empty'),
		                         ([[0, 0, 0.5]], 'integer'), ([['0', '0', '1']], 'integer'), ([[0, 0, 3]], 'no pile'), ([[0, 0, -1]], 'no pile'),
		                         ([[0, 0, 1], [1, 0, 0]], 'different dishes')):
			with self.subTest(recipes=recipes), self.assertRaisesRegex(ValueError, message):
				OvercookedV2Jax(LAYOUT, recipes=recipes)
		with self.assertRaisesRegex(ValueError, 'no pile'):
			OvercookedV2Jax('demo_cook_wide', recipes=[[0, 1, 2]])
		np.testing.assert_array_equal(check_recipes([[0, 1, 3]], [0, 1, 3]), [[0, 1, 3]])

	def test_invalid_informed_agent(self):
		with self.assertRaises(ValueError):
			OvercookedV2Jax(LAYOUT, informed_agents=[2])

	def test_render_text(self):
		env = OvercookedV2Jax(LAYOUT)
		text = env.render_text(env.reset(self.key, 1)[1])
		self.assertIn('Recipe 1 [1, 1, 1]', text)
		self.assertEqual(len(text.split('\n')), 6)


if __name__ == '__main__':
	unittest.main()
