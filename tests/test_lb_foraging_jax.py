#! /usr/bin/env python
"""Unit tests for the pure-JAX LB-Foraging environment: equivalence with FoodCOOPLBForaging and vmap/scan usage."""

import unittest
import numpy as np
import jax
import jax.numpy as jnp

from dl_envs.lb_foraging.lb_foraging_coop import FoodCOOPLBForaging
from dl_envs.lb_foraging_jax import LBForagingJax, Action


FOOD_LOCS_6X6 = [(0, 0), (0, 5), (1, 2), (1, 3), (3, 4), (4, 2), (5, 0), (5, 5)]


def mirror_state(jax_env: LBForagingJax, env: FoodCOOPLBForaging, food_locs):
	"""Build a JAX state equal to the current state of the original environment."""
	food_lvl = np.zeros(len(food_locs), dtype=np.int32)
	food_active = np.zeros(len(food_locs), dtype=bool)
	for food in env.foods:
		idx = food_locs.index(tuple(int(x) for x in food.position))
		food_lvl[idx] = food.level
		food_active[idx] = not food.picked
	return jax_env.make_state(agent_pos=[p.position for p in env.players], agent_lvl=[p.level for p in env.players], food_lvl=food_lvl,
	                          food_active=food_active, objective=food_locs.index(tuple(env.obj_food)), timestep=env.timestep)


def guided_actions(env: FoodCOOPLBForaging, rng: np.random.Generator) -> np.ndarray:
	"""Random actions mixed with moves towards the target food and loads next to it, so that all reward cases happen."""
	obj = np.array(env.obj_food)
	actions = []
	for player in env.players:
		diff = obj - np.array(player.position)
		u = rng.random()
		if np.abs(diff).sum() == 1:
			action = Action.LOAD if u < 0.7 else rng.integers(0, 6)
		elif u < 0.6:
			if abs(diff[0]) >= abs(diff[1]):
				action = Action.SOUTH if diff[0] > 0 else Action.NORTH
			else:
				action = Action.EAST if diff[1] > 0 else Action.WEST
		elif u < 0.75:
			action = Action.LOAD
		else:
			action = rng.integers(0, 6)
		actions.append(int(action))
	return np.array(actions)


class TestEquivalenceWithOriginal(unittest.TestCase):

	def run_comparison(self, n_agents, player_level, field, sight, food_level, force_coop, n_spawn, grid, n_episodes=30, max_steps=40, seed=0,
	                   obs_layout='legacy'):
		food_locs = FOOD_LOCS_6X6
		rng = np.random.default_rng(seed)
		env = FoodCOOPLBForaging(n_agents, player_level, field, len(food_locs), sight, max_steps, force_coop, food_level, 1234 + seed, food_locs,
		                         use_encoding=True, agent_center=True, grid_observation=grid, obs_layout=obs_layout)
		jax_env = LBForagingJax(n_agents, player_level, field, food_locs, sight, max_steps, force_coop, food_level, agent_center=True, grid_observation=grid,
		                        obs_layout=obs_layout)
		if obs_layout == 'fixed' and not grid:
			# the observation space describes the observations returned on both reset and step
			self.assertEqual(env.observation_space[0].shape, jax_env.obs_shape)
		step_fn = jax.jit(jax_env.step)
		obs_fn = jax.jit(jax_env.get_obs, static_argnums=1)
		key = jax.random.PRNGKey(seed)
		n_terminated = 0
		n_wrong_picks = 0
		for ep in range(n_episodes):
			env.set_objective(food_locs[ep % len(food_locs)])
			env.food_spawn_pos = None
			env.n_food_spawn = 0
			env.spawn_food(n_spawn, food_level)
			obs, *_ = env.reset()
			state = mirror_state(jax_env, env, food_locs)
			np.testing.assert_array_equal(np.asarray(obs_fn(state, True)), np.asarray(obs, dtype=np.float32), err_msg='reset obs, episode %d' % ep)
			if obs_layout == 'fixed' and not grid:
				self.assertEqual(obs.shape, (n_agents, ) + jax_env.obs_shape)
			done = False
			while not done:
				actions = guided_actions(env, rng)
				n_foods_before = env.count_foods()
				obs, rewards, terminated, timeout, _ = env.step(actions)
				key, subkey = jax.random.split(key)
				j_obs, state, j_rewards, j_term, j_timeout = step_fn(subkey, state, jnp.asarray(actions))
				msg = 'episode %d, step %d, actions %s' % (ep, env.timestep, actions)
				np.testing.assert_array_equal(np.asarray(state.agent_pos), np.array([p.position for p in env.players]), err_msg=msg)
				np.testing.assert_array_equal(np.asarray(j_obs), np.asarray(obs, dtype=np.float32), err_msg=msg)
				np.testing.assert_allclose(np.asarray(j_rewards), np.asarray(rewards, dtype=np.float32), rtol=1e-6, atol=1e-7, err_msg=msg)
				self.assertEqual(bool(j_term), bool(terminated), msg)
				self.assertEqual(bool(j_timeout), bool(timeout), msg)
				if env.count_foods() < n_foods_before and not terminated:
					n_wrong_picks += 1
				n_terminated += int(terminated)
				done = terminated or timeout
		env.close()
		return n_terminated, n_wrong_picks

	def test_coop_vector_obs(self):
		n_term, n_wrong = self.run_comparison(n_agents=2, player_level=1, field=(6, 6), sight=6, food_level=2, force_coop=True, n_spawn=8, grid=False)
		self.assertGreater(n_term, 0)
		self.assertGreater(n_wrong, 0)

	def test_partial_spawn_limited_sight(self):
		n_term, _ = self.run_comparison(n_agents=2, player_level=1, field=(6, 6), sight=2, food_level=2, force_coop=True, n_spawn=3, grid=False, seed=1)
		self.assertGreater(n_term, 0)

	def test_mixed_levels_three_agents(self):
		n_term, _ = self.run_comparison(n_agents=3, player_level=2, field=(6, 6), sight=6, food_level=6, force_coop=False, n_spawn=5, grid=False, seed=2)
		self.assertGreaterEqual(n_term, 0)

	def test_single_food(self):
		self.run_comparison(n_agents=2, player_level=1, field=(6, 6), sight=6, food_level=2, force_coop=True, n_spawn=1, grid=False, seed=3)

	def test_grid_obs(self):
		n_term, _ = self.run_comparison(n_agents=2, player_level=1, field=(6, 6), sight=6, food_level=2, force_coop=True, n_spawn=4, grid=True, seed=4)
		self.assertGreater(n_term, 0)

	def test_grid_obs_mixed(self):
		self.run_comparison(n_agents=2, player_level=2, field=(6, 6), sight=3, food_level=3, force_coop=False, n_spawn=8, grid=True, seed=5, n_episodes=15)

	def test_fixed_layout_coop(self):
		n_term, n_wrong = self.run_comparison(n_agents=2, player_level=1, field=(6, 6), sight=6, food_level=2, force_coop=True, n_spawn=8, grid=False,
		                                      seed=6, obs_layout='fixed')
		self.assertGreater(n_term, 0)
		self.assertGreater(n_wrong, 0)

	def test_fixed_layout_food_level_not_players_sum(self):
		# food_level != max_player_level * n_agents: the legacy layout cannot be used here (reset and step sizes differ)
		n_term, _ = self.run_comparison(n_agents=2, player_level=1, field=(6, 6), sight=2, food_level=3, force_coop=True, n_spawn=3, grid=False,
		                                seed=7, obs_layout='fixed')
		self.assertGreaterEqual(n_term, 0)

	def test_fixed_layout_mixed_three_agents(self):
		self.run_comparison(n_agents=3, player_level=2, field=(6, 6), sight=6, food_level=6, force_coop=False, n_spawn=5, grid=False, seed=8,
		                    obs_layout='fixed')

	def test_fixed_layout_numpy_target_slot(self):
		env = FoodCOOPLBForaging(2, 1, (6, 6), 8, 6, 20, True, 3, 0, FOOD_LOCS_6X6, use_encoding=True, agent_center=True, obs_layout='fixed')
		env.set_objective((3, 4))
		env.spawn_players([1, 1], [(2, 2), (4, 4)])
		env.spawn_food(8, 3)
		obs = env.make_obs_dqn_array()[0]
		block = 3 + 3
		np.testing.assert_array_equal(obs[0, :block], [1, 2, 0, 0, 0, 1])		# target (3, 4) in slot 0, relative to agent 0 at (2, 2)
		np.testing.assert_array_equal(obs[0, block:2 * block], [-2, -2, 0, 0, 0, 1])	# food (0, 0) in slot 1
		np.testing.assert_array_equal(obs[0, 8 * block:8 * block + 4], [0, 0, 0, 1])		# agent 0 itself, level 1
		np.testing.assert_array_equal(obs[0, -2:], [1, 2])

	def test_invalid_layout(self):
		with self.assertRaises(ValueError):
			FoodCOOPLBForaging(2, 1, (6, 6), 8, 6, 20, True, 2, 0, FOOD_LOCS_6X6, use_encoding=True, obs_layout='other')


class TestJaxUsage(unittest.TestCase):

	def setUp(self):
		self.env = LBForagingJax(2, 1, (6, 6), FOOD_LOCS_6X6, 6, 20, True, 2)

	def test_reset_spawn(self):
		reset = jax.jit(jax.vmap(self.env.reset, in_axes=(0, None, None)))
		_, states = reset(jax.random.split(jax.random.PRNGKey(0), 256), 3, 4)
		active = np.asarray(states.food_active)
		self.assertTrue(np.all(active.sum(axis=1) == 4))
		self.assertTrue(np.all(active[:, 3]))
		pos = np.asarray(states.agent_pos)
		self.assertTrue(np.all(np.any(pos[:, 0] != pos[:, 1], axis=-1)))
		cells = pos[..., 0] * 6 + pos[..., 1]
		food_cells = np.array([r * 6 + c for r, c in FOOD_LOCS_6X6])
		for b in range(len(cells)):
			self.assertFalse(np.any(np.isin(cells[b], food_cells[active[b]])))

	def test_vmap_scan_autoreset(self):
		n_envs, n_steps = 32, 200
		env = self.env

		def rollout_step(carry, key):
			obs, states = carry
			k_act, k_env = jax.random.split(key)
			actions = jax.vmap(env.sample_actions)(jax.random.split(k_act, n_envs))
			obs, states, next_obs, rewards, term, timeout = jax.vmap(env.step_autoreset)(jax.random.split(k_env, n_envs), states, actions)
			return (obs, states), (rewards, term, timeout, states.timestep)

		key = jax.random.PRNGKey(1)
		obs, states = jax.vmap(env.reset, in_axes=(0, None, None))(jax.random.split(key, n_envs), 0, 8)
		(_, states), (rewards, term, timeout, timesteps) = jax.jit(lambda c, k: jax.lax.scan(rollout_step, c, k))(
				(obs, states), jax.random.split(key, n_steps))
		self.assertEqual(rewards.shape, (n_steps, n_envs, 2))
		timesteps = np.asarray(timesteps)
		done = np.asarray(term | timeout)
		# After an episode end the env restarts at timestep 0, otherwise the timestep increases by one
		np.testing.assert_array_equal(timesteps[done], 0)
		self.assertTrue(np.all(timesteps <= env.max_steps))
		self.assertTrue(np.any(np.asarray(timeout)))

	def test_fixed_layout(self):
		env = LBForagingJax(2, 1, (6, 6), FOOD_LOCS_6X6, 6, 20, True, 3, obs_layout='fixed')
		state = env.make_state(agent_pos=[(2, 2), (4, 4)], agent_lvl=[1, 1], food_lvl=[3] * 8, food_active=[True] * 8, objective=4)
		obs = np.asarray(env.get_obs(state))
		self.assertEqual(obs.shape, (2,) + env.obs_shape)
		block = 3 + 3
		# Target food (index 4, at (3, 4)) is in slot 0, relative to agent 0 at (2, 2)
		np.testing.assert_array_equal(obs[0, :block], [1, 2, 0, 0, 0, 1])
		np.testing.assert_array_equal(obs[0, -2:], [1, 2])
		# Food 0 (at (0, 0)) is in slot 1
		np.testing.assert_array_equal(obs[0, block:2 * block], [-2, -2, 0, 0, 0, 1])
		np.testing.assert_array_equal(np.asarray(env.get_obs(state, on_reset=True)), obs)

	def test_legacy_size_check(self):
		with self.assertRaises(ValueError):
			LBForagingJax(2, 1, (6, 6), FOOD_LOCS_6X6, 6, 20, True, 3, obs_layout='legacy')


if __name__ == '__main__':
	unittest.main()
