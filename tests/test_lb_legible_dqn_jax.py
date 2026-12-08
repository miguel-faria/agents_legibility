#! /usr/bin/env python
"""Unit tests for the legible building blocks of src/trainers/lb_jax_legible_common.py (JAX legible LB-Foraging trainers)."""

import tempfile
import logging
import unittest
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax

from pathlib import Path
from flax.training.train_state import TrainState
from dl_algos.dqn import DQNetwork
from dl_envs.lb_foraging_jax import LBForagingJax
from trainers import lb_jax_common as common
from trainers import lb_jax_legible_common as legible


FOOD_LOCS_6X6 = [(0, 0), (0, 5), (1, 2), (1, 3), (3, 4), (4, 2), (5, 0), (5, 5)]


def v2_legible_reward(goal_q, actions, objective, spawned, rewards, terminated, n_leg, beta, temp, gamma, reward_type, n_goals):
	"""train_lb_legible_dqn_v2.py's legible reward loop, with numpy."""
	goals = [g for g in range(len(spawned)) if spawned[g]]
	out = np.zeros(n_leg)
	for a_idx in range(n_leg):
		if n_goals > 1:
			act = actions[a_idx]
			act_q_vals = np.array([np.exp(beta * (goal_q[g, a_idx, act] - goal_q[g, a_idx].mean()) / temp) for g in goals])
			ratio = act_q_vals[goals.index(objective)] / act_q_vals.sum()
			if reward_type == 'reward':
				out[a_idx] = ratio * max(rewards[a_idx], 1e-3)
			elif reward_type == 'q_vals':
				out[a_idx] = ratio * goal_q[objective, a_idx, act]
			elif reward_type == 'info':
				out[a_idx] = ratio + rewards[a_idx]
			else:
				out[a_idx] = ratio
		else:
			out[a_idx] = rewards[a_idx]
	return out / (1 - gamma) if terminated else out


class TestLegibleReward(unittest.TestCase):

	def test_matches_v2_formula(self):
		rng = np.random.default_rng(0)
		for reward_type in legible.LEGIBLE_REWARDS:
			for terminated in (False, True):
				for n_leg in (1, 2):
					with self.subTest(reward_type=reward_type, terminated=terminated, n_leg=n_leg):
						goal_q = rng.normal(size=(8, 3, 6)).astype(np.float32)
						spawned = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=bool)
						actions = rng.integers(0, 6, 3)
						rewards = np.array([0.0, 5.0, 0.002], np.float32)
						expected = v2_legible_reward(goal_q, actions, 3, spawned, rewards, terminated, n_leg, 0.9, 0.5, 0.95, reward_type, 4)
						got = legible.legible_rewards(jnp.asarray(goal_q), jnp.asarray(actions), jnp.int32(3), jnp.asarray(spawned), jnp.asarray(rewards),
						                              jnp.bool_(terminated), n_leg, 0.9, 0.5, 0.95, reward_type, True)
						np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5)

	def test_single_goal_uses_env_reward(self):
		rewards = np.array([0.5, 5.0], np.float32)
		got = legible.legible_rewards(jnp.zeros((8, 2, 6)), jnp.zeros(2, jnp.int32), jnp.int32(0), jnp.zeros(8, bool).at[0].set(True), jnp.asarray(rewards),
		                              jnp.bool_(True), 1, 0.9, 0.5, 0.9, 'q_vals', False)
		np.testing.assert_allclose(np.asarray(got), [5.0], rtol=1e-6)


class TestGoalObservations(unittest.TestCase):

	def check(self, obs_layout, grid):
		env = LBForagingJax(2, 1, (6, 6), FOOD_LOCS_6X6, 6, 30, True, 2, grid_observation=grid, obs_layout=obs_layout)
		goal_observations = jax.jit(legible.make_goal_observations(env))
		obs, state = env.reset(jax.random.PRNGKey(3), 2, 4)
		at_reset = goal_observations(state)
		self.assertEqual(at_reset.shape, (env.n_foods, env.n_agents, *env.obs_shape))
		np.testing.assert_array_equal(np.asarray(at_reset[2]), np.asarray(obs))
		next_obs, next_state, *_ = env.step(jax.random.PRNGKey(4), state, jnp.array([1, 2]))
		after_step = goal_observations(next_state)
		np.testing.assert_array_equal(np.asarray(after_step[2]), np.asarray(next_obs))
		for goal in (0, 5):
			np.testing.assert_array_equal(np.asarray(after_step[goal]), np.asarray(env.get_obs(next_state.replace(objective=jnp.int32(goal)))))
		return at_reset, after_step

	def test_legacy_fixed_and_grid(self):
		for obs_layout in ('legacy', 'fixed'):
			for grid in (False, True):
				with self.subTest(obs_layout=obs_layout, grid=grid):
					at_reset, after_step = self.check(obs_layout, grid)
					# the target changes the observation
					self.assertFalse(np.array_equal(np.asarray(after_step[0]), np.asarray(after_step[5])))


class TestLegibleLossAndModels(unittest.TestCase):

	def setUp(self):
		self.env = LBForagingJax(2, 1, (6, 6), FOOD_LOCS_6X6, 6, 30, True, 2)
		self.dqn_args = (self.env.n_actions, 2, nn.relu, [16, 16], 0.9, False, False, False, None)
		self.q_network = DQNetwork(*self.dqn_args).q_network
		self.q_values = common.make_q_values(self.q_network, self.env.obs_shape, None)
		self.params = common.init_q_params(self.q_network, jnp.zeros(self.env.obs_shape), None)

	def test_vdn_loss_uses_optimal_values_for_teammates(self):
		with jax.default_matmul_precision('highest'):
			batch, n_agents, gamma = 6, 3, 0.9
			rng = np.random.default_rng(1)
			obs = jnp.asarray(rng.integers(-3, 3, (batch, n_agents, *self.env.obs_shape)), jnp.int8)
			next_obs = jnp.asarray(rng.integers(-3, 3, (batch, n_agents, *self.env.obs_shape)), jnp.int8)
			buffer = legible.init_legible_buffer(batch, n_agents, self.env.obs_shape, jnp.int8)
			actions = jnp.asarray(rng.integers(0, 6, (batch, n_agents)), jnp.int32)
			rewards = jnp.asarray(rng.normal(size=(batch, n_agents)), jnp.float32)
			dones = jnp.asarray(rng.integers(0, 2, batch).astype(bool))
			opt_q = jnp.asarray(rng.normal(size=(batch, n_agents)), jnp.float32)
			opt_next_v = jnp.asarray(rng.normal(size=(batch, n_agents)), jnp.float32)
			buffer = legible.legible_buffer_add(buffer, jax.random.PRNGKey(0), obs, next_obs, actions, rewards, dones, opt_q, opt_next_v, False)
			target = jax.tree_util.tree_map(lambda x: x + 0.01, self.params)
			q_state = TrainState.create(apply_fn=self.q_network.apply, params=self.params, tx=optax.sgd(0.0))
			update = legible.make_legible_update(self.q_values, gamma, True, False, 64, n_agents, 1)
			_, loss = update(q_state, target, buffer, jax.random.PRNGKey(5))

			# The batch samples rows with replacement: recompute the expected loss on the same rows
			idx = np.asarray(jax.random.randint(jax.random.PRNGKey(5), (64,), 0, batch))
			q_online = np.asarray(self.q_values(self.params, obs.astype(jnp.float32)))
			next_target = np.asarray(self.q_values(target, next_obs.astype(jnp.float32))).max(axis=-1)
			expected = 0.0
			for i in idx:
				q_tot = q_online[i, 0, int(actions[i, 0])] + float(opt_q[i, 1:].sum())
				next_v = np.concatenate([[next_target[i, 0]], np.asarray(opt_next_v[i, 1:])])
				y_tot = float((np.asarray(rewards[i]) + gamma * (1 - float(dones[i])) * next_v).sum())
				expected += (q_tot - y_tot) ** 2 / len(idx)
			self.assertAlmostEqual(float(loss), expected, places=3)

	def test_load_optimal_params(self):
		logger = logging.getLogger('test_lb_legible_dqn_jax')
		with tempfile.TemporaryDirectory() as tmp:
			tmp = Path(tmp)
			with self.assertRaises(FileNotFoundError):
				legible.load_optimal_params(tmp, FOOD_LOCS_6X6, self.params, False)
			models = []
			for i, loc in enumerate(FOOD_LOCS_6X6):
				agent = DQNetwork(*self.dqn_args)
				agent.init_network_states(i, np.zeros(self.env.obs_shape), 1e-3)
				common.save_model(agent, 'food_%dx%d' % loc, tmp, logger)
				models.append(agent.online_state.params)
			stacked = legible.load_optimal_params(tmp, FOOD_LOCS_6X6, self.params, False)
			obs = jnp.ones(self.env.obs_shape)
			for i in (0, 7):
				np.testing.assert_allclose(np.asarray(self.q_values(jax.tree_util.tree_map(lambda x: x[i], stacked), obs)),
				                           np.asarray(self.q_values(models[i], obs)), rtol=1e-6)
			with self.assertRaises(FileNotFoundError):
				legible.load_optimal_params(tmp, FOOD_LOCS_6X6, self.params, True)
			common.save_model(agent, legible.ALL_FOODS_MODEL, tmp, logger)
			all_foods = legible.load_optimal_params(tmp, FOOD_LOCS_6X6, self.params, True)
			np.testing.assert_allclose(np.asarray(self.q_values(all_foods, obs)), np.asarray(self.q_values(models[-1], obs)), rtol=1e-6)


class TestLegibleTraining(unittest.TestCase):

	def test_train_and_evaluate(self):
		env = LBForagingJax(2, 1, (6, 6), FOOD_LOCS_6X6, 6, 30, True, 2)
		dqn_args = (env.n_actions, 2, nn.relu, [16, 16], 0.9, True, True, False, None)
		q_network = DQNetwork(*dqn_args).q_network
		q_values = common.make_q_values(q_network, env.obs_shape, None)
		logger = logging.getLogger('test_lb_legible_dqn_jax')
		template = common.init_q_params(q_network, jnp.zeros(env.obs_shape), None)
		for all_foods in (False, True):
			for use_vdn in (True, False):
				with self.subTest(all_foods=all_foods, use_vdn=use_vdn):
					opt_params = template if all_foods else jax.tree_util.tree_map(lambda x: jnp.stack([x] * env.n_foods), template)
					goal_q_fn, true_goal_q_fn = legible.make_optimal_q_fns(env, q_values, all_foods)
					update = legible.make_legible_update(q_values, 0.9, use_vdn, True, 16, 2, 1)
					eps_fn = lambda episodes, steps: common.eps_schedule('linear', 1.0, 0.05, 0.75, episodes, 20)
					chunk = legible.make_legible_train_chunk(env, q_values, goal_q_fn, true_goal_q_fn, update, 4, 40, 1, 32, 1, 5, 0.1, eps_fn, False, 1, 0.9,
					                                         0.5, 0.9, 'q_vals', True, all_foods)
					agent = DQNetwork(*dqn_args)
					legible.train_legible_model(env, agent, q_network, chunk, opt_params, 3, 3, 12, 500, jnp.int8, 1e-3, optax.adam(1e-3), 4, 0, logger, None,
					                            random_objective=all_foods)
					self.assertGreater(int(agent.online_state.step), 0)
					evaluate = common.make_evaluate_policy(env, legible.make_legible_act(q_values, true_goal_q_fn, 2, 1), 10, random_objective=all_foods)
					success, length, returns, objectives = evaluate((agent.online_state.params, opt_params), jax.random.PRNGKey(0), jnp.int32(3), jnp.int32(3))
					self.assertEqual(success.shape, (10,))
					if all_foods:
						self.assertGreater(len(set(np.asarray(objectives).tolist())), 1)
					else:
						self.assertTrue(np.all(np.asarray(objectives) == 3))


if __name__ == '__main__':
	unittest.main()
