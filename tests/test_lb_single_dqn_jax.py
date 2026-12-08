#! /usr/bin/env python
"""Unit tests for the building blocks of src/trainers/train_lb_single_dqn_v2_jax.py."""

import sys
import tempfile
import logging
import unittest
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax

from pathlib import Path
from dl_algos.dqn import DQNetwork, EPS_TYPE
from dl_envs.lb_foraging_jax import LBForagingJax
from trainers import lb_jax_common as common

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src' / 'trainers'))
import train_lb_single_dqn_v2_jax as trainer


FOOD_LOCS_6X6 = [(0, 0), (0, 5), (1, 2), (1, 3), (3, 4), (4, 2), (5, 0), (5, 5)]


class TestBuffer(unittest.TestCase):

	def test_fifo_wraparound(self):
		buffer = trainer.init_buffer(5, 2, (3,), jnp.int8)
		key = jax.random.PRNGKey(0)
		for step in range(3):
			obs = jnp.full((2, 2, 3), step, jnp.float32)
			buffer = trainer.buffer_add(buffer, key, obs, obs + 1, jnp.full((2, 2), step), jnp.ones((2, 2)), jnp.array([False, True]), False)
		self.assertEqual(int(buffer.size), 5)
		self.assertEqual(int(buffer.pos), 1)
		np.testing.assert_array_equal(np.asarray(buffer.actions[:, 0]), [2, 0, 1, 1, 2])
		np.testing.assert_array_equal(np.asarray(buffer.dones), [1, 1, 0, 1, 0])
		self.assertEqual(buffer.observations.dtype, jnp.int8)

	def test_smart_add_keeps_size(self):
		buffer = trainer.init_buffer(4, 1, (1,), jnp.float32)
		for step in range(10):
			buffer = trainer.buffer_add(buffer, jax.random.PRNGKey(step), jnp.ones((2, 1, 1)), jnp.ones((2, 1, 1)), jnp.zeros((2, 1), jnp.int32),
			                            jnp.zeros((2, 1)), jnp.zeros(2, bool), True)
		self.assertEqual(int(buffer.size), 4)


class TestHelpers(unittest.TestCase):

	def test_eps_schedule_matches_dqnetwork(self):
		for eps_type in EPS_TYPE:
			for step in (0, 10, 500, 3000):
				expected = DQNetwork.eps_update(EPS_TYPE[eps_type], 1.0, 0.05, 0.75, step, 4000)
				self.assertAlmostEqual(float(trainer.eps_schedule(eps_type, 1.0, 0.05, 0.75, jnp.int32(step), 4000)), expected, places=5)

	def test_greedy_random_ties(self):
		q = jnp.tile(jnp.array([1.0, 3.0, 3.0, 0.0]), (2000, 1))
		actions = np.asarray(trainer.greedy_random_ties(jax.random.PRNGKey(0), q))
		self.assertTrue(set(np.unique(actions)) == {1, 2})
		self.assertGreater((actions == 1).mean(), 0.4)

	def test_vdn_loss_formula(self):
		dqn = DQNetwork(6, 1, nn.relu, [8], 0.9, use_ddqn=False)
		q_values = trainer.make_q_values(dqn.q_network, (5,), None)
		params = dqn.q_network.init(jax.random.PRNGKey(0), jnp.zeros(5))
		target = jax.tree_util.tree_map(lambda x: x * 0.5, params)
		key = jax.random.split(jax.random.PRNGKey(1), 5)
		obs, next_obs = jax.random.normal(key[0], (7, 2, 5)), jax.random.normal(key[1], (7, 2, 5))
		actions = jax.random.randint(key[2], (7, 2), 0, 6)
		rewards = jax.random.normal(key[3], (7, 2))
		dones = jnp.array([0, 1, 0, 0, 1, 0, 0], jnp.float32)
		# full-precision matmuls: on GPU the default (TF32) makes the batched and per-sample results differ by ~1e-4
		with jax.default_matmul_precision('highest'):
			loss = trainer.make_loss(q_values, 0.9, True, False)(params, target, obs, actions, next_obs, rewards, dones)
			expected = 0.0
			for b in range(7):
				q_tot, y_tot = 0.0, 0.0
				for a in range(2):
					q_tot += dqn.q_network.apply(params, obs[b, a])[actions[b, a]]
					y_tot += rewards[b, a] + 0.9 * (1 - dones[b]) * dqn.q_network.apply(target, next_obs[b, a]).max()
				expected += (q_tot - y_tot) ** 2 / 7
		self.assertAlmostEqual(float(loss), float(expected), places=4)


class TestEpsilon(unittest.TestCase):

	def test_step_schedule(self):
		# every type reaches final_eps after decay * eps_steps environment steps (5000 here); the number of episodes is ignored
		for eps_type, halfway in (('linear', 0.525), ('log', 1 / (1 + 19 * 0.5)), ('exp', 0.05 ** 0.5)):
			with self.subTest(eps_type=eps_type):
				eps_fn = common.make_eps_fn(eps_type, 1.0, 0.05, 0.5, 100, 30, eps_steps=10000)
				self.assertAlmostEqual(float(eps_fn(jnp.int32(90), jnp.int32(0))), 1.0, places=6)
				self.assertAlmostEqual(float(eps_fn(jnp.int32(0), jnp.int32(2500))), halfway, places=5)
				self.assertAlmostEqual(float(eps_fn(jnp.int32(0), jnp.int32(5000))), 0.05, places=5)
				self.assertAlmostEqual(float(eps_fn(jnp.int32(0), jnp.int32(9000))), 0.05, places=6)
				values = [float(eps_fn(jnp.int32(0), jnp.int32(s))) for s in range(0, 5001, 500)]
				self.assertTrue(all(a > b for a, b in zip(values, values[1:])))
		# the linear step schedule is v2's linear schedule with eps_steps steps in place of n_iterations episodes
		linear = common.make_eps_fn('linear', 1.0, 0.05, 0.75, 100, 30, eps_steps=10000)
		for steps in (0, 1234, 7000):
			self.assertAlmostEqual(float(linear(jnp.int32(0), jnp.int32(steps))),
			                       float(common.eps_schedule('linear', 1.0, 0.05, 0.75, steps / 100, 100)), places=5)
		# with final_eps = 0, log and exp are shaped to reach 0.1% of start_eps at the horizon
		log_zero = common.make_eps_fn('log', 1.0, 0.0, 0.5, 100, 30, eps_steps=10000)
		self.assertAlmostEqual(float(log_zero(jnp.int32(0), jnp.int32(500))), 1 / (1 + 999 * 0.1), places=6)
		self.assertAlmostEqual(float(log_zero(jnp.int32(0), jnp.int32(5000))), 0.001, places=6)

	def test_episode_schedule_without_eps_steps(self):
		eps_fn = common.make_eps_fn('linear', 1.0, 0.05, 0.5, 100, 30)
		self.assertAlmostEqual(float(eps_fn(jnp.int32(25), jnp.int32(99999))), 0.525, places=5)


class TestExactStop(unittest.TestCase):

	def test_counted_episodes(self):
		done = jnp.array([True, False, True, True])
		np.testing.assert_array_equal(np.asarray(common.counted_episodes(done, jnp.int32(8), jnp.int32(10))), [True, False, True, False])
		np.testing.assert_array_equal(np.asarray(common.counted_episodes(done, jnp.int32(10), jnp.int32(10))), [False] * 4)

	def test_chunk_stops_at_target(self):
		env = LBForagingJax(2, 1, (6, 6), FOOD_LOCS_6X6, 6, 5, True, 2)
		dqn = DQNetwork(env.n_actions, 2, nn.relu, [16, 16], 0.9, False, False, False, None)
		q_values = trainer.make_q_values(dqn.q_network, env.obs_shape, None)
		update = trainer.make_update(trainer.make_loss(q_values, 0.9, True, False), 8, True, 2)
		eps_fn = common.make_eps_fn('linear', 1.0, 0.05, 0.5, 10, 5, eps_steps=200)
		# 4 envs, episodes of at most 5 steps: 7 episodes end inside the 40-step chunk, then the remaining steps are skipped
		chunk = trainer.make_train_chunk(env, q_values, update, 4, 40, 1, 8, 1, 5, 0.1, eps_fn, False)
		logger = logging.getLogger('test_lb_single_dqn_jax')
		agent = DQNetwork(env.n_actions, 2, nn.relu, [16, 16], 0.9, False, False, False, None)
		episodes = trainer.train_lb_model(env, agent, dqn.q_network, chunk, 0, 2, 7, 200, jnp.int8, 1e-3, optax.adam(1e-3), 4, 0, logger, None)
		self.assertEqual(episodes, 7)
		obs, env_states = common.reset_envs(env, jax.random.PRNGKey(0), 4, 0, 2, False)
		q_state, target_params = common.init_train_state(agent, dqn.q_network, optax.adam(1e-3), obs[0, 0], 1e-3, 0, '', logger, None)
		carry = common.TrainCarry(q_state=q_state, target_params=target_params, buffer=common.init_buffer(200, 2, env.obs_shape, jnp.int8),
		                           env_states=env_states, obs=obs, ep_return=jnp.zeros(4), ep_len=jnp.zeros(4, jnp.int32), ep_q=jnp.zeros(4),
		                           vec_step=jnp.int32(0), env_steps=jnp.int32(0), episodes=jnp.int32(0))
		carry = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), carry)
		carry, metrics = chunk(carry, jax.random.PRNGKey(1), jnp.int32(7))
		metrics = jax.device_get(metrics)
		self.assertEqual(int(carry.episodes), 7)
		self.assertEqual(int(metrics['episodes_done'].sum()), 7)
		active = int(carry.vec_step)
		self.assertLess(active, 40)
		self.assertEqual(int(carry.env_steps), 4 * active)
		self.assertTrue(np.all(np.isnan(metrics['eps'][active:])))
		self.assertFalse(np.any(np.isnan(metrics['eps'][:active])))


class TestTrainAndPersistence(unittest.TestCase):

	def test_train_save_load(self):
		env = LBForagingJax(2, 1, (6, 6), FOOD_LOCS_6X6, 6, 30, True, 2)
		dqn_args = (env.n_actions, 2, nn.relu, [32, 32], 0.9, True, True, False, None)
		template = DQNetwork(*dqn_args)
		q_values = trainer.make_q_values(template.q_network, env.obs_shape, None)
		update = trainer.make_update(trainer.make_loss(q_values, 0.9, True, True), 16, True, 2)
		eps_fn = lambda episodes, steps: trainer.eps_schedule('linear', 1.0, 0.05, 0.75, episodes, 40)
		chunk = trainer.make_train_chunk(env, q_values, update, 8, 50, 2, 64, 1, 5, 0.1, eps_fn, False)
		tx = optax.adam(1e-3)
		logger = logging.getLogger('test_lb_single_dqn_jax')
		agent_dqn = DQNetwork(*dqn_args)
		episodes = trainer.train_lb_model(env, agent_dqn, template.q_network, chunk, 4, 3, 40, 1000, jnp.int8, 1e-3, tx, 8, 0, logger, None)
		self.assertEqual(episodes, 40)
		self.assertGreater(int(agent_dqn.online_state.step), 0)

		success, length, _ = trainer.make_evaluate(env, q_values, 10)(agent_dqn.online_state.params, jax.random.PRNGKey(0), jnp.int32(4), jnp.int32(3))
		self.assertEqual(success.shape, (10,))
		self.assertTrue(np.all((np.asarray(length) >= 1) & (np.asarray(length) <= env.max_steps + 1)))

		with tempfile.TemporaryDirectory() as tmp:
			trainer.save_model(agent_dqn, 'food_3x4', Path(tmp), logger)
			loaded = DQNetwork(*dqn_args)
			loaded.load_model('food_3x4_single_model.model', Path(tmp), logger, env.obs_shape)
			obs = jnp.ones(env.obs_shape)
			np.testing.assert_allclose(np.asarray(loaded.q_network.apply(loaded.online_state.params, obs)),
			                           np.asarray(agent_dqn.q_network.apply(agent_dqn.online_state.params, obs)), rtol=1e-6)
			restarted = DQNetwork(*dqn_args)
			trainer.load_checkpoint(restarted, 'food_3x4', Path(tmp), logger, env.obs_shape, 1e-3)
			self.assertEqual(int(restarted.online_state.step), int(agent_dqn.online_state.step))


if __name__ == '__main__':
	unittest.main()
