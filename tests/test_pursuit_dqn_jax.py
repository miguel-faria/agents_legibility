#! /usr/bin/env python
"""Unit tests for the JAX Pursuit DQN trainers (src/trainers/pursuit_jax_common.py, train_pursuit_{single,legible}_dqn_jax.py)."""

import logging
import os
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
import yaml

from pathlib import Path
from dl_algos.dqn import DQNetwork
from dl_envs.pursuit_jax import PursuitJax, Action
from trainers import lb_jax_common as common
from trainers import pursuit_jax_common as pursuit


REPO = Path(__file__).resolve().parents[1]


def numpy_legible_reward(goal_q, actions, target, candidates, rewards, terminated, n_leg, beta, temp, gamma, reward_type, n_preys):
	"""train_pursuit_legible_dqn.py's legible reward loop, with numpy (restricted to the candidate goals)."""
	goals = [g for g in range(len(candidates)) if candidates[g]]
	out = np.array(rewards, dtype=np.float64)
	if n_preys > 1:
		for a_idx in range(n_leg):
			act = actions[a_idx]
			act_q_vals = np.array([np.exp(beta * (goal_q[g, a_idx, act] - goal_q[g, a_idx].max()) / temp) for g in goals])
			ratio = act_q_vals[goals.index(target)] / act_q_vals.sum()
			if reward_type == 'reward':
				out[a_idx] = ratio * rewards[a_idx]
			elif reward_type == 'q_vals':
				out[a_idx] = ratio * goal_q[target, a_idx, act]
			elif reward_type == 'info':
				out[a_idx] = ratio + rewards[a_idx]
			else:
				out[a_idx] = ratio
	return out / (1 - gamma) if terminated else out


class TestLegibleReward(unittest.TestCase):

	def test_matches_numpy_formula(self):
		rng = np.random.default_rng(0)
		for reward_type in pursuit.LEGIBLE_REWARDS:
			for terminated in (False, True):
				for n_leg in (1, 2):
					with self.subTest(reward_type=reward_type, terminated=terminated, n_leg=n_leg):
						goal_q = rng.normal(size=(4, 3, 5)).astype(np.float32)
						candidates = np.array([1, 0, 1, 1], dtype=bool)
						actions = rng.integers(0, 5, 3)
						rewards = np.array([0.125, 5.0, 0.0], np.float32)
						expected = numpy_legible_reward(goal_q, actions, 2, candidates, rewards, terminated, n_leg, 0.9, 0.5, 0.95, reward_type, 4)
						got = pursuit.legible_rewards(jnp.asarray(goal_q), jnp.asarray(actions), jnp.int32(2), jnp.asarray(candidates), jnp.asarray(rewards),
						                              jnp.bool_(terminated), n_leg, 0.9, 0.5, 0.95, reward_type, True)
						np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5)

	def test_single_prey_uses_env_reward(self):
		rewards = np.array([5.0, 0.0], np.float32)
		got = pursuit.legible_rewards(jnp.zeros((1, 2, 5)), jnp.zeros(2, jnp.int32), jnp.int32(0), jnp.ones(1, bool), jnp.asarray(rewards),
		                              jnp.bool_(True), 1, 0.9, 0.5, 0.9, 'q_vals', False)
		np.testing.assert_allclose(np.asarray(got), [50.0, 0.0], rtol=1e-6)


class TestCurriculumAndPaths(unittest.TestCase):

	def test_curriculum_model_path(self):
		logger = logging.getLogger('test')
		with tempfile.TemporaryDirectory() as tmp:
			best = Path(tmp)
			for n in (2, 3):
				(best / ('%d-preys_single_model.model' % n)).touch()
			self.assertEqual(pursuit.curriculum_model_path(best, 3, 8, logger, use_lower_model=True), (str(best / '2-preys_single_model.model'), True))
			self.assertEqual(pursuit.curriculum_model_path(best, 2, 8, logger, use_higher_model=True), (str(best / '3-preys_single_model.model'), True))
			self.assertEqual(pursuit.curriculum_model_path(best, 3, 3, logger, use_higher_model=True), ('', False))
			self.assertEqual(pursuit.curriculum_model_path(best, 1, 8, logger, use_lower_model=True), ('', False))
			self.assertEqual(pursuit.curriculum_model_path(best, 4, 8, logger, improve_trained_model=True), ('', False))
			self.assertEqual(pursuit.curriculum_model_path(best, 3, 8, logger, improve_trained_model=True), (str(best / '3-preys_single_model.model'), True))
			self.assertEqual(pursuit.curriculum_model_path(best, 3, 8, logger, use_general_model=True, general_path='x.model'), ('x.model', True))

	def test_paths_separate_from_numpy(self):
		root = pursuit.models_root(Path('models'), 'legible', True, (10, 10), 2, 'idle')
		self.assertEqual(root, Path('models/pursuit_legible_vdn_dqn_jax/10x10-field/2-hunters/idle-prey'))
		self.assertEqual(pursuit.performance_file(Path('data'), False, 'greedy', False).name, 'train_performances_greedy_jax.yaml')
		self.assertEqual(pursuit.performance_file(Path('data'), True, 'greedy', True).name, 'train_legible_performances_greedy_vdn_jax.yaml')


class TestTrainingLoops(unittest.TestCase):

	def setUp(self):
		self.env, self.test_env = pursuit.make_envs(2, 'idle', 2, (5, 5), 5, 1, 20, 5.0, use_cnn=True)
		self.dqn_args = (self.env.n_actions, 2, nn.relu, [32, 32], 0.9, True, True, True, [1, [8], [(3, 3)], [(2, 2)]])
		self.q_network = DQNetwork(*self.dqn_args).q_network
		obs_shape, self.cnn_shape, _ = pursuit.network_shapes(self.env, True)
		self.q_values = common.make_q_values(self.q_network, obs_shape, self.cnn_shape)
		self.logger = logging.getLogger('test')
		self.eps_fn = common.make_eps_fn('linear', 1.0, 0.05, 0.5, 30, 20)

	def test_optimal_training_stops_at_exact_episodes(self):
		update = common.make_update(common.make_loss(self.q_values, 0.9, True, True), 16, True, 2)
		chunk = common.make_train_chunk(self.env, self.q_values, update, 4, 20, 1, 50, 1, 10, 0.1, self.eps_fn, False)
		agent = DQNetwork(*self.dqn_args)
		episodes = pursuit.train_optimal_model(self.env, agent, self.q_network, chunk, 30, 500, jnp.int8, 1e-3, optax.adam(1e-3), 4, 0, self.logger,
		                                       self.cnn_shape)
		self.assertEqual(episodes, 30)
		evaluate = pursuit.make_evaluate(self.test_env, lambda params, key, obs: pursuit.greedy_argmax(self.q_values(params, obs)), 12)
		success, length, returns, targets = jax.device_get(evaluate(agent.online_state.params, jax.random.PRNGKey(1)))
		self.assertEqual((success.shape, returns.shape), ((12,), (12, 2)))
		self.assertTrue(np.all((length >= 1) & (length <= self.test_env.max_steps + 1)))
		self.assertTrue(set(targets.tolist()) <= {0, 1})

	def test_legible_training_vdn_and_independent(self):
		template = common.init_q_params(self.q_network, jnp.zeros(self.env.obs_shape), self.cnn_shape)
		for use_vdn in (True, False):
			with self.subTest(use_vdn=use_vdn):
				update = pursuit.make_pursuit_legible_update(self.q_values, 0.9, use_vdn, True, 16, 2, 1)
				chunk = pursuit.make_legible_train_chunk(self.env, self.q_values, update, 4, 20, 1, 50, 1, 10, 0.1, self.eps_fn, False, 1, 0.9, 0.5, 0.9, 'info')
				agent = DQNetwork(*self.dqn_args)
				episodes = pursuit.train_legible_model(self.env, agent, self.q_network, chunk, template, 25, 500, jnp.int8, 1e-3, optax.adam(1e-3), 4, 0,
				                                       self.logger, self.cnn_shape)
				self.assertEqual(episodes, 25)
				act = pursuit.make_legible_act(self.q_values, 2, 1)
				obs, _ = pursuit.reset_envs(self.env, jax.random.PRNGKey(2), 3)
				expected_opt = pursuit.greedy_argmax(self.q_values(template, obs))[:, 1]
				np.testing.assert_array_equal(np.asarray(act((agent.online_state.params, template), None, obs))[:, 1], np.asarray(expected_opt))


class TestEntryPoints(unittest.TestCase):
	"""Run both trainers end to end in temporary directories (wandb disabled, CPU)."""

	def test_single_then_legible(self):
		with tempfile.TemporaryDirectory() as tmp:
			tmp = Path(tmp)
			(tmp / 'data' / 'configs').mkdir(parents=True)
			(tmp / 'data' / 'configs' / 'q_network_architectures.yaml').write_text((REPO / 'data' / 'configs' / 'q_network_architectures.yaml').read_text())
			env = dict(os.environ, WANDB_MODE='disabled', JAX_PLATFORMS='cpu', PYTHONPATH=os.pathsep.join([str(REPO / 'src'), str(REPO)]))
			common_args = ['--n-agents', '2', '--hunter-ids', 'h1', 'h2', '--prey-ids', 'p1', 'p2', '--prey-type', 'idle', '--field-size', '4',
			               '--n-hunters-catch', '1', '--steps-episode', '15', '--architecture', 'v3', '--buffer', '300', '--batch', '8', '--train-freq', '1',
			               '--target-freq', '5', '--iterations', '12', '--warmup-steps', '20', '--n-envs', '4', '--chunk-steps', '10', '--vdn',
			               '--models-dir', str(tmp / 'models'), '--data-dir', str(tmp / 'data'), '--logs-dir', str(tmp / 'logs'), '--seeds', '1']
			for script, extra in (('train_pursuit_single_dqn_jax.py', []), ('train_pursuit_legible_dqn_jax.py', ['--use-opt-vdn', '--reward', 'info'])):
				result = subprocess.run([sys.executable, str(REPO / 'src' / 'trainers' / script)] + common_args + extra, env=env, capture_output=True,
				                        text=True, timeout=600)
				self.assertEqual(result.returncode, 0, result.stderr[-2000:])
			for agent_type in ('single', 'legible'):
				best = tmp / 'models' / ('pursuit_%s_vdn_dqn_jax' % agent_type) / '4x4-field' / '2-hunters' / 'idle-prey' / 'best' / '2-preys_single_model.model'
				self.assertTrue(best.is_file(), best)
			perf = yaml.safe_load((tmp / 'data' / 'performances' / 'pursuit' / 'train_legible_performances_idle_vdn_jax.yaml').read_text())
			self.assertIn('2-preys', perf['4x4']['2-hunters'])
			self.assertFalse((tmp / 'data' / 'performances' / 'pursuit' / 'train_performances_idle_vdn.yaml').exists())


if __name__ == '__main__':
	unittest.main()
