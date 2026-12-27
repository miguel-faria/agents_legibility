#! /usr/bin/env python
"""Unit tests for the JAX Overcooked DQN trainer (src/trainers/overcooked_jax_common.py, train_overcooked_single_dqn_jax.py)."""

import contextlib
import io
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
from dl_envs.overcooked_v2_jax import OvercookedV2Jax
from trainers import lb_jax_common as common
from trainers import overcooked_jax_common as oc


REPO = Path(__file__).resolve().parents[1]
LAYOUT = 'grounded_coord_simple'	# 2 agents, recipes [0, 0, 0] and [1, 1, 1], (5, 8, 40) observations
TINY_CNN = [1, [8], [(3, 3)], [(2, 2)]]


def make_test_envs(max_steps: int = 15, view=None):
	return oc.make_envs(LAYOUT, max_steps, view, None, 1.0, False, False, False)


class TestHelpers(unittest.TestCase):

	def test_paths_and_names(self):
		self.assertEqual(oc.goal_name(1), 'recipe-1')
		self.assertEqual(oc.goal_name(oc.ALL_RECIPES), 'all-recipes')
		root = oc.models_root(Path('models'), 'single', True, LAYOUT, None, 2)
		self.assertEqual(root, Path('models/overcooked_single_vdn_dqn_jax/grounded_coord_simple/2-agents'))
		root = oc.models_root(Path('models'), 'legible', False, LAYOUT, 2, 2)
		self.assertEqual(root, Path('models/overcooked_legible_dqn_jax/grounded_coord_simple_view2/2-agents'))
		self.assertEqual(oc.performance_file(Path('data'), False, True), Path('data/performances/overcooked/train_performances_vdn_jax.yaml'))
		self.assertEqual(oc.performance_file(Path('data'), True, False).name, 'train_legible_performances_jax.yaml')
		# custom recipes: sorted ingredients of every recipe, in the order of the list
		self.assertEqual(oc.recipes_tag(None), '')
		self.assertEqual(oc.recipes_tag([[1, 0, 0], [0, 1, 2], [2, 1, 1]]), '_r001-012-112')
		self.assertEqual(oc.recipes_tag([[0, 1, 12]]), '_r0.1.12')
		self.assertEqual(oc.layout_key(LAYOUT, 2, [[0, 0, 1], [1, 1, 1]]), 'grounded_coord_simple_r001-111_view2')
		root = oc.models_root(Path('models'), 'single', True, LAYOUT, None, 2, [[0, 0, 1], [1, 1, 1]])
		self.assertEqual(root, Path('models/overcooked_single_vdn_dqn_jax/grounded_coord_simple_r001-111/2-agents'))
		args = oc.argparse.ArgumentParser()
		oc.add_recipes_arg(args)
		self.assertEqual(args.parse_args(['--recipes', '0,0,1', '1,1,2']).recipes, [[0, 0, 1], [1, 1, 2]])
		self.assertIsNone(args.parse_args([]).recipes)
		for bad in ('0,0', '0,a,1', '0,-1,1'):
			with self.subTest(bad=bad), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
				args.parse_args(['--recipes', bad])

	def test_network_shapes_and_mlp_q_values(self):
		env, _ = make_test_envs()
		self.assertEqual(oc.network_shapes(env, True), ((5, 8, 40), (5, 8, 40), (1, 5, 8, 40)))
		self.assertEqual(oc.network_shapes(env, False), ((1600,), None, (1600,)))
		q_network = DQNetwork(env.n_actions, 1, nn.relu, [16], 0.9).q_network
		params = q_network.init(jax.random.PRNGKey(0), jnp.zeros((1600,)))
		q_values = oc.make_overcooked_q_values(q_network, env, False)
		obs, _ = oc.reset_envs(env, jax.random.PRNGKey(1), 3, 0)
		q = q_values(params, obs)
		self.assertEqual(q.shape, (3, 2, env.n_actions))
		np.testing.assert_allclose(np.asarray(q[1, 0]), np.asarray(q_network.apply(params, obs[1, 0].reshape(-1))), rtol=1e-5)

	def test_test_env_start_positions(self):
		"""The test env starts from random positions unless training does not and fixed test positions are asked for."""
		def starts(env, n=16):
			_, states = oc.reset_envs(env, jax.random.PRNGKey(3), n, 0)
			agents = states.env_state.agents
			return np.stack([np.asarray(agents.pos.x), np.asarray(agents.pos.y), np.asarray(agents.dir)], axis=-1)	# (n, n_agents, 3)

		train_env, test_env = make_test_envs()
		self.assertFalse(train_env.random_agent_positions)
		self.assertTrue(test_env.random_agent_positions)
		self.assertEqual(len({s.tobytes() for s in starts(train_env)}), 1)
		random_starts = starts(test_env)
		self.assertGreater(len({s.tobytes() for s in random_starts}), 8)
		static = np.asarray(test_env.reset(jax.random.PRNGKey(0), 0)[1].env_state.grid[:, :, 0])
		for start in random_starts:
			self.assertTrue(all(static[y, x] == 0 for x, y, _ in start))		# agents start on empty cells
			self.assertEqual(len({(x, y) for x, y, _ in start}), len(start))	# never on the same cell

		_, fixed_test_env = oc.make_envs(LAYOUT, 15, None, None, 1.0, False, False, False, test_random_positions=False)
		self.assertEqual(len({s.tobytes() for s in starts(fixed_test_env)}), 1)
		random_train_env, random_test_env = oc.make_envs(LAYOUT, 15, None, None, 1.0, False, False, True, test_random_positions=False)
		self.assertTrue(random_train_env.random_agent_positions and random_test_env.random_agent_positions)

	def test_shaped_weight_schedule(self):
		weight = oc.make_shaped_weight_fn(1.0, 0.2, 100)
		for steps, expected in ((0, 1.0), (50, 0.6), (100, 0.2), (1000, 0.2)):
			self.assertAlmostEqual(float(weight(steps)), expected, places=6)
		self.assertAlmostEqual(float(oc.make_shaped_weight_fn(0.5, 1.5, 10)(5)), 1.0, places=6)		# can also grow
		for constant in (oc.make_shaped_weight_fn(0.7), oc.make_shaped_weight_fn(0.7, 0.0, 0)):
			self.assertAlmostEqual(float(constant(10 ** 6)), 0.7, places=6)
		self.assertAlmostEqual(float(jax.jit(weight)(jnp.int32(25))), 0.8, places=6)

	def test_shaped_buffer(self):
		buffer = oc.init_shaped_buffer(4, 2, (3,), jnp.int8)
		obs = jnp.ones((3, 2, 3))
		buffer = oc.shaped_buffer_add(buffer, jax.random.PRNGKey(0), obs, obs, jnp.zeros((3, 2), jnp.int32), jnp.full((3, 2), 20.0),
		                              jnp.array([[1.0, 2.0], [3.0, 0.0], [0.0, 5.0]]), jnp.array([True, False, False]), False)
		self.assertEqual(int(buffer.base.size), 3)
		np.testing.assert_allclose(np.asarray(oc.weighted_buffer(buffer, 0.5).rewards[:3]), [[20.5, 21.0], [21.5, 20.0], [20.0, 22.5]])
		np.testing.assert_allclose(np.asarray(oc.weighted_buffer(buffer, 0.0).rewards[:3]), 20.0)

	def test_check_args_shaped_schedule(self):
		import argparse
		parser = argparse.ArgumentParser()
		oc.add_common_args(parser)
		base = ['--layout', LAYOUT, '--architecture', 'v3', '--buffer', '10', '--batch', '2', '--iterations', '1', '--target-freq', '1', '--train-freq', '1']
		self.assertIsNone(oc.check_args(parser.parse_args(base)))
		self.assertIsNone(oc.check_args(parser.parse_args(base + ['--shaped-reward-final', '0', '--shaped-reward-steps', '100'])))
		self.assertIsNone(oc.check_args(parser.parse_args(base + ['--shaped-reward-final', '1'])))		# equal to the initial weight
		self.assertIn('needs --shaped-reward-steps', oc.check_args(parser.parse_args(base + ['--shaped-reward-final', '0'])))
		self.assertIn('must not be negative', oc.check_args(parser.parse_args(base + ['--shaped-reward-steps', '-1'])))
		self.assertIn('--test-eps', oc.check_args(parser.parse_args(base + ['--test-eps', '1.5'])))
		self.assertIsNone(oc.check_args(parser.parse_args(base + ['--test-eps', '0.05'])))

	def test_test_act(self):
		env, _ = make_test_envs()
		q_network = DQNetwork(env.n_actions, 1, nn.relu, [16], 0.9).q_network
		params = q_network.init(jax.random.PRNGKey(0), jnp.zeros((1600,)))
		q_values = oc.make_overcooked_q_values(q_network, env, False)
		obs, _ = oc.reset_envs(env, jax.random.PRNGKey(1), 64, 0)
		greedy = np.asarray(oc.greedy_argmax(q_values(params, obs)))
		np.testing.assert_array_equal(np.asarray(oc.make_test_act(q_values, 0.0)(params, jax.random.PRNGKey(2), obs)), greedy)
		random_actions = np.asarray(jax.jit(oc.make_test_act(q_values, 1.0))(params, jax.random.PRNGKey(2), obs))
		self.assertEqual(random_actions.shape, (64, 2))
		self.assertTrue(np.all((random_actions >= 0) & (random_actions < env.n_actions)))
		self.assertGreater(np.mean(random_actions != greedy), 0.5)		# about 5 / 6 differ
		self.assertEqual(len(np.unique(random_actions)), env.n_actions)
		# with test_eps = 0.3 whole test episodes explore (both agents at once) or follow the greedy policy
		mixed = np.asarray(oc.make_test_act(q_values, 0.3)(params, jax.random.PRNGKey(3), obs))
		explored = np.any(mixed != greedy, axis=-1)
		self.assertTrue(0 < explored.sum() < 64)

	def test_check_cnn_fits(self):
		self.assertIsNone(oc.check_cnn_fits((5, 8, 40), [2, [32, 64], [(3, 3), (2, 2)], [(2, 2), (2, 2)]]))
		self.assertIsNotNone(oc.check_cnn_fits((5, 8, 40), [3, [32, 64, 64], [(3, 3)] * 3, [(2, 2)] * 3]))

	def test_curriculum_model_path(self):
		logger = logging.getLogger('test')
		with tempfile.TemporaryDirectory() as tmp:
			best = Path(tmp)
			self.assertEqual(oc.curriculum_model_path(best, 0, logger), '')
			self.assertEqual(oc.curriculum_model_path(best, 0, logger, use_general_model=True, general_path='x.model'), 'x.model')
			self.assertEqual(oc.curriculum_model_path(best, 0, logger, improve_trained_model=True), '')
			(best / 'recipe-0_single_model.model').write_text('')
			(best / 'all-recipes_single_model.model').write_text('')
			self.assertEqual(oc.curriculum_model_path(best, 0, logger, improve_trained_model=True), str(best / 'recipe-0_single_model.model'))
			self.assertEqual(oc.curriculum_model_path(best, 1, logger, use_all_recipes_model=True), str(best / 'all-recipes_single_model.model'))
			self.assertEqual(oc.curriculum_model_path(best, oc.ALL_RECIPES, logger, use_all_recipes_model=True), '')


class TestTrainingLoop(unittest.TestCase):

	def setUp(self):
		self.env, self.test_env = make_test_envs()
		self.logger = logging.getLogger('test')
		self.eps_fn = common.make_eps_fn('linear', 1.0, 0.05, 0.5, 20, 15)

	def run_training(self, goal, use_cnn, use_vdn):
		dqn_args = (self.env.n_actions, 1, nn.relu, [16], 0.9, False, True, use_cnn, TINY_CNN)
		q_network = DQNetwork(*dqn_args).q_network
		q_values = oc.make_overcooked_q_values(q_network, self.env, use_cnn)
		update = common.make_update(common.make_loss(q_values, 0.9, use_vdn, True), 8, use_vdn, 2)
		chunk = oc.make_train_chunk(self.env, q_values, update, 4, 20, 1, 30, 1, 10, 0.1, self.eps_fn, False, oc.make_shaped_weight_fn(1.0, 0.0, 200))
		agent = DQNetwork(*dqn_args)
		episodes = oc.train_optimal_model(self.env, agent, q_network, chunk, goal, 20, 300, 1e-3, optax.adam(1e-3), 4, 0, self.logger, use_cnn)
		return agent, q_values, episodes

	def test_one_recipe_model(self):
		agent, q_values, episodes = self.run_training(1, True, True)
		self.assertEqual(episodes, 20)
		evaluate = oc.make_evaluate(self.test_env, lambda params, key, obs: oc.greedy_argmax(q_values(params, obs)), 6)
		success, length, returns, goals = jax.device_get(evaluate(agent.online_state.params, jax.random.PRNGKey(1), 1))
		self.assertEqual((success.shape, returns.shape), ((6,), (6, 2)))
		self.assertTrue(np.all((length >= 1) & (length <= self.test_env.max_steps)))
		np.testing.assert_array_equal(goals, 1)

	def test_all_recipes_model_mlp_independent(self):
		agent, q_values, episodes = self.run_training(oc.ALL_RECIPES, False, False)
		self.assertEqual(episodes, 20)
		evaluate = oc.make_evaluate(self.test_env, lambda params, key, obs: oc.greedy_argmax(q_values(params, obs)), 16)
		goals = jax.device_get(evaluate(agent.online_state.params, jax.random.PRNGKey(1), oc.ALL_RECIPES))[3]
		self.assertEqual(set(goals.tolist()), {0, 1})

	def test_loss_uses_current_shaped_weight(self):
		"""
		The update sees team + w * shaped rewards for every stored transition, w being the weight at the current step: a stub update returns the
		mean of the buffer rewards it gets as its loss, compared with the final buffer and weight of a chunk.
		"""
		env = OvercookedV2Jax(LAYOUT, max_steps=30, shaped_reward_scale=1.0)
		n_envs, chunk_steps = 4, 60
		weight_fn = oc.make_shaped_weight_fn(2.0, 0.5, 300)
		stub_update = lambda q_state, target_params, buffer, key: (q_state, buffer.rewards.mean())
		q_network = DQNetwork(env.n_actions, 1, nn.relu, [8], 0.9).q_network
		q_values = oc.make_overcooked_q_values(q_network, env, False)
		chunk = oc.make_train_chunk(env, q_values, stub_update, n_envs, chunk_steps, 1, 0, 1, 1000, 0.1, lambda episodes, steps: jnp.float32(1.0), False,
		                            weight_fn)
		obs, states = oc.reset_envs(env, jax.random.PRNGKey(0), n_envs, 0)
		params = q_network.init(jax.random.PRNGKey(1), jnp.zeros(oc.network_shapes(env, False)[0]))
		from flax.training.train_state import TrainState
		q_state = TrainState.create(apply_fn=q_network.apply, params=params, tx=optax.adam(1e-3))
		zeros = jnp.zeros(n_envs, jnp.float32)
		# known transitions with shaped rewards first (random play rarely gets any); the chunk adds 240 more, so they are not overwritten
		buffer = oc.init_shaped_buffer(500, 2, env.obs_shape, jnp.int8)
		n_known = 50
		buffer = oc.shaped_buffer_add(buffer, jax.random.PRNGKey(3), jnp.zeros((n_known, 2) + env.obs_shape), jnp.zeros((n_known, 2) + env.obs_shape),
		                              jnp.zeros((n_known, 2), jnp.int32), jnp.zeros((n_known, 2)), jax.random.uniform(jax.random.PRNGKey(4), (n_known, 2), maxval=5.0),
		                              jnp.zeros(n_known, jnp.bool_), False)
		carry = oc.ShapedCarry(q_state=q_state, target_params=jax.tree_util.tree_map(jnp.array, params), buffer=buffer,
		                       env_states=states, obs=obs, ep_return=zeros, ep_env_return=zeros, ep_len=jnp.zeros(n_envs, jnp.int32), ep_q=zeros,
		                       vec_step=jnp.int32(0), env_steps=jnp.int32(0), episodes=jnp.int32(0))
		carry = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), carry)		# the chunk donates its carry
		carry, metrics = chunk(carry, jax.random.PRNGKey(2), jnp.int32(10 ** 6))
		self.assertGreater(float(jnp.abs(carry.buffer.shaped).sum()), 0)
		last_weight = weight_fn(int(carry.env_steps) - n_envs)
		self.assertAlmostEqual(float(last_weight), 2.0 - 1.5 * (chunk_steps - 1) * n_envs / 300, places=5)
		expected = float(oc.weighted_buffer(carry.buffer, last_weight).rewards.mean())
		self.assertAlmostEqual(float(metrics['loss'][-1]), expected, places=5)
		self.assertNotAlmostEqual(expected, float(oc.weighted_buffer(carry.buffer, 2.0).rewards.mean()), places=5)

	def test_evaluate_timeouts(self):
		"""Agents that always stay never deliver: every test times out after exactly max_steps steps with no reward."""
		stay = lambda params, key, obs: jnp.full(obs.shape[:2], 4, dtype=jnp.int32)
		success, length, returns, goals = jax.device_get(oc.make_evaluate(self.test_env, stay, 5)(None, jax.random.PRNGKey(0), 0))
		np.testing.assert_array_equal(success, False)
		np.testing.assert_array_equal(length, self.test_env.max_steps)
		np.testing.assert_array_equal(returns, 0.0)
		np.testing.assert_array_equal(goals, 0)


class TestEntryPoint(unittest.TestCase):
	"""Run the trainer end to end in temporary directories (wandb disabled, CPU)."""

	def run_trainer(self, tmp: Path, extra):
		env = dict(os.environ, WANDB_MODE='disabled', JAX_PLATFORMS='cpu', PYTHONPATH=os.pathsep.join([str(REPO / 'src'), str(REPO)]))
		args = ['--layout', LAYOUT, '--steps-episode', '15', '--architecture', 'v3', '--buffer', '300', '--batch', '8', '--train-freq', '1',
		        '--target-freq', '5', '--iterations', '12', '--warmup-steps', '20', '--n-envs', '4', '--chunk-steps', '10',
		        '--models-dir', str(tmp / 'models'), '--data-dir', str(tmp / 'data'), '--logs-dir', str(tmp / 'logs'), '--seeds', '1'] + extra
		return subprocess.run([sys.executable, str(REPO / 'src' / 'trainers' / 'train_overcooked_single_dqn_jax.py')] + args, env=env, capture_output=True,
		                      text=True, timeout=900)

	def test_trainer(self):
		with tempfile.TemporaryDirectory() as tmp:
			tmp = Path(tmp)
			(tmp / 'data' / 'configs').mkdir(parents=True)
			(tmp / 'data' / 'configs' / 'q_network_architectures.yaml').write_text((REPO / 'data' / 'configs' / 'q_network_architectures.yaml').read_text())
			for extra in (['--vdn', '--cnn', '--shaped-reward-final', '0', '--shaped-reward-steps', '100', '--test-eps', '0.05', '--tensorboard'], ['--all-recipes']):
				result = self.run_trainer(tmp, extra)
				self.assertEqual(result.returncode, 0, result.stderr[-3000:])
			runs = list((tmp / 'models').glob('overcooked_single_vdn_dqn_jax/%s/2-agents/1/*/recipe-*_single_model.model' % LAYOUT))
			self.assertEqual(sorted(p.name for p in runs), ['recipe-0_single_model.model', 'recipe-1_single_model.model'])
			self.assertEqual(len(list((tmp / 'models').glob('overcooked_single_dqn_jax/%s/2-agents/1/*/all-recipes_single_model.model' % LAYOUT))), 1)
			perf = yaml.safe_load((tmp / 'data' / 'performances' / 'overcooked' / 'train_performances_vdn_jax.yaml').read_text())
			self.assertEqual(set(perf[LAYOUT]['2-agents'].keys()), {'recipe-0', 'recipe-1'})
			perf = yaml.safe_load((tmp / 'data' / 'performances' / 'overcooked' / 'train_performances_jax.yaml').read_text())
			self.assertIn('all-recipes', perf[LAYOUT]['2-agents'])
			logs = ''.join(p.read_text() for p in (tmp / 'logs').glob('*_log.txt'))
			self.assertIn('Agents start from the layout\'s positions in training and from random positions in the tests', logs)
			self.assertIn('Shaped reward weight: 1, going linearly to 0 over 100 environment steps', logs)
			self.assertIn('mean env return', logs)
			self.assertIn('Test policy: epsilon-greedy with epsilon 0.05', logs)
			self.assertEqual(logs.count('Greedy policy: passed'), 2)		# one per recipe of the --vdn run, none in the greedy --all-recipes run
			self.assertIn('Test policy: greedy', logs)
			# invalid goals, recipes without a pile in the layout and too many pooling layers are refused before training
			result = self.run_trainer(tmp, ['--goals', '5'])
			self.assertIn('do not exist', result.stdout)
			result = self.run_trainer(tmp, ['--recipes', '0,0,5', '1,1,1'])
			self.assertIn('no pile', result.stdout)
			result = self.run_trainer(tmp, ['--cnn', '--architecture', 'v4'])
			self.assertIn('too small', result.stdout)


if __name__ == '__main__':
	unittest.main()
