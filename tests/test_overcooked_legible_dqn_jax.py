#! /usr/bin/env python
"""Unit tests for the JAX Overcooked legible DQN trainer (src/trainers/overcooked_jax_legible_common.py, train_overcooked_legible_dqn_jax.py)."""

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
from trainers import lb_jax_common as common
from trainers import overcooked_jax_common as oc
from trainers import overcooked_jax_legible_common as leg


REPO = Path(__file__).resolve().parents[1]
LAYOUT = 'grounded_coord_ring'		# 2 agents, 2 recipes
GAMMA, BETA, TEMP = 0.9, 0.8, 0.3


def make_test_envs(max_steps: int = 15):
	return oc.make_envs(LAYOUT, max_steps, None, None, 1.0, False, False, True)


class LegibleTestCase(unittest.TestCase):

	def setUp(self):
		self.env, self.test_env = make_test_envs()
		self.dqn_args = (self.env.n_actions, 1, nn.relu, [16], GAMMA, False, True, False, None)
		self.q_network = DQNetwork(*self.dqn_args).q_network
		self.q_values = oc.make_overcooked_q_values(self.q_network, self.env, False)
		self.params = [self.q_network.init(jax.random.PRNGKey(i), jnp.zeros(oc.network_shapes(self.env, False)[0])) for i in range(3)]

	def optimal_params(self, goal):
		if goal == oc.ALL_RECIPES:
			return leg.OptimalParams(goals=self.params[0], true=self.params[0], per_recipe=False)
		return leg.OptimalParams(goals=jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *self.params[:2]), true=self.params[goal], per_recipe=True)


class TestRewards(LegibleTestCase):

	def reference(self, reward_type, goal_q, actions, goal, team, shaped, terminated, weight, n_leg):
		"""Plain-Python version of the formula in the module docstring."""
		rewards = []
		for agent in range(goal_q.shape[1]):
			r = team[agent] + weight * shaped[agent]
			if agent < n_leg:
				scores = [BETA * (q[agent, actions[agent]] - q[agent].max()) / TEMP for q in goal_q]
				p = np.exp(scores[goal]) / np.sum(np.exp(scores))
				r = {'simple': p, 'reward': p * r, 'q_vals': p * goal_q[goal, agent, actions[agent]], 'info': p + r}[reward_type]
				r = r / (1 - GAMMA) if terminated else r
			rewards.append(r)
		return rewards

	def test_reward_parts_match_the_formula(self):
		rng = np.random.default_rng(0)
		for reward_type in leg.LEGIBLE_REWARDS:
			for n_leg in (1, 2):
				for terminated in (False, True):
					with self.subTest(reward_type=reward_type, n_leg=n_leg, terminated=terminated):
						goal_q, actions, goal = rng.normal(size=(3, 2, 6)), rng.integers(0, 6, 2), int(rng.integers(0, 3))
						team, shaped = np.full(2, 20.0 if terminated else 0.0), rng.uniform(0, 5, 2)
						base, shaped_part = leg.legible_reward_parts(jnp.asarray(goal_q), jnp.asarray(actions), jnp.int32(goal), jnp.asarray(team), jnp.asarray(shaped),
						                                             jnp.bool_(terminated), n_leg, BETA, TEMP, GAMMA, reward_type)
						for weight in (0.0, 0.4, 1.0):
							np.testing.assert_allclose(np.asarray(base + weight * shaped_part),
							                           self.reference(reward_type, goal_q, actions, goal, team, shaped, terminated, weight, n_leg), rtol=1e-4)

	def test_goal_q_queries_each_recipe_with_its_model(self):
		_, states = oc.reset_envs(self.env, jax.random.PRNGKey(0), 3, oc.ALL_RECIPES)
		goal_q_fn = leg.make_goal_q(self.env, self.q_values)
		for goal in (1, oc.ALL_RECIPES):
			goal_q = np.asarray(goal_q_fn(self.optimal_params(goal), states))
			self.assertEqual(goal_q.shape, (3, 2, 2, self.env.n_actions))
			for e in range(3):
				state = jax.tree_util.tree_map(lambda x: x[e], states)
				for g in range(2):
					expected = self.q_values(self.params[0 if goal == oc.ALL_RECIPES else g], self.env.goal_obs(state, g))
					np.testing.assert_allclose(goal_q[e, g], np.asarray(expected), rtol=1e-4, atol=1e-5)

	def test_policy_observations_are_those_of_the_optimal_models(self):
		"""With every agent informed, the observations equal goal_obs of the true recipe, at resets and during the episodes."""
		obs, states = oc.reset_envs(self.env, jax.random.PRNGKey(0), 4, oc.ALL_RECIPES)
		for t in range(20):
			np.testing.assert_array_equal(np.asarray(obs), np.asarray(jax.vmap(self.env.goal_obs)(states, states.goal)))
			keys = jax.random.split(jax.random.PRNGKey(t + 1), 4)
			obs, states = jax.vmap(self.env.step_autoreset_split)(keys, states, jax.vmap(self.env.sample_actions)(keys))[:2]

	def test_team_q_values(self):
		obs, _ = oc.reset_envs(self.env, jax.random.PRNGKey(1), 5, 0)
		q = np.asarray(leg.make_team_q_values(self.q_values, 2, 1)((self.params[2], self.params[0]), obs))
		np.testing.assert_allclose(q[:, 0], np.asarray(self.q_values(self.params[2], obs))[:, 0], rtol=1e-5)
		np.testing.assert_allclose(q[:, 1], np.asarray(self.q_values(self.params[0], obs))[:, 1], rtol=1e-5)

	def test_buffer_keeps_the_parts_aligned(self):
		"""Every stored transition keeps its own shaped part, also once the buffer is full and with smart add."""
		for smart_add in (False, True):
			buffer = leg.init_legible_shaped_buffer(8, 2, (3,), jnp.int8)
			for step in range(6):
				values = jnp.arange(step * 3, step * 3 + 3, dtype=jnp.float32)[:, None] * jnp.ones((3, 2)) + 1
				obs = jnp.zeros((3, 2, 3))
				buffer = leg.legible_shaped_buffer_add(buffer, jax.random.PRNGKey(step), obs, obs, jnp.zeros((3, 2), jnp.int32), values, 10 * values,
				                                       jnp.zeros(3, jnp.bool_), 2 * values, 3 * values, smart_add)
			base = np.asarray(buffer.legible.base.rewards)
			self.assertTrue(np.all(base > 0))
			np.testing.assert_allclose(np.asarray(buffer.shaped), 10 * base)
			np.testing.assert_allclose(np.asarray(buffer.legible.opt_q), 2 * base)
			np.testing.assert_allclose(np.asarray(leg.weighted_legible_buffer(buffer, 0.5).base.rewards), 6 * base)


class TestTrainingLoop(LegibleTestCase):

	def run_training(self, goal, use_vdn, reward_type):
		eps_fn = common.make_eps_fn('linear', 1.0, 0.05, 0.5, 20, 15)
		chunk = leg.make_legible_train_chunk(self.env, self.q_values, use_vdn, True, 8, 4, 20, 1, 30, 1, 10, 0.1, eps_fn, False,
		                                     oc.make_shaped_weight_fn(1.0, 0.0, 200), 1, BETA, TEMP, GAMMA, reward_type)
		agent, opt_params = DQNetwork(*self.dqn_args), self.optimal_params(goal)
		before = jax.tree_util.tree_map(np.array, opt_params)
		episodes = leg.train_legible_model(self.env, agent, self.q_network, chunk, opt_params, goal, 20, 300, 1e-3, optax.adam(1e-3), 4, 0,
		                                   logging.getLogger('test'), False)
		jax.tree_util.tree_map(np.testing.assert_array_equal, before, jax.tree_util.tree_map(np.array, opt_params))	# frozen, and not donated
		return agent, opt_params, episodes

	def test_training_and_evaluation(self):
		for goal, use_vdn, reward_type in ((1, True, 'info'), (oc.ALL_RECIPES, False, 'q_vals')):
			with self.subTest(goal=goal, use_vdn=use_vdn):
				agent, opt_params, episodes = self.run_training(goal, use_vdn, reward_type)
				self.assertEqual(episodes, 20)
				self.assertTrue(all(np.all(np.isfinite(x)) for x in jax.tree_util.tree_leaves(agent.online_state.params)))
				evaluate = oc.make_evaluate(self.test_env, oc.make_test_act(leg.make_team_q_values(self.q_values, 2, 1), 0.05), 8)
				success, length, returns, goals = jax.device_get(evaluate((agent.online_state.params, opt_params.true), jax.random.PRNGKey(1), goal))
				self.assertEqual((success.shape, returns.shape), ((8,), (8, 2)))
				self.assertEqual(set(goals.tolist()), {1} if goal == 1 else {0, 1})


class TestEntryPoint(unittest.TestCase):
	"""Run the optimal and legible trainers end to end in temporary directories (wandb disabled, CPU)."""

	def run_trainer(self, tmp: Path, kind: str, extra, layout=LAYOUT):
		env = dict(os.environ, WANDB_MODE='disabled', JAX_PLATFORMS='cpu', PYTHONPATH=os.pathsep.join([str(REPO / 'src'), str(REPO)]))
		args = ['--layout', layout, '--steps-episode', '15', '--architecture', 'v3', '--buffer', '300', '--batch', '8', '--train-freq', '1',
		        '--target-freq', '5', '--iterations', '12', '--warmup-steps', '20', '--n-envs', '4', '--chunk-steps', '10', '--train-performance', '1.1',
		        '--models-dir', str(tmp / 'models'), '--data-dir', str(tmp / 'data'), '--logs-dir', str(tmp / 'logs'), '--seeds', '1'] + extra
		# the tiny optimal models rarely pass a test, so they are not copied to best/ by the trainer: take them from the run
		result = subprocess.run([sys.executable, str(REPO / 'src' / 'trainers' / ('train_overcooked_%s_dqn_jax.py' % kind))] + args, env=env,
		                        capture_output=True, text=True, timeout=900)
		self.assertEqual(result.returncode, 0, result.stderr[-3000:])
		return result

	def test_trainer(self):
		with tempfile.TemporaryDirectory() as tmp:
			tmp = Path(tmp)
			(tmp / 'data' / 'configs').mkdir(parents=True)
			(tmp / 'data' / 'configs' / 'q_network_architectures.yaml').write_text((REPO / 'data' / 'configs' / 'q_network_architectures.yaml').read_text())
			per_recipe = ['--vdn', '--shaped-reward-final', '0', '--shaped-reward-steps', '100']
			legible = ['--reward', 'info', '--use-opt-vdn', '--test-eps', '0.05', '--tracker']
			optimal_root = tmp / 'models' / 'overcooked_single_vdn_dqn_jax' / LAYOUT / '2-agents'
			for extra in (per_recipe, ['--vdn', '--all-recipes']):
				self.run_trainer(tmp, 'single', extra)
			# one missing recipe is enough to refuse training: it is a candidate goal
			(optimal_root / 'best').mkdir(exist_ok=True)
			for path in (optimal_root / '1').glob('*/*.model'):
				(optimal_root / 'best' / path.name).write_bytes(path.read_bytes())
			(optimal_root / 'best' / 'recipe-1_single_model.model').unlink()
			result = self.run_trainer(tmp, 'legible', per_recipe + legible + ['--goals', '0'])
			self.assertIn('recipe-1_single_model.model not found', result.stdout)
			self.assertFalse((tmp / 'models' / 'overcooked_legible_vdn_dqn_jax').exists())
			path = next((optimal_root / '1').glob('*/recipe-1_single_model.model'))
			(optimal_root / 'best' / path.name).write_bytes(path.read_bytes())

			for extra in (per_recipe, ['--vdn', '--all-recipes']):
				self.run_trainer(tmp, 'legible', extra + legible)
			runs = list((tmp / 'models' / 'overcooked_legible_vdn_dqn_jax' / LAYOUT / '2-agents' / '1').glob('*/*_single_model.model'))
			names = {'recipe-0', 'recipe-1', 'all-recipes'}
			self.assertEqual({p.name.removesuffix('_single_model.model') for p in runs}, names)
			perf = yaml.safe_load((tmp / 'data' / 'performances' / 'overcooked' / 'train_legible_performances_vdn_jax.yaml').read_text())
			self.assertEqual(set(perf[LAYOUT]['2-agents']), names)
			logs = ''.join(p.read_text() for p in (tmp / 'logs').glob('train_overcooked_legible*_log.txt'))
			self.assertIn('1 legible agents, reward info', logs)
			self.assertEqual(logs.count('Greedy policy: passed'), 3)

			# refused before training: a layout without goals to communicate, agents that do not see the recipe
			self.assertIn('single recipe', self.run_trainer(tmp, 'legible', legible, layout='cramped_room').stdout)
			self.assertIn('every agent informed', self.run_trainer(tmp, 'legible', legible + ['--informed-agents', '0']).stdout)

	def test_custom_recipes(self):
		"""--recipes: models and performances under <layout>_r<recipes>, the legible trainer uses the optimal models of the same recipes."""
		recipes, key = ['--recipes', '0,0,1', '0,1,2', '1,1,2'], LAYOUT + '_r001-012-112'
		with tempfile.TemporaryDirectory() as tmp:
			tmp = Path(tmp)
			(tmp / 'data' / 'configs').mkdir(parents=True)
			(tmp / 'data' / 'configs' / 'q_network_architectures.yaml').write_text((REPO / 'data' / 'configs' / 'q_network_architectures.yaml').read_text())
			self.run_trainer(tmp, 'single', ['--vdn'] + recipes)
			optimal_root = tmp / 'models' / 'overcooked_single_vdn_dqn_jax' / key / '2-agents'
			runs = sorted(p.name for p in (optimal_root / '1').glob('*/*_single_model.model'))
			self.assertEqual(runs, ['recipe-%d_single_model.model' % g for g in range(3)])
			self.assertFalse((tmp / 'models' / 'overcooked_single_vdn_dqn_jax' / LAYOUT).exists())
			perf = yaml.safe_load((tmp / 'data' / 'performances' / 'overcooked' / 'train_performances_vdn_jax.yaml').read_text())
			self.assertEqual(set(perf), {key})
			self.assertIn('recipes [[0, 0, 1], [0, 1, 2], [1, 1, 2]]', ''.join(p.read_text() for p in (tmp / 'logs').glob('*_log.txt')))
			# the legible trainer does not take the optimal models of the default recipes
			(optimal_root / 'best').mkdir()
			for path in (optimal_root / '1').glob('*/*.model'):
				(optimal_root / 'best' / path.name).write_bytes(path.read_bytes())
			self.assertIn('not found', self.run_trainer(tmp, 'legible', ['--vdn', '--use-opt-vdn', '--reward', 'info']).stdout)
			self.run_trainer(tmp, 'legible', ['--vdn', '--use-opt-vdn', '--reward', 'info', '--goals', '2'] + recipes)
			runs = list((tmp / 'models' / 'overcooked_legible_vdn_dqn_jax' / key / '2-agents' / '1').glob('*/*_single_model.model'))
			self.assertEqual([p.name for p in runs], ['recipe-2_single_model.model'])


if __name__ == '__main__':
	unittest.main()
