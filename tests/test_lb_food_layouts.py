#! /usr/bin/env python
"""
Unit tests for the named food layouts of LB-Foraging (data/configs/layouts/lb_foraging/food_layouts.yaml, --food-layout) and for the
resets during training when the layout has more locations than foods spawned: the train chunks of the JAX DQN, legible DQN and MAPPO
trainers are run one step at a time and the environment states before and after every reset are compared.
"""

import logging
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
import yaml

from pathlib import Path
from dl_algos.dqn import DQNetwork
from dl_envs.lb_foraging.food_layouts import food_layout_suffix, load_food_locs
from dl_envs.lb_foraging_jax import LBForagingJax
from trainers import lb_jax_common as common
from trainers import lb_jax_legible_common as legible
from trainers.lb_jax_mappo_common import MAPPOConfig, MAPPONetworks, SequentialObjectivesEnv, init_runner, make_optimizer, make_train_chunk, make_update
from scripts import (run_test_lb_mappo_collaboration, run_train_lb_mappo_jax, run_train_lb_mappo_legible_jax, run_train_lb_vdn_legible_dqn_jax,
                     run_train_lb_vdn_single_dqn_jax)


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data'
CONFIGS = ROOT / 'scripts' / 'env_configs'
FIELD = (8, 8)
POOL = load_food_locs(DATA_DIR, FIELD, 'pool12')
N_SPAWN = 8
N_ENVS = 64
N_STEPS = 200
FOOD_LAYER = 1


class LayoutFileTests(unittest.TestCase):

	def test_stored_layouts(self):
		with open(DATA_DIR / 'configs' / 'layouts' / 'lb_foraging' / 'food_layouts.yaml') as file:
			layouts = yaml.safe_load(file)
		self.assertNotIn('default', layouts)
		n_foods = {'shared_paths': 8, 'max_ambiguity': 8, 'pool12': 12, 'pool16': 16}
		self.assertEqual(set(layouts), set(n_foods))
		for name in ('max_ambiguity', 'pool12', 'pool16'):
			self.assertEqual(list(layouts[name]), ['%dx%d' % (n, n) for n in (8, 10, 15, 20, 25, 50)])
		for name, fields in layouts.items():
			for field_idx in fields:
				with self.subTest(layout=name, field=field_idx):
					field = tuple(int(x) for x in field_idx.split('x'))
					locs = load_food_locs(DATA_DIR, field, name)
					self.assertEqual(len(locs), n_foods[name])
					# No adjacent foods, diagonals included: two agents can always load every food
					for i, a in enumerate(locs):
						for b in locs[:i]:
							self.assertGreater(max(abs(a[0] - b[0]), abs(a[1] - b[1])), 1, (a, b))

	def test_default_layout(self):
		with open(DATA_DIR / 'configs' / 'layouts' / 'lb_foraging' / 'field_configs.yaml') as file:
			expected = yaml.safe_load(file)['food_locs']['8x8']
		self.assertEqual(load_food_locs(DATA_DIR, FIELD), [tuple(loc) for loc in expected])
		self.assertEqual(len(load_food_locs(DATA_DIR, (9, 9))), 81)
		self.assertEqual((food_layout_suffix('default'), food_layout_suffix('pool12')), ('', '_foods-pool12'))

	def test_invalid_layouts(self):
		for field, name in ((FIELD, 'missing'), ((5, 5), 'pool12')):
			with self.assertRaises(ValueError):
				load_food_locs(DATA_DIR, field, name)
		with tempfile.TemporaryDirectory() as tmp:
			layouts_dir = Path(tmp) / 'configs' / 'layouts' / 'lb_foraging'
			layouts_dir.mkdir(parents=True)
			(layouts_dir / 'food_layouts.yaml').write_text('repeated:\n  8x8: [[0, 1], [0, 1]]\noutside:\n  8x8: [[0, 8]]\n')
			for name in ('repeated', 'outside'):
				with self.assertRaises(ValueError):
					load_food_locs(Path(tmp), FIELD, name)


def relative_shape(cells):
	"""Cells relative to the smallest row and column: the same for a set of foods wherever the observing agent is."""
	cells = np.asarray(cells)
	return sorted(map(tuple, (cells - cells.min(axis=0)).tolist()))


class PoolResetTests(unittest.TestCase):
	"""Auto-resets inside the train chunks with 8 foods spawned out of a pool of 12."""

	def make_env(self, grid=False):
		# At most 4 steps per episode, for many resets
		return LBForagingJax(2, 1, FIELD, POOL, 8, 4, True, 2, agent_center=True, grid_observation=grid, obs_layout='fixed')

	def check_resets(self, history, fixed_target=None):
		"""history: (food_active, objective, timestep) of the environments after every step, the first entry before training."""
		active, objective, timestep = (np.stack([np.asarray(step[i]) for step in history]) for i in range(3))
		done = timestep[1:] == 0
		self.assertGreater(done.sum(), 2000)
		# Within an episode foods are only picked, never added or swapped
		self.assertFalse(np.any(active[1:] & ~active[:-1] & ~done[..., None]))

		first_active, first_objective = active[1:][done], objective[1:][done]
		np.testing.assert_array_equal(first_active.sum(axis=-1), N_SPAWN)
		self.assertTrue(np.all(np.take_along_axis(first_active, first_objective[:, None], axis=-1)))
		if fixed_target is not None:
			self.assertTrue(np.all(objective == fixed_target))
		else:
			np.testing.assert_allclose(np.bincount(first_objective, minlength=len(POOL)) / len(first_objective), 1 / len(POOL), atol=0.025)

		# Every other food is spawned with the same probability, 7 of 11
		is_target = np.arange(len(POOL)) == first_objective[:, None]
		others = first_active & ~is_target
		np.testing.assert_allclose(others.sum(axis=0) / np.maximum((~is_target).sum(axis=0), 1), np.where(is_target.all(axis=0), 0, 7 / 11), atol=0.05)
		self.assertGreater(len({row.tobytes() for row in first_active}), 300)

		# The subset of an episode does not depend on the previous one of the same environment
		if fixed_target is not None:
			overlaps = []
			for env in range(done.shape[1]):
				starts = active[1:, env][done[:, env]]
				overlaps += (starts[1:] & starts[:-1]).sum(axis=-1).tolist()
			self.assertAlmostEqual(np.mean(overlaps), 1 + 7 * 7 / 11, delta=0.1)

	@staticmethod
	def snapshot(env_states):
		return jax.device_get((env_states.food_active, env_states.objective, env_states.timestep))

	def test_optimal_dqn(self):
		logger = logging.getLogger('test_lb_food_layouts')
		env = self.make_env(grid=True)
		cnn = [1, [2], [(3, 3)], [(2, 2)]]
		cnn_shape = (*env.obs_shape[1:], env.obs_shape[0])
		agent = DQNetwork(env.n_actions, 1, nn.relu, [8], 0.9, False, False, True, cnn)
		q_values = common.make_q_values(agent.q_network, env.obs_shape, cnn_shape)
		update = common.make_update(common.make_loss(q_values, 0.9, True, False), 8, True, 2)
		foods = np.asarray(POOL)
		for random_objective in (False, True):
			with self.subTest(random_objective=random_objective):
				chunk = common.make_train_chunk(env, q_values, update, N_ENVS, 1, 1, 10 ** 9, 1, 5, 0.1, lambda episodes, steps: jnp.float32(1.0), False,
				                                random_objective)
				obs, env_states = common.reset_envs(env, jax.random.PRNGKey(0), N_ENVS, 5, N_SPAWN, random_objective)
				q_state, target_params = common.init_train_state(agent, agent.q_network, optax.adam(1e-3), obs[0, 0], 1e-3, 0, '', logger, cnn_shape)
				zeros = jnp.zeros(N_ENVS)
				# A buffer of N_ENVS rows holds exactly the transitions of the last step
				carry = common.TrainCarry(q_state=q_state, target_params=target_params, buffer=common.init_buffer(N_ENVS, 2, env.obs_shape, jnp.int8),
				                          env_states=env_states, obs=obs, ep_return=zeros, ep_len=jnp.zeros(N_ENVS, jnp.int32), ep_q=zeros,
				                          vec_step=jnp.int32(0), env_steps=jnp.int32(0), episodes=jnp.int32(0))
				carry = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), carry)
				history = [self.snapshot(carry.env_states)]
				n_checked = 0
				for step in range(N_STEPS):
					carry, _ = chunk(carry, jax.random.PRNGKey(step), jnp.int32(10 ** 9))
					history.append(self.snapshot(carry.env_states))
					if step < 20:
						# The buffer stores the last observation of the episode, not the one of the new subset; the new episode starts from the latter
						next_obs, new_obs = jax.device_get((carry.buffer.next_observations, carry.obs))
						for idx in np.flatnonzero((history[-1][2] == 0) & (np.asarray(carry.buffer.dones) == 0)):
							old_foods, new_foods = (foods[history[i][0][idx]] for i in (-2, -1))
							if (next_obs[idx, 0, FOOD_LAYER] != 0).sum() == len(old_foods):
								self.assertEqual(relative_shape(np.argwhere(next_obs[idx, 0, FOOD_LAYER])), relative_shape(old_foods))
								n_checked += 1
							self.assertEqual(relative_shape(np.argwhere(new_obs[idx, 0, FOOD_LAYER])), relative_shape(new_foods))
				self.assertGreater(n_checked, 50)
				self.check_resets(history, None if random_objective else 5)

	def test_legible_dqn(self):
		logger = logging.getLogger('test_lb_food_layouts')
		env = self.make_env()
		agent = DQNetwork(env.n_actions, 1, nn.relu, [8], 0.9, False, False, False, None)
		q_values = common.make_q_values(agent.q_network, env.obs_shape, None)
		template = common.init_q_params(agent.q_network, jnp.zeros(env.obs_shape), None)
		for all_foods in (False, True):
			with self.subTest(all_foods=all_foods):
				opt_params = template if all_foods else jax.tree_util.tree_map(lambda x: jnp.stack([x] * env.n_foods), template)
				goal_q_fn, true_goal_q_fn = legible.make_optimal_q_fns(env, q_values, all_foods)
				update = legible.make_legible_update(q_values, 0.9, True, True, 8, 2, 1)
				chunk = legible.make_legible_train_chunk(env, q_values, goal_q_fn, true_goal_q_fn, update, N_ENVS, 1, 1, 64, 1, 5, 0.1,
				                                         lambda episodes, steps: jnp.float32(0.5), False, 1, 0.9, 0.5, 0.9, 'simple', True, all_foods)
				obs, env_states = common.reset_envs(env, jax.random.PRNGKey(0), N_ENVS, 5, N_SPAWN, all_foods)
				q_state, target_params = common.init_train_state(agent, agent.q_network, optax.adam(1e-3), obs[0, 0], 1e-3, 0, '', logger, None)
				zeros = jnp.zeros(N_ENVS)
				carry = legible.LegibleCarry(
						q_state=q_state, target_params=target_params, buffer=legible.init_legible_buffer(500, 2, env.obs_shape, jnp.int8), env_states=env_states,
						obs=obs, spawned=env_states.food_active, ep_return=zeros, ep_env_return=zeros, ep_len=jnp.zeros(N_ENVS, jnp.int32), ep_q=zeros,
						vec_step=jnp.int32(0), env_steps=jnp.int32(0), episodes=jnp.int32(0))
				carry = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), carry)
				history, spawned = [self.snapshot(carry.env_states)], np.asarray(carry.spawned)
				for step in range(N_STEPS):
					carry, _ = chunk(carry, jax.random.PRNGKey(step), jnp.int32(10 ** 9), opt_params)
					history.append(self.snapshot(carry.env_states))
					# The candidate goals of the legibility reward are the foods spawned in the current episode
					spawned = np.where((history[-1][2] == 0)[:, None], history[-1][0], spawned)
					np.testing.assert_array_equal(np.asarray(carry.spawned), spawned)
				self.check_resets(history, None if all_foods else 5)

	def test_unspawned_foods_are_not_candidate_goals(self):
		goal_q = jax.random.normal(jax.random.PRNGKey(0), (len(POOL), 2, 6))
		spawned = jnp.arange(len(POOL)) < N_SPAWN
		args = (jnp.array([1, 2]), jnp.int32(3), spawned, jnp.zeros(2), jnp.bool_(False), 1, 0.9, 0.5, 0.9, 'simple', True)
		reward = legible.legible_rewards(goal_q, *args)
		np.testing.assert_allclose(reward, legible.legible_rewards(goal_q.at[N_SPAWN:].add(100.0 * goal_q[N_SPAWN:]), *args), rtol=1e-6)

	def test_mappo(self):
		env = self.make_env()
		seq_env = SequentialObjectivesEnv(env, 2)
		nets = MAPPONetworks(env.n_actions, 1, [8], 1, [8], 0, 4, None)
		config = MAPPOConfig(n_envs=N_ENVS, rollout_steps=1, n_updates=N_STEPS, epochs=1, minibatches=1, gamma=0.99, gae_lambda=0.95, clip_eps=0.2,
		                     vf_coef=0.5, ent_coef=0.01, ent_coef_final=0.0, value_norm=True)
		runner = init_runner(seq_env, nets, make_optimizer(1e-3, 0.5), N_ENVS, N_SPAWN, jax.random.PRNGKey(0))
		chunk = make_train_chunk(make_update(seq_env, nets, config, jnp.int8), 1, N_STEPS)
		history = [self.snapshot(runner.env_states.env)]
		for step in range(N_STEPS):
			runner, _ = chunk(runner, jax.random.PRNGKey(step))
			history.append(self.snapshot(runner.env_states.env))
		self.check_resets(history)


class LauncherTests(unittest.TestCase):

	def test_option_reaches_the_trainers(self):
		with tempfile.TemporaryDirectory() as tmp:
			for launcher, name in ((run_train_lb_vdn_single_dqn_jax, 'lb_vdn_single_dqn_jax'), (run_train_lb_vdn_legible_dqn_jax, 'lb_vdn_legible_dqn_jax_local'),
			                       (run_train_lb_mappo_jax, 'lb_mappo_jax_local'), (run_train_lb_mappo_legible_jax, 'lb_mappo_legible_jax_local')):
				with self.subTest(launcher=launcher.__name__):
					text = (CONFIGS / (name + '.toml')).read_text(encoding='utf-8')
					self.assertIn('FOOD_LAYOUT = "default"', text)
					path = Path(tmp) / 'config.toml'
					for content, expected in ((text, False), (text.replace('FOOD_LAYOUT', '# FOOD_LAYOUT'), False),
					                          (text.replace('FOOD_LAYOUT = "default"', 'FOOD_LAYOUT = "pool12"'), True)):
						path.write_text(content, encoding='utf-8')
						command = launcher.build_command(launcher.load_config(path), 8)
						self.assertEqual('--food-layout pool12' in command, expected)
						self.assertEqual('--food-layout' in command, expected)

	def test_mappo_evaluation_launcher(self):
		self.assertNotIn('--food-layout', run_test_lb_mappo_collaboration.build_args([]))
		self.assertIn(' --food-layout pool12', run_test_lb_mappo_collaboration.build_args(['--food-layout', 'pool12', '--max-foods', '12']))


class EndToEndTests(unittest.TestCase):
	"""Trainers and evaluations with 2 or 3 foods spawned from pool12 in temporary directories."""

	ENV_ARGS = ['--player-level', '1', '--field-size', '8', '--n-food', '12', '--food-level', '2', '--steps-episode', '10', '--obs-layout', 'fixed',
	            '--food-layout', 'pool12']
	DQN_ARGS = ['--architecture', 'v3', '--buffer', '500', '--iterations', '4', '--batch', '8', '--train-freq', '4', '--target-freq', '10', '--alpha', '0.001',
	            '--tau', '0.1', '--init-eps', '1.0', '--final-eps', '0.05', '--eps-decay', '0.5', '--eps-type', 'linear', '--warmup-steps', '32', '--n-envs', '4',
	            '--chunk-steps', '20', '--vdn', '--ddqn', '--seeds', '1']
	CONFIG_DIR = Path('8x8-field') / '2-agents'

	def setUp(self):
		self.tmp = Path(tempfile.mkdtemp())
		self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
		shutil.copytree(DATA_DIR / 'configs', self.tmp / 'data' / 'configs')

	def run_script(self, script, *args, check=True):
		env = dict(os.environ, WANDB_MODE='disabled', PYTHONPATH=os.pathsep.join([str(ROOT / 'src'), str(ROOT)]))
		result = subprocess.run([sys.executable, str(ROOT / script), *args, '--models-dir', str(self.tmp / 'models'), '--data-dir', str(self.tmp / 'data'),
		                         '--logs-dir', str(self.tmp / 'logs')], env=env, text=True, capture_output=True, cwd=self.tmp)
		if check:
			self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
		return result

	def use_as_best(self, models_name, n_spawn):
		"""Untrained models never beat the recorded rate, so best/ may be missing: copy the seed's run."""
		config_dir = self.tmp / 'models' / models_name / self.CONFIG_DIR / ('%d-foods_2-food-level' % n_spawn)
		run = next((config_dir / '1').iterdir())
		shutil.copytree(run, config_dir / 'best', dirs_exist_ok=True)

	def test_dqn_v3_training_and_evaluation(self):
		# The evaluation only plays CNN models
		self.run_script('src/trainers/train_lb_single_dqn_v3_jax.py', '--nagents', '2', '--cnn', *self.DQN_ARGS, *self.ENV_ARGS, '--n-foods-spawn', '2')
		self.use_as_best('lb_coop_single_jax_vdn_dqn_fixed-obs_foods-pool12', 2)
		self.run_script('src/trainers/train_lb_legible_dqn_v3_jax.py', '--n-agents', '2', '--n-players', '2', '--n-leg-agents', '1', '--beta', '0.9', '--cnn',
		                '--reward', 'simple', '--legibility-temp', '0.5', '--use-opt-vdn', *self.DQN_ARGS, *self.ENV_ARGS, '--n-foods-spawn', '2')
		self.use_as_best('lb_coop_legible_jax_vdn_dqn_fixed-obs_foods-pool12', 2)
		for kind in ('single', 'legible'):
			# the evaluation loads the models of one food less after each pick
			config_dir = self.tmp / 'models' / ('lb_coop_%s_jax_vdn_dqn_fixed-obs_foods-pool12' % kind) / self.CONFIG_DIR
			shutil.copytree(config_dir / '2-foods_2-food-level', config_dir / '1-foods_2-food-level')
		self.assertEqual({path.name for path in (self.tmp / 'models').iterdir()},
		                 {'lb_coop_%s_jax_vdn_dqn_fixed-obs_foods-pool12' % kind for kind in ('single', 'legible')})
		records = self.tmp / 'data' / 'performances' / 'lb_foraging'
		self.assertEqual({path.name for path in records.glob('*.yaml')}, {'train_performances_vdn_2a_fixed-obs_foods-pool12_all_foods_jax.yaml',
		                                                                  'train_legible_vdn_performances_2a_fixed-obs_foods-pool12_all_foods_jax.yaml'})
		test_args = ['--mode', '2', '--runs', '2', '--n-agents', '2', '--n-foods-spawn', '2', '--architecture', 'v3', '--cnn', '--vdn', '--ddqn', '--jax', '--version', 'v3',
		             *self.ENV_ARGS]
		self.run_script('tests/test_lb_legible_collaboration.py', *test_args)
		(results,) = records.glob('test_mode-2*.csv')
		self.assertIn('_fixed-obs_foods-pool12_v3_jax', results.name)
		self.assertEqual(len(results.read_text().splitlines()), 3)
		# A wrong number of foods is an error, instead of silently using the first foods of the layout
		result = self.run_script('tests/test_lb_legible_collaboration.py', *[arg if arg != '12' else '8' for arg in test_args], check=False)
		self.assertNotEqual(result.returncode, 0)
		self.assertIn('--n-food is 8', result.stderr)

	def test_mappo_training_and_evaluation(self):
		self.run_script('src/trainers/train_lb_mappo_jax.py', '--nagents', '2', '--architecture', 'v3', '--total-steps', '32', '--n-envs', '4', '--rollout-steps', '8',
		                '--minibatches', '2', '--epochs', '1', '--gru-size', '8', '--seeds', '1', *self.ENV_ARGS, '--n-foods-spawn', '3')
		self.use_as_best('lb_coop_mappo_jax_fixed-obs_foods-pool12', 3)
		self.assertTrue((self.tmp / 'data' / 'performances' / 'lb_foraging' / 'train_performances_mappo_2a_fixed-obs_foods-pool12_jax.yaml').is_file())
		self.run_script('tests/test_lb_mappo_collaboration.py', '--runs', '2', *self.ENV_ARGS, '--n-foods-spawn', '3')
		results = self.tmp / 'data' / 'performances' / 'lb_foraging' / 'mappo_field_8-8_foods-3_agents-2_fixed-obs_foods-pool12_Lbest_Fbest.csv'
		self.assertEqual(len(results.read_text().splitlines()), 3)


if __name__ == '__main__':
	unittest.main()
