import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dl_envs.lb_foraging.food_layouts import load_food_locs
from scripts import run_train_lb_vdn_single_dqn_jax as single_launcher
from scripts import run_train_lb_vdn_legible_dqn_jax as legible_launcher
from scripts import run_train_lb_vdn_single_dqn as numpy_launcher  # holds the run loop
from trainers.lb_jax_common import make_eps_fn


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / 'scripts' / 'env_configs'
SINGLE_CONFIG = CONFIG_DIR / 'lb_vdn_single_dqn_jax.toml'
SINGLE_SLURM_CONFIG = CONFIG_DIR / 'lb_vdn_single_dqn_jax_slurm_s8.toml'
LEGIBLE_CONFIG = CONFIG_DIR / 'lb_vdn_legible_dqn_jax_local.toml'
LEGIBLE_SLURM_CONFIG = CONFIG_DIR / 'lb_vdn_legible_dqn_jax_slurm.toml'


def run_launcher(launcher, path):
	with patch.object(sys, 'argv', ['launcher', '--config', str(path)]), \
			patch.object(numpy_launcher.subprocess, 'run') as run, \
			contextlib.redirect_stdout(io.StringIO()):
		launcher.main()
	return [call.args[0] for call in run.call_args_list]


def option(command, name):
	return command[command.index(name) + 1]


class JaxLauncherTests(unittest.TestCase):
	def setUp(self):
		self.temp_dir = tempfile.TemporaryDirectory()
		self.addCleanup(self.temp_dir.cleanup)

	def custom(self, source, *replacements):
		content = source.read_text(encoding='utf-8')
		for old, new in replacements:
			self.assertIn(old, content)
			content = content.replace(old, new)
		path = Path(self.temp_dir.name) / 'custom.toml'
		path.write_text(content, encoding='utf-8')
		return path

	def assert_fails(self, launcher, path):
		with patch.object(sys, 'argv', ['launcher', '--config', str(path)]), \
				patch.object(numpy_launcher.subprocess, 'run') as run, \
				contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
			launcher.main()
		run.assert_not_called()

	def test_single_configurations(self):
		local = run_launcher(single_launcher, SINGLE_CONFIG)
		self.assertEqual([option(c, '--n-foods-spawn') for c in local], [str(n) for n in range(1, 9)])
		for command in local:
			self.assertTrue(command[1].endswith('/src/trainers/train_lb_single_dqn_v2_jax.py'))
			config = single_launcher.load_config(SINGLE_CONFIG)
			self.assertEqual((option(command, '--n-envs'), option(command, '--chunk-steps'), option(command, '--grad-steps')),
			                 (str(config.N_ENVS), str(config.CHUNK_STEPS), str(config.GRAD_STEPS)))
			self.assertEqual(option(command, '--obs-layout'), 'legacy')
			self.assertEqual(option(command, '--eps-steps'), str(single_launcher.load_config(SINGLE_CONFIG).EPS_STEPS))
			for flag in ('--vdn', '--ddqn', '--dueling', '--cnn', '--gpu', '--tensorboard'):
				self.assertIn(flag, command)
			for flag in ('--max-cycles', '--cycle-type', '--render'):
				self.assertNotIn(flag, command)
		cluster = run_launcher(single_launcher, SINGLE_SLURM_CONFIG)
		self.assertEqual([option(c, '--n-foods-spawn') for c in cluster], [str(n) for n in range(1, 9)])
		self.assertIn('--use-lower-model', cluster[0])

	def test_single_v3_and_options(self):
		path = self.custom(SINGLE_CONFIG, ('VERSION = "v2"', 'VERSION = "v3"'), ('OBS_LAYOUT = "legacy"', 'OBS_LAYOUT = "fixed"'),
		                   ('N_ENVS = 16', 'N_ENVS = 4'), ('NO_FORCE_COOP = false', 'NO_FORCE_COOP = true'),
		                   ('MODELS_DIR = ""', 'MODELS_DIR = "models with spaces"'))
		command = run_launcher(single_launcher, path)[0]
		self.assertTrue(command[1].endswith('/src/trainers/train_lb_single_dqn_v3_jax.py'))
		self.assertEqual(option(command, '--obs-layout'), 'fixed')
		self.assertEqual(option(command, '--n-envs'), '4')
		self.assertEqual(option(command, '--models-dir'), 'models with spaces')
		self.assertIn('--no-force-coop', command)

	def test_legible_configurations(self):
		local = run_launcher(legible_launcher, LEGIBLE_CONFIG)
		self.assertEqual(len(local), 1)
		command = local[0]
		self.assertTrue(command[1].endswith('/src/trainers/train_lb_legible_dqn_jax.py'))
		self.assertEqual(option(command, '--n-foods-spawn'), '2')
		self.assertEqual(option(command, '--n-leg-agents'), '1')
		self.assertEqual(option(command, '--reward'), 'info')
		self.assertEqual(option(command, '--obs-layout'), 'legacy')
		self.assertEqual(option(command, '--eps-steps'), str(legible_launcher.load_config(LEGIBLE_CONFIG).EPS_STEPS))
		for flag in ('--vdn', '--use-opt-vdn', '--tracker', '--use-lower-model'):
			self.assertIn(flag, command)
		self.assertNotIn('--seeds', command)
		cluster = run_launcher(legible_launcher, LEGIBLE_SLURM_CONFIG)
		self.assertEqual([option(c, '--n-foods-spawn') for c in cluster], [str(i) for i in range(8, 0, -1)])
		cluster_config = legible_launcher.load_config(LEGIBLE_SLURM_CONFIG)
		self.assertEqual(option(cluster[0], '--eps-decay'), '%f' % cluster_config.EPS_DECAY)
		self.assertEqual(option(cluster[0], '--eps-type'), cluster_config.EPS_TYPE)
		self.assertEqual(option(cluster[-1], '--eps-decay'), '0.175000')
		self.assertEqual(option(cluster[-1], '--eps-type'), 'log')

	def test_field_size_configs_match_optimal(self):
		# each legible per-field-size config must use the field, budget, JAX and network settings of its optimal counterpart
		shared = ('N_AGENTS', 'ARCHITECTURE', 'USE_CNN', 'USE_DUELING', 'USE_DDQN', 'BUFFER_SIZE', 'ITERATIONS', 'BATCH_SIZE', 'WARMUP', 'SEEDS',
		          'N_ENVS', 'CHUNK_STEPS', 'GRAD_STEPS', 'EPS_STEPS', 'EPS_TYPE', 'EPS_DECAY', 'START_EPS', 'FINAL_EPS', 'N_FOODS', 'FIELD_LEN', 'EPISODE_STEPS', 'PLAYER_LEVEL', 'FOOD_LVL', 'LIMITS',
		          'NO_FORCE_COOP', 'OBS_LAYOUT', 'FOOD_LAYOUT', 'VERSION')
		for size, name in [(size, 's%d' % size) for size in (8, 10, 15, 20, 25, 50)] + [(size, 'slurm_s%d' % size) for size in (25, 50)]:
			with self.subTest(name=name):
				optimal = single_launcher.load_config(CONFIG_DIR / ('lb_vdn_single_dqn_jax_%s.toml' % name))
				legible = legible_launcher.load_config(CONFIG_DIR / ('lb_vdn_legible_dqn_jax_%s.toml' % name))
				self.assertEqual(legible.FIELD_LEN, size)
				self.assertEqual(legible.N_PLAYERS, legible.N_AGENTS)
				self.assertEqual(len(load_food_locs(ROOT / 'data', (size, size), optimal.FOOD_LAYOUT)), optimal.N_FOODS)
				for key in shared:
					self.assertEqual(getattr(legible, key), getattr(optimal, key), key)
				commands = run_launcher(legible_launcher, CONFIG_DIR / ('lb_vdn_legible_dqn_jax_%s.toml' % name))
				self.assertEqual(len(commands), legible.LIMITS[1] - legible.LIMITS[0] + 1)
				self.assertEqual(option(commands[0], '--field-size'), str(size))

	def test_legible_v3(self):
		path = self.custom(LEGIBLE_CONFIG, ('VERSION = "v2"', 'VERSION = "v3"'), ('SEEDS = []', 'SEEDS = [1, 2]'), ('TRAIN_THRESH = ""', 'TRAIN_THRESH = 0'))
		command = run_launcher(legible_launcher, path)[0]
		self.assertTrue(command[1].endswith('/src/trainers/train_lb_legible_dqn_v3_jax.py'))
		self.assertEqual(command[command.index('--seeds') + 1:], ['1', '2'])
		self.assertEqual(option(command, '--train-performance'), '0.000000')

	def test_epsilon_follows_episodes_without_eps_steps(self):
		episodes = ('EPS_STEPS =', 'EPS_STEPS = 0 #')
		for launcher, source in ((single_launcher, SINGLE_CONFIG), (legible_launcher, LEGIBLE_SLURM_CONFIG)):
			path = self.custom(source, episodes)
			commands = run_launcher(launcher, path)
			self.assertEqual(len(commands), 8)
			for command in commands:
				# every number of foods, also the single one of the legible launcher, uses the configured linear schedule
				with self.subTest(launcher=launcher.__name__, n_foods_spawn=option(command, '--n-foods-spawn')):
					self.assertNotIn('--eps-steps', command)
					self.assertEqual((option(command, '--eps-type'), option(command, '--eps-decay')), ('linear', '0.750000'))
			for eps_type in ('log', 'exp', 'epoch'):
				with self.subTest(launcher=launcher.__name__, eps_type=eps_type):
					self.assert_fails(launcher, self.custom(source, episodes, ('EPS_TYPE = "linear"', 'EPS_TYPE = "%s"' % eps_type)))

	def test_episode_schedule_of_the_trainers(self):
		# without eps_steps, linear reaches final_eps after decay * n_iterations episodes, whatever the number of environment steps
		eps_fn = make_eps_fn('linear', 1.0, 0.05, 0.75, 5000, 400)
		for env_steps in (0, 10 ** 6):
			for episodes, eps in ((0, 1.0), (1250, 0.68333), (2500, 0.36667), (3750, 0.05), (5000, 0.05)):
				self.assertAlmostEqual(float(eps_fn(episodes, env_steps)), eps, places=4)

	def test_invalid_configs_fail_before_launch(self):
		for launcher, source, replacements in (
			(single_launcher, SINGLE_CONFIG, (('VERSION = "v2"', 'VERSION = "jax"'), ('VERSION = "v2"', 'VERSION = "v1"'),
			                                  ('OBS_LAYOUT = "legacy"', 'OBS_LAYOUT = "other"'), ('OBS_LAYOUT = "legacy"', ''),
			                                  ('N_ENVS = 16', 'N_ENVS = 0'), ('GRAD_STEPS = 1', ''), ('[JAX]', '[OTHER]'),
			                                  ('[TRAIN]', '[TRAIN]\nMAX_CYCLES = 100'), ('EPS_STEPS =', 'OTHER_STEPS ='),
			                                  ('EPS_STEPS =', 'EPS_STEPS = -1 #'))),
			(legible_launcher, LEGIBLE_CONFIG, (('VERSION = "v2"', 'VERSION = "v1"'), ('CHUNK_STEPS =', 'CHUNK_STEPS = 0 #'),
			                                    ('N_PLAYERS = 2', 'N_PLAYERS = 3'), ('LEG_REWARD = "info"', 'LEG_REWARD = "x"'),
			                                    ('OBS_LAYOUT = "legacy"', ''), ('EPS_STEPS =', 'OTHER_STEPS ='), ('EPS_DECAY =', 'EPS_DECAY = 0 #'))),
		):
			for old, new in replacements:
				with self.subTest(launcher=launcher.__name__, old=old, new=new):
					self.assert_fails(launcher, self.custom(source, (old, new)))


if __name__ == '__main__':
	unittest.main()
