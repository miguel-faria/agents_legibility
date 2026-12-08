import contextlib
import io
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_train_lb_vdn_single_dqn as launcher

CONFIG_DIR = Path(__file__).resolve().parents[1] / 'scripts' / 'env_configs'
EXAMPLE_CONFIG = CONFIG_DIR / 'lb_vdn_single_dqn.toml'


class LauncherConfigTests(unittest.TestCase):
	def setUp(self):
		self.temp_dir = tempfile.TemporaryDirectory()
		self.addCleanup(self.temp_dir.cleanup)
		content = EXAMPLE_CONFIG.read_text(encoding='utf-8')
		for key, value in (('VERSION', '"v1"'), ('LIMITS', '[1, 8]'), ('TRAIN_THRESH', '""')):
			content, count = re.subn(rf'^{key}\s*=.*$', f'{key} = {value}', content, flags=re.MULTILINE)
			self.assertEqual(count, 1)
		self.example = Path(self.temp_dir.name) / 'example.toml'
		self.example.write_text(content, encoding='utf-8')

	def run_launcher(self, config_path):
		with patch.object(sys, 'argv', ['launcher', '--config', str(config_path)]), \
				patch.object(launcher.subprocess, 'run') as run, \
				contextlib.redirect_stdout(io.StringIO()):
			launcher.main()
		return [call.args[0] for call in run.call_args_list]

	def test_example_config_preserves_launches(self):
		commands = self.run_launcher(self.example)
		self.assertEqual(len(commands), 8)
		for i, command in enumerate(commands, 1):
			self.assertTrue(command[1].endswith('/src/trainers/train_lb_single_dqn.py'))
			self.assertEqual(command[command.index('--n-foods-spawn') + 1], str(i))
			self.assertEqual(command[command.index('--buffer') + 1], '2000')
			self.assertEqual(command[command.index('--warmup-steps') + 1], '800')
			self.assertIn('--dueling', command)
			self.assertIn('--ddqn', command)
			self.assertIn('--cnn', command)
			self.assertIn('--vdn', command)
			self.assertIn('--tensorboard', command)
			self.assertIn('--gpu', command)
			self.assertNotIn('--train-performance', command)

	def test_custom_config_reverse_order_and_quoted_paths(self):
		with tempfile.TemporaryDirectory() as directory:
			config = Path(directory) / 'custom.toml'
			content = self.example.read_text(encoding='utf-8')
			for old, new in (
				('LIMITS = [1, 8]', 'LIMITS = [2, 3]'), ('VERSION = "v1"', 'VERSION = "v3"'),
				('USE_HIGHER_CURRICULUM = false', 'USE_HIGHER_CURRICULUM = true'),
				('USE_GPU = true', 'USE_GPU = false'), ('MODELS_DIR = ""', 'MODELS_DIR = "models with spaces"'),
				('TRAIN_THRESH = ""', 'TRAIN_THRESH = 0.9'),
				('BUFFER_SMART_ADD = false', 'BUFFER_SMART_ADD = true'),
				('BUFFER_METHOD = "uniform"', 'BUFFER_METHOD = "weighted"'),
			):
				content = content.replace(old, new)
			config.write_text(content, encoding='utf-8')
			commands = self.run_launcher(config)
		self.assertEqual([cmd[cmd.index('--n-foods-spawn') + 1] for cmd in commands], ['3', '2'])
		for command in commands:
			self.assertTrue(command[1].endswith('/src/trainers/train_lb_single_dqn_v3.py'))
			self.assertNotIn('--gpu', command)
			self.assertEqual(command[command.index('--models-dir') + 1], 'models with spaces')
			self.assertEqual(command[command.index('--buffer-method') + 1], 'weighted')
			self.assertEqual(command[command.index('--train-performance') + 1], '0.900000')

	def test_invalid_and_missing_configs_fail_before_launching(self):
		with tempfile.TemporaryDirectory() as directory:
			config = Path(directory) / 'custom.toml'
			example = self.example.read_text(encoding='utf-8')
			for old, new in (
				('USE_GPU = true', 'USE_GPU = "true"'), ('USE_GPU = true', 'UNKNOWN = 1'),
				('LIMITS = [1, 8]', 'LIMITS = 1'), ('LIMITS = [1, 8]', 'LIMITS = [1]'),
				('LIMITS = [1, 8]', 'LIMITS = [1, true]'), ('BATCH_SIZE = 32', 'BATCH_SIZE = true'),
				('ONLINE_LR = 0.001', 'ONLINE_LR = "0.1"'), ('TRAIN_THRESH = ""', ''),
				('USE_GPU = true', 'USE_GPU = true\nUSE_GPU = false'),
				('USE_GPU = true', 'USE_GPU = "unterminated'), ('[ENV]', '[OTHER]'),
				('EPS_TYPE = "log"', 'EPS_TYPE = "invalid"'), ('SEEDS = [20261205, 20261206, 20261207, 20261208, 20261209]', 'SEEDS = []'),
			):
				with self.subTest(old=old, new=new):
					config.write_text(example.replace(old, new), encoding='utf-8')
					with patch.object(launcher.subprocess, 'run') as run, \
							patch.object(sys, 'argv', ['launcher', '--config', str(config)]), \
							contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
						launcher.main()
					run.assert_not_called()
			with patch.object(launcher.subprocess, 'run') as run, \
					patch.object(sys, 'argv', ['launcher', '--config', str(Path(directory) / 'missing.toml')]), \
					contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
				launcher.main()
			run.assert_not_called()

	def test_partial_configuration_is_rejected(self):
		with tempfile.TemporaryDirectory() as directory:
			config = Path(directory) / 'custom.toml'
			config.write_text('[DQN]\nN_AGENTS = 2\n[TRAIN]\n[ENV]\n', encoding='utf-8')
			with patch.object(launcher.subprocess, 'run') as run, \
					patch.object(sys, 'argv', ['launcher', '--config', str(config)]), \
					contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
				launcher.main()
			self.assertIn('missing', errors.getvalue())
			run.assert_not_called()

	def test_toml_strings_are_literal_and_zero_threshold_is_forwarded(self):
		with tempfile.TemporaryDirectory() as directory:
			config = Path(directory) / 'custom.toml'
			content = self.example.read_text(encoding='utf-8')
			content = content.replace('LIMITS = [1, 8]', 'LIMITS = [2, 2]')
			content = content.replace('DATA_DIR = ""', 'DATA_DIR = "${LB_TEST_ROOT}/data #1"')
			content = content.replace('TRAIN_THRESH = ""', 'TRAIN_THRESH = 0')
			config.write_text(content, encoding='utf-8')
			with patch.dict('os.environ', {'LB_TEST_ROOT': 'root with spaces'}):
				commands = self.run_launcher(config)
		self.assertEqual(len(commands), 1)
		command = commands[0]
		self.assertEqual(command[command.index('--data-dir') + 1], '${LB_TEST_ROOT}/data #1')
		self.assertEqual(command[command.index('--train-performance') + 1], '0.000000')

	def test_slurm_configurations(self):
		for field_len in (8, 10, 15, 20):
			with self.subTest(field_len=field_len):
				cluster = self.run_launcher(CONFIG_DIR / ('lb_vdn_single_dqn_slurm_s%d.toml' % field_len))
				self.assertEqual(len(cluster), 8)
				self.assertEqual([c[c.index('--n-foods-spawn') + 1] for c in cluster], [str(n) for n in range(1, 9)])
				self.assertEqual(cluster[0][cluster[0].index('--field-size') + 1], str(field_len))
				self.assertTrue(cluster[0][1].endswith('train_lb_single_dqn_v2.py'))
				self.assertIn('--use-lower-model', cluster[0])
		local = self.run_launcher(CONFIG_DIR / 'lb_vdn_single_dqn_local.toml')
		self.assertEqual(len(local), 1)
		self.assertTrue(local[0][1].endswith('train_lb_single_dqn_v3.py'))
		self.assertIn('--no-force-coop', local[0])


if __name__ == '__main__':
	unittest.main()
