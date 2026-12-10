import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_train_lb_vdn_legible_dqn as launcher
from scripts import run_train_lb_vdn_single_dqn as single_launcher  # holds the run loop


CONFIG_DIR = Path(__file__).resolve().parents[1] / 'scripts' / 'env_configs'
LOCAL_CONFIG = CONFIG_DIR / 'lb_vdn_legible_dqn_local.toml'
SLURM_CONFIG = CONFIG_DIR / 'lb_vdn_legible_dqn_slurm.toml'


class LegibleLauncherTests(unittest.TestCase):
	def run_launcher(self, path):
		with patch.object(sys, 'argv', ['launcher', '--config', str(path)]), \
				patch.object(single_launcher.subprocess, 'run') as run, \
				contextlib.redirect_stdout(io.StringIO()):
			launcher.main()
		return [call.args[0] for call in run.call_args_list]

	def test_local_and_slurm_configurations(self):
		local = self.run_launcher(LOCAL_CONFIG)
		slurm = self.run_launcher(SLURM_CONFIG)
		self.assertEqual(len(local), 1)
		self.assertEqual(local[0][local[0].index('--n-foods-spawn') + 1], '2')
		self.assertIn('--use-lower-model', local[0])
		self.assertNotIn('--seeds', local[0])
		self.assertEqual(len(slurm), 8)
		self.assertEqual([cmd[cmd.index('--n-foods-spawn') + 1] for cmd in slurm],
						 [str(i) for i in range(8, 0, -1)])
		self.assertIn('--use-higher-model', slurm[0])
		self.assertEqual(slurm[0][slurm[0].index('--eps-decay') + 1], '0.070000')
		self.assertEqual(slurm[-1][slurm[-1].index('--eps-decay') + 1], '0.175000')

	def test_configurable_options_and_seeds(self):
		with tempfile.TemporaryDirectory() as directory:
			path = Path(directory) / 'custom.toml'
			content = LOCAL_CONFIG.read_text(encoding='utf-8')
			for old, new in (
				('VERSION = "v2"', 'VERSION = "v1"'), ('SEEDS = []', 'SEEDS = [42, 43]'),
				('MODELS_DIR = ""', 'MODELS_DIR = "models with spaces"'),
				('TRAIN_THRESH = ""', 'TRAIN_THRESH = 0'),
				('BUFFER_SMART_ADD = false', 'BUFFER_SMART_ADD = true'),
				('BUFFER_METHOD = "uniform"', 'BUFFER_METHOD = "weighted"'),
				('USE_GPU = true', 'USE_GPU = false'),
			):
				content = content.replace(old, new)
			path.write_text(content, encoding='utf-8')
			command = self.run_launcher(path)[0]
		self.assertTrue(command[1].endswith('/src/trainers/train_lb_legible_dqn.py'))
		self.assertEqual(command[command.index('--seeds') + 1:], ['42', '43'])
		self.assertEqual(command[command.index('--models-dir') + 1], 'models with spaces')
		self.assertEqual(command[command.index('--train-performance') + 1], '0.000000')
		self.assertEqual(command[command.index('--buffer-method') + 1], 'weighted')
		self.assertNotIn('--gpu', command)

	def test_invalid_and_incomplete_configs_fail_before_launch(self):
		example = LOCAL_CONFIG.read_text(encoding='utf-8')
		with tempfile.TemporaryDirectory() as directory:
			path = Path(directory) / 'custom.toml'
			for old, new in (
				('LEG_REWARD = "info"', 'LEG_REWARD = "invalid"'),
				('VERSION = "v2"', 'VERSION = "v3"'),
				('N_LEG_AGENTS = 1', ''), ('[ENV]', '[OTHER]'),
				('SEEDS = []', 'SEEDS = [true]'), ('LIMITS = [2, 2]', 'LIMITS = [2]'),
				('USE_GPU = true', 'USE_GPU = "true"'), ('TRAIN_THRESH = ""', ''),
				('USE_GPU = true', 'USE_GPU = true\nUSE_GPU = false'),
			):
				with self.subTest(old=old, new=new):
					path.write_text(example.replace(old, new), encoding='utf-8')
					with patch.object(sys, 'argv', ['launcher', '--config', str(path)]), \
							patch.object(single_launcher.subprocess, 'run') as run, \
							contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
						launcher.main()
					run.assert_not_called()
			with patch.object(sys, 'argv', ['launcher', '--config', str(path.parent / 'missing.toml')]), \
					patch.object(single_launcher.subprocess, 'run') as run, \
					contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
				launcher.main()
			run.assert_not_called()


if __name__ == '__main__':
	unittest.main()
