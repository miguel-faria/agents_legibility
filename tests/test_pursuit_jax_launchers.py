#! /usr/bin/env python
"""Unit tests for the Pursuit JAX DQN launchers (scripts/run_train_pursuit_{single,legible}_vdn_dqn_jax.py) and their TOML configs."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
import yaml

from pathlib import Path
from unittest.mock import patch

from scripts import run_train_pursuit_single_vdn_dqn_jax as single_launcher
from scripts import run_train_pursuit_legible_vdn_dqn_jax as legible_launcher
from trainers import train_pursuit_single_dqn_jax as single_trainer
from trainers import train_pursuit_legible_dqn_jax as legible_trainer
from trainers.pursuit_jax_common import check_args


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / 'scripts' / 'env_configs'
CONFIGS = {(kind, place): CONFIG_DIR / ('pursuit_vdn_%s_dqn_jax_%s.toml' % (kind, place)) for kind in ('single', 'legible') for place in ('local', 'slurm')}


def run_launcher(launcher, path):
	with patch.object(sys, 'argv', ['launcher', '--config', str(path)]), \
			patch.object(single_launcher.subprocess, 'run') as run, \
			contextlib.redirect_stdout(io.StringIO()):
		launcher.main()
	return [call.args[0] for call in run.call_args_list]


def option(command, name):
	return command[command.index(name) + 1]


def trainer_args(trainer, command):
	"""Parse a launcher command with the trainer's own argument parser."""
	with patch.object(sys, 'argv', command[1:]):
		return trainer.args_parser()


class PursuitJaxLauncherTests(unittest.TestCase):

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

	def test_commands_are_valid_trainer_arguments(self):
		for (kind, place), path in CONFIGS.items():
			launcher, trainer = (single_launcher, single_trainer) if kind == 'single' else (legible_launcher, legible_trainer)
			config = launcher.load_config(path)
			commands = run_launcher(launcher, path)
			expected = list(range(config.LIMITS[0], config.LIMITS[1] + 1))
			with self.subTest(kind=kind, place=place):
				self.assertEqual([len(trainer_args(trainer, c).prey_ids) for c in commands], expected[::-1] if config.USE_HIGHER_CURRICULUM else expected)
				for command in commands:
					self.assertTrue(command[1].endswith('/src/trainers/train_pursuit_%s_dqn_jax.py' % kind))
					args = trainer_args(trainer, command)
					self.assertIsNone(check_args(args))
					self.assertEqual((args.n_envs, args.chunk_steps, args.grad_steps, args.eps_steps), (config.N_ENVS, config.CHUNK_STEPS, config.GRAD_STEPS, config.EPS_STEPS))
					self.assertEqual((args.field_lengths, args.max_steps, args.require_catch, args.prey_type, args.max_preys),
					                 ([config.FIELD_LEN], config.EPISODE_STEPS, config.N_CATCH, config.PREY_TYPE, config.LIMITS[1]))
					self.assertEqual(args.hunter_ids, ['h%d' % (i + 1) for i in range(config.N_AGENTS)])
					self.assertEqual((args.use_vdn, args.use_cnn, args.dueling_dqn, args.use_ddqn, args.use_gpu),
					                 (config.USE_VDN, config.USE_CNN, config.USE_DUELING, config.USE_DDQN, config.USE_GPU))
					self.assertEqual((args.use_lower_model, args.use_higher_model), (config.USE_LOWER_CURRICULUM, config.USE_HIGHER_CURRICULUM))
					self.assertEqual(args.models_dir, config.MODELS_DIR)
					if kind == 'legible':
						self.assertEqual((args.n_leg_agents, args.leg_reward, args.opt_vdn, args.use_tracker),
						                 (config.N_LEG_AGENTS, config.LEG_REWARD, config.OPT_VDN, config.USE_TRACKER))
					else:
						self.assertEqual(args.use_tensorboard, config.USE_TENSORBOARD)

	def test_legible_configs_match_their_optimal_config(self):
		# the legible models need the optimal models of the same configuration, in the same directories
		shared = ('N_AGENTS', 'ARCHITECTURE', 'USE_CNN', 'USE_DUELING', 'USE_DDQN', 'FIELD_LEN', 'EPISODE_STEPS', 'N_CATCH', 'CATCH_REWARD', 'PREY_TYPE',
		          'LIMITS', 'MODELS_DIR', 'DATA_DIR')
		for place in ('local', 'slurm'):
			with self.subTest(place=place):
				optimal = single_launcher.load_config(CONFIGS['single', place])
				legible = legible_launcher.load_config(CONFIGS['legible', place])
				for key in shared:
					self.assertEqual(getattr(legible, key), getattr(optimal, key), key)
				self.assertEqual(legible.OPT_VDN, optimal.USE_VDN)

	def test_options(self):
		path = self.custom(CONFIGS['single', 'local'], ('SEEDS = [6102023]', 'SEEDS = [1, 2]'), ('TRAIN_THRESH = ""', 'TRAIN_THRESH = 0'),
		                   ('MODELS_DIR = ""', 'MODELS_DIR = "models with spaces"'), ('CURRICULUM_PATH = ""', 'CURRICULUM_PATH = "a b.model"'),
		                   ('USE_CNN = true', 'USE_CNN = false'), ('RESTART = false', 'RESTART = true'))
		command = run_launcher(single_launcher, path)[0]
		args = trainer_args(single_trainer, command)
		self.assertEqual((args.seeds, args.min_train_performance, args.models_dir), ([1, 2], 0.0, 'models with spaces'))
		self.assertEqual((args.use_general_model, args.curriculum_path, args.use_cnn), (True, 'a b.model', False))
		self.assertEqual(args.restart_info, ['20230724-171745', '2-preys', '2'])
		self.assertNotIn('--seeds', run_launcher(legible_launcher, CONFIGS['legible', 'local'])[0])

	def test_invalid_configs_fail_before_launch(self):
		for launcher, source, replacements in (
			(single_launcher, CONFIGS['single', 'local'], (('PREY_TYPE = "idle"', 'PREY_TYPE = "other"'), ('N_CATCH = 2', 'N_CATCH = 5'),
			                                               ('LIMITS = [1, 4]', 'LIMITS = [3, 2]'), ('LIMITS = [1, 4]', 'LIMITS = [0, 2]'),
			                                               ('N_ENVS = 8', 'N_ENVS = 0'), ('GRAD_STEPS = 1', ''), ('[JAX]', '[OTHER]'),
			                                               ('USE_HIGHER_CURRICULUM = false', 'USE_HIGHER_CURRICULUM = true'), ('SEEDS = [6102023]', 'SEEDS = []'),
			                                               ('[TRAIN]', '[TRAIN]\nVERSION = "v2"'))),
			(legible_launcher, CONFIGS['legible', 'local'], (('LEG_REWARD = "info"', 'LEG_REWARD = "x"'), ('N_LEG_AGENTS = 1', 'N_LEG_AGENTS = 3'),
			                                                 ('USE_TRACKER', 'USE_TENSORBOARD'), ('EPS_DECAY =', 'EPS_DECAY = 0 #'), ('OPT_VDN = true', ''))),
		):
			for old, new in replacements:
				with self.subTest(launcher=launcher.__name__, old=old, new=new):
					with patch.object(sys, 'argv', ['launcher', '--config', str(self.custom(source, (old, new)))]), \
							patch.object(single_launcher.subprocess, 'run') as run, \
							contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
						launcher.main()
					run.assert_not_called()

	def test_wrappers_use_the_launchers_and_configs(self):
		for kind in ('single', 'legible'):
			wrapper = (ROOT / 'scripts' / ('run_train_pursuit_%s_vdn_dqn_jax_slurm_conda.sh' % kind)).read_text(encoding='utf-8')
			with self.subTest(kind=kind):
				self.assertIn('run_train_pursuit_%s_vdn_dqn_jax.py --config "$config"' % kind, wrapper)
				for place in ('local', 'slurm'):
					self.assertIn('env_configs/pursuit_vdn_%s_dqn_jax_%s.toml' % (kind, place), wrapper)
					self.assertTrue(CONFIGS[kind, place].is_file())

	def test_optimal_then_legible_end_to_end(self):
		"""Run both launchers for real with a tiny configuration in temporary directories (wandb disabled, CPU)."""
		tmp = Path(self.temp_dir.name)
		(tmp / 'data' / 'configs').mkdir(parents=True)
		(tmp / 'data' / 'configs' / 'q_network_architectures.yaml').write_text((ROOT / 'data' / 'configs' / 'q_network_architectures.yaml').read_text())
		small = (('FIELD_LEN = 10', 'FIELD_LEN = 4'), ('EPISODE_STEPS = 400', 'EPISODE_STEPS = 15'), ('N_CATCH = 2', 'N_CATCH = 1'),
		         ('LIMITS = [1, 4]', 'LIMITS = [1, 2]'), ('BUFFER_SIZE = 5000', 'BUFFER_SIZE = 300'), ('BATCH_SIZE = 32', 'BATCH_SIZE = 8'),
		         ('N_ENVS = 8', 'N_ENVS = 4'), ('CHUNK_STEPS = 500', 'CHUNK_STEPS = 10'), ('WARMUP = 800', 'WARMUP = 20'),
		         ('DATA_DIR = ""', 'DATA_DIR = "%s"' % (tmp / 'data').as_posix()), ('LOGS_DIR = ""', 'LOGS_DIR = "%s"' % (tmp / 'logs').as_posix()),
		         ('MODELS_DIR = ""', 'MODELS_DIR = "%s"' % (tmp / 'models').as_posix()), ('EPS_STEPS = ', 'EPS_STEPS = 300 #'))
		env = dict(os.environ, WANDB_MODE='disabled', JAX_PLATFORMS='cpu', PYTHONPATH=os.pathsep.join([str(ROOT / 'src'), str(ROOT)]))
		for kind, iterations in (('single', ('ITERATIONS = 2000', 'ITERATIONS = 12')), ('legible', ('ITERATIONS = 1500', 'ITERATIONS = 12'))):
			config = tmp / ('%s.toml' % kind)
			config.write_text(self.custom(CONFIGS[kind, 'local'], iterations, *small).read_text(encoding='utf-8'), encoding='utf-8')
			result = subprocess.run([sys.executable, str(ROOT / 'scripts' / ('run_train_pursuit_%s_vdn_dqn_jax.py' % kind)), '--config', str(config)],
			                        env=env, capture_output=True, text=True, timeout=900)
			self.assertEqual(result.returncode, 0, result.stderr[-2000:])
			self.assertNotIn('Caught', result.stdout)
		for kind in ('single', 'legible'):
			for n in (1, 2):
				best = tmp / 'models' / ('pursuit_%s_vdn_dqn_jax' % kind) / '4x4-field' / '2-hunters' / 'idle-prey' / 'best' / ('%d-preys_single_model.model' % n)
				self.assertTrue(best.is_file(), best)
		perf = yaml.safe_load((tmp / 'data' / 'performances' / 'pursuit' / 'train_legible_performances_idle_vdn_jax.yaml').read_text())
		self.assertEqual(set(perf['4x4']['2-hunters']), {'1-preys', '2-preys'})


if __name__ == '__main__':
	unittest.main()
