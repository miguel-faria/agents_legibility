#! /usr/bin/env python
"""
Unit tests for the Overcooked JAX DQN launchers (scripts/run_train_overcooked_{single,legible}_vdn_dqn_jax.py) and their TOML configs, and for
the --recipes {default,custom} option of every Overcooked launcher (scripts/overcooked_recipes.py, data/configs/overcooked/custom_recipes.yaml).
"""

import contextlib
import io
import sys
import tempfile
import unittest
import yaml

from pathlib import Path
from unittest.mock import patch

from jaxmarl.environments.overcooked_v2 import overcooked_v2_layouts
from scripts import run_train_lb_vdn_single_dqn as base_launcher
from scripts import run_train_overcooked_single_vdn_dqn_jax as single_launcher
from scripts import run_train_overcooked_legible_vdn_dqn_jax as legible_launcher
from scripts import run_train_overcooked_mappo_jax as mappo_launcher
from scripts import run_train_overcooked_mappo_legible_jax as mappo_legible_launcher
from scripts import run_test_mappo_collaboration as test_launcher
from scripts import overcooked_recipes
from dl_envs.overcooked_v2_jax import OvercookedV2Jax
from trainers import train_overcooked_single_dqn_jax as single_trainer
from trainers import train_overcooked_legible_dqn_jax as legible_trainer
from trainers import train_overcooked_mappo_jax as mappo_trainer
from trainers.overcooked_jax_common import check_args


CONFIG_DIR = Path(__file__).resolve().parents[1] / 'scripts' / 'env_configs'
KINDS = {'single': (single_launcher, single_trainer), 'legible': (legible_launcher, legible_trainer)}
CONFIGS = {(kind, place): CONFIG_DIR / ('overcooked_vdn_%s_dqn_jax_%s.toml' % (kind, place)) for kind in KINDS for place in ('local', 'slurm')}
LEGIBLE_KEYS = {'N_LEG_AGENTS', 'LEG_REWARD', 'BETA', 'TEMP', 'OPT_VDN'}


def run_launcher(launcher, path, *options):
	with patch.object(sys, 'argv', ['launcher', '--config', str(path), *options]), patch.object(base_launcher.subprocess, 'run') as run, \
			contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
		launcher.main()
	return [call.args[0] for call in run.call_args_list]


def trainer_args(trainer, command):
	"""Parse a launcher command with the trainer's own argument parser."""
	with patch.object(sys, 'argv', command[1:]):
		return trainer.args_parser()


class OvercookedJaxLauncherTests(unittest.TestCase):

	def setUp(self):
		self.temp_dir = tempfile.TemporaryDirectory()
		self.addCleanup(self.temp_dir.cleanup)

	def custom(self, source, **settings):
		"""A copy of a config with some 'KEY = value' lines replaced (None removes the line)."""
		lines = source.read_text(encoding='utf-8').splitlines()
		for key, value in settings.items():
			index = [i for i, text in enumerate(lines) if text.startswith(key + ' =')]
			self.assertEqual(len(index), 1, key)
			lines[index[0]] = '' if value is None else '%s = %s' % (key, value)
		path = Path(self.temp_dir.name) / 'custom.toml'
		path.write_text('\n'.join(lines), encoding='utf-8')
		return path

	def test_commands_are_valid_trainer_arguments(self):
		for (kind, place), path in CONFIGS.items():
			launcher, trainer = KINDS[kind]
			config = launcher.load_config(path)
			commands = run_launcher(launcher, path)
			with self.subTest(kind=kind, place=place):
				self.assertEqual([trainer_args(trainer, command).layout for command in commands], config.LAYOUTS)
				for command in commands:
					self.assertTrue(Path(command[1]).is_file())
					self.assertEqual(Path(command[1]).name, 'train_overcooked_%s_dqn_jax.py' % kind)
					args = trainer_args(trainer, command)
					self.assertIsNone(check_args(args))
					self.assertIn(args.layout, overcooked_v2_layouts)
					for name, key in (('architecture', 'ARCHITECTURE'), ('buffer_size', 'BUFFER_SIZE'), ('gamma', 'GAMMA'), ('dueling_dqn', 'USE_DUELING'),
					                  ('use_ddqn', 'USE_DDQN'), ('use_cnn', 'USE_CNN'), ('use_vdn', 'USE_VDN'), ('buffer_smart_add', 'BUFFER_SMART_ADD'),
					                  ('n_iterations', 'ITERATIONS'), ('batch_size', 'BATCH_SIZE'), ('train_freq', 'TRAIN_FREQ'), ('target_freq', 'TARGET_FREQ'),
					                  ('learn_rate', 'ONLINE_LR'), ('target_learn_rate', 'TARGET_LR'), ('initial_eps', 'START_EPS'), ('final_eps', 'FINAL_EPS'),
					                  ('eps_decay', 'EPS_DECAY'), ('eps_type', 'EPS_TYPE'), ('test_eps', 'TEST_EPS'), ('use_gpu', 'USE_GPU'), ('seeds', 'SEEDS'),
					                  ('warmup', 'WARMUP'), ('models_dir', 'MODELS_DIR'), ('data_dir', 'DATA_DIR'), ('logs_dir', 'LOGS_DIR'),
					                  ('n_envs', 'N_ENVS'), ('chunk_steps', 'CHUNK_STEPS'), ('grad_steps', 'GRAD_STEPS'), ('eps_steps', 'EPS_STEPS'),
					                  ('all_recipes', 'ALL_RECIPES'), ('max_steps', 'EPISODE_STEPS'), ('shaped_reward_scale', 'SHAPED_REWARD'),
					                  ('shaped_reward_final', 'SHAPED_REWARD_FINAL'), ('shaped_reward_steps', 'SHAPED_REWARD_STEPS'),
					                  ('random_agent_positions', 'RANDOM_AGENT_POSITIONS'), ('fixed_test_positions', 'FIXED_TEST_POSITIONS')):
						self.assertEqual(getattr(args, name), getattr(config, key), key)
					self.assertEqual((args.goals, args.recipes, args.agent_view_size), (config.GOALS or None, None, config.AGENT_VIEW_SIZE or None))
					if kind == 'legible':
						self.assertEqual((args.n_leg_agents, args.leg_reward, args.beta, args.temp, args.opt_vdn, args.use_tracker),
						                 (config.N_LEG_AGENTS, config.LEG_REWARD, config.BETA, config.TEMP, config.OPT_VDN, config.USE_TRACKER))
					else:
						self.assertEqual(args.use_tensorboard, config.USE_TRACKER)

	def test_legible_configs_match_their_optimal_config(self):
		for place in ('local', 'slurm'):
			optimal = vars(single_launcher.load_config(CONFIGS['single', place]))
			legible = vars(legible_launcher.load_config(CONFIGS['legible', place]))
			with self.subTest(place=place):
				self.assertEqual(set(legible) - set(optimal), LEGIBLE_KEYS)
				for key in set(optimal) - {'LAYOUTS'}:
					self.assertEqual(legible[key], optimal[key], key)
				self.assertLessEqual(set(legible['LAYOUTS']), set(optimal['LAYOUTS']))
				self.assertEqual(legible['OPT_VDN'], optimal['USE_VDN'])

	def test_options(self):
		for kind, (launcher, trainer) in KINDS.items():
			path = self.custom(CONFIGS[kind, 'local'], GOALS='[0, 1]', AGENT_VIEW_SIZE='2', MODELS_DIR='"models with spaces"', TRAIN_THRESH='0',
			                   CURRICULUM_PATH='"a b.model"', RESTART='true', RESTART_DIR='"1/20260101-000000"', RESTART_MODEL='"recipe-0"', SEEDS='[1, 2]',
			                   USE_CNN='false', NEGATIVE_REWARDS='true', IMPROVE_TRAINED_MODEL='true')
			args = trainer_args(trainer, run_launcher(launcher, path)[0])
			self.assertIsNone(check_args(args))
			self.assertEqual((args.goals, args.agent_view_size, args.models_dir, args.min_train_performance), ([0, 1], 2, 'models with spaces', 0.0))
			self.assertEqual((args.use_general_model, args.curriculum_path, args.seeds), (True, 'a b.model', [1, 2]))
			self.assertEqual((args.restart_train, args.restart_info), (True, ['1/20260101-000000', 'recipe-0']))
			self.assertEqual((args.use_cnn, args.negative_rewards, args.improve_trained_model), (False, True, True))
			path = self.custom(CONFIGS[kind, 'local'], ALL_RECIPES='true')
			self.assertTrue(trainer_args(trainer, run_launcher(launcher, path)[0]).all_recipes)

	def test_invalid_configs_fail_before_launch(self):
		invalid = [dict(LAYOUTS='[]'), dict(LAYOUTS='[1]'), dict(N_ENVS='0'), dict(TEST_EPS='2'), dict(EPS_DECAY='0'), dict(EPS_TYPE='"x"'),
		           dict(GOALS='[-1]'), dict(GOALS='["0"]'), dict(GOALS='[0]', ALL_RECIPES='true'), dict(SHAPED_REWARD_STEPS='0'),
		           dict(AGENT_VIEW_SIZE='-1'), dict(RESTART='true'), dict(GRAD_STEPS=None), dict(SEEDS='[]')]
		legible = [dict(LEG_REWARD='"x"'), dict(N_LEG_AGENTS='0'), dict(TEMP='0'), dict(OPT_VDN=None)]
		for kind, cases in (('single', invalid), ('legible', invalid + legible)):
			for settings in cases:
				with self.subTest(kind=kind, settings=settings), self.assertRaises(SystemExit):
					run_launcher(KINDS[kind][0], self.custom(CONFIGS[kind, 'local'], **settings))



class OvercookedRecipesOptionTests(unittest.TestCase):
	"""--recipes {default,custom} of the Overcooked training and test launchers."""

	def setUp(self):
		self.temp_dir = tempfile.TemporaryDirectory()
		self.addCleanup(self.temp_dir.cleanup)
		with open(overcooked_recipes.CUSTOM_RECIPES_FILE) as f:
			self.file_recipes = yaml.safe_load(f)

	def test_custom_recipes_file_is_valid_for_every_layout(self):
		"""Every list of the file builds an OvercookedV2Jax whose goals are those recipes."""
		self.assertTrue(self.file_recipes)
		for layout, recipes in self.file_recipes.items():
			with self.subTest(layout=layout):
				self.assertIn(layout, overcooked_v2_layouts)
				self.assertGreaterEqual(len(recipes), 2)
				self.assertEqual(overcooked_recipes.load_custom_recipes([layout])[layout], recipes)
				self.assertEqual(OvercookedV2Jax(layout, recipes=recipes).recipes.tolist(), recipes)

	def train_commands(self, launcher, config, *options):
		return run_launcher(launcher, CONFIG_DIR / config, *options)

	def test_training_launchers(self):
		cases = ((single_launcher, single_trainer, 'overcooked_vdn_single_dqn_jax_local.toml'),
		         (legible_launcher, legible_trainer, 'overcooked_vdn_legible_dqn_jax_local.toml'),
		         (mappo_launcher, mappo_trainer, 'overcooked_mappo_jax_local.toml'),
		         (mappo_legible_launcher, mappo_trainer, 'overcooked_mappo_legible_jax_local.toml'))
		for launcher, trainer, config in cases:
			with self.subTest(launcher=launcher.__name__):
				layouts = launcher.load_config(CONFIG_DIR / config).LAYOUTS
				for options in ((), ('--recipes', 'default')):
					commands = self.train_commands(launcher, config, *options)
					self.assertEqual([trainer_args(trainer, command).recipes for command in commands], [None] * len(layouts))
				commands = self.train_commands(launcher, config, '--recipes', 'custom')
				self.assertEqual([trainer_args(trainer, command).layout for command in commands], layouts)
				self.assertEqual([trainer_args(trainer, command).recipes for command in commands], [self.file_recipes[layout] for layout in layouts])

	def test_custom_recipes_errors(self):
		path = Path(self.temp_dir.name) / 'recipes.yaml'
		for content, message in (('grounded_coord_ring: [[0, 0, 1]]\n', 'no custom recipes'), ('cramped_room: [[0, 0]]\n', 'must be a non-empty list'),
		                         ('cramped_room: []\n', 'must be a non-empty list'), ('cramped_room: [[0, 0, -1]]\n', 'must be a non-empty list')):
			path.write_text(content)
			with self.subTest(content=content), self.assertRaisesRegex(ValueError, message):
				overcooked_recipes.load_custom_recipes(['cramped_room'], path)
		with self.assertRaisesRegex(ValueError, 'not found'):
			overcooked_recipes.load_custom_recipes(['cramped_room'], Path(self.temp_dir.name) / 'missing.yaml')
		# a layout of the TOML without custom recipes stops the launcher before any run
		path.write_text('two_rooms: [[0, 0, 1], [0, 1, 1]]\n')
		with patch.object(overcooked_recipes, 'CUSTOM_RECIPES_FILE', path), patch.object(base_launcher.subprocess, 'run') as run, \
				self.assertRaises(SystemExit):
			run_launcher(single_launcher, CONFIG_DIR / 'overcooked_vdn_single_dqn_jax_local.toml', '--recipes', 'custom')
		run.assert_not_called()
		with self.assertRaises(SystemExit):
			run_launcher(single_launcher, CONFIG_DIR / 'overcooked_vdn_single_dqn_jax_local.toml', '--recipes', 'other')

	def test_test_launcher(self):
		config_path = Path(__file__).resolve().parents[1] / 'scripts' / 'test_configs' / 'overcooked_mappo_collaboration_default.toml'
		config = test_launcher.load_config(config_path, 'overcooked')
		default = test_launcher.build_command(config, 'overcooked', 2, 0)
		self.assertNotIn('--recipes', default)
		overcooked_recipes.set_recipes(config, 'custom', [config.LAYOUT])
		command = test_launcher.build_command(config, 'overcooked', 2, 0)
		self.assertIn(' --recipes ' + ' '.join(','.join(map(str, r)) for r in self.file_recipes[config.LAYOUT]), command)
		self.assertTrue(test_launcher.job_tag(config, 'overcooked').endswith('_custom-recipes'))
		pursuit = Path(__file__).resolve().parents[1] / 'scripts' / 'test_configs' / 'pursuit_mappo_collaboration_default.toml'
		with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
			test_launcher.main(['--env', 'pursuit', '--config', str(pursuit), '--recipes', 'custom', '--list-jobs'])


if __name__ == '__main__':
	unittest.main()
