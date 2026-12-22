#! /usr/bin/env python
"""
Tests of the Pursuit and Overcooked MAPPO launchers: scripts/run_train_{pursuit,overcooked}_mappo[_legible]_jax.py with their TOML files, and
the pair evaluation's scripts/run_test_mappo_collaboration.py and run_test_mappo_collaboration_slurm.sh. The LB-Foraging ones are tested in
test_lb_mappo_jax.py and test_lb_mappo_evaluation.py, the training wrappers in test_slurm_train_launcher.py.

Run from the repository root with src and the root on PYTHONPATH: python -m unittest tests.test_mappo_launchers
"""

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path
from scripts import run_test_mappo_collaboration as test_launcher
from scripts import (run_train_overcooked_mappo_jax, run_train_overcooked_mappo_legible_jax, run_train_pursuit_mappo_jax,
                     run_train_pursuit_mappo_legible_jax)
from scripts.mappo_config import CURRICULUM_KEYS
from trainers import train_overcooked_mappo_jax, train_pursuit_mappo_jax


ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / 'scripts' / 'env_configs'
TEST_CONFIGS = ROOT / 'scripts' / 'test_configs'
# environment: (baseline launcher, legible launcher, trainer, item given to build_command, its argument in the trainer, settings allowed to differ)
LAUNCHERS = {
	'pursuit': (run_train_pursuit_mappo_jax, run_train_pursuit_mappo_legible_jax, train_pursuit_mappo_jax, 4, 'n_preys', 'LIMITS'),
	'overcooked': (run_train_overcooked_mappo_jax, run_train_overcooked_mappo_legible_jax, train_overcooked_mappo_jax, 'grounded_coord_ring', 'layout', 'LAYOUTS'),
}


class TrainLauncherTests(unittest.TestCase):

	def test_configs_build_valid_trainer_commands(self):
		for env, (baseline, legible, trainer, item, argument, _) in LAUNCHERS.items():
			for kind in ('local', 'slurm'):
				for launcher, name in ((baseline, '%s_mappo_jax_%s.toml'), (legible, '%s_mappo_legible_jax_%s.toml')):
					with self.subTest(config=name % (env, kind)):
						config = launcher.load_config(CONFIGS / (name % (env, kind)))
						command = shlex.split(launcher.build_command(config, item))
						self.assertTrue(command[1].endswith('train_%s_mappo_jax.py' % env))
						args = trainer.args_parser(command[2:])
						self.assertEqual(getattr(args, argument), item)
						self.assertEqual((args.total_steps, args.n_envs, args.minibatches, args.max_steps, args.seeds, args.use_cnn),
						                 (config.TOTAL_STEPS, config.N_ENVS, config.MINIBATCHES, config.EPISODE_STEPS, config.SEEDS, config.USE_CNN))
						self.assertEqual(args.legible, launcher is legible)
						self.assertIsNone(trainer.check_mappo_args(args))

	def test_legible_configs_follow_the_baseline_ones(self):
		for env, (baseline, legible, *_, items) in LAUNCHERS.items():
			allowed = {items, *CURRICULUM_KEYS}		# a legible team may start from the optimal one
			for kind in ('local', 'slurm'):
				with self.subTest(env=env, kind=kind):
					base = vars(baseline.load_config(CONFIGS / ('%s_mappo_jax_%s.toml' % (env, kind))))
					config = vars(legible.load_config(CONFIGS / ('%s_mappo_legible_jax_%s.toml' % (env, kind))))
					# The shaped rewards are not needed by a team that already delivers
					ignored = allowed | ({'SHAPED_REWARD'} if config['CURRICULUM'] != 'none' else set())
					self.assertEqual({k: v for k, v in config.items() if k in base and k not in ignored}, {k: v for k, v in base.items() if k not in ignored})

	def test_curriculum_settings(self):
		for env, (baseline, legible, trainer, item, *_) in LAUNCHERS.items():
			for launcher, name in ((baseline, '%s_mappo_jax_local.toml'), (legible, '%s_mappo_legible_jax_local.toml')):
				text = (CONFIGS / (name % env)).read_text()
				keys = [line for line in text.splitlines() if line.startswith(('CURRICULUM', 'CRITIC_WARMUP'))]
				self.assertEqual(len(keys), 3)
				with tempfile.TemporaryDirectory() as tmp, self.subTest(config=name % env):
					def load(*lines):
						path = Path(tmp) / 'config.toml'
						path.write_text(text.replace(keys[0], '\n'.join(lines)).replace(keys[1], '').replace(keys[2], ''))
						return launcher.load_config(path)

					args = lambda config: trainer.args_parser(shlex.split(launcher.build_command(config, item))[2:])
					self.assertEqual(args(load()).curriculum, 'none')			# the keys are optional
					parsed = args(load('CURRICULUM = "optimal"', 'CRITIC_WARMUP = 3'))
					self.assertEqual((parsed.curriculum, parsed.curriculum_path, parsed.critic_warmup), ('optimal', '', 3))
					parsed = args(load('CURRICULUM = "path"', 'CURRICULUM_PATH = "some dir/best"'))
					self.assertEqual((parsed.curriculum, parsed.curriculum_path, parsed.critic_warmup), ('path', 'some dir/best', 10))
					self.assertIsNone(trainer.check_mappo_args(parsed))
					for lines in (('CURRICULUM = "other"',), ('CURRICULUM = "path"',), ('CURRICULUM_PATH = "x"',), ('CURRICULUM = "best"', 'CRITIC_WARMUP = -1')):
						with self.assertRaises(ValueError):
							load(*lines)

	def test_environment_flags(self):
		config = run_train_overcooked_mappo_jax.load_config(CONFIGS / 'overcooked_mappo_jax_local.toml')
		self.assertEqual(run_train_overcooked_mappo_jax.layouts(config), config.LAYOUTS)
		args = shlex.split(run_train_overcooked_mappo_jax.build_command(config, 'cramped_room'))
		for flag in ('--agent-view-size', '--negative-rewards', '--fixed-test-positions'):
			self.assertNotIn(flag, args)
		self.assertIn('--random-agent-positions', args)			# as the tests
		config.AGENT_VIEW_SIZE, config.NEGATIVE_REWARDS, config.START_COOKING_INTERACTION = 2, True, True
		args = train_overcooked_mappo_jax.args_parser(shlex.split(run_train_overcooked_mappo_jax.build_command(config, 'cramped_room'))[2:])
		self.assertEqual((args.agent_view_size, args.negative_rewards, args.start_cooking_interaction), (2, True, True))

	def test_invalid_configs(self):
		cases = (
			(run_train_pursuit_mappo_jax, 'pursuit_mappo_jax_local.toml', (('N_ENVS = 64', 'N_ENVS = 63'), ('N_CATCH = 2', 'N_CATCH = 3'), ('LIMITS = [1, 4]', 'LIMITS = [4, 1]'),
			                                                                ('PREY_TYPE = "random"', 'PREY_TYPE = "fast"'), ('N_AGENTS = 2', 'N_AGENTS = 1'))),
			(run_train_pursuit_mappo_legible_jax, 'pursuit_mappo_legible_jax_local.toml', (('GOAL_ACCESS = "leader"', 'GOAL_ACCESS = "both"'), ('TEMP = 1.0', 'TEMP = 0.0'))),
			(run_train_overcooked_mappo_jax, 'overcooked_mappo_jax_local.toml', (('LAYOUTS = ["grounded_coord_simple", "grounded_coord_ring", "fun_coordination", "demo_cook_simple"]', 'LAYOUTS = []'),
			                                                                      ('SHAPED_REWARD_STEPS = 4000000', 'SHAPED_REWARD_STEPS = 0'))),
		)
		with tempfile.TemporaryDirectory() as tmp:
			path = Path(tmp) / 'config.toml'
			for launcher, name, changes in cases:
				text = (CONFIGS / name).read_text()
				for old, new in changes:
					with self.subTest(config=name, change=new):
						self.assertIn(old, text)
						path.write_text(text.replace(old, new))
						with self.assertRaises(ValueError):
							launcher.load_config(path)


class EvaluationLauncherTests(unittest.TestCase):

	def load(self, env, *changes):
		text = (TEST_CONFIGS / ('%s_mappo_collaboration_default.toml' % env)).read_text()
		with tempfile.TemporaryDirectory() as tmp:
			for old, new in changes:
				self.assertIn(old, text)
				text = text.replace(old, new)
			path = Path(tmp) / 'config.toml'
			path.write_text(text)
			return test_launcher.load_config(path, env)

	def test_commands(self):
		config = self.load('pursuit', ('LEGIBLE = false', 'LEGIBLE = true'), ('FOLLOWER_VARIANT = ""', 'FOLLOWER_VARIANT = "baseline"'), ('N_TESTS = 250', 'N_TESTS = 120'))
		args = shlex.split(test_launcher.build_command(config, 'pursuit', 100, 50, {'models': '/m d', 'data': ''}))
		self.assertTrue(args[1].endswith('test_pursuit_mappo_collaboration.py'))
		for flag, value in (('--runs', '100'), ('--start-run', '50'), ('--n-preys', '4'), ('--follower-variant', 'baseline'), ('--models-dir', '/m d')):
			self.assertEqual(args[args.index(flag) + 1], value)
		self.assertIn('--legible', args)
		self.assertNotIn('--data-dir', args)
		self.assertEqual(test_launcher.jobs(config), [(0, 50), (50, 100), (100, 120)])
		self.assertEqual(test_launcher.job_tag(config, 'pursuit'), 'pursuit_mappo_leader_legible_Lbest_Fbaseline-best')
		args = shlex.split(test_launcher.build_command(self.load('overcooked'), 'overcooked', 250, 0))
		self.assertEqual(args[args.index('--layout') + 1], 'grounded_coord_ring')
		self.assertNotIn('--agent-view-size', args)

	def test_invalid_configs(self):
		for changes in ((('LEGIBLE = false', 'LEGIBLE = true'), ('GOAL_ACCESS = "leader"     #', 'GOAL_ACCESS = "both"     #')), (('LEADER_MODEL = "best"', 'LEADER_MODEL = "x;y"'),),
		                (('START_RUN = 0', 'START_RUN = 250'),), (('PREY_TYPE = "random"', 'PREY_TYPE = "fast"'),)):
			with self.subTest(changes=changes), self.assertRaises(ValueError):
				self.load('pursuit', *changes)


class EvaluationWrapperTests(unittest.TestCase):
	"""run_test_mappo_collaboration_slurm.sh with stub hostname, conda, sbatch and python (which only runs the job list for real)."""

	def setUp(self):
		temp_dir = tempfile.TemporaryDirectory()
		self.addCleanup(temp_dir.cleanup)
		self.dir = Path(temp_dir.name)
		self.bin_dir = self.dir / 'stubs'
		(self.bin_dir / 'bin').mkdir(parents=True)
		(self.bin_dir / 'bin' / 'activate').write_text('', encoding='utf-8')
		for name, content in (
			('hostname', '#!/bin/sh\nprintf "%s\\n" "$TEST_HOST"\n'),
			('python', '#!/bin/sh\ncase "$*" in *--list-jobs*|-\\ *) exec %s "$@" ;; esac\nprintf "PYTHON %%s\\n" "$*"\n' % shlex.quote(sys.executable)),
			('conda', '#!/bin/sh\n'),
			('sbatch', '#!/bin/sh\nprintf "Submitted batch job 7%s\\n" "$(ls "$(dirname "$1")" | grep -c sbatch_job)"\n'),
		):
			command = self.bin_dir / name
			command.write_text(content, encoding='utf-8')
			command.chmod(0o755)
		# Copies, so that the sbatch scripts written next to the wrapper stay in the temporary directory
		for name in ('run_test_mappo_collaboration_slurm.sh', 'run_test_lb_legible_collaboration_slurm.sh', 'run_test_mappo_collaboration.py', 'lb_dqn_config.py',
		             'overcooked_recipes.py'):
			shutil.copy(ROOT / 'scripts' / name, self.dir / name)

	def run_wrapper(self, host, *args):
		env = dict(os.environ, PATH=f'{self.bin_dir}{os.pathsep}{os.environ["PATH"]}', TEST_HOST=host, CONDA_HOME=str(self.bin_dir), CONDA_PREFIX=str(self.bin_dir))
		env.pop('CONDA_PREFIX_1', None)
		env.pop('SLURM_JOB_ID', None)
		return subprocess.run(['bash', str(self.dir / 'run_test_mappo_collaboration_slurm.sh'), *args], cwd=self.dir, env=env, text=True, capture_output=True)

	def test_local_run(self):
		for env, config, script in (('pursuit', 'pursuit', 'run_test_mappo_collaboration.py --env pursuit --config '),
		                            ('overcooked', 'overcooked', 'run_test_mappo_collaboration.py --env overcooked --config '),
		                            ('lb_foraging', 'lb', 'run_test_lb_mappo_collaboration.py ')):
			with self.subTest(env=env):
				result = self.run_wrapper('laptop', '--env', env, '--toml', str(TEST_CONFIGS / ('%s_mappo_collaboration_default.toml' % config)))
				self.assertEqual(result.returncode, 0, result.stderr)
				(launched,) = [line for line in result.stdout.splitlines() if line.startswith('PYTHON ')]
				self.assertIn(script, launched)

	def test_cluster_jobs(self):
		config = self.dir / 'with space.toml'
		config.write_text((TEST_CONFIGS / 'pursuit_mappo_collaboration_default.toml').read_text().replace('N_TESTS = 250', 'N_TESTS = 70'), encoding='utf-8')
		result = self.run_wrapper('a01', '--toml=' + str(config), '--env=pursuit')
		self.assertEqual(result.returncode, 0, result.stderr)
		first, second = ((self.dir / ('sbatch_job_pursuit_mappo_leader_Lbest_Fbest_%s.sh' % runs)).read_text() for runs in ('0-50', '50-70'))
		self.assertNotIn('--dependency', first)
		self.assertIn('#SBATCH --dependency=afterok:71', second)
		self.assertIn('#SBATCH --qos=cheetah', first)
		command = shlex.split(second.splitlines()[-1])
		self.assertEqual(command[command.index('--config') + 1], str(config.resolve()))
		for flag, value in (('--tests', '70'), ('--start-run', '50'), ('--logs-dir', '/cfs/home/u001669/research/agent_legibility/logs/pursuit')):
			self.assertEqual(command[command.index(flag) + 1], value)

	def test_invalid_arguments(self):
		toml = str(TEST_CONFIGS / 'pursuit_mappo_collaboration_default.toml')
		for args in ((), ('--env', 'pursuit'), ('--toml', toml), ('--env', 'smax', '--toml', toml), ('--env', 'pursuit', '--toml', 'missing.toml'),
		             ('--env', 'overcooked', '--toml', toml), ('--env', 'pursuit', '--toml', toml, '--mappo')):
			with self.subTest(args=args):
				result = self.run_wrapper('laptop', *args)
				self.assertNotEqual(result.returncode, 0)
				self.assertNotIn('PYTHON', result.stdout)
				self.assertTrue(result.stderr)


if __name__ == '__main__':
	unittest.main()
