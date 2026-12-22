#! /usr/bin/env python
"""
Unit tests of --follower-model (cross-play) in the LB-Foraging and Pursuit legible-collaboration tests: which model files the leader and
the followers of each team mode load, the lookup of a training seed's models among its runs, the check for missing models, the warning
for a follower equal to the best model, the models the agents end up with, and the Pursuit test wrapper with its TOML file. Run from the repo root with src and the root on PYTHONPATH:
	python -m unittest tests.test_follower_model
"""
import argparse
import logging
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch
from flax.linen import relu
from tests import test_lb_legible_collaboration as lb_test
from tests import test_pursuit_legible_collaboration as pursuit_test
from utilities.tests import legible_collaboration as common

ROOT = Path(__file__).resolve().parent.parent
WRAPPER = ROOT / 'scripts' / 'run_test_pursuit_legible_collaboration_slurm.sh'
PURSUIT_TOML = ROOT / 'scripts' / 'test_configs' / 'pursuit_legible_collaboration_default.toml'
LOCS = [(0, 2), (1, 7)]
LOGGER = logging.getLogger('test_follower_model')
LOGGER.propagate = False
LOGGER.addHandler(logging.NullHandler())


class FakeDQN:
	"""Stand-in for DQNetwork that only records the file it loads."""

	def __init__(self, *args):
		self.file = None

	def load_model(self, filename, model_dir, *args):
		self.file = model_dir / filename


class FollowerModelTests(unittest.TestCase):

	def setUp(self):
		tmp = tempfile.TemporaryDirectory()
		self.addCleanup(tmp.cleanup)
		self.root = Path(tmp.name)
		self.opt, self.leg = self.root / 'single', self.root / 'legible'

	def add(self, path: Path, content: str = '') -> Path:
		path.parent.mkdir(parents=True, exist_ok=True)
		path.write_text(content or str(path), encoding='utf-8')
		return path

	def add_lb_models(self, models_dir: Path, run: str, locs=LOCS, n_foods: int = 2):
		return [self.add(models_dir / ('%d-foods_2-food-level' % n_foods) / run / ('food_%dx%d_single_model.model' % loc)) for loc in locs]

	def load_lb(self, mode: int, **kwargs):
		leader_dir, follower_dir = common.team_model_dirs(mode, self.opt, self.leg)
		with patch.object(lb_test, 'DQNetwork', FakeDQN):
			return lb_test.load_models(LOGGER, leader_dir, follower_dir, 2, LOCS, 2, 1, relu, [8], 0.9, False, False, False, (0,), **kwargs)

	def files(self, models):
		return [models[str(loc)].file for loc in LOCS]

	def test_argument(self):
		self.assertEqual(common.follower_model_arg('best'), 'best')
		self.assertEqual(common.follower_model_arg('20261206'), '20261206')
		for value in ('', 'last', '12/..', '-1'):
			with self.assertRaises(argparse.ArgumentTypeError):
				common.follower_model_arg(value)

	def test_modes_with_best_models(self):
		best = {'opt': self.add_lb_models(self.opt, 'best'), 'leg': self.add_lb_models(self.leg, 'best')}
		for mode, (leader, follower) in enumerate((('opt', 'opt'), ('opt', 'leg'), ('leg', 'opt'), ('leg', 'leg'))):
			leader_models, follower_models = self.load_lb(mode)
			self.assertEqual(self.files(leader_models), best[leader])
			self.assertEqual(self.files(follower_models), best[follower])

	def test_cross_play_only_changes_the_follower(self):
		best = {0: self.add_lb_models(self.opt, 'best'), 2: self.add_lb_models(self.leg, 'best')}
		seed = self.add_lb_models(self.opt, '12/20260101-000000')
		for mode in (0, 2):
			leader_models, follower_models = self.load_lb(mode, follower_model='12')
			self.assertEqual(self.files(leader_models), best[mode])
			self.assertEqual(self.files(follower_models), seed)

	def test_latest_run_with_each_model(self):
		self.add_lb_models(self.opt, 'best')
		old = self.add_lb_models(self.opt, '12/20260101-000000')
		new = self.add_lb_models(self.opt, '12/20260102-000000', LOCS[:1])
		self.assertEqual(self.files(self.load_lb(0, follower_model='12')[1]), [new[0], old[1]])

	def test_location_agnostic_models(self):
		name = 'all_foods_single_model.model'
		self.add(self.opt / '2-foods_2-food-level' / 'best' / name)
		seed = self.add(self.opt / '2-foods_2-food-level' / '12' / '20260101-000000' / name)
		_, follower_models = self.load_lb(0, follower_model='12', version='v3')
		self.assertEqual(self.files(follower_models), [seed, seed])
		self.assertIs(follower_models[str(LOCS[0])], follower_models[str(LOCS[1])])

	def test_missing_models(self):
		self.add_lb_models(self.opt, 'best')
		self.assertEqual(self.load_lb(0, follower_model='12'), ({}, {}))
		self.add_lb_models(self.opt, '12/20260101-000000', LOCS[:1])
		find = {str(loc): (lambda loc=loc: lb_test.goal_model_file(self.opt, 2, 2, loc, 'v2', '12')) for loc in LOCS}
		common.check_follower_models({str(LOCS[0]): find[str(LOCS[0])]})
		with self.assertRaises(SystemExit) as error:
			common.check_follower_models(find)
		self.assertIn(str(LOCS[1]), str(error.exception))
		self.assertNotIn(str(LOCS[0]), str(error.exception))

	def test_warns_when_the_follower_is_the_best_model(self):
		best = self.add_lb_models(self.opt, 'best')
		seed = self.add_lb_models(self.opt, '12/20260101-000000')
		seed[0].write_bytes(best[0].read_bytes())
		with self.assertLogs(LOGGER, logging.WARNING) as logs:
			self.load_lb(0, follower_model='12')
		self.assertEqual(len(logs.output), 1)
		self.assertIn('food_0x2', logs.output[0])

	def test_pursuit_models_from_one_run_per_preys(self):
		config = Path('2-hunters') / 'random-prey'
		best = self.add(self.opt / config / 'best' / '1-preys_single_model.model')
		seed = [self.add(self.opt / config / '12' / ('2026010%d-000000' % n) / ('%d-preys_single_model.model' % n)) for n in (1, 2)]
		self.assertEqual([pursuit_test.prey_model_file(self.opt, 2, 'random', n, '12') for n in (1, 2)], seed)
		with patch.object(pursuit_test, 'DQNetwork', FakeDQN):
			leader_models, follower_models = pursuit_test.load_models(LOGGER, self.opt, self.opt, 2, 'random', 1, 1, relu, [8], 0.9, True, False, False, (1,),
			                                                          follower_model='12')
		self.assertEqual((leader_models['p1'].file, follower_models['p1'].file), (best, seed[0]))

	def test_followers_act_and_infer_with_their_models(self):
		leader_models, follower_models, new_leader, new_follower = {'a': 1}, {'a': 2}, {'a': 3}, {'a': 4}
		leader, followers = common.make_team(leader_models, follower_models, 2, 7)
		common_models = lambda: [(agent.goal_models, agent.sample_models) for agent in followers]
		self.assertIs(leader.goal_models, leader_models)
		self.assertEqual(common_models(), [(follower_models, follower_models)] * 2)
		common.set_team_models(leader, followers, new_leader, new_follower)
		self.assertIs(leader.goal_models, new_leader)
		self.assertEqual(common_models(), [(new_follower, new_follower)] * 2)

	def test_results_suffix(self):
		self.assertEqual(lb_test.results_suffix('legacy', 'v2', False, False, 'best'), '')
		self.assertEqual(lb_test.results_suffix('legacy', 'v2', True, True, '12'), '_jax_oracle_F12')


class PursuitWrapperTests(unittest.TestCase):
	"""The Pursuit test wrapper run with stub hostname, conda, sbatch and python (python - runs the real interpreter: the TOML check)."""

	def setUp(self):
		tmp = tempfile.TemporaryDirectory()
		self.addCleanup(tmp.cleanup)
		self.dir = Path(tmp.name)
		self.bin_dir = self.dir / 'stubs'
		(self.bin_dir / 'bin').mkdir(parents=True)
		(self.bin_dir / 'bin' / 'activate').write_text('', encoding='utf-8')
		for name, content in (
			('hostname', '#!/bin/sh\nprintf "%s\\n" "$TEST_HOST"\n'),
			('python', '#!/bin/sh\nif [ "$1" = "-" ]; then exec %s "$@"; fi\nprintf "PYTHON %%s\\n" "$*"\n' % shlex.quote(sys.executable)),
			('conda', '#!/bin/sh\n'),
			('sbatch', '#!/bin/sh\nprintf "Submitted batch job 1\\n"\n'),
		):
			(self.bin_dir / name).write_text(content, encoding='utf-8')
			(self.bin_dir / name).chmod(0o755)
		self.wrapper = Path(shutil.copy(WRAPPER, self.dir))

	def run_wrapper(self, host, *args):
		env = dict(os.environ, PATH='%s%s%s' % (self.bin_dir, os.pathsep, os.environ['PATH']), TEST_HOST=host, CONDA_HOME=str(self.bin_dir),
		           CONDA_PREFIX=str(self.bin_dir))
		env.pop('CONDA_PREFIX_1', None)
		env.pop('SLURM_JOB_ID', None)
		return subprocess.run(['bash', str(self.wrapper), *args], cwd=self.dir, env=env, text=True, capture_output=True)

	def options(self, *args):
		"""Flag -> value of the launcher command of a local run."""
		result = self.run_wrapper('laptop', *args)
		self.assertEqual(result.returncode, 0, result.stderr)
		(command,) = [line.split()[2:] for line in result.stdout.splitlines() if line.startswith('PYTHON ')]
		return {flag: value for flag, value in zip(command, command[1:] + ['']) if flag.startswith('--')}

	def test_toml(self):
		options = self.options('--toml', str(PURSUIT_TOML))
		self.assertEqual(options, {'--tests': '250', '--start-run': '0', '--mode': '2', '--field-len': '10', '--preys': '4', '--hunters': '2',
		                           '--prey-type': 'random', '--required-hunters': '2', '--steps': '600', '--jax': ''})

	def test_flags_override_the_toml(self):
		config = self.dir / 'cross.toml'
		config.write_text(PURSUIT_TOML.read_text().replace('FOLLOWER_MODEL = "best"', 'FOLLOWER_MODEL = "12"'), encoding='utf-8')
		self.assertEqual(self.options('--toml', str(config))['--follower-model'], '12')
		options = self.options('-m', '0', '--toml', str(config), '--preys', '3', '--follower-model', 'best')
		self.assertEqual((options['--mode'], options['--preys'], options['--prey-type']), ('0', '3', 'random'))
		self.assertNotIn('--follower-model', options)

	def test_flags_only(self):
		self.assertEqual(self.options('-m', '1'), {'--tests': '250', '--start-run': '0', '--mode': '1', '--field-len': '10', '--preys': '7',
		                                           '--hunters': '2', '--prey-type': 'idle'})

	def test_cluster_jobs(self):
		result = self.run_wrapper('a01', '--toml', str(PURSUIT_TOML), '-n', '25', '--follower-model', '12')
		self.assertEqual(result.returncode, 0, result.stderr)
		self.assertEqual(len(list(self.dir.glob('sbatch_job_*.sh'))), 3)
		text = (self.dir / 'sbatch_job_random_10_2_F12_3_20-25.sh').read_text()
		self.assertIn('--tests 25 --start-run 20 --mode 2 --field-len 10 --preys 4 --hunters 2 --prey-type random --required-hunters 2 --steps 600 '
		              '--jax --follower-model 12 --logs-dir', text)
		self.assertIn('#SBATCH --dependency=afterok:1', text)

	def test_invalid_toml(self):
		text = PURSUIT_TOML.read_text()
		config = self.dir / 'bad.toml'
		for old, new, message in (('MODE = 2', 'MODE = 7', 'MODE must be'), ('JAX = true', 'JAX = 1', 'JAX in [TEST]'), ('N_PREYS = 4', '', 'missing key N_PREYS'),
		                          ('PREY_TYPE = "random"', 'PREY_TYPE = "x$(id)"', 'PREY_TYPE must be'), ('N_CATCH', 'CATCH', 'unknown key CATCH'),
		                          ('START_RUN = 0', 'START_RUN = 250', 'start run')):
			with self.subTest(new=new):
				self.assertIn(old, text)
				config.write_text(text.replace(old, new, 1), encoding='utf-8')
				result = self.run_wrapper('laptop', '--toml', str(config))
				self.assertNotEqual(result.returncode, 0)
				self.assertIn(message, result.stderr)
				self.assertNotIn('PYTHON ', result.stdout)
		self.assertNotEqual(self.run_wrapper('laptop', '--toml', 'missing.toml').returncode, 0)


if __name__ == '__main__':
	unittest.main()
