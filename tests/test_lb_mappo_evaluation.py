#! /usr/bin/env python
"""
Tests of the legible-collaboration evaluation of the LB-Foraging MAPPO pairs (tests/test_lb_mappo_collaboration.py, its launcher
scripts/run_test_lb_mappo_collaboration.py) and of scripts/run_test_lb_legible_collaboration_slurm.sh (--toml, --mappo).

Run from the repository root with src and the root on PYTHONPATH: python -m unittest tests.test_lb_mappo_evaluation
"""

import csv
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import jax
import jax.numpy as jnp
import yaml

os.environ.setdefault('WANDB_MODE', 'disabled')

from dl_envs.lb_foraging_jax import LBForagingJax
from dl_envs.lb_foraging_jax.lb_foraging_jax import Action
from trainers.lb_jax_mappo_common import SequentialObjectivesEnv, SeqState
from trainers import train_lb_mappo_jax
from tests import test_lb_mappo_collaboration as evaluation
from scripts import run_test_lb_mappo_collaboration as launcher
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
WRAPPER = ROOT / 'scripts' / 'run_test_lb_legible_collaboration_slurm.sh'
DQN_TOML = ROOT / 'scripts' / 'test_configs' / 'lb_legible_collaboration_default.toml'
MAPPO_TOML = ROOT / 'scripts' / 'test_configs' / 'lb_mappo_collaboration_default.toml'


def food_locs_8x8():
	with open(ROOT / 'data' / 'configs' / 'layouts' / 'lb_foraging' / 'field_configs.yaml') as file:
		return [tuple(x) for x in yaml.safe_load(file)['food_locs']['8x8']]


class ConfigurationTests(unittest.TestCase):

	def setUp(self):
		self.food_locs = food_locs_8x8()
		self.kwds = dict(n_agents=2, player_level=1, field_size=(8, 8), max_foods=8, sight=8, max_steps=50, foods_lvl=2, food_locs=self.food_locs, n_spawn=4)

	def test_same_configuration_and_target_order_each_time(self):
		env_a, order_a = evaluation.initial_configuration(3, **self.kwds)
		env_b, order_b = evaluation.initial_configuration(3, **self.kwds)
		self.assertEqual(order_a, order_b)
		self.assertEqual([p.position for p in env_a.players], [p.position for p in env_b.players])
		self.assertEqual(tuple(env_a.obj_food), tuple(order_a[0]))
		self.assertEqual(sorted(order_a), sorted(tuple(int(x) for x in f.position) for f in env_a.foods))
		_, order_c = evaluation.initial_configuration(4, **self.kwds)
		self.assertNotEqual(order_a, order_c)

	def test_mirrored_state_gives_the_numpy_observations(self):
		for grid, layout in ((False, 'legacy'), (False, 'fixed'), (True, 'legacy')):
			with self.subTest(grid=grid, layout=layout):
				kwds = dict(self.kwds)
				env, order = evaluation.initial_configuration(0, **kwds)
				env.close()
				from dl_envs.lb_foraging.lb_foraging_coop import FoodCOOPLBForaging
				np_env = FoodCOOPLBForaging(2, 1, (8, 8), 8, 8, 50, True, 2, evaluation.RNG_SEED, self.food_locs, use_encoding=True, agent_center=True,
				                            grid_observation=grid, obs_layout=layout)
				rng_gen = np.random.default_rng(evaluation.RNG_SEED)
				spawned = [self.food_locs[idx] for idx in rng_gen.choice(8, size=4, replace=False)]
				np_env.food_spawn_pos = spawned
				np_env.n_food_spawn = 4
				np_env.set_objective(order[0])
				np_env.spawn_players()
				np_env.spawn_food(4, 2)
				np_obs, _ = np_env.reset()
				jax_env = LBForagingJax(2, 1, (8, 8), self.food_locs, 8, 50, True, 2, grid_observation=grid, obs_layout=layout)
				state = evaluation.mirror_state(jax_env, np_env, self.food_locs)
				np.testing.assert_array_equal(np.asarray(jax_env.get_obs(state, on_reset=True)), np.asarray(np_obs, dtype=np.float32))
				np_env.close()

	def test_target_priorities(self):
		priority = evaluation.target_priorities([self.food_locs[5], self.food_locs[2]], self.food_locs)
		self.assertEqual(int(priority[5]), 0)
		self.assertEqual(int(priority[2]), 1)
		self.assertTrue(np.all(np.delete(priority, [2, 5]) == evaluation.NOT_SPAWNED))


class AlwaysLoad(object):
	"""Stand-in for MAPPONetworks whose agents always load."""

	def init_hidden(self, n_envs, n_agents):
		return jnp.zeros((n_envs, 1)), jnp.zeros((n_envs * (n_agents - 1), 1))

	def policy_logits(self, params, h_leader, h_follower, actor_obs, resets):
		logits = jnp.zeros((*actor_obs.shape[:3], 6)).at[..., Action.LOAD].set(1.0)
		return h_leader, h_follower, logits


class PlayTests(unittest.TestCase):

	def test_targets_follow_the_priority_order(self):
		food_locs = [(1, 1), (3, 3), (1, 3)]
		env = LBForagingJax(2, 1, (5, 5), food_locs, 5, 10, True, 2, obs_layout='fixed')
		seq = SequentialObjectivesEnv(env, 2)
		# Run 0: both agents next to food 0 (target) and food 2 is the next target; run 1: nobody next to the target, times out
		states = [env.make_state([[0, 1], [1, 0]], [1, 1], [2, 2, 2], [True, True, True], 0, n_spawn=3),
		          env.make_state([[4, 4], [4, 0]], [1, 1], [2, 2, 2], [True, True, True], 1, n_spawn=3)]
		states = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *states)
		priorities = jnp.asarray([[0, 2, 1], [1, 0, 2]], jnp.int32)
		play = evaluation.make_play(seq, AlwaysLoad())
		records = jax.device_get(play(None, SeqState(env=states, objectives_done=jnp.zeros(2, jnp.int32)), priorities, jax.random.PRNGKey(0)))
		run0, run1 = evaluation.summarize_run(records, 0), evaluation.summarize_run(records, 1)
		self.assertEqual(run0['caught_foods'], 1)
		self.assertFalse(run0['success'])
		self.assertEqual(run0['n_steps'], 11)
		self.assertEqual(run0['steps_food'], [1, 10])
		self.assertEqual(run1, dict(run1, n_steps=11, success=False, caught_foods=0, wrong_foods=0, steps_food=[11]))
		# The follower of run 0 starts next to food 0 (distance 1) and then measures to food 2 at (1, 3), from (1, 0)
		self.assertEqual(records['target_dist'][0, 0], 1)
		self.assertEqual(records['target_dist'][1, 0], 3)


class EndToEndTests(unittest.TestCase):

	@classmethod
	def setUpClass(cls):
		cls.tmp = Path(tempfile.mkdtemp())
		shutil.copytree(ROOT / 'data' / 'configs', cls.tmp / 'data' / 'configs')
		train_lb_mappo_jax.main(['--nagents', '2', '--architecture', 'v3', '--total-steps', '32', '--n-envs', '4', '--rollout-steps', '8',
		                         '--minibatches', '2', '--epochs', '1', '--gru-size', '8', '--player-level', '1', '--field-size', '8', '--n-food', '8',
		                         '--food-level', '2', '--steps-episode', '10', '--n-foods-spawn', '3', '--obs-layout', 'fixed', '--models-dir',
		                         str(cls.tmp / 'models'), '--data-dir', str(cls.tmp / 'data'), '--logs-dir', str(cls.tmp / 'logs'), '--seeds', '11', '12'])
		# Untrained models never beat the recorded success rate, so best/ is not written: use seed 11's run as the best models
		config_dir = cls.tmp / 'models' / 'lb_coop_mappo_jax_fixed-obs' / '8x8-field' / '2-agents' / '3-foods_2-food-level'
		shutil.copytree(evaluation.model_run_dir(config_dir, '11'), config_dir / 'best')

	@classmethod
	def tearDownClass(cls):
		shutil.rmtree(cls.tmp, ignore_errors=True)

	def evaluate(self, *extra):
		return evaluation.main(['--player-level', '1', '--field-size', '8', '--n-food', '8', '--food-level', '2', '--steps-episode', '20',
		                        '--n-foods-spawn', '3', '--obs-layout', 'fixed', '--models-dir', str(self.tmp / 'models'), '--data-dir', str(self.tmp / 'data'),
		                        '--logs-dir', str(self.tmp / 'logs'), *extra])

	def read_results(self, name):
		with open(self.tmp / 'data' / 'performances' / 'lb_foraging' / (name + '.csv')) as file:
			return list(csv.DictReader(file))

	def test_self_play_and_cross_play(self):
		self.assertEqual(self.evaluate('--runs', '4'), 0)
		rows = self.read_results('mappo_field_8-8_foods-3_agents-2_fixed-obs_Lbest_Fbest')
		self.assertEqual([row['test_nr'] for row in rows], ['0', '1', '2', '3'])
		self.assertEqual(list(rows[0]), ['test_nr', *evaluation.RESULT_COLUMNS])
		self.assertEqual(self.evaluate('--runs', '6', '--start-run', '4'), 0)
		self.assertEqual(len(self.read_results('mappo_field_8-8_foods-3_agents-2_fixed-obs_Lbest_Fbest')), 6)
		self.assertEqual(self.evaluate('--runs', '3', '--leader-model', '11', '--follower-model', '12', '--sample-actions'), 0)
		rows = self.read_results('mappo_field_8-8_foods-3_agents-2_fixed-obs_L11_F12_sampled')
		self.assertEqual(len(rows), 3)
		for row in rows:
			self.assertLessEqual(int(row['num_steps']), 21)
			self.assertIn(row['success'], ('True', 'False'))

	def test_legible_teams(self):
		config_dir = Path('8x8-field') / '2-agents' / '3-foods_2-food-level' / 'best'
		models = self.tmp / 'models'
		self.assertEqual(self.evaluate('--runs', '2', '--legible'), 1)
		shutil.copytree(models / 'lb_coop_mappo_jax_fixed-obs' / config_dir, models / 'lb_coop_mappo_legible_jax_fixed-obs' / config_dir)
		self.assertEqual(self.evaluate('--runs', '2', '--legible'), 0)
		self.assertEqual(len(self.read_results('mappo_legible_field_8-8_foods-3_agents-2_fixed-obs_Lbest_Fbest')), 2)
		with self.assertRaises(SystemExit):
			self.evaluate('--runs', '2', '--legible', '--goal-access', 'both')

	def test_mixed_pairs(self):
		config_dir = Path('8x8-field') / '2-agents' / '3-foods_2-food-level'
		models = self.tmp / 'mixed_models'
		baseline = self.tmp / 'models' / 'lb_coop_mappo_jax_fixed-obs' / config_dir
		mixed = lambda *extra: self.evaluate('--runs', '3', '--models-dir', str(models), *extra)
		# Seed 11's team as the baseline, seed 12's as the legible one: the mixed pair must play as the cross-play of the two seeds
		for name, seed in (('lb_coop_mappo_jax_fixed-obs', '11'), ('lb_coop_mappo_legible_jax_fixed-obs', '12')):
			shutil.copytree(evaluation.model_run_dir(baseline, seed), models / name / config_dir / 'best')
		results = 'mappo%s_field_8-8_foods-3_agents-2_fixed-obs_L%s_F%s'
		for flags, name, leader, follower in ((('--legible', '--follower-variant', 'baseline'), results % ('_legible', 'best', 'baseline-best'), '12', '11'),
		                                      (('--follower-variant', 'legible'), results % ('', 'best', 'legible-best'), '11', '12')):
			with self.subTest(flags=flags):
				self.assertEqual(mixed(*flags), 0)
				self.assertEqual(self.evaluate('--runs', '3', '--leader-model', leader, '--follower-model', follower), 0)
				self.assertEqual(self.read_results(name), self.read_results(results % ('', leader, follower)))
		# Naming the leader's own variant is the ordinary pair; a missing team and a follower trained with another goal access are refused
		self.assertEqual(mixed('--legible', '--follower-variant', 'legible'), 0)
		self.assertEqual(len(self.read_results(results % ('_legible', 'best', 'best'))), 3)
		self.assertEqual(mixed('--legible', '--follower-variant', 'informed'), 1)
		shutil.copytree(baseline / 'best', models / 'lb_coop_mappo_informed_jax_fixed-obs' / config_dir / 'best')
		self.assertEqual(mixed('--legible', '--follower-variant', 'informed'), 1)
		config_file = models / 'lb_coop_mappo_informed_jax_fixed-obs' / config_dir / 'best' / 'mappo_config.yaml'
		config_file.write_text(config_file.read_text().replace('goal_access: leader', 'goal_access: both'))
		self.assertEqual(mixed('--legible', '--follower-variant', 'informed'), 0)
		with self.assertRaises(SystemExit):
			mixed('--goal-access', 'none', '--follower-variant', 'informed')

	def test_goal_access_of_mixed_pairs(self):
		legible = evaluation.LEGIBLE
		for leader, follower, expected in (('leader', 'leader', 'leader'), (legible, 'leader', 'leader'), ('leader', legible, 'leader'), ('both', 'leader', 'leader'),
		                                   ('both', 'none', 'leader'), (legible, 'both', 'both'), ('both', 'both', 'both'), ('none', legible, 'none')):
			with self.subTest(leader=leader, follower=follower):
				self.assertEqual(evaluation.pair_goal_access(leader, follower), expected)

	def test_same_runs_same_results(self):
		self.evaluate('--runs', '3')
		first = self.read_results('mappo_field_8-8_foods-3_agents-2_fixed-obs_Lbest_Fbest')
		self.evaluate('--runs', '3')
		self.assertEqual(first, self.read_results('mappo_field_8-8_foods-3_agents-2_fixed-obs_Lbest_Fbest'))

	def test_missing_models_and_wrong_settings(self):
		self.assertEqual(self.evaluate('--runs', '2', '--leader-model', '99'), 1)
		self.assertEqual(self.evaluate('--runs', '2', '--goal-access', 'both'), 1)
		with self.assertRaises(SystemExit):
			self.evaluate('--runs', '2', '--leader-model', '../x')
		# Models trained with another food level
		self.assertEqual(evaluation.main(['--player-level', '1', '--field-size', '8', '--n-food', '8', '--food-level', '3', '--steps-episode', '20',
		                                  '--n-foods-spawn', '3', '--obs-layout', 'fixed', '--models-dir', str(self.tmp / 'models'), '--data-dir',
		                                  str(self.tmp / 'data'), '--logs-dir', str(self.tmp / 'logs'), '--runs', '2']), 1)


class LauncherTests(unittest.TestCase):

	def test_command(self):
		command = shlex.split(launcher.build_args(['--tests', '20', '--start-run', '10', '--leader-model', '5', '--follower-model', '6', '--sample-actions',
		                                           '--models-dir', '/m']))
		self.assertTrue(command[1].endswith('test_lb_mappo_collaboration.py'))
		args = command[2:]
		for flag, value in (('--runs', '20'), ('--start-run', '10'), ('--leader-model', '5'), ('--follower-model', '6'), ('--n-foods-spawn', '6'),
		                    ('--steps-episode', '600'), ('--food-level', '2'), ('--models-dir', '/m')):
			self.assertEqual(args[args.index(flag) + 1], value)
		self.assertIn('--sample-actions', args)
		self.assertNotIn('--follower-model', shlex.split(launcher.build_args([])))
		self.assertNotIn('--legible', args)
		self.assertNotIn('--follower-variant', args)
		args = shlex.split(launcher.build_args(['--legible', '--follower-variant', 'baseline']))
		self.assertIn('--legible', args)
		self.assertEqual(args[args.index('--follower-variant') + 1], 'baseline')


class WrapperTests(unittest.TestCase):
	"""The test wrapper run with stub hostname, conda, sbatch and python (python - runs the real interpreter: the TOML check)."""

	def setUp(self):
		self.temp_dir = tempfile.TemporaryDirectory()
		self.addCleanup(self.temp_dir.cleanup)
		self.dir = Path(self.temp_dir.name)
		self.bin_dir = self.dir / 'stubs'
		(self.bin_dir / 'bin').mkdir(parents=True)
		(self.bin_dir / 'bin' / 'activate').write_text('', encoding='utf-8')
		for name, content in (
			('hostname', '#!/bin/sh\nprintf "%s\\n" "$TEST_HOST"\n'),
			('python', '#!/bin/sh\nif [ "$1" = "-" ]; then exec %s "$@"; fi\nprintf "PYTHON %%s\\n" "$*"\n' % shlex.quote(sys.executable)),
			('conda', '#!/bin/sh\n'),
			('sbatch', '#!/bin/sh\nprintf "Submitted batch job %s\\n" "$(basename "$1")"\n'),
		):
			command = self.bin_dir / name
			command.write_text(content, encoding='utf-8')
			command.chmod(0o755)
		# A copy of the wrapper, so that the sbatch scripts it writes next to itself stay in the temporary directory
		self.wrapper = self.dir / 'run_test_lb_legible_collaboration_slurm.sh'
		shutil.copy(WRAPPER, self.wrapper)

	def run_wrapper(self, host, *args):
		env = os.environ.copy()
		env['PATH'] = f'{self.bin_dir}{os.pathsep}{env["PATH"]}'
		env['TEST_HOST'] = host
		env['CONDA_HOME'] = env['CONDA_PREFIX'] = str(self.bin_dir)
		env.pop('CONDA_PREFIX_1', None)
		env.pop('SLURM_JOB_ID', None)
		return subprocess.run(['bash', str(self.wrapper), *args], cwd=self.dir, env=env, text=True, capture_output=True)

	def launched(self, result):
		return [line[len('PYTHON '):].split() for line in result.stdout.splitlines() if line.startswith('PYTHON ')]

	def test_dqn_tests_by_default(self):
		result = self.run_wrapper('laptop', '--toml', str(DQN_TOML))
		self.assertEqual(result.returncode, 0, result.stderr)
		(command,) = self.launched(result)
		self.assertTrue(command[0].endswith('run_test_lb_legible_collaboration.py'))
		self.assertEqual(command[command.index('--mode') + 1], '2')
		self.assertEqual(command[command.index('--tests') + 1], '250')

	def test_food_layout(self):
		config = self.dir / 'pool.toml'
		for toml, flags in ((DQN_TOML, ()), (MAPPO_TOML, ('--mappo',))):
			text = toml.read_text(encoding='utf-8')
			self.assertNotIn('--food-layout', self.launched(self.run_wrapper('laptop', '--toml', str(toml), *flags))[0])
			config.write_text(text.replace('FOOD_LAYOUT = "default"', 'FOOD_LAYOUT = "pool12"').replace('MAX_FOODS = 8', 'MAX_FOODS = 12'), encoding='utf-8')
			(command,) = self.launched(self.run_wrapper('laptop', '--toml', str(config), *flags))
			self.assertEqual((command[command.index('--food-layout') + 1], command[command.index('--max-foods') + 1]), ('pool12', '12'))
			self.assertEqual(self.run_wrapper('artemis', '--toml', str(config), *flags).returncode, 0)
			self.assertTrue(list(self.dir.glob('sbatch_job_*_foods-pool12_1_0-*.sh')))
			config.write_text(text.replace('FOOD_LAYOUT = "default"', 'FOOD_LAYOUT = "a; b"'), encoding='utf-8')
			self.assertNotEqual(self.run_wrapper('laptop', '--toml', str(config), *flags).returncode, 0)

	def test_mappo_tests(self):
		result = self.run_wrapper('laptop', '--mappo', '--toml', str(MAPPO_TOML))
		self.assertEqual(result.returncode, 0, result.stderr)
		(command,) = self.launched(result)
		self.assertTrue(command[0].endswith('run_test_lb_mappo_collaboration.py'))
		for flag, value in (('--goal-access', 'leader'), ('--leader-model', 'best'), ('--follower-model', 'best'), ('--spawn-foods', '6'),
		                    ('--tests', '250'), ('--start-run', '0')):
			self.assertEqual(command[command.index(flag) + 1], value)
		self.assertNotIn('--mode', command)

	def test_legible_mappo_tests(self):
		config = self.dir / 'legible.toml'
		config.write_text(MAPPO_TOML.read_text().replace('LEGIBLE = false', 'LEGIBLE = true'), encoding='utf-8')
		result = self.run_wrapper('laptop', '--toml', str(config), '--mappo')
		self.assertEqual(result.returncode, 0, result.stderr)
		self.assertIn('--legible', self.launched(result)[0])
		result = self.run_wrapper('artemis', '--toml', str(config), '--mappo')
		self.assertTrue((self.dir / 'sbatch_job_mappo_leader_legible_Lbest_Fbest_1_0-50.sh').is_file(), result.stderr)
		config.write_text(config.read_text().replace('GOAL_ACCESS = "leader"', 'GOAL_ACCESS = "both"'), encoding='utf-8')
		result = self.run_wrapper('laptop', '--toml', str(config), '--mappo')
		self.assertNotEqual(result.returncode, 0)
		self.assertIn('LEGIBLE needs GOAL_ACCESS', result.stderr)

	def test_mixed_mappo_tests(self):
		text = MAPPO_TOML.read_text().replace('LEGIBLE = false', 'LEGIBLE = true')
		self.assertIn('FOLLOWER_VARIANT = ""', text)
		config = self.dir / 'mixed.toml'
		config.write_text(text.replace('FOLLOWER_VARIANT = ""', 'FOLLOWER_VARIANT = "baseline"'), encoding='utf-8')
		result = self.run_wrapper('laptop', '--toml', str(config), '--mappo')
		self.assertEqual(result.returncode, 0, result.stderr)
		(command,) = self.launched(result)
		self.assertIn('--legible', command)
		self.assertEqual(command[command.index('--follower-variant') + 1], 'baseline')
		result = self.run_wrapper('artemis', '--toml', str(config), '--mappo')
		script = self.dir / 'sbatch_job_mappo_leader_legible_Lbest_Fbaseline-best_1_0-50.sh'
		self.assertTrue(script.is_file(), result.stderr)
		self.assertIn('--legible --follower-variant baseline', script.read_text())
		config.write_text(text.replace('FOLLOWER_VARIANT = ""', 'FOLLOWER_VARIANT = "x;y"'), encoding='utf-8')
		result = self.run_wrapper('laptop', '--toml', str(config), '--mappo')
		self.assertNotEqual(result.returncode, 0)
		self.assertIn('FOLLOWER_VARIANT must be', result.stderr)

	def test_mappo_cross_play_on_the_cluster(self):
		config = self.dir / 'cross.toml'
		config.write_text(MAPPO_TOML.read_text().replace('LEADER_MODEL = "best"', 'LEADER_MODEL = "11"').replace('FOLLOWER_MODEL = ""', 'FOLLOWER_MODEL = "12"')
		                  .replace('N_TESTS = 250', 'N_TESTS = 120'), encoding='utf-8')
		result = self.run_wrapper('artemis', '--toml', str(config), '--mappo')
		self.assertEqual(result.returncode, 0, result.stderr)
		scripts = sorted(self.dir.glob('sbatch_job_*.sh'), key=lambda path: int(path.name.split('_')[-2]))
		self.assertEqual([path.name for path in scripts], ['sbatch_job_mappo_leader_L11_F12_1_0-50.sh', 'sbatch_job_mappo_leader_L11_F12_2_50-100.sh',
		                                                   'sbatch_job_mappo_leader_L11_F12_3_100-120.sh'])
		first, second, last = (path.read_text() for path in scripts)
		self.assertNotIn('--dependency', first)
		self.assertIn('#SBATCH --dependency=afterok:', second)
		self.assertIn('#SBATCH --partition=a6000', first)
		self.assertIn('--leader-model 11 --follower-model 12', last)
		self.assertIn('--tests 120 --start-run 100', last)
		self.assertIn('--models-dir /mnt/data-artemis/miguelfaria/deep_rl/models', last)

	def test_dqn_jobs_on_the_cluster(self):
		result = self.run_wrapper('a01', '--toml', str(DQN_TOML))
		self.assertEqual(result.returncode, 0, result.stderr)
		scripts = list(self.dir.glob('sbatch_job_*.sh'))
		self.assertEqual(len(scripts), 25)
		text = (self.dir / 'sbatch_job_2_1_0-10.sh').read_text()
		self.assertIn('run_test_lb_legible_collaboration.py --mode 2', text)
		self.assertIn('#SBATCH --qos=cheetah', text)
		self.assertIn('--tests 10 --start-run 0', text)

	def test_dqn_cross_play(self):
		text = DQN_TOML.read_text()
		self.assertIn('FOLLOWER_MODEL = "best"', text)
		self.assertNotIn('--follower-model', self.launched(self.run_wrapper('laptop', '--toml', str(DQN_TOML)))[0])
		config = self.dir / 'cross.toml'
		config.write_text(text.replace('FOLLOWER_MODEL = "best"', 'FOLLOWER_MODEL = "12"'), encoding='utf-8')
		(command,) = self.launched(self.run_wrapper('laptop', '--toml', str(config)))
		self.assertEqual(command[command.index('--follower-model') + 1], '12')
		result = self.run_wrapper('a01', '--toml', str(config))
		script = self.dir / 'sbatch_job_2_F12_1_0-10.sh'
		self.assertTrue(script.is_file(), result.stderr)
		self.assertIn('--follower-model 12', script.read_text())
		config.write_text(text.replace('FOLLOWER_MODEL = "best"', 'FOLLOWER_MODEL = "x;y"'), encoding='utf-8')
		result = self.run_wrapper('laptop', '--toml', str(config))
		self.assertNotEqual(result.returncode, 0)
		self.assertIn('FOLLOWER_MODEL must be', result.stderr)

	def test_invalid_arguments(self):
		for args in ((), (str(DQN_TOML),), ('--toml',), ('--toml', str(self.dir / 'missing.toml')), ('--mappo',), ('--toml', str(DQN_TOML), '--jax')):
			with self.subTest(args=args):
				result = self.run_wrapper('laptop', *args)
				self.assertNotEqual(result.returncode, 0)
				self.assertEqual(self.launched(result), [])
				self.assertTrue(result.stderr)

	def test_schema_follows_the_test_kind(self):
		for toml, args in ((DQN_TOML, ('--mappo',)), (MAPPO_TOML, ())):
			with self.subTest(toml=toml.name, args=args):
				result = self.run_wrapper('laptop', '--toml', str(toml), *args)
				self.assertNotEqual(result.returncode, 0)
				self.assertIn('is --mappo missing or not needed?', result.stderr)
		config = self.dir / 'bad.toml'
		config.write_text(MAPPO_TOML.read_text().replace('GOAL_ACCESS = "leader"', 'GOAL_ACCESS = "follower"').replace('LEADER_MODEL = "best"', 'LEADER_MODEL = "x;y"'),
		                  encoding='utf-8')
		result = self.run_wrapper('laptop', '--toml', str(config), '--mappo')
		self.assertNotEqual(result.returncode, 0)
		self.assertIn('GOAL_ACCESS must be', result.stderr)
		self.assertIn('LEADER_MODEL must be', result.stderr)


if __name__ == '__main__':
	unittest.main()
