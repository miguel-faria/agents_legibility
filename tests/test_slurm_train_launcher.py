import os
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / 'scripts' / 'slurm_train_launcher.sh'


class SlurmTrainLauncherTests(unittest.TestCase):
	def setUp(self):
		self.temp_dir = tempfile.TemporaryDirectory()
		self.addCleanup(self.temp_dir.cleanup)
		self.bin_dir = Path(self.temp_dir.name)
		for name, content in (
			('hostname', '#!/bin/sh\nprintf "%s\\n" "$TEST_HOST"\n'),
			('sbatch', '#!/bin/sh\nprintf "%s\\n" "$@"\n'),
		):
			command = self.bin_dir / name
			command.write_text(content, encoding='utf-8')
			command.chmod(0o755)

	def run_launcher(self, host, *args):
		env = os.environ.copy()
		env['PATH'] = f'{self.bin_dir}{os.pathsep}{env["PATH"]}'
		env['TEST_HOST'] = host
		return subprocess.run(
			['bash', str(LAUNCHER), *args], cwd=self.bin_dir,
			env=env, text=True, capture_output=True,
		)

	def test_combinations_and_host_settings(self):
		wrapper = 'run_train_dqn_slurm_conda.sh'
		# (launcher arguments) -> (job options, wrapper, wrapper arguments)
		lb, pursuit = ('--env', 'lb_foraging'), ('--env', 'pursuit')
		jobs = {
			(*lb, '--agent', 'optimal'): (['--job-name=train_lb_foraging_vdn_optimal'], wrapper, [*lb, '--agent', 'optimal', '--algo', 'dqn']),
			(*lb, '--agent', 'legible', '--algo', 'dqn'): (['--job-name=train_lb_foraging_vdn_legible'], wrapper, [*lb, '--agent', 'legible', '--algo', 'dqn']),
			(*lb, '--agent', 'optimal', '--jax'): (['--job-name=train_lb_foraging_vdn_optimal_jax'], wrapper, [*lb, '--agent', 'optimal', '--algo', 'dqn', '--jax']),
			('--jax', '--agent=legible', '--env=lb_foraging'): (['--job-name=train_lb_foraging_vdn_legible_jax'], wrapper,
			                                                     [*lb, '--agent', 'legible', '--algo', 'dqn', '--jax']),
			(*lb, '--algo', 'mappo', '--jax'): (['--job-name=train_lb_foraging_mappo_jax'], wrapper, [*lb, '--agent', 'optimal', '--algo', 'mappo', '--jax']),
			(*lb, '--agent', 'optimal', '--algo', 'mappo', '--jax'): (['--job-name=train_lb_foraging_mappo_jax'], wrapper,
			                                                        [*lb, '--agent', 'optimal', '--algo', 'mappo', '--jax']),
			(*lb, '--agent', 'legible', '--algo', 'mappo', '--jax'): (['--job-name=train_lb_foraging_mappo_legible_jax'], wrapper,
			                                                        [*lb, '--agent', 'legible', '--algo', 'mappo', '--jax']),
			(*pursuit, '--algo', 'mappo', '--jax'): (['--job-name=train_pursuit_mappo_jax'], wrapper, [*pursuit, '--agent', 'optimal', '--algo', 'mappo', '--jax']),
			('--env', 'overcooked', '--agent', 'legible', '--algo', 'mappo', '--jax'): (['--job-name=train_overcooked_mappo_legible_jax'], wrapper,
			                                                                          ['--env', 'overcooked', '--agent', 'legible', '--algo', 'mappo', '--jax']),
			('--env', 'overcooked', '--agent', 'optimal', '--jax'): (['--job-name=train_overcooked_vdn_optimal_jax'], wrapper,
			                                                        ['--env', 'overcooked', '--agent', 'optimal', '--algo', 'dqn', '--jax']),
			('--env', 'overcooked', '--agent', 'legible', '--jax'): (['--job-name=train_overcooked_vdn_legible_jax'], wrapper,
			                                                        ['--env', 'overcooked', '--agent', 'legible', '--algo', 'dqn', '--jax']),
			(*pursuit, '--agent', 'optimal'): ([], 'run_train_pursuit_single_vdn_slurm_conda.sh', []),
			(*pursuit, '--agent', 'legible'): ([], 'run_train_pursuit_legible_vdn_slurm_conda.sh', []),
			(*pursuit, '--agent', 'optimal', '--jax'): (['--job-name=train_pursuit_vdn_optimal_jax'], wrapper, [*pursuit, '--agent', 'optimal', '--algo', 'dqn', '--jax']),
			(*pursuit, '--agent', 'legible', '--jax'): (['--job-name=train_pursuit_vdn_legible_jax'], wrapper, [*pursuit, '--agent', 'legible', '--algo', 'dqn', '--jax']),
		}
		hosts = {
			'artemis': ['--gres=gpu:1', '--time=5-00:00:00', '--qos=gpu-long', '--partition=a6000'],
			'maia-node': ['--gres=gpu:1', '--time=5-00:00:00', '--qos=gpu-long', '--partition=a6000'],
			'a01': ['--gres=gpu:1', '--time=3-00:00:00', '--qos=bear', '--partition=gaips_phd'],
			'a07-node': ['--gres=gpu:1', '--time=3-00:00:00', '--qos=bear', '--partition=gaips_phd'],
		}
		for host, options in hosts.items():
			for args, (job_options, script, wrapper_args) in jobs.items():
				with self.subTest(host=host, args=args):
					result = self.run_launcher(host, *args)
					self.assertEqual(result.returncode, 0, result.stderr)
					self.assertEqual(result.stdout.splitlines(), options + job_options + [str(ROOT / 'scripts' / script)] + wrapper_args)
					self.assertTrue((ROOT / 'scripts' / script).is_file())

	def test_toml_is_passed_to_the_wrapper(self):
		wrapper = str(ROOT / 'scripts' / 'run_train_dqn_slurm_conda.sh')
		configs = ROOT / 'scripts' / 'env_configs'
		config = str(configs / 'lb_vdn_single_dqn_slurm_s8.toml')
		result = self.run_launcher('artemis', '--env', 'lb_foraging', '--agent', 'optimal', '--toml', config)
		self.assertEqual(result.returncode, 0, result.stderr)
		self.assertEqual(result.stdout.splitlines()[-9:], [wrapper, '--env', 'lb_foraging', '--agent', 'optimal', '--algo', 'dqn', '--toml', config])
		config = str(configs / 'lb_mappo_jax_slurm.toml')
		result = self.run_launcher('a01', '--toml=' + config, '--algo', 'mappo', '--env', 'lb_foraging', '--jax')
		self.assertEqual(result.returncode, 0, result.stderr)
		self.assertEqual(result.stdout.splitlines()[-10:], [wrapper, '--env', 'lb_foraging', '--agent', 'optimal', '--algo', 'mappo', '--jax', '--toml', config])

	def test_recipes_are_passed_to_the_wrapper(self):
		wrapper = str(ROOT / 'scripts' / 'run_train_dqn_slurm_conda.sh')
		result = self.run_launcher('artemis', '--env', 'overcooked', '--agent', 'optimal', '--jax', '--recipes', 'custom')
		self.assertEqual(result.returncode, 0, result.stderr)
		lines = result.stdout.splitlines()
		self.assertIn('--job-name=train_overcooked_vdn_optimal_jax_custom-recipes', lines)
		self.assertEqual(lines[-10:], [wrapper, '--env', 'overcooked', '--agent', 'optimal', '--algo', 'dqn', '--jax', '--recipes', 'custom'])
		result = self.run_launcher('a01', '--env', 'overcooked', '--algo', 'mappo', '--jax', '--recipes=default')
		self.assertEqual(result.returncode, 0, result.stderr)
		lines = result.stdout.splitlines()
		self.assertIn('--job-name=train_overcooked_mappo_jax', lines)
		self.assertEqual(lines[-2:], ['--recipes', 'default'])
		# --recipes default is dropped for the other environments, whose launchers do not take it
		result = self.run_launcher('artemis', '--env', 'pursuit', '--agent', 'optimal', '--jax', '--recipes', 'default')
		self.assertEqual(result.returncode, 0, result.stderr)
		self.assertNotIn('--recipes', result.stdout)

	def test_invalid_arguments_and_hosts_do_not_submit(self):
		config = str(ROOT / 'scripts' / 'env_configs' / 'lb_mappo_jax_slurm.toml')
		for host, args in (
			('artemis', ()), ('artemis', ('--env', 'lb_foraging')), ('artemis', ('--agent', 'optimal')),
			('artemis', ('lb_foraging', 'optimal')), ('artemis', ('--env', 'lb_foraging', '--agent', 'optimal', 'jax')),
			('artemis', ('--env', 'unknown', '--agent', 'optimal')), ('artemis', ('--env', 'pursuit', '--agent', 'unknown')),
			('artemis', ('--env', 'pursuit', '--agent', 'optimal', '--algo', 'ppo')), ('artemis', ('--env', '--agent', 'optimal')),
			('artemis', ('--env', 'lb_foraging', '--agent')), ('artemis', ('--env=', '--agent', 'optimal')),
			('unknown', ('--env', 'pursuit', '--agent', 'legible')), ('a08', ('--env', 'lb_foraging', '--agent', 'optimal')),
			('artemis', ('--env', 'lb_foraging', '--algo', 'mappo')), ('artemis', ('--env', 'pursuit', '--algo', 'mappo')),
			('artemis', ('--env', 'overcooked', '--agent', 'optimal')),
			('artemis', ('--env', 'lb_foraging', '--agent', 'legible', '--algo', 'mappo')),
			('artemis', ('--env', 'pursuit', '--agent', 'optimal', '--toml', config)),
			('artemis', ('--env', 'lb_foraging', '--agent', 'legible', '--toml', 'missing.toml')),
			('artemis', ('--env', 'overcooked', '--agent', 'optimal', '--jax', '--recipes', 'other')),
			('artemis', ('--env', 'pursuit', '--agent', 'optimal', '--jax', '--recipes', 'custom')),
		):
			with self.subTest(host=host, args=args):
				result = self.run_launcher(host, *args)
				self.assertNotEqual(result.returncode, 0)
				self.assertEqual(result.stdout, '')
				self.assertTrue(result.stderr)


class TrainWrapperTests(unittest.TestCase):
	"""run_train_dqn_slurm_conda.sh run directly, with stub hostname, conda activate and python commands."""

	def setUp(self):
		self.temp_dir = tempfile.TemporaryDirectory()
		self.addCleanup(self.temp_dir.cleanup)
		self.bin_dir = Path(self.temp_dir.name)
		for name, content in (
			('hostname', '#!/bin/sh\nprintf "%s\\n" "$TEST_HOST"\n'),
			('python', '#!/bin/sh\nprintf "%s\\n" "$@"\n'),
			('conda', '#!/bin/sh\n'),
		):
			command = self.bin_dir / name
			command.write_text(content, encoding='utf-8')
			command.chmod(0o755)
		(self.bin_dir / 'bin').mkdir()
		(self.bin_dir / 'bin' / 'activate').write_text('', encoding='utf-8')

	def run_wrapper(self, host, *args):
		env = os.environ.copy()
		env['PATH'] = f'{self.bin_dir}{os.pathsep}{env["PATH"]}'
		env['TEST_HOST'] = host
		env['CONDA_HOME'] = env['CONDA_PREFIX'] = str(self.bin_dir)
		env.pop('CONDA_PREFIX_1', None)
		env.pop('SLURM_JOB_ID', None)
		result = subprocess.run(['bash', str(ROOT / 'scripts' / 'run_train_dqn_slurm_conda.sh'), *args], cwd=self.bin_dir,
								env=env, text=True, capture_output=True)
		lines = result.stdout.splitlines()
		# the launcher and its arguments: --config <toml> [--recipes <set>] (the wrapper prints `date` after them)
		if '--config' not in lines:
			return result, None
		start = lines.index('--config') - 1
		end = start + (5 if lines[start + 3:start + 4] == ['--recipes'] else 3)
		launched = lines[start:end]
		return result, launched

	def test_launcher_and_default_configs(self):
		configs = ROOT / 'scripts' / 'env_configs'
		custom = str(configs / 'lb_vdn_single_dqn_slurm_s8.toml')
		lb, pursuit = ('--env', 'lb_foraging'), ('--env', 'pursuit')
		for host, args, launcher, config in (
			('laptop', (*lb, '--agent', 'optimal'), 'run_train_lb_vdn_single_dqn.py', 'lb_vdn_single_dqn.toml'),
			('artemis', (*lb, '--agent', 'legible', '--algo', 'dqn'), 'run_train_lb_vdn_legible_dqn.py', 'lb_vdn_legible_dqn_slurm.toml'),
			('laptop', (*lb, '--agent', 'optimal', '--jax'), 'run_train_lb_vdn_single_dqn_jax.py', 'lb_vdn_single_dqn_jax.toml'),
			('a01', ('--jax', '--agent=legible', '--env=lb_foraging'), 'run_train_lb_vdn_legible_dqn_jax.py', 'lb_vdn_legible_dqn_jax_slurm.toml'),
			('laptop', (*lb, '--algo', 'mappo', '--jax'), 'run_train_lb_mappo_jax.py', 'lb_mappo_jax_local.toml'),
			('artemis', (*lb, '--agent', 'optimal', '--algo=mappo', '--jax'), 'run_train_lb_mappo_jax.py', 'lb_mappo_jax_slurm.toml'),
			('laptop', (*lb, '--agent', 'legible', '--algo', 'mappo', '--jax'), 'run_train_lb_mappo_legible_jax.py', 'lb_mappo_legible_jax_local.toml'),
			('a01', (*lb, '--agent', 'legible', '--algo', 'mappo', '--jax'), 'run_train_lb_mappo_legible_jax.py', 'lb_mappo_legible_jax_slurm.toml'),
			('maia', (*pursuit, '--agent', 'optimal', '--jax'), 'run_train_pursuit_single_vdn_dqn_jax.py', 'pursuit_vdn_single_dqn_jax_slurm.toml'),
			('laptop', (*pursuit, '--agent', 'legible', '--jax'), 'run_train_pursuit_legible_vdn_dqn_jax.py', 'pursuit_vdn_legible_dqn_jax_local.toml'),
			('laptop', (*pursuit, '--algo', 'mappo', '--jax'), 'run_train_pursuit_mappo_jax.py', 'pursuit_mappo_jax_local.toml'),
			('a01', (*pursuit, '--agent', 'legible', '--algo', 'mappo', '--jax'), 'run_train_pursuit_mappo_legible_jax.py', 'pursuit_mappo_legible_jax_slurm.toml'),
			('artemis', ('--env', 'overcooked', '--algo', 'mappo', '--jax'), 'run_train_overcooked_mappo_jax.py', 'overcooked_mappo_jax_slurm.toml'),
			('laptop', ('--env', 'overcooked', '--agent', 'legible', '--algo', 'mappo', '--jax'), 'run_train_overcooked_mappo_legible_jax.py',
			 'overcooked_mappo_legible_jax_local.toml'),
			('artemis', ('--env', 'overcooked', '--agent', 'optimal', '--jax'), 'run_train_overcooked_single_vdn_dqn_jax.py',
			 'overcooked_vdn_single_dqn_jax_slurm.toml'),
			('laptop', ('--env', 'overcooked', '--agent', 'legible', '--jax'), 'run_train_overcooked_legible_vdn_dqn_jax.py',
			 'overcooked_vdn_legible_dqn_jax_local.toml'),
			('artemis', (*lb, '--agent', 'optimal', '--toml', custom), 'run_train_lb_vdn_single_dqn.py', None),
			('laptop', ('--toml=' + custom, *lb, '--agent', 'optimal'), 'run_train_lb_vdn_single_dqn.py', None),
			('laptop', (*lb, '--agent', 'optimal', '--recipes', 'default'), 'run_train_lb_vdn_single_dqn.py', 'lb_vdn_single_dqn.toml'),
			('laptop', ('--env', 'overcooked', '--agent', 'legible', '--jax', '--recipes', 'custom'), 'run_train_overcooked_legible_vdn_dqn_jax.py',
			 'overcooked_vdn_legible_dqn_jax_local.toml'),
			('artemis', ('--env', 'overcooked', '--algo', 'mappo', '--jax', '--recipes=default'), 'run_train_overcooked_mappo_jax.py',
			 'overcooked_mappo_jax_slurm.toml'),
		):
			with self.subTest(host=host, args=args):
				result, launched = self.run_wrapper(host, *args)
				self.assertEqual(result.returncode, 0, result.stderr)
				expected = str(configs / config) if config else custom
				# the wrapper passes --recipes to the Overcooked launchers only
				recipes = next((value for i, value in enumerate(args) if i and args[i - 1] == '--recipes'),
				               next((a.split('=', 1)[1] for a in args if a.startswith('--recipes=')), None)) if 'overcooked' in args else None
				self.assertEqual(launched, [str(ROOT / 'scripts' / launcher), '--config', expected] + (['--recipes', recipes] if recipes else []))
				self.assertTrue((ROOT / 'scripts' / launcher).is_file())
				if config:
					self.assertTrue((configs / config).is_file())

	def test_invalid_arguments_and_missing_defaults_do_not_launch(self):
		lb = ('--env', 'lb_foraging')
		for host, args in (
			('laptop', ()), ('laptop', lb), ('laptop', ('--agent', 'optimal')), ('laptop', ('lb_foraging', 'optimal')),
			('laptop', (*lb, '--agent', 'optimal', 'jax')), ('laptop', ('--env', 'pursuit', '--agent', 'optimal')),
			('laptop', ('--env', 'unknown', '--agent', 'legible')), ('laptop', (*lb, '--agent', 'optimal', '--algo', 'ppo')),
			('artemis', (*lb, '--agent', 'optimal')), ('a01', (*lb, '--agent', 'optimal', '--jax')), ('laptop', (*lb, '--algo', 'mappo')),
			('laptop', ('--env', 'pursuit', '--algo', 'mappo')), ('laptop', ('--env', 'overcooked', '--agent', 'optimal')), ('laptop', (*lb, '--agent', 'legible', '--algo', 'mappo')),
			('laptop', (*lb, '--agent', 'optimal', '--toml')), ('laptop', (*lb, '--agent', 'optimal', '--toml', 'missing.toml')),
			('laptop', (*lb, '--agent', '--jax')),
		):
			with self.subTest(host=host, args=args):
				result, launched = self.run_wrapper(host, *args)
				self.assertNotEqual(result.returncode, 0)
				self.assertIsNone(launched)
				self.assertTrue(result.stderr)


if __name__ == '__main__':
	unittest.main()
