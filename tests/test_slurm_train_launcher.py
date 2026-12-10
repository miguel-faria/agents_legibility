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
		jobs = {
			('lb_foraging', 'optimal'): (['--job-name=train_lb_foraging_vdn_optimal'], wrapper, ['lb_foraging', 'optimal']),
			('lb_foraging', 'legible'): (['--job-name=train_lb_foraging_vdn_legible'], wrapper, ['lb_foraging', 'legible']),
			('lb_foraging', 'optimal', 'jax'): (['--job-name=train_lb_foraging_vdn_optimal_jax'], wrapper, ['lb_foraging', 'optimal', 'jax']),
			('lb_foraging', 'legible', 'jax'): (['--job-name=train_lb_foraging_vdn_legible_jax'], wrapper, ['lb_foraging', 'legible', 'jax']),
			('pursuit', 'optimal'): ([], 'run_train_pursuit_single_vdn_slurm_conda.sh', []),
			('pursuit', 'legible'): ([], 'run_train_pursuit_legible_vdn_slurm_conda.sh', []),
			('pursuit', 'optimal', 'jax'): (['--job-name=train_pursuit_vdn_optimal_jax'], wrapper, ['pursuit', 'optimal', 'jax']),
			('pursuit', 'legible', 'jax'): (['--job-name=train_pursuit_vdn_legible_jax'], wrapper, ['pursuit', 'legible', 'jax']),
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

	def test_extra_arguments_are_passed_to_the_wrapper(self):
		wrapper = str(ROOT / 'scripts' / 'run_train_dqn_slurm_conda.sh')
		config = 'scripts/env_configs/lb_vdn_single_dqn_slurm_s8.toml'
		result = self.run_launcher('artemis', 'lb_foraging', 'optimal', config)
		self.assertEqual(result.returncode, 0, result.stderr)
		self.assertEqual(result.stdout.splitlines()[-4:], [wrapper, 'lb_foraging', 'optimal', config])
		config = 'scripts/env_configs/lb_vdn_single_dqn_jax_slurm_s8.toml'
		result = self.run_launcher('a01', 'lb_foraging', 'optimal', 'jax', config)
		self.assertEqual(result.returncode, 0, result.stderr)
		self.assertEqual(result.stdout.splitlines()[-5:], [wrapper, 'lb_foraging', 'optimal', 'jax', config])
		config = 'scripts/env_configs/pursuit_vdn_legible_dqn_jax_slurm.toml'
		result = self.run_launcher('artemis', 'pursuit', 'legible', 'jax', config)
		self.assertEqual(result.returncode, 0, result.stderr)
		self.assertEqual(result.stdout.splitlines()[-5:], [wrapper, 'pursuit', 'legible', 'jax', config])
		# jax is only recognised as the third argument: later ones are passed to the wrapper unchanged
		result = self.run_launcher('artemis', 'pursuit', 'optimal', config, 'jax')
		self.assertEqual(result.returncode, 0, result.stderr)
		self.assertEqual(result.stdout.splitlines()[-3:], [str(ROOT / 'scripts' / 'run_train_pursuit_single_vdn_slurm_conda.sh'), config, 'jax'])

	def test_invalid_arguments_and_hosts_do_not_submit(self):
		for host, args in (
			('artemis', ()), ('artemis', ('lb_foraging',)),
			('artemis', ('unknown', 'optimal')), ('artemis', ('pursuit', 'unknown')), ('artemis', ('pursuit_numpy', 'optimal')),
			('artemis', ('pursuit_jax', 'optimal')), ('artemis', ('lb_foraging_jax', 'legible')), ('artemis', ('jax', 'pursuit', 'optimal')),
			('unknown', ('pursuit', 'legible')), ('a08', ('lb_foraging', 'optimal')),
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
		launched = lines[lines.index('--config') - 1:lines.index('--config') + 2] if '--config' in lines else None
		return result, launched

	def test_launcher_and_default_configs(self):
		configs = ROOT / 'scripts' / 'env_configs'
		for host, args, launcher, config in (
			('laptop', ('lb_foraging', 'optimal'), 'run_train_lb_vdn_single_dqn.py', 'lb_vdn_single_dqn.toml'),
			('artemis', ('lb_foraging', 'legible'), 'run_train_lb_vdn_legible_dqn.py', 'lb_vdn_legible_dqn_slurm.toml'),
			('laptop', ('lb_foraging', 'optimal', 'jax'), 'run_train_lb_vdn_single_dqn_jax.py', 'lb_vdn_single_dqn_jax.toml'),
			('a01', ('lb_foraging', 'legible', 'jax'), 'run_train_lb_vdn_legible_dqn_jax.py', 'lb_vdn_legible_dqn_jax_slurm.toml'),
			('maia', ('pursuit', 'optimal', 'jax'), 'run_train_pursuit_single_vdn_dqn_jax.py', 'pursuit_vdn_single_dqn_jax_slurm.toml'),
			('laptop', ('pursuit', 'legible', 'jax'), 'run_train_pursuit_legible_vdn_dqn_jax.py', 'pursuit_vdn_legible_dqn_jax_local.toml'),
			('artemis', ('lb_foraging', 'optimal', 'x.toml'), 'run_train_lb_vdn_single_dqn.py', None),
		):
			with self.subTest(host=host, args=args):
				result, launched = self.run_wrapper(host, *args)
				self.assertEqual(result.returncode, 0, result.stderr)
				expected = str(configs / config) if config else 'x.toml'
				self.assertEqual(launched, [str(ROOT / 'scripts' / launcher), '--config', expected])
				self.assertTrue((ROOT / 'scripts' / launcher).is_file())
				if config:
					self.assertTrue((configs / config).is_file())

	def test_invalid_arguments_and_missing_defaults_do_not_launch(self):
		for host, args in (
			('laptop', ()), ('laptop', ('lb_foraging',)), ('laptop', ('pursuit', 'optimal')), ('laptop', ('unknown', 'legible')),
			('artemis', ('lb_foraging', 'optimal')), ('a01', ('lb_foraging', 'optimal', 'jax')),
		):
			with self.subTest(host=host, args=args):
				result, launched = self.run_wrapper(host, *args)
				self.assertNotEqual(result.returncode, 0)
				self.assertIsNone(launched)
				self.assertTrue(result.stderr)


if __name__ == '__main__':
	unittest.main()
