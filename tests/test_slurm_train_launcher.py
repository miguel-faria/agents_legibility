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
		scripts = {
			('lb_foraging', 'optimal'): 'run_train_lb_single_vdn_dqn_slurm_conda.sh',
			('lb_foraging', 'legible'): 'run_train_lb_legible_vdn_dqn_slurm_conda.sh',
			('lb_foraging', 'optimal', 'jax'): 'run_train_lb_single_vdn_dqn_jax_slurm_conda.sh',
			('lb_foraging', 'legible', 'jax'): 'run_train_lb_legible_vdn_dqn_jax_slurm_conda.sh',
			('pursuit', 'optimal'): 'run_train_pursuit_single_vdn_slurm_conda.sh',
			('pursuit', 'legible'): 'run_train_pursuit_legible_vdn_slurm_conda.sh',
			('pursuit', 'optimal', 'jax'): 'run_train_pursuit_single_vdn_dqn_jax_slurm_conda.sh',
			('pursuit', 'legible', 'jax'): 'run_train_pursuit_legible_vdn_dqn_jax_slurm_conda.sh',
		}
		hosts = {
			'artemis': ['--gres=gpu:1', '--time=5-00:00:00', '--qos=gpu-long', '--partition=a6000'],
			'maia-node': ['--gres=gpu:1', '--time=5-00:00:00', '--qos=gpu-long', '--partition=a6000'],
			'a01': ['--gres=gpu:1', '--time=3-00:00:00', '--qos=bear', '--partition=gaips_phd'],
			'a07-node': ['--gres=gpu:1', '--time=3-00:00:00', '--qos=bear', '--partition=gaips_phd'],
		}
		for host, options in hosts.items():
			for args, script in scripts.items():
				with self.subTest(host=host, args=args):
					result = self.run_launcher(host, *args)
					self.assertEqual(result.returncode, 0, result.stderr)
					self.assertEqual(result.stdout.splitlines(), options + [str(ROOT / 'scripts' / script)])
					self.assertTrue((ROOT / 'scripts' / script).is_file())

	def test_extra_arguments_are_passed_to_the_wrapper(self):
		config = 'scripts/env_configs/lb_vdn_single_dqn_slurm_s8.toml'
		result = self.run_launcher('artemis', 'lb_foraging', 'optimal', config)
		self.assertEqual(result.returncode, 0, result.stderr)
		self.assertEqual(result.stdout.splitlines()[-2:], [str(ROOT / 'scripts' / 'run_train_lb_single_vdn_dqn_slurm_conda.sh'), config])
		config = 'scripts/env_configs/lb_vdn_single_dqn_jax_slurm_s8.toml'
		result = self.run_launcher('a01', 'lb_foraging', 'optimal', 'jax', config)
		self.assertEqual(result.returncode, 0, result.stderr)
		self.assertEqual(result.stdout.splitlines()[-2:], [str(ROOT / 'scripts' / 'run_train_lb_single_vdn_dqn_jax_slurm_conda.sh'), config])
		config = 'scripts/env_configs/pursuit_vdn_legible_dqn_jax_slurm.toml'
		result = self.run_launcher('artemis', 'pursuit', 'legible', 'jax', config)
		self.assertEqual(result.returncode, 0, result.stderr)
		self.assertEqual(result.stdout.splitlines()[-2:], [str(ROOT / 'scripts' / 'run_train_pursuit_legible_vdn_dqn_jax_slurm_conda.sh'), config])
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


if __name__ == '__main__':
	unittest.main()
