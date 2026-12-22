#! /usr/bin/env python
"""
Launch the collaboration evaluation of the Pursuit or Overcooked MAPPO pairs (tests/test_{pursuit,overcooked}_mappo_collaboration.py) from a
TOML configuration. Examples: scripts/test_configs/{pursuit,overcooked}_mappo_collaboration_default.toml. Called by
run_test_mappo_collaboration_slurm.sh, which splits the runs into jobs with --list-jobs; LB-Foraging has its own launcher
(run_test_lb_mappo_collaboration.py). For Overcooked, --recipes custom evaluates the models trained with the layout's custom recipe list
(data/configs/overcooked/custom_recipes.yaml, see overcooked_recipes.py).
"""
import argparse
import shlex
import subprocess
import sys
import time

from pathlib import Path

if __package__:
	from .lb_dqn_config import load_config as load_toml_config
	from .overcooked_recipes import add_recipes_option, recipes_flag, set_recipes
else:
	from lb_dqn_config import load_config as load_toml_config
	from overcooked_recipes import add_recipes_option, recipes_flag, set_recipes


TESTS_DIR = Path(__file__).resolve().parent.parent / 'tests'
PRECOMP_FRAC = 0.3
TEST_TABLE = {'N_TESTS': int, 'START_RUN': int, 'TESTS_PER_JOB': int}
TEST_OPTIONAL = {
	'GOAL_ACCESS': (str, 'leader'), 'LEADER_MODEL': (str, 'best'), 'FOLLOWER_MODEL': (str, ''), 'LEGIBLE': (bool, False),
	'FOLLOWER_VARIANT': (str, ''), 'SAMPLE_ACTIONS': (bool, False), 'USE_GPU': (bool, True),
}
ENV_TABLES = {
	'pursuit': {'FIELD_LEN': int, 'N_PREYS': int, 'PREY_TYPE': str, 'N_CATCH': int, 'EPISODE_STEPS': int},
	'overcooked': {'LAYOUT': str, 'AGENT_VIEW_SIZE': int, 'START_COOKING_INTERACTION': bool, 'OBJECTIVES': int, 'EPISODE_STEPS': int, 'FIXED_POSITIONS': bool},
}
CHOICES = {'GOAL_ACCESS': ('leader', 'both', 'none'), 'FOLLOWER_VARIANT': ('', 'baseline', 'informed', 'blind', 'legible')}
ENV_CHOICES = {'pursuit': {'PREY_TYPE': ('idle', 'greedy', 'random')}, 'overcooked': {}}


def load_config(path, env):
	config = load_toml_config(path, {'TEST': TEST_TABLE, 'ENV': ENV_TABLES[env]}, {**CHOICES, **ENV_CHOICES[env]}, optional={'TEST': TEST_OPTIONAL})
	if config.TESTS_PER_JOB < 1 or not 0 <= config.START_RUN < config.N_TESTS:
		raise ValueError('TEST.TESTS_PER_JOB must be positive and TEST.START_RUN at least 0 and smaller than TEST.N_TESTS')
	for key in ('LEADER_MODEL', 'FOLLOWER_MODEL'):
		value = getattr(config, key)
		if value != 'best' and not value.isdigit() and not (key == 'FOLLOWER_MODEL' and value == ''):
			raise ValueError('TEST.%s must be "best" or a training seed' % key)
	if config.LEGIBLE and config.GOAL_ACCESS != 'leader':
		raise ValueError('TEST.LEGIBLE needs TEST.GOAL_ACCESS "leader"')
	if config.FOLLOWER_VARIANT == 'informed' and config.GOAL_ACCESS == 'none':
		raise ValueError('TEST.FOLLOWER_VARIANT "informed" cannot be paired with TEST.GOAL_ACCESS "none"')
	if config.EPISODE_STEPS < 1:
		raise ValueError('ENV.EPISODE_STEPS must be positive')
	return config


def env_args(config, env):
	if env == 'pursuit':
		return (" --field-size %d --n-preys %d --prey-type %s --n-hunters-catch %d --steps-episode %d"
				% (config.FIELD_LEN, config.N_PREYS, config.PREY_TYPE, config.N_CATCH, config.EPISODE_STEPS))
	return (" --layout %s --objectives %d --steps-episode %d" % (shlex.quote(config.LAYOUT), config.OBJECTIVES, config.EPISODE_STEPS) + recipes_flag(config, config.LAYOUT) +
			(" --agent-view-size %d" % config.AGENT_VIEW_SIZE if config.AGENT_VIEW_SIZE > 0 else "") +
			(" --start-cooking-interaction" if config.START_COOKING_INTERACTION else "") + (" --fixed-positions" if config.FIXED_POSITIONS else ""))


def build_command(config, env, n_tests, start_run, dirs=None):
	"""Command playing the runs start_run .. n_tests - 1. dirs: {'models': path, 'data': path, 'logs': path}, '' for the repository's."""
	args = (" --runs %d --start-run %d --goal-access %s --leader-model %s --fraction %f" % (n_tests, start_run, config.GOAL_ACCESS, config.LEADER_MODEL, PRECOMP_FRAC) +
			(" --follower-model %s" % config.FOLLOWER_MODEL if config.FOLLOWER_MODEL else "") + (" --legible" if config.LEGIBLE else "") +
			(" --follower-variant %s" % config.FOLLOWER_VARIANT if config.FOLLOWER_VARIANT else "") +
			(" --sample-actions" if config.SAMPLE_ACTIONS else "") + (" --use_gpu" if config.USE_GPU else "") +
			''.join(" --%s-dir %s" % (name, shlex.quote(path)) for name, path in (dirs or {}).items() if path))
	return shlex.quote(sys.executable) + ' ' + shlex.quote(str(TESTS_DIR / ('test_%s_mappo_collaboration.py' % env))) + args + env_args(config, env)


def jobs(config):
	"""(start, end) runs of each job."""
	return [(start, min(start + config.TESTS_PER_JOB, config.N_TESTS)) for start in range(config.START_RUN, config.N_TESTS, config.TESTS_PER_JOB)]


def job_tag(config, env):
	"""Name of the pair for the sbatch scripts and jobs."""
	follower = (config.FOLLOWER_VARIANT + '-' if config.FOLLOWER_VARIANT else '') + (config.FOLLOWER_MODEL or config.LEADER_MODEL)
	return '%s_mappo_%s%s_L%s_F%s%s%s' % (env, config.GOAL_ACCESS, '_legible' if config.LEGIBLE else '', config.LEADER_MODEL, follower,
										  '_sampled' if config.SAMPLE_ACTIONS else '', '_custom-recipes' if getattr(config, 'RECIPE_LISTS', None) else '')


def main(argv=None):
	parser = argparse.ArgumentParser(description='Launch the collaboration evaluation of the Pursuit or Overcooked MAPPO pairs from a TOML configuration.')
	parser.add_argument('--env', type=str, required=True, choices=sorted(ENV_TABLES), help='Environment')
	parser.add_argument('--config', type=Path, required=True, help='Path to a .toml configuration file')
	parser.add_argument('--tests', type=int, default=None, help='Play the runs up to tests - 1 instead of TEST.N_TESTS')
	parser.add_argument('--start-run', dest='start_run', type=int, default=None, help='First run instead of TEST.START_RUN')
	parser.add_argument('--list-jobs', dest='list_jobs', action='store_true', help='Only print "<tag> <start run> <end run>" for each Slurm job')
	parser.add_argument('--models-dir', type=str, default='', help='Model directory')
	parser.add_argument('--data-dir', type=str, default='', help='Data directory')
	parser.add_argument('--logs-dir', type=str, default='', help='Logs directory')
	add_recipes_option(parser)
	args = parser.parse_args(argv)
	if args.recipes != 'default' and args.env != 'overcooked':
		parser.error('--recipes custom is only for --env overcooked')
	try:
		config = load_config(args.config, args.env)
		if args.env == 'overcooked':
			set_recipes(config, args.recipes, [config.LAYOUT])
	except ValueError as exc:
		parser.error(str(exc))
	if args.list_jobs:
		for start, end in jobs(config):
			print(job_tag(config, args.env), start, end)
		return

	command = shlex.split(build_command(config, args.env, config.N_TESTS if args.tests is None else args.tests,
										config.START_RUN if args.start_run is None else args.start_run,
										{'models': args.models_dir, 'data': args.data_dir, 'logs': args.logs_dir}))
	print(command)
	start_time = time.time()
	try:
		returncode = subprocess.run(command).returncode
	except KeyboardInterrupt as ki:
		print('Caught keyboard interrupt by user: %s Exiting....' % ki)
		returncode = 1
	print('Finished testing, took %.3f seconds' % (time.time() - start_time))
	if returncode != 0:
		sys.exit(returncode)


if __name__ == '__main__':
	main()
