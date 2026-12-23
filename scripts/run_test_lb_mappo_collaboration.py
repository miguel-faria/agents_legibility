#! /usr/bin/env python
"""
Launch the legible-collaboration evaluation of the LB-Foraging MAPPO pairs (tests/test_lb_mappo_collaboration.py). The environment
constants are those of run_test_lb_legible_collaboration.py, so the runs replay the DQN tests' configurations; called by
run_test_lb_legible_collaboration_slurm.sh --mappo.
"""
import argparse
import shlex
import subprocess
import sys
import time

from pathlib import Path


tests_dir = Path(__file__).parent.absolute().parent.absolute() / 'tests'
USE_SHELL = False

# Test parameters
N_TESTS = 20
USE_GPU = True
PRECOMP_FRAC = 0.3

# Environment parameters (as run_test_lb_legible_collaboration.py)
N_AGENTS = 2
PLAYER_LVL = 1
FIELD_LENGTH = 8
MAX_FOODS = 8
MAX_SPAWN_FOODS = 6
FOOD_LEVEL = 2
STEPS_EPISODE = 600
OBS_LAYOUT = 'legacy'


def build_args(argv=None):
	parser = argparse.ArgumentParser(description='Launch the legible-collaboration evaluation of the LB-Foraging MAPPO pairs.')
	parser.add_argument('--field-len', dest='field_len', type=int, default=FIELD_LENGTH, help='Length of the field.')
	parser.add_argument('--tests', type=int, default=N_TESTS, help='Runs start-run .. tests - 1 are played')
	parser.add_argument('--start-run', dest='start_run', type=int, default=0, help='Starting test run number')
	parser.add_argument('--max-foods', type=int, default=MAX_FOODS, help='Maximum number of foods.')
	parser.add_argument('--spawn-foods', type=int, default=MAX_SPAWN_FOODS, help='Number of foods to spawn')
	parser.add_argument('--steps', type=int, default=STEPS_EPISODE, help='Maximum number of steps per run')
	parser.add_argument('--goal-access', dest='goal_access', type=str, default='leader', choices=['leader', 'both', 'none'], help='MAPPO variant')
	parser.add_argument('--legible', action='store_true', help='Evaluate the teams trained with a legible leader')
	parser.add_argument('--follower-variant', dest='follower_variant', type=str, default='', choices=['', 'baseline', 'informed', 'blind', 'legible'],
	                    help='Take the follower from a team of this variant (default: the leader\'s)')
	parser.add_argument('--leader-model', dest='leader_model', type=str, default='best', help='Leader models: best or a training seed')
	parser.add_argument('--follower-model', dest='follower_model', type=str, default='', help='Follower models: best or a training seed (default: the leader\'s)')
	parser.add_argument('--sample-actions', dest='sample_actions', action='store_true', help='Sample the actions instead of taking the greedy ones')
	parser.add_argument('--obs-layout', dest='obs_layout', type=str, default=OBS_LAYOUT, choices=['legacy', 'fixed'], help='Observation layout of the models')
	parser.add_argument('--food-layout', dest='food_layout', type=str, default='default',
	                    help='Food layout the models were trained with (food_layouts.yaml), --max-foods must be its number of locations')
	parser.add_argument('--data-dir', type=str, default='', help='Data directory')
	parser.add_argument('--models-dir', type=str, default='', help='Model directory')
	parser.add_argument('--logs-dir', type=str, default='', help='Logs directory')
	args = parser.parse_args(argv)

	command = (' --runs %d --start-run %d --goal-access %s --leader-model %s --n-agents %d --player-level %d --field-size %d --n-food %d --food-level %d'
	           ' --steps-episode %d --n-foods-spawn %d --obs-layout %s --fraction %f'
	           % (args.tests, args.start_run, args.goal_access, shlex.quote(args.leader_model), N_AGENTS, PLAYER_LVL, args.field_len, args.max_foods,
	              FOOD_LEVEL, args.steps, args.spawn_foods, args.obs_layout, PRECOMP_FRAC))
	command += ((' --follower-model %s' % shlex.quote(args.follower_model) if args.follower_model else '') +
	            (' --food-layout %s' % shlex.quote(args.food_layout) if args.food_layout != 'default' else '') +
	            (' --legible' if args.legible else '') + (' --follower-variant %s' % args.follower_variant if args.follower_variant else '') +
	            (' --sample-actions' if args.sample_actions else '') + (' --use_gpu' if USE_GPU else '') +
	            (' --models-dir %s' % shlex.quote(args.models_dir) if args.models_dir else '') +
	            (' --data-dir %s' % shlex.quote(args.data_dir) if args.data_dir else '') +
	            (' --logs-dir %s' % shlex.quote(args.logs_dir) if args.logs_dir else ''))
	return shlex.quote(sys.executable) + ' ' + shlex.quote(str(tests_dir / 'test_lb_mappo_collaboration.py')) + command


def main():
	command = build_args()
	if not USE_SHELL:
		command = shlex.split(command)
	print(command)
	start_time = time.time()
	try:
		subprocess.run(command, shell=USE_SHELL, check=True)
	except subprocess.CalledProcessError as e:
		print(e.output)
	except KeyboardInterrupt as ki:
		print('Caught keyboard interrupt by user: %s Exiting....' % ki)
	print('Finished testing, took %.3f seconds' % (time.time() - start_time))


if __name__ == '__main__':
	main()
