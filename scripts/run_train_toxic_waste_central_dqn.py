#! /usr/bin/env python
"""
Launch the centralized (joint policy) toxic waste DQN trainer (src/trainers/train_waste_centralized_dqn.py) once per game level.
The field size of each run is read from the level's layout in <data-dir>/configs/layouts/toxic_waste/<level>.yaml.
"""
import argparse
import shlex
import subprocess
import sys
import time

import yaml

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
TRAINER = ROOT_DIR / 'src' / 'trainers' / 'train_waste_centralized_dqn.py'
USE_SHELL = False

# DQN params
N_AGENTS = 2
BUFFER = 10000
GAMMA = 0.9
ARCHITECTURE = "v3"
USE_DUELING = True
USE_DDQN = True
USE_CNN = True
USE_TENSORBOARD = True

# Train params
N_ITERATIONS = 1000
BATCH_SIZE = 32
TRAIN_FREQ = 1
TARGET_FREQ = 10
ONLINE_LR = 0.001
TARGET_LR = 0.1
INIT_EPS = 1.0
FINAL_EPS = 0.05
EPS_DECAY = 0.08	# for log eps
# EPS_DECAY = 0.5	# for linear eps
EPS_TYPE = "log"
USE_GPU = True
DEBUG = False
PRECOMP_FRAC = 0.3

# Environment params
ENV_VERSION = 2
GAME_LEVELS = ['level_one']
PROBLEM_TYPE = 'full'
PROBLEM_TYPES = ['only_movement', 'move_catch', 'pick_one', 'only_green', 'green_yellow', 'all_balls', 'full']
STEPS_EPISODE = 400
WARMUP_STEPS = STEPS_EPISODE * 2
USE_RENDER = False


def field_size(data_dir: Path, level: str) -> tuple:
	"""Rows and columns of a level's layout, the order ToxicWasteEnv expects for terrain_size."""
	layout = data_dir / 'configs' / 'layouts' / 'toxic_waste' / (level + '.yaml')
	with layout.open() as layout_file:
		field = yaml.safe_load(layout_file)['field']
	return len(field), len(field[0])


def build_command(input_args, level: str, rows: int, cols: int) -> str:
	tracker_dir = input_args.tracker_dir or str((Path(input_args.logs_dir) if input_args.logs_dir else ROOT_DIR / 'logs') / 'toxic_waste')
	args = (" --nagents %d --architecture %s --buffer %d --gamma %f --iterations %d --batch %d --train-freq %d --target-freq %d "
			"--alpha %f --tau %f --init-eps %f --final-eps %f --eps-decay %f --eps-type %s --warmup-steps %d --fraction %f "
			"--version %d --game-levels %s --max-env-steps %d --field-size %d %d --problem-type %s --tensorboardDetails %s 50 25 .log"
			% (input_args.n_agents, shlex.quote(ARCHITECTURE), input_args.buffer_size, GAMMA, input_args.n_iterations, input_args.batch_size,		# DQN parameters
			   TRAIN_FREQ, TARGET_FREQ, input_args.online_lr, input_args.target_lr, input_args.start_eps, input_args.final_eps,					# Train parameters
			   input_args.eps_decay, input_args.eps_type, input_args.warmup, PRECOMP_FRAC,
			   input_args.env_version, shlex.quote(level), input_args.max_steps, rows, cols, input_args.problem_type, shlex.quote(tracker_dir)))	# Environment parameters
	args += ((" --dueling" if USE_DUELING else "") + (" --ddqn" if USE_DDQN else "") + (" --cnn" if USE_CNN else "") +
			 (" --gpu" if USE_GPU else "") + (" --tensorboard" if USE_TENSORBOARD else "") + (" --render" if USE_RENDER else "") +
			 (" --debug" if DEBUG else "") + (" --has-pick-all" if input_args.has_pick_all else "") +
			 (" --buffer-smart-add --buffer-method %s" % input_args.buffer_method if input_args.buffer_smart_add else "") +
			 (" --use-curriculum --curriculum-model %s" % shlex.quote(input_args.curriculum_model) if input_args.curriculum_model else "") +
			 (" --restart --checkpoint-file %s" % shlex.quote(input_args.checkpoint_file) if input_args.checkpoint_file else "") +
			 (" --models-dir %s" % shlex.quote(input_args.models_dir) if input_args.models_dir else "") +
			 (" --data-dir %s" % shlex.quote(input_args.data_dir) if input_args.data_dir else "") +
			 (" --logs-dir %s" % shlex.quote(input_args.logs_dir) if input_args.logs_dir else ""))
	return shlex.quote(sys.executable) + " " + shlex.quote(str(TRAINER)) + args


def main():
	parser = argparse.ArgumentParser(description='Launch train_waste_centralized_dqn.py once per toxic waste game level')
	parser.add_argument('--agents', dest='n_agents', type=int, required=False, default=N_AGENTS, help='Number of agents in the environment')
	parser.add_argument('--batch-size', dest='batch_size', type=int, required=False, default=BATCH_SIZE)
	parser.add_argument('--buffer-size', dest='buffer_size', type=int, required=False, default=BUFFER)
	parser.add_argument('--buffer-method', dest='buffer_method', type=str, required=False, default='uniform', choices=['uniform', 'weighted'],
						help='Method of deciding how to add new experience samples when replay buffer is full')
	parser.add_argument('--buffer-smart-add', dest='buffer_smart_add', action='store_true',
						help='Flag denoting the use of smart sample add to experience replay buffer instead of first-in first-out')
	parser.add_argument('--checkpoint-file', dest='checkpoint_file', type=str, default='',
						help='JSON file with the iteration and temperature of a previous training, to restart from it')
	parser.add_argument('--curriculum-model', dest='curriculum_model', type=str, default='', help='Model to use as a starting point (curriculum learning)')
	parser.add_argument('--data-dir', dest='data_dir', type=str, default='',
						help='Directory to retrieve data regarding configs and layouts, if left blank using default location')
	parser.add_argument('--dry-run', dest='dry_run', action='store_true', help='Only print the commands that would be launched')
	parser.add_argument('--env-version', dest='env_version', type=int, choices=[1, 2], default=ENV_VERSION, help='Toxic waste environment version')
	parser.add_argument('--eps-decay', dest='eps_decay', type=float, required=False, default=EPS_DECAY, help='Epsilon decay.')
	parser.add_argument('--eps-type', dest='eps_type', type=str, required=False, choices=['linear', 'log', 'exp', 'epoch'], default=EPS_TYPE,
						help='Type of epsilon decay.')
	parser.add_argument('--episode-steps', dest='max_steps', type=int, required=False, default=STEPS_EPISODE, help='Maximum number of steps per episode.')
	parser.add_argument('--final-eps', dest='final_eps', type=float, required=False, default=FINAL_EPS, help='Minimum epsilon greedy.')
	parser.add_argument('--has-pick-all', dest='has_pick_all', action='store_true',
						help='All green and yellow balls have to be picked before the human exits')
	parser.add_argument('--iterations', dest='n_iterations', type=int, required=False, default=N_ITERATIONS, help='Number of training iterations')
	parser.add_argument('--levels', dest='levels', type=str, nargs='+', default=GAME_LEVELS,
						help='Game levels to train, layouts in <data-dir>/configs/layouts/toxic_waste/')
	parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Directory to store logs, if left blank stored in default location')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='', help='Directory to store trained models, if left blank stored in default location')
	parser.add_argument('--online-lr', dest='online_lr', type=float, default=ONLINE_LR, help='Learning rate for the online model.')
	parser.add_argument('--problem-type', dest='problem_type', type=str, choices=PROBLEM_TYPES, default=PROBLEM_TYPE,
						help='Simplification of the toxic waste problem to train')
	parser.add_argument('--start-eps', dest='start_eps', type=float, required=False, default=INIT_EPS, help='Starting value for exploration epsilon greedy.')
	parser.add_argument('--target-lr', dest='target_lr', type=float, default=TARGET_LR, help='Learning rate for the target model.')
	parser.add_argument('--tracker-dir', dest='tracker_dir', type=str, required=False, default='',
						help='Directory for the wandb/tensorboard files, if left blank <logs-dir>/toxic_waste')
	parser.add_argument('--warmup', dest='warmup', type=int, default=WARMUP_STEPS, help='Number of steps to collect data before starting train')
	input_args = parser.parse_args()

	data_dir = Path(input_args.data_dir) if input_args.data_dir else ROOT_DIR / 'data'
	for level in input_args.levels:
		try:
			rows, cols = field_size(data_dir, level)
		except (OSError, KeyError, TypeError, IndexError, yaml.YAMLError) as exc:
			parser.error('Cannot read the field of level %s: %s' % (level, exc))
		print('Launching training script for level %s (%dx%d field)' % (level, rows, cols))
		command = build_command(input_args, level, rows, cols)
		if not USE_SHELL:
			command = shlex.split(command)
		print(command)
		if input_args.dry_run:
			continue
		start_time = time.time()
		try:
			subprocess.run(command, shell=USE_SHELL, check=True)
		except subprocess.CalledProcessError as e:
			print(e.output)
		except KeyboardInterrupt as ki:
			print('Caught keyboard interrupt by user: %s Exiting....' % ki)
			break
		except Exception as e:
			print('Caught general exception: %s' % e)
		wall_time = time.time() - start_time
		print('Finished training, took %.3f seconds' % wall_time)


if __name__ == '__main__':
	main()
