#! /usr/bin/env python
"""
Test the LB-Foraging single DQN models (tests/test_lb_single_dqn_model.py), once per number of foods spawned in --limits: the optimal
models by default, the legible ones with --legible.
--test-mode full: the best/all_final model of each number of foods, on full LB-Foraging runs (picking every food in the field).
--test-mode single_food: every model directory of each number of foods (its best model), on runs with that number of foods spawned.
"""
import argparse
import shlex
import subprocess
import sys
import time

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
TESTS_DIR = ROOT_DIR / 'tests'
USE_SHELL = False

# DQN params
N_AGENTS = 2
ARCHITECTURE = "v3"
GAMMA = 0.9
AGENTS = ("agent_1", "agent_2")
USE_DUELING = True
USE_DDQN = True
USE_CNN = True
USE_VDN = True

# Environment params
N_FOODS = 8
FIELD_LENGTH = 8
STEPS_EPISODE = 400
PLAYER_LEVEL = 1
FOOD_LVL = 2
USE_RENDER = False
DEBUG = False

# Testing params
N_CYCLES = 250
RUN_PARALLEL = False
MAX_SPAWN_FOODS = 8
TEST_MODES = {'full': 0, 'single_food': 1}		# tests/test_lb_single_dqn_model.py TestType values


def build_command(n_spawn_foods: int, model_info: list, test_mode: int, use_gpu: bool, legible: bool = False) -> str:
	args = (" --nagents %d --architecture %s --gamma %f --agent-ids %s "
			"--player-level %d --field-size %d --n-food %d --food-level %d --steps-episode %d "
			"--cycles %d --model-info %s %s --n-foods-spawn %d --test-mode %d --test-len %d"
			% (N_AGENTS, ARCHITECTURE, GAMMA, ' '.join(AGENTS),												# DQN parameters
			   PLAYER_LEVEL, FIELD_LENGTH, N_FOODS, FOOD_LVL, STEPS_EPISODE,								# Environment parameters
			   N_CYCLES, shlex.quote(model_info[0]), shlex.quote(model_info[1]), n_spawn_foods, test_mode, n_spawn_foods))	# Testing parameters
	args += ((" --dueling" if USE_DUELING else "") + (" --ddqn" if USE_DDQN else "") + (" --render" if USE_RENDER else "") +
			 (" --gpu" if use_gpu else "") + (" --cnn" if USE_CNN else "") + (" --parallel" if RUN_PARALLEL else "") +
			 (" --debug" if DEBUG else "") + (" --vdn" if USE_VDN else "") + (" --legible" if legible else ""))
	return shlex.quote(sys.executable) + " " + shlex.quote(str(TESTS_DIR / 'test_lb_single_dqn_model.py')) + args


def main():
	parser = argparse.ArgumentParser(description='Test the optimal (or legible) LB-Foraging single DQN models for each number of foods spawned')
	parser.add_argument('--limits', dest='limits', nargs=2, type=int, required=False, default=[1, MAX_SPAWN_FOODS],
						help='Minimum and maximum food spawns')
	parser.add_argument('--test-mode', dest='test_mode', choices=list(TEST_MODES), default='full',
						help='full: the best model of each number of foods on full runs; single_food: every model directory of each number of foods')
	parser.add_argument('--legible', dest='legible', action='store_true', help='Test the legible models instead of the optimal ones')
	parser.add_argument('--cpu', dest='use_cpu', action='store_true', help='Run the tests on CPU instead of GPU')
	parser.add_argument('--dry-run', dest='dry_run', action='store_true', help='Only print the commands that would be launched')
	input_args = parser.parse_args()

	models_dir = (ROOT_DIR / 'models' / ('lb_coop_%s%s_dqn' % ('legible' if input_args.legible else 'single', '_vdn' if USE_VDN else '')) /
				  ('%dx%d-field' % (FIELD_LENGTH, FIELD_LENGTH)) / ('%d-agents' % N_AGENTS))
	for n_spawn_foods in range(input_args.limits[0], input_args.limits[1] + 1):
		if input_args.test_mode == 'full':
			models_info = [["best", "all_final"]]
		else:
			foods_dir = models_dir / ('%d-foods_%d-food-level' % (n_spawn_foods, FOOD_LVL))
			if not foods_dir.is_dir():
				print('No models for %d foods spawned in %s, skipping' % (n_spawn_foods, foods_dir))
				continue
			models_info = [[model.name, "best"] for model in sorted(foods_dir.iterdir()) if model.is_dir()]

		for model_info in models_info:
			command = build_command(n_spawn_foods, model_info, TEST_MODES[input_args.test_mode], not input_args.use_cpu, input_args.legible)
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
				return
			except Exception as e:
				print('Caught general exception: %s' % e)
			print('Finished testing, took %.3f seconds' % (time.time() - start_time))


if __name__ == '__main__':
	main()
