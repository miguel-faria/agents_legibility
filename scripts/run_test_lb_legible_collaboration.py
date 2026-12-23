#! /usr/bin/env python
import shlex
import subprocess
import sys
import time
import argparse

from pathlib import Path


tests_dir = Path(__file__).parent.absolute().parent.absolute() / 'tests'
USE_SHELL = False

# Test parameters
TEST_MODE = 2
N_TESTS = 20
USE_GPU = True
RUN_PARALELL = False
USE_RENDER = False
PRECOMP_FRAC = 0.3

# Environemnt parameters
N_AGENTS = 2
PLAYER_LVL = 1
FIELD_LENGTH = 8
MAX_FOODS = 8
MAX_SPAWN_FOODS = 6
FOOD_LEVEL = 2
STEPS_EPISODE = 600

# Models parameters
N_LEG_AGENTS = 1
ARCHITECTURE = 'v3'
GAMMA = 0.95
USE_CNN = True
USE_DUELING = True
USE_DDQN = True
USE_VDN = True
# v2: one model per food location (v2 and JAX v2 trainers); v3: location-agnostic all_foods models (v3 trainers)
VERSION = 'v2'
# Evaluate the models of the JAX trainers (models/lb_coop_*_dqn_jax/) instead of the NumPy ones
USE_JAX = False
# Oracle follower (upper bound): the follower is told the leader's true target instead of inferring it
ORACLE = False
# Follower models: 'best', or a training seed for cross-play (its latest models; the leader always uses the best ones)
FOLLOWER_MODEL = 'best'

parser = argparse.ArgumentParser()

parser.add_argument('--field-len', dest='field_len', type=int, default=FIELD_LENGTH, help='Length of the field.')
parser.add_argument('--tests', type=int, default=N_TESTS, help='Number of tests to run')
parser.add_argument('--max-foods', type=int, default=MAX_FOODS, help='Maximum number of foods.')
parser.add_argument('--spawn-foods', type=int, default=MAX_SPAWN_FOODS, help='Number of foods to spawn')
parser.add_argument('--data-dir', type=str, default='', help='Data directory')
parser.add_argument('--models-dir', type=str, default='', help='Model directory')
parser.add_argument('--logs-dir', type=str, default='', help='Logs directory')
parser.add_argument('--mode', type=int, default=TEST_MODE, choices=[0, 1, 2, 3],
						help='Team composition mode:'
							 '\n\t0 - Optimal agent controls interaction with an optimal follower '
							 '\n\t1 - Legible agent controls interaction with a legible follower '
							 '\n\t2 - Legible agent controls interaction with an optimal follower'
							 '\n\t3 - Optimal agent controls interaction with a legible follower')
parser.add_argument('--leg-agents', type=int, default=N_LEG_AGENTS, help='Number of legible agents')
parser.add_argument('--steps', type=int, default=STEPS_EPISODE, help='Maximum number of steps per episode')
parser.add_argument('--render', action='store_true', help='Flag that denotes the usage of a render')
parser.add_argument('--paralell', action='store_true', help='Flag that denotes the usage of a render')
parser.add_argument('--start-run', dest='start_run', type=int, default=0, help='Starting test run number')
parser.add_argument('--obs-layout', dest='obs_layout', type=str, default='legacy', choices=['legacy', 'fixed'],
                    help='Observation layout the models were trained with (fixed reads the "_fixed-obs" model directories)')
parser.add_argument('--food-layout', dest='food_layout', type=str, default='default',
                    help='Food layout the models were trained with (food_layouts.yaml), --max-foods must be its number of locations')
parser.add_argument('--version', dest='version', type=str, default=VERSION, choices=['v2', 'v3'],
                    help='Models to evaluate: v2 one model per food location, v3 the location-agnostic all_foods models')
parser.add_argument('--jax', dest='use_jax', action='store_true', help='Evaluate the JAX-trained models (models/lb_coop_*_dqn_jax/)')
parser.add_argument('--oracle', dest='oracle', action='store_true',
                    help='Oracle follower (upper bound): told the leader\'s true target instead of inferring it, results with an "_oracle" suffix')

parser.add_argument('--follower-model', dest='follower_model', type=str, default=FOLLOWER_MODEL,
                    help='Follower models: best, or a training seed for cross-play, results with a "_F<seed>" suffix')

input_args = parser.parse_args()
field_len = input_args.field_len
n_tests = input_args.tests
max_foods = input_args.max_foods
max_spawn_foods = input_args.spawn_foods
data_dir = input_args.data_dir
models_dir = input_args.models_dir
logs_dir = input_args.logs_dir
mode = input_args.mode
n_leg_agents = input_args.leg_agents
steps = input_args.steps
render = input_args.render or USE_RENDER
paralell = input_args.paralell or RUN_PARALELL
start_run = input_args.start_run

args = (' --mode %d --runs %d --n-agents %d --player-level %d --field-size %d --start-run %d'
        ' --n-food %d --food-level %d --steps-episode %d --n-foods-spawn %d --n-leg-agents %d --architecture %s --gamma %f'
        % (mode, n_tests, N_AGENTS, PLAYER_LVL, field_len, start_run, max_foods, FOOD_LEVEL, steps, max_spawn_foods, n_leg_agents, ARCHITECTURE, GAMMA))
args += ((' --render' if render else '') + (' --paralell' if paralell else '') + (' --use_gpu' if USE_GPU else '') + (" --fraction %f" % PRECOMP_FRAC) +
         (' --cnn' if USE_CNN else '') + (' --dueling' if USE_DUELING else '') + (' --ddqn' if USE_DDQN else '') + (' --vdn' if USE_VDN else '') +
         (' --models-dir %s' % models_dir if models_dir != '' else '') + (' --data-dir %s' % data_dir if data_dir != '' else '') +
         (' --logs-dir %s' % logs_dir if logs_dir != '' else '') +
         (' --obs-layout %s' % input_args.obs_layout if input_args.obs_layout != 'legacy' else '') +
         (' --food-layout %s' % shlex.quote(input_args.food_layout) if input_args.food_layout != 'default' else '') +
         (' --version %s' % input_args.version if input_args.version != 'v2' else '') + (' --jax' if input_args.use_jax or USE_JAX else '') +
         (' --oracle' if input_args.oracle or ORACLE else '') +
         (' --follower-model %s' % input_args.follower_model if input_args.follower_model != 'best' else ''))

command = shlex.quote(sys.executable) + " " + shlex.quote(str(tests_dir / 'test_lb_legible_collaboration.py')) + args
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

except Exception as e:
	print('Caught general exception: %s' % e)

wall_time = time.time() - start_time
print('Finished training, took %.3f seconds' % wall_time)
