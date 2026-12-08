#! /usr/bin/env python
import subprocess
import sys
import time
import argparse

from pathlib import Path


src_dir = Path(__file__).parent.absolute().parent.absolute() / 'src' / 'trainers'
log_dir = Path(__file__).parent.absolute().parent.absolute() / 'logs' / 'pursuit'

# PPO params
N_AGENTS = 2
N_LEG_AGENTS = 1
ARQUITECTURE = "v3"
GAMMA = 0.9
BETA = 0.9
TEMP = 0.1
USE_CNN = True			# required when using optimal DQN models
USE_TRACKER = True
LEG_REWARD = 'reward'
OPTIMAL_TYPE = 'dqn'	# 'dqn' (train_pursuit_single_dqn.py models) or 'ppo' (train_pursuit_single_ppo.py models)
OPT_VDN = True			# only used with optimal DQN models
OPT_DUELING = True		# only used with optimal DQN models

# Train params
N_ITERATIONS = 1000
BATCH_SIZE = 64
ONLINE_LR = 2.5e-4
ROLLOUT_LENGTH = 512
N_EPOCHS = 4
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2
VF_COEF = 0.5
ENT_COEF = 0.01
MAX_GRAD_NORM = 0.5
USE_GPU = True
RESTART = False
DEBUG = False
RESTART_INFO = ["20230724-171745", "2-preys"]
PRECOMP_FRAC = 0.3

# Environment params
MAX_PREYS = 4
HUNTER_CLASSES = 1
FIELD_LENGTH = 10
STEPS_EPISODE = 400
USE_RENDER = False
PREY_TYPE = 'idle'

parser = argparse.ArgumentParser(description='Launch train_pursuit_legible_ppo.py for each number of preys')
parser.add_argument('--batch-size', dest='batch_size', type=int, required=False, default=BATCH_SIZE)
parser.add_argument('--beta', dest='beta', type=float, required=False, default=BETA, help='Value for adherence to the optimal policy. Default: 0.9')
parser.add_argument('--catch-reward', dest='catch_reward', type=float, required=False, default=5.0, help='Reward for catching a prey')
parser.add_argument('--data-dir', dest='data_dir', type=str, default='',
					help='Directory to retrieve data regarding configs and model performances, if left blank using default location')
parser.add_argument('--dry-run', dest='dry_run', action='store_true', help='Only print the commands that would be launched')
parser.add_argument('--ent-coef', dest='ent_coef', type=float, required=False, default=ENT_COEF, help='Entropy bonus weight.')
parser.add_argument('--episode-steps', dest='max_steps', type=int, required=False, default=STEPS_EPISODE, help='Maximum number of steps per episode.')
parser.add_argument('--field-len', dest='field_len', type=int, required=False, default=FIELD_LENGTH, help='Length of the field.')
parser.add_argument('--hunters', dest='n_hunters', type=int, required=False, default=N_AGENTS, help='Number of hunters to spawn')
parser.add_argument('--iterations', dest='max_iterations', type=int, required=False, default=N_ITERATIONS, help='Number of iterations to train.')
parser.add_argument('--legible-reward', dest='legible_reward', type=str, choices=['simple', 'q_vals', 'info', 'reward'], required=False, default=LEG_REWARD,
					help='Type of legible reward. Types: simple, q_vals, info, reward')
parser.add_argument('--limits', dest='limits', nargs=2, type=int, required=False, default=[1, MAX_PREYS], help='Minimum and maximum number of preys')
parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Directory to store logs, if left blank stored in default location')
parser.add_argument('--models-dir', dest='models_dir', type=str, default='',
					help='Directory to store trained models and load optimal models, if left blank stored in default location')
parser.add_argument('--n-epochs', dest='n_epochs', type=int, required=False, default=N_EPOCHS, help='Number of passes over each rollout.')
parser.add_argument('--online-lr', dest='online_lr', type=float, default=ONLINE_LR, help='Learning rate for the actor-critic.')
parser.add_argument('--optimal-type', dest='optimal_type', type=str, choices=['dqn', 'ppo'], default=OPTIMAL_TYPE, help='Algorithm of the optimal model.')
parser.add_argument('--prey-type', dest='prey_type', type=str, required=False, choices=['idle', 'random', 'greedy'], default=PREY_TYPE,
					help='Type of prey to be caught')
parser.add_argument('--rollout-length', dest='rollout_length', type=int, required=False, default=ROLLOUT_LENGTH, help='Environment steps between updates.')
parser.add_argument('--temp', dest='temp', type=float, required=False, default=TEMP, help='Temperature parameter for the legibility softmax.')
parser.add_argument('--tracker-dir', dest='logs', type=str, required=False, default='', help='Directory to store the performance logs.')
parser.add_argument('--train-thresh', dest='train_thresh', type=float, required=False, default=None, help='Minimum performance threshold to skip model training.')
parser.add_argument('--use-lower-curriculum', dest='use_lower_model', action='store_true',
					help='Flag that signals the use of curriculum learning with a model with one less prey spawned.')
parser.add_argument('--use-higher-curriculum', dest='use_higher_model', action='store_true',
					help='Flag that signals the use of curriculum learning with a model with one more prey spawned.')
parser.add_argument('--improve-trained-model', dest='improve_trained_model', action='store_true',
					help='FLag that signals curriculum learning to continue improving previous trained model for the number of hunters and preys spawned.')
parser.add_argument('--use-general-model', dest='use_general_model', action='store_true',
					help='Flag that signals using curriculum learning using a model as initial weights.')
parser.add_argument('--curriculum-path', dest='curriculum_path', type=str, default='', help='Path to the curriculum model to use.')

input_args = parser.parse_args()
batch_size = input_args.batch_size
beta = input_args.beta
catch_reward = input_args.catch_reward
data_dir = input_args.data_dir
dry_run = input_args.dry_run
ent_coef = input_args.ent_coef
field_len = input_args.field_len
n_iterations = input_args.max_iterations
leg_reward = input_args.legible_reward
limits = input_args.limits
logs_dir = input_args.logs_dir
models_dir = input_args.models_dir
max_steps = input_args.max_steps
n_epochs = input_args.n_epochs
n_hunters = input_args.n_hunters
n_required_hunters = n_hunters
online_lr = input_args.online_lr
optimal_type = input_args.optimal_type
prey_type = input_args.prey_type
rollout_length = input_args.rollout_length
temp = input_args.temp
train_thresh = input_args.train_thresh
tracker_logs = input_args.logs
use_lower_model = input_args.use_lower_model
use_higher_model = input_args.use_higher_model
use_general_model = input_args.use_general_model
improve_trained_model = input_args.improve_trained_model
curriculum_path = input_args.curriculum_path

if optimal_type == 'ppo' and leg_reward == 'q_vals':
	print('The q_vals legible reward requires an optimal DQN model, use --optimal-type dqn or another --legible-reward')
	sys.exit(1)
if optimal_type == 'dqn' and not USE_CNN:
	print('Optimal Pursuit DQN models read grid observations, set USE_CNN = True or use --optimal-type ppo')
	sys.exit(1)

for i in (reversed(range(limits[0], limits[1] + 1)) if use_higher_model else range(limits[0], limits[1] + 1)):
	print('Launching training script for %d preys' % i)
	n_spawn_preys = i
	HUNTER_IDS = [('h%d' % (idx + 1)) for idx in range(n_hunters)]
	PREY_IDS = [('p%d' % (idx + 1)) for idx in range(n_spawn_preys)]
	args = (" --n-agents %d --n-leg-agents %d --architecture %s --gamma %f --beta %f --reward %s --legibility-temp %f --optimal-type %s "
			"--iterations %d --batch %d --alpha %f --rollout-length %d --n-epochs %d --gae-lambda %f --clip-eps %f --vf-coef %f --ent-coef %f --max-grad-norm %f "
			"--hunter-ids %s --prey-ids %s --hunter-classes %d --prey-type %s --field-size %d --n-hunters-catch %d --steps-episode %d --catch-reward %f"
			% (n_hunters, N_LEG_AGENTS, ARQUITECTURE, GAMMA, beta, leg_reward, temp, optimal_type,                                                # PPO parameters
			   n_iterations, batch_size, online_lr, rollout_length, n_epochs, GAE_LAMBDA, CLIP_EPS, VF_COEF, ent_coef, MAX_GRAD_NORM,             # Train parameters
			   ' '.join(HUNTER_IDS), ' '.join(PREY_IDS), HUNTER_CLASSES, prey_type, field_len, n_required_hunters, max_steps, catch_reward))     # Environment parameters
	args += ((" --render" if USE_RENDER else "") + (" --gpu" if USE_GPU else "") + (" --cnn" if USE_CNN else "") + (" --tracker" if USE_TRACKER else "") +
			 (" --use-opt-vdn" if OPT_VDN and optimal_type == 'dqn' else "") + (" --no-opt-dueling" if not OPT_DUELING and optimal_type == 'dqn' else "") +
			 (" --restart --restart-info %s %s" % (RESTART_INFO[0], RESTART_INFO[1]) if RESTART else "") +
			 (" --debug" if DEBUG else "") + (" --fraction %f" % PRECOMP_FRAC) + (" --use-lower-model" if use_lower_model else "") +
			 (" --use-higher-model" if use_higher_model else "") + (" --improve-trained-model" if improve_trained_model else "") +
			 (" --train-performance %f" % train_thresh if train_thresh is not None else ""))
	command = [sys.executable, str(src_dir / 'train_pursuit_legible_ppo.py')] + args.split()
	command += (["--use-general-model", "--curriculum-path", curriculum_path] if use_general_model else []) + \
			   (["--models-dir", models_dir] if models_dir != '' else []) + (["--data-dir", data_dir] if data_dir != '' else []) + \
			   (["--logs-dir", logs_dir] if logs_dir != '' else []) + (["--tracker-dir", tracker_logs] if tracker_logs != '' else [])

	print(command)
	if dry_run:
		continue
	start_time = time.time()
	try:
		subprocess.run(command, check=True)

	except subprocess.CalledProcessError as e:
		print(e.output)

	except KeyboardInterrupt as ki:
		print('Caught keyboard interrupt by user: %s Exiting....' % ki)
		break

	except Exception as e:
		print('Caught general exception: %s' % e)

	wall_time = time.time() - start_time
	print('Finished training, took %.3f seconds' % wall_time)
