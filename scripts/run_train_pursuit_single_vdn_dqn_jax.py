#! /usr/bin/env python
"""
Launch the vectorised pure-JAX Pursuit optimal DQN trainer (src/trainers/train_pursuit_single_dqn_jax.py) from a TOML configuration,
once per number of preys spawned in ENV.LIMITS. Examples: scripts/env_configs/pursuit_vdn_single_dqn_jax_local.toml and
scripts/env_configs/pursuit_vdn_single_dqn_jax_slurm.toml.
"""
import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

if __package__:
	from .lb_dqn_config import load_config as load_toml_config
else:
	from lb_dqn_config import load_config as load_toml_config


SCRIPT_DIR = Path(__file__).resolve().parent
TRAINER = SCRIPT_DIR.parent / 'src' / 'trainers' / 'train_pursuit_single_dqn_jax.py'
CONFIG_SCHEMA = {
	'DQN': {
		'N_AGENTS': int, 'ARCHITECTURE': str, 'BUFFER_SIZE': int, 'GAMMA': float,
		'USE_DUELING': bool, 'USE_DDQN': bool, 'USE_CNN': bool, 'USE_VDN': bool,
		'BUFFER_METHOD': str, 'BUFFER_SMART_ADD': bool,
	},
	'TRAIN': {
		'ITERATIONS': int, 'BATCH_SIZE': int, 'TRAIN_FREQ': int, 'TARGET_FREQ': int,
		'ONLINE_LR': float, 'TARGET_LR': float, 'START_EPS': float, 'FINAL_EPS': float,
		'EPS_DECAY': float, 'EPS_TYPE': str, 'USE_GPU': bool, 'USE_TRACKER': bool,
		'RESTART': bool, 'DEBUG': bool, 'RESTART_INFO': list, 'PRECOMP_FRAC': float,
		'SEEDS': list, 'WARMUP': int, 'USE_SHELL': bool, 'DATA_DIR': str,
		'TRACKER_DIR': str, 'LOGS_DIR': str, 'MODELS_DIR': str, 'TRAIN_THRESH': float,
		'USE_LOWER_CURRICULUM': bool, 'USE_HIGHER_CURRICULUM': bool,
		'IMPROVE_TRAINED_MODEL': bool, 'CURRICULUM_PATH': str,
	},
	'JAX': {
		'N_ENVS': int, 'CHUNK_STEPS': int, 'GRAD_STEPS': int, 'EPS_STEPS': int,
	},
	'ENV': {
		'FIELD_LEN': int, 'EPISODE_STEPS': int, 'N_CATCH': int, 'CATCH_REWARD': float,
		'PREY_TYPE': str, 'LIMITS': list,
	},
}
CHOICES = {
	'EPS_TYPE': ('linear', 'log', 'exp', 'epoch'),
	'BUFFER_METHOD': ('uniform', 'weighted'),
	'PREY_TYPE': ('idle', 'greedy', 'random'),
}


def check_config(config):
	"""Checks shared by the optimal and legible Pursuit JAX launchers."""
	if min(config.N_ENVS, config.CHUNK_STEPS, config.GRAD_STEPS, config.EPS_STEPS) < 1:
		raise ValueError('JAX.N_ENVS, JAX.CHUNK_STEPS, JAX.GRAD_STEPS and JAX.EPS_STEPS must be positive')
	if config.EPS_DECAY <= 0:
		raise ValueError('TRAIN.EPS_DECAY must be positive')
	if not 1 <= config.LIMITS[0] <= config.LIMITS[1]:
		raise ValueError('ENV.LIMITS must be [MIN, MAX] with 1 <= MIN <= MAX')
	if not 1 <= config.N_CATCH <= 4:
		raise ValueError('ENV.N_CATCH must be between 1 and 4')
	if config.USE_LOWER_CURRICULUM and config.USE_HIGHER_CURRICULUM:
		raise ValueError('TRAIN.USE_LOWER_CURRICULUM and TRAIN.USE_HIGHER_CURRICULUM cannot both be true')
	return config


def load_config(path):
	return check_config(load_toml_config(path, CONFIG_SCHEMA, CHOICES))


def common_args(config, n_preys, eps):
	"""Trainer flags shared by the optimal and legible Pursuit JAX trainers, for n_preys preys spawned."""
	hunter_ids = ' '.join('h%d' % (idx + 1) for idx in range(config.N_AGENTS))
	prey_ids = ' '.join('p%d' % (idx + 1) for idx in range(n_preys))
	args = (" --n-agents %d --architecture %s --buffer %d --gamma %f --iterations %d --batch %d --train-freq %d --target-freq %d "
			"--alpha %f --tau %f --init-eps %f --final-eps %f --eps-decay %f --eps-type %s --warmup-steps %d "
			"--hunter-ids %s --prey-ids %s --prey-type %s --field-size %d --n-hunters-catch %d --steps-episode %d --catch-reward %f "
			"--max-preys %d --n-envs %d --chunk-steps %d --grad-steps %d --eps-steps %d --fraction %f"
			% (config.N_AGENTS, shlex.quote(config.ARCHITECTURE), config.BUFFER_SIZE, config.GAMMA, config.ITERATIONS, config.BATCH_SIZE,
			   config.TRAIN_FREQ, config.TARGET_FREQ, config.ONLINE_LR, config.TARGET_LR, eps, config.FINAL_EPS, config.EPS_DECAY,
			   config.EPS_TYPE, config.WARMUP, hunter_ids, prey_ids, config.PREY_TYPE, config.FIELD_LEN, config.N_CATCH, config.EPISODE_STEPS,
			   config.CATCH_REWARD, config.LIMITS[1], config.N_ENVS, config.CHUNK_STEPS, config.GRAD_STEPS, config.EPS_STEPS, config.PRECOMP_FRAC))
	args += ((" --dueling" if config.USE_DUELING else "") + (" --ddqn" if config.USE_DDQN else "") +
			 (" --gpu" if config.USE_GPU else "") + (" --cnn" if config.USE_CNN else "") + (" --vdn" if config.USE_VDN else "") +
			 (" --restart --restart-info %s" % ' '.join(shlex.quote(value) for value in config.RESTART_INFO) if config.RESTART else "") +
			 (" --debug" if config.DEBUG else "") +
			 (" --models-dir %s" % shlex.quote(config.MODELS_DIR) if config.MODELS_DIR else "") +
			 (" --data-dir %s" % shlex.quote(config.DATA_DIR) if config.DATA_DIR else "") +
			 (" --logs-dir %s" % shlex.quote(config.LOGS_DIR) if config.LOGS_DIR else "") +
			 (" --tracker-dir %s" % shlex.quote(config.TRACKER_DIR) if config.TRACKER_DIR else "") +
			 (" --use-lower-model" if config.USE_LOWER_CURRICULUM else "") +
			 (" --use-higher-model" if config.USE_HIGHER_CURRICULUM else "") +
			 (" --improve-trained-model" if config.IMPROVE_TRAINED_MODEL else "") +
			 (" --use-general-model --curriculum-path %s" % shlex.quote(config.CURRICULUM_PATH) if config.CURRICULUM_PATH else "") +
			 (" --buffer-smart-add --buffer-method %s" % config.BUFFER_METHOD if config.BUFFER_SMART_ADD else "") +
			 (" --train-performance %f" % config.TRAIN_THRESH if config.TRAIN_THRESH is not None else "") +
			 (" --seeds %s" % ' '.join(str(seed) for seed in config.SEEDS) if config.SEEDS else ""))
	return args


def build_command(config, n_preys):
	args = common_args(config, n_preys, config.START_EPS) + (" --tensorboard" if config.USE_TRACKER else "")
	return shlex.quote(sys.executable) + " " + shlex.quote(str(TRAINER)) + args


def preys_order(config):
	"""Numbers of preys to train, from the largest when the curriculum starts from the model with one more prey."""
	preys = range(config.LIMITS[0], config.LIMITS[1] + 1)
	return reversed(preys) if config.USE_HIGHER_CURRICULUM else preys


def run(config, build):
	for n_preys in preys_order(config):
		print('Launching training script for %d preys spawned' % n_preys)
		command = build(config, n_preys)
		if not config.USE_SHELL:
			command = shlex.split(command)

		print(command)
		start_time = time.time()
		try:
			subprocess.run(command, shell=config.USE_SHELL, check=True)
		except subprocess.CalledProcessError as exc:
			print(exc.output)
		except KeyboardInterrupt as exc:
			print('Caught keyboard interrupt by user: %s Exiting....' % exc)
			break
		except Exception as exc:
			print('Caught general exception: %s' % exc)

		print('Finished training, took %.3f seconds' % (time.time() - start_time))


def main():
	parser = argparse.ArgumentParser(description='Launch Pursuit optimal DQN training with the vectorised JAX trainer from a TOML configuration.')
	parser.add_argument('--config', type=Path, required=True, help='Path to a .toml configuration file')
	cli = parser.parse_args()
	try:
		config = load_config(cli.config)
	except ValueError as exc:
		parser.error(str(exc))
	run(config, build_command)


if __name__ == '__main__':
	main()
