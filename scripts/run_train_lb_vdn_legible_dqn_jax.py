#! /usr/bin/env python
"""
Launch the vectorised pure-JAX LB-Foraging legible DQN trainers from a TOML configuration, once per number of foods spawned in
ENV.LIMITS. TRAIN.VERSION selects the trainer: "v2" -> src/trainers/train_lb_legible_dqn_jax.py (one model per food location, needs
the v2/jax optimal models), "v3" -> src/trainers/train_lb_legible_dqn_v3_jax.py (one location-agnostic model, needs the v3 optimal
model). Example: scripts/env_configs/lb_vdn_legible_dqn_jax_local.toml.
"""
import argparse
import shlex
import subprocess
import time
from pathlib import Path

if __package__:
	from .lb_dqn_config import load_config as load_toml_config
else:
	from lb_dqn_config import load_config as load_toml_config


SCRIPT_DIR = Path(__file__).resolve().parent
TRAINERS_DIR = SCRIPT_DIR.parent / 'src' / 'trainers'
TRAINERS = {'v2': 'train_lb_legible_dqn_jax.py', 'v3': 'train_lb_legible_dqn_v3_jax.py'}
CONFIG_SCHEMA = {
	'DQN': {
		'N_AGENTS': int, 'N_LEG_AGENTS': int, 'ARCHITECTURE': str, 'BUFFER_SIZE': int,
		'GAMMA': float, 'BETA': float, 'TEMP': float, 'LEG_REWARD': str,
		'USE_DUELING': bool, 'USE_DDQN': bool, 'USE_CNN': bool, 'USE_VDN': bool,
		'OPT_VDN': bool, 'BUFFER_METHOD': str, 'BUFFER_SMART_ADD': bool,
	},
	'TRAIN': {
		'ITERATIONS': int, 'BATCH_SIZE': int, 'TRAIN_FREQ': int, 'TARGET_FREQ': int,
		'ONLINE_LR': float, 'TARGET_LR': float, 'START_EPS': float, 'FINAL_EPS': float,
		'EPS_DECAY': float, 'EPS_TYPE': str, 'USE_GPU': bool, 'USE_TRACKER': bool,
		'RESTART': bool, 'DEBUG': bool, 'RESTART_INFO': list, 'PRECOMP_FRAC': float,
		'VERSION': str, 'SEEDS': list, 'WARMUP': int, 'USE_SHELL': bool, 'DATA_DIR': str,
		'TRACKER_DIR': str, 'LOGS_DIR': str, 'MODELS_DIR': str, 'TRAIN_THRESH': float,
		'USE_LOWER_CURRICULUM': bool, 'USE_HIGHER_CURRICULUM': bool,
		'IMPROVE_TRAINED_MODEL': bool,
	},
	'JAX': {
		'N_ENVS': int, 'CHUNK_STEPS': int, 'GRAD_STEPS': int, 'EPS_STEPS': int,
	},
	'ENV': {
		'N_PLAYERS': int, 'N_FOODS': int, 'FIELD_LEN': int, 'EPISODE_STEPS': int,
		'PLAYER_LEVEL': int, 'FOOD_LVL': int, 'LIMITS': list, 'NO_FORCE_COOP': bool,
		'OBS_LAYOUT': str,
	},
}


def load_config(path):
	config = load_toml_config(path, CONFIG_SCHEMA, {
		'EPS_TYPE': ('linear', 'log', 'exp', 'epoch'),
		'BUFFER_METHOD': ('uniform', 'weighted'),
		'LEG_REWARD': ('simple', 'q_vals', 'info', 'reward'),
		'VERSION': tuple(TRAINERS),
		'OBS_LAYOUT': ('legacy', 'fixed'),
	}, allow_empty_seeds=True)
	if min(config.N_ENVS, config.CHUNK_STEPS, config.GRAD_STEPS, config.EPS_STEPS) < 1:
		raise ValueError('JAX.N_ENVS, JAX.CHUNK_STEPS, JAX.GRAD_STEPS and JAX.EPS_STEPS must be positive')
	if config.EPS_DECAY <= 0:
		raise ValueError('TRAIN.EPS_DECAY must be positive')
	if config.N_PLAYERS != config.N_AGENTS:
		raise ValueError('ENV.N_PLAYERS must be equal to DQN.N_AGENTS')
	return config


def build_command(config, n_foods_spawn):
	# Same exploration override for one food spawned as run_train_lb_vdn_legible_dqn.py
	eps = 'log' if n_foods_spawn == 1 else config.EPS_TYPE
	decay = 0.175 if n_foods_spawn == 1 else config.EPS_DECAY
	args = (" --n-agents %d --architecture %s --buffer %d --gamma %f --beta %f --reward %s --iterations %d --batch %d --train-freq %d "
			"--target-freq %d --alpha %f --tau %f --init-eps %f --final-eps %f --eps-decay %f --eps-type %s --warmup-steps %d --legibility-temp %f "
			"--n-players %d --player-level %d --field-size %d --n-food %d --food-level %d --steps-episode %d --n-foods-spawn %d "
			"--n-envs %d --chunk-steps %d --grad-steps %d --eps-steps %d --obs-layout %s --n-leg-agents %d"
			% (config.N_AGENTS, shlex.quote(config.ARCHITECTURE), config.BUFFER_SIZE, config.GAMMA,
			   config.BETA, config.LEG_REWARD, config.ITERATIONS, config.BATCH_SIZE, config.TRAIN_FREQ,
			   config.TARGET_FREQ, config.ONLINE_LR, config.TARGET_LR, config.START_EPS, config.FINAL_EPS,
			   decay, eps, config.WARMUP, config.TEMP, config.N_PLAYERS, config.PLAYER_LEVEL,
			   config.FIELD_LEN, config.N_FOODS, config.FOOD_LVL, config.EPISODE_STEPS, n_foods_spawn,
			   config.N_ENVS, config.CHUNK_STEPS, config.GRAD_STEPS, config.EPS_STEPS, config.OBS_LAYOUT, config.N_LEG_AGENTS))
	args += ((" --dueling" if config.USE_DUELING else "") + (" --ddqn" if config.USE_DDQN else "") +
			 (" --gpu" if config.USE_GPU else "") + (" --cnn" if config.USE_CNN else "") +
			 (" --tracker" if config.USE_TRACKER else "") + (" --vdn" if config.USE_VDN else "") +
			 (" --restart --restart-info %s" % ' '.join(shlex.quote(value) for value in config.RESTART_INFO) if config.RESTART else "") +
			 (" --debug" if config.DEBUG else "") + (" --use-opt-vdn" if config.OPT_VDN else "") +
			 (" --fraction %f" % config.PRECOMP_FRAC) +
			 (" --models-dir %s" % shlex.quote(config.MODELS_DIR) if config.MODELS_DIR else "") +
			 (" --data-dir %s" % shlex.quote(config.DATA_DIR) if config.DATA_DIR else "") +
			 (" --logs-dir %s" % shlex.quote(config.LOGS_DIR) if config.LOGS_DIR else "") +
			 (" --use-lower-model" if config.USE_LOWER_CURRICULUM else "") +
			 (" --use-higher-model" if config.USE_HIGHER_CURRICULUM else "") +
			 (" --buffer-smart-add --buffer-method %s" % config.BUFFER_METHOD if config.BUFFER_SMART_ADD else "") +
			 (" --tracker-dir %s" % shlex.quote(config.TRACKER_DIR) if config.TRACKER_DIR else "") +
			 (" --train-performance %f" % config.TRAIN_THRESH if config.TRAIN_THRESH is not None else "") +
			 (" --no-force-coop" if config.NO_FORCE_COOP else "") +
			 (" --improve-trained-model" if config.IMPROVE_TRAINED_MODEL else "") +
			 (" --seeds %s" % ' '.join(str(seed) for seed in config.SEEDS) if config.SEEDS else ""))
	return "python " + shlex.quote(str(TRAINERS_DIR / TRAINERS[config.VERSION])) + args


def main():
	parser = argparse.ArgumentParser(description='Launch legible LB-Foraging DQN training with the vectorised JAX trainers from a TOML configuration.')
	parser.add_argument('--config', type=Path, required=True, help='Path to a .toml configuration file')
	cli = parser.parse_args()
	try:
		config = load_config(cli.config)
	except ValueError as exc:
		parser.error(str(exc))

	for i in (reversed(range(config.LIMITS[0], config.LIMITS[1] + 1)) if config.USE_HIGHER_CURRICULUM
			  else range(config.LIMITS[0], config.LIMITS[1] + 1)):
		print('Launching training script for %d foods spawned' % i)
		command = build_command(config, i)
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


if __name__ == '__main__':
	main()
