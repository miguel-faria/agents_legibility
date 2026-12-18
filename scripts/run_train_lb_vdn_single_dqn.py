#! /usr/bin/env python
"""
Launch the LB-Foraging optimal DQN trainers from a TOML configuration, once per number of foods spawned in ENV.LIMITS. TRAIN.VERSION
selects the trainer: "v1" -> src/trainers/train_lb_single_dqn.py, "v2"/"v3"/"jax" -> src/trainers/train_lb_single_dqn_<VERSION>.py.
Examples: scripts/env_configs/lb_vdn_single_dqn.toml and scripts/env_configs/lb_vdn_single_dqn_slurm_s{8,10,15,20}.toml.
The flag builders and run loop below are shared with the legible and JAX LB launchers.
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
OBS_LAYOUTS = ('legacy', 'fixed')
CONFIG_SCHEMA = {
	'DQN': {
		'N_AGENTS': int, 'ARCHITECTURE': str, 'BUFFER_SIZE': int, 'GAMMA': float,
		'USE_DUELING': bool, 'USE_DDQN': bool, 'USE_CNN': bool, 'USE_VDN': bool,
		'BUFFER_METHOD': str, 'BUFFER_SMART_ADD': bool,
	},
	'TRAIN': {
		'MAX_CYCLES': int, 'ITERATIONS': int, 'BATCH_SIZE': int, 'TRAIN_FREQ': int,
		'TARGET_FREQ': int, 'ONLINE_LR': float, 'TARGET_LR': float, 'START_EPS': float,
		'FINAL_EPS': float, 'EPS_DECAY': float, 'CYCLE_EPS': float, 'EPS_TYPE': str,
		'CYCLE_TYPE': str, 'USE_GPU': bool, 'USE_TENSORBOARD': bool, 'RESTART': bool,
		'DEBUG': bool, 'RESTART_INFO': list, 'PRECOMP_FRAC': float, 'VERSION': str,
		'SEEDS': list, 'WARMUP': int, 'USE_SHELL': bool, 'DATA_DIR': str,
		'TRACKER_DIR': str, 'LOGS_DIR': str, 'MODELS_DIR': str, 'TRAIN_THRESH': float,
		'USE_LOWER_CURRICULUM': bool, 'USE_HIGHER_CURRICULUM': bool,
		'IMPROVE_TRAINED_MODEL': bool,
	},
	'ENV': {
		'N_FOODS': int, 'FIELD_LEN': int, 'EPISODE_STEPS': int, 'PLAYER_LEVEL': int,
		'FOOD_LVL': int, 'USE_RENDER': bool, 'LIMITS': list, 'NO_FORCE_COOP': bool,
	},
}
# Settings of the NumPy-trainer DQN cycles only, absent from the legible and JAX configurations
CYCLE_KEYS = ('MAX_CYCLES', 'CYCLE_EPS', 'CYCLE_TYPE')
CHOICES = {
	'EPS_TYPE': ('linear', 'log', 'exp', 'epoch'),
	'BUFFER_METHOD': ('uniform', 'weighted'),
}
OPTIONAL = {'ENV': {'OBS_LAYOUT': (str, 'legacy')}}
VERSIONS = ('v1', 'v2', 'v3', 'jax')


def check_obs_layout(config, versions):
	"""OBS_LAYOUT = "fixed" is only implemented by the trainers of the given versions."""
	if config.OBS_LAYOUT not in OBS_LAYOUTS:
		raise ValueError('OBS_LAYOUT must be one of %s' % ', '.join(OBS_LAYOUTS))
	if config.OBS_LAYOUT != 'legacy' and config.VERSION not in versions:
		raise ValueError('OBS_LAYOUT = "%s" requires VERSION = %s' % (config.OBS_LAYOUT, ' or '.join('"%s"' % v for v in versions)))
	return config


def load_config(path):
	return check_obs_layout(load_toml_config(path, CONFIG_SCHEMA, dict(CHOICES, VERSION=VERSIONS), optional=OPTIONAL), ('v2', 'jax'))


def common_args(config, n_foods_spawn, eps_type=None, eps_decay=None):
	"""Trainer flags shared by the LB optimal and legible trainers (NumPy and JAX), for n_foods_spawn foods spawned."""
	args = (" --architecture %s --buffer %d --gamma %f --iterations %d --batch %d --train-freq %d --target-freq %d "
			"--alpha %f --tau %f --init-eps %f --final-eps %f --eps-decay %f --eps-type %s --warmup-steps %d "
			"--player-level %d --field-size %d --n-food %d --food-level %d --steps-episode %d --n-foods-spawn %d --fraction %f"
			% (shlex.quote(config.ARCHITECTURE), config.BUFFER_SIZE, config.GAMMA, config.ITERATIONS, config.BATCH_SIZE,
			   config.TRAIN_FREQ, config.TARGET_FREQ, config.ONLINE_LR, config.TARGET_LR, config.START_EPS, config.FINAL_EPS,
			   config.EPS_DECAY if eps_decay is None else eps_decay, config.EPS_TYPE if eps_type is None else eps_type,
			   config.WARMUP, config.PLAYER_LEVEL, config.FIELD_LEN, config.N_FOODS, config.FOOD_LVL, config.EPISODE_STEPS,
			   n_foods_spawn, config.PRECOMP_FRAC))
	args += ((" --dueling" if config.USE_DUELING else "") + (" --ddqn" if config.USE_DDQN else "") +
			 (" --gpu" if config.USE_GPU else "") + (" --cnn" if config.USE_CNN else "") + (" --vdn" if config.USE_VDN else "") +
			 (" --restart --restart-info %s" % ' '.join(shlex.quote(value) for value in config.RESTART_INFO) if config.RESTART else "") +
			 (" --debug" if config.DEBUG else "") +
			 (" --models-dir %s" % shlex.quote(config.MODELS_DIR) if config.MODELS_DIR else "") +
			 (" --data-dir %s" % shlex.quote(config.DATA_DIR) if config.DATA_DIR else "") +
			 (" --logs-dir %s" % shlex.quote(config.LOGS_DIR) if config.LOGS_DIR else "") +
			 (" --use-lower-model" if config.USE_LOWER_CURRICULUM else "") +
			 (" --use-higher-model" if config.USE_HIGHER_CURRICULUM else "") +
			 (" --buffer-smart-add --buffer-method %s" % config.BUFFER_METHOD if config.BUFFER_SMART_ADD else "") +
			 (" --tracker-dir %s" % shlex.quote(config.TRACKER_DIR) if config.TRACKER_DIR else "") +
			 (" --train-performance %f" % config.TRAIN_THRESH if config.TRAIN_THRESH is not None else "") +
			 (" --no-force-coop" if config.NO_FORCE_COOP else "") +
			 (" --improve-trained-model" if config.IMPROVE_TRAINED_MODEL else ""))
	return args


def numpy_args(config):
	"""Flags of the NumPy-env trainers only (optimal and legible)."""
	return (" --render" if config.USE_RENDER else "") + (" --obs-layout %s" % config.OBS_LAYOUT if config.OBS_LAYOUT != 'legacy' else "")


def trainer_command(trainer, args, config):
	"""The trainer's command line; --seeds takes any number of values, so it goes last."""
	return "python " + shlex.quote(str(trainer)) + args + (" --seeds %s" % ' '.join(str(seed) for seed in config.SEEDS) if config.SEEDS else "")


def build_command(config, n_foods_spawn):
	args = (" --nagents %d" % config.N_AGENTS + common_args(config, n_foods_spawn) + numpy_args(config) +
			" --max-cycles %d --cycle-eps-decay %f --cycle-type %s" % (config.MAX_CYCLES, config.CYCLE_EPS, shlex.quote(config.CYCLE_TYPE)) +
			(" --tensorboard" if config.USE_TENSORBOARD else ""))
	return trainer_command(TRAINERS_DIR / ('train_lb_single_dqn%s.py' % ('_' + config.VERSION if config.VERSION != 'v1' else '')), args, config)


def foods_order(config):
	"""Numbers of foods to train, from the largest when the curriculum starts from the model with one more food."""
	foods = range(config.LIMITS[0], config.LIMITS[1] + 1)
	return reversed(foods) if getattr(config, 'USE_HIGHER_CURRICULUM', False) else foods


def run(config, build, items=foods_order, label='%s foods spawned'):
	"""Run build(config, item) for every item of items(config): the numbers of foods spawned by default."""
	for item in items(config):
		print('Launching training script for ' + label % item)
		command = build(config, item)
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


def main(description='Launch LB-Foraging VDN DQN training from a TOML configuration.', load=load_config, build=build_command,
         items=foods_order, label='%s foods spawned'):
	parser = argparse.ArgumentParser(description=description)
	parser.add_argument('--config', type=Path, required=True, help='Path to a .toml configuration file')
	cli = parser.parse_args()
	try:
		config = load(cli.config)
	except ValueError as exc:
		parser.error(str(exc))
	run(config, build, items, label)


if __name__ == '__main__':
	main()
