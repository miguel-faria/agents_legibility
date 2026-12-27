#! /usr/bin/env python
"""
Launch the vectorised pure-JAX LB-Foraging optimal DQN trainers from a TOML configuration, once per number of foods spawned in
ENV.LIMITS. TRAIN.VERSION selects the trainer: "v2" -> src/trainers/train_lb_single_dqn_v2_jax.py (one model per food location),
"v3" -> src/trainers/train_lb_single_dqn_v3_jax.py (one location-agnostic model). Example: scripts/env_configs/lb_vdn_single_dqn_jax.toml.
Schema, flags and run loop extend those of run_train_lb_vdn_single_dqn.py; the JAX checks and flags are shared with the legible JAX launcher.
"""
import shlex

if __package__:
	from .lb_dqn_config import load_config as load_toml_config
	from .run_train_lb_vdn_single_dqn import (CONFIG_SCHEMA as NUMPY_SCHEMA, CHOICES as NUMPY_CHOICES, CYCLE_KEYS, OBS_LAYOUTS, TRAINERS_DIR,
	                                          common_args, trainer_command, main as launch)
else:
	from lb_dqn_config import load_config as load_toml_config
	from run_train_lb_vdn_single_dqn import (CONFIG_SCHEMA as NUMPY_SCHEMA, CHOICES as NUMPY_CHOICES, CYCLE_KEYS, OBS_LAYOUTS, TRAINERS_DIR,
	                                         common_args, trainer_command, main as launch)


TRAINERS = {'v2': 'train_lb_single_dqn_v2_jax.py', 'v3': 'train_lb_single_dqn_v3_jax.py'}
JAX_SCHEMA = {
	'N_ENVS': int, 'CHUNK_STEPS': int, 'GRAD_STEPS': int, 'EPS_STEPS': int,
}


def jax_env_schema(env_schema):
	"""ENV section of a JAX configuration: no render, required OBS_LAYOUT."""
	return {key: value for key, value in env_schema.items() if key != 'USE_RENDER'} | {'OBS_LAYOUT': str}


CONFIG_SCHEMA = {
	'DQN': NUMPY_SCHEMA['DQN'],
	'TRAIN': {key: value for key, value in NUMPY_SCHEMA['TRAIN'].items() if key not in CYCLE_KEYS},
	'JAX': JAX_SCHEMA,
	'ENV': jax_env_schema(NUMPY_SCHEMA['ENV']),
}
CHOICES = dict(NUMPY_CHOICES, OBS_LAYOUT=OBS_LAYOUTS)
# FOOD_LAYOUT: a layout of data/configs/layouts/lb_foraging/food_layouts.yaml, shared by every LB JAX launcher (DQN and MAPPO)
OPTIONAL = {'ENV': {'FOOD_LAYOUT': (str, 'default')}}


def check_config(config):
	"""Checks shared by the optimal and legible LB JAX launchers."""
	if min(config.N_ENVS, config.CHUNK_STEPS, config.GRAD_STEPS) < 1:
		raise ValueError('JAX.N_ENVS, JAX.CHUNK_STEPS and JAX.GRAD_STEPS must be positive')
	if config.EPS_STEPS < 0:
		raise ValueError('JAX.EPS_STEPS must be positive, or 0 for epsilon to follow the completed episodes')
	if config.EPS_STEPS == 0 and config.EPS_TYPE != 'linear':
		# per episode, EPS_DECAY is a rate for log and exp, which would end exploration after a few episodes
		raise ValueError('JAX.EPS_STEPS = 0 (epsilon follows the completed episodes) needs TRAIN.EPS_TYPE = "linear"')
	if config.EPS_DECAY <= 0:
		raise ValueError('TRAIN.EPS_DECAY must be positive')
	return config


def load_config(path):
	return check_config(load_toml_config(path, CONFIG_SCHEMA, dict(CHOICES, VERSION=tuple(TRAINERS)), optional=OPTIONAL))


def food_layout_args(config):
	return " --food-layout %s" % shlex.quote(config.FOOD_LAYOUT) if config.FOOD_LAYOUT != 'default' else ""


def jax_args(config):
	"""Flags of the JAX trainers only (optimal and legible)."""
	return (" --n-envs %d --chunk-steps %d --grad-steps %d" % (config.N_ENVS, config.CHUNK_STEPS, config.GRAD_STEPS) +
			(" --eps-steps %d" % config.EPS_STEPS if config.EPS_STEPS else "") +	# without it, epsilon follows the completed episodes
			" --obs-layout %s" % config.OBS_LAYOUT + food_layout_args(config))


def build_command(config, n_foods_spawn):
	args = (" --nagents %d" % config.N_AGENTS + common_args(config, n_foods_spawn) + jax_args(config) +
			(" --tensorboard" if config.USE_TENSORBOARD else ""))
	return trainer_command(TRAINERS_DIR / TRAINERS[config.VERSION], args, config)


def main():
	launch('Launch LB-Foraging optimal DQN training with the vectorised JAX trainers from a TOML configuration.', load_config, build_command)


if __name__ == '__main__':
	main()
