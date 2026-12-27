#! /usr/bin/env python
"""
Launch the vectorised pure-JAX LB-Foraging legible DQN trainers from a TOML configuration, once per number of foods spawned in
ENV.LIMITS. TRAIN.VERSION selects the trainer: "v2" -> src/trainers/train_lb_legible_dqn_jax.py (one model per food location, needs
the v2/jax optimal models), "v3" -> src/trainers/train_lb_legible_dqn_v3_jax.py (one location-agnostic model, needs the v3 optimal
model). Example: scripts/env_configs/lb_vdn_legible_dqn_jax_local.toml. Schema and flags combine those of
run_train_lb_vdn_legible_dqn.py (legibility) and run_train_lb_vdn_single_dqn_jax.py (JAX).
"""
if __package__:
	from .lb_dqn_config import load_config as load_toml_config
	from .run_train_lb_vdn_legible_dqn import (CONFIG_SCHEMA as NUMPY_SCHEMA, CHOICES as NUMPY_CHOICES, legible_args,
	                                           legible_exploration)
	from .run_train_lb_vdn_single_dqn import OBS_LAYOUTS, TRAINERS_DIR, common_args, trainer_command, main as launch
	from .run_train_lb_vdn_single_dqn_jax import JAX_SCHEMA, OPTIONAL, check_config, jax_args, jax_env_schema
else:
	from lb_dqn_config import load_config as load_toml_config
	from run_train_lb_vdn_legible_dqn import CONFIG_SCHEMA as NUMPY_SCHEMA, CHOICES as NUMPY_CHOICES, legible_args, legible_exploration
	from run_train_lb_vdn_single_dqn import OBS_LAYOUTS, TRAINERS_DIR, common_args, trainer_command, main as launch
	from run_train_lb_vdn_single_dqn_jax import JAX_SCHEMA, OPTIONAL, check_config, jax_args, jax_env_schema


TRAINERS = {'v2': 'train_lb_legible_dqn_jax.py', 'v3': 'train_lb_legible_dqn_v3_jax.py'}
CONFIG_SCHEMA = {
	'DQN': NUMPY_SCHEMA['DQN'],
	'TRAIN': NUMPY_SCHEMA['TRAIN'],
	'JAX': JAX_SCHEMA,
	'ENV': jax_env_schema(NUMPY_SCHEMA['ENV']),
}
CHOICES = dict(NUMPY_CHOICES, OBS_LAYOUT=OBS_LAYOUTS)


def load_config(path):
	config = check_config(load_toml_config(path, CONFIG_SCHEMA, dict(CHOICES, VERSION=tuple(TRAINERS)), allow_empty_seeds=True, optional=OPTIONAL))
	if config.N_PLAYERS != config.N_AGENTS:
		raise ValueError('ENV.N_PLAYERS must be equal to DQN.N_AGENTS')
	return config


def jax_legible_exploration(config, n_foods_spawn):
	"""
	Exploration schedule (type, decay) of legible_exploration, but with EPS_STEPS = 0 the configured linear schedule is also used with one
	food spawned: the 0.175 log decay counted in episodes would end exploration after about a hundred of them.
	"""
	return legible_exploration(config, n_foods_spawn) if config.EPS_STEPS else (config.EPS_TYPE, config.EPS_DECAY)


def build_command(config, n_foods_spawn):
	args = legible_args(config) + common_args(config, n_foods_spawn, *jax_legible_exploration(config, n_foods_spawn)) + jax_args(config)
	return trainer_command(TRAINERS_DIR / TRAINERS[config.VERSION], args, config)


def main():
	launch('Launch legible LB-Foraging DQN training with the vectorised JAX trainers from a TOML configuration.', load_config, build_command)


if __name__ == '__main__':
	main()
