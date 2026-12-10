#! /usr/bin/env python
"""
Launch the LB-Foraging legible DQN trainers from a TOML configuration, once per number of foods spawned in ENV.LIMITS. TRAIN.VERSION
selects the trainer: "v1" -> src/trainers/train_lb_legible_dqn.py, "v2" -> src/trainers/train_lb_legible_dqn_v2.py. The optimal models
for the same configuration must already be in their best/ directory. Examples: scripts/env_configs/lb_vdn_legible_dqn_local.toml and
scripts/env_configs/lb_vdn_legible_dqn_slurm.toml. Schema, flags and run loop extend those of run_train_lb_vdn_single_dqn.py.
"""
if __package__:
	from .lb_dqn_config import load_config as load_toml_config
	from .run_train_lb_vdn_single_dqn import (CONFIG_SCHEMA as OPTIMAL_SCHEMA, CHOICES as OPTIMAL_CHOICES, CYCLE_KEYS, OPTIONAL, TRAINERS_DIR,
	                                          check_obs_layout, common_args, numpy_args, trainer_command, main as launch)
else:
	from lb_dqn_config import load_config as load_toml_config
	from run_train_lb_vdn_single_dqn import (CONFIG_SCHEMA as OPTIMAL_SCHEMA, CHOICES as OPTIMAL_CHOICES, CYCLE_KEYS, OPTIONAL, TRAINERS_DIR,
	                                         check_obs_layout, common_args, numpy_args, trainer_command, main as launch)


CONFIG_SCHEMA = {
	'DQN': dict(OPTIMAL_SCHEMA['DQN'], N_LEG_AGENTS=int, BETA=float, TEMP=float, LEG_REWARD=str, OPT_VDN=bool),
	'TRAIN': {key: value for key, value in OPTIMAL_SCHEMA['TRAIN'].items() if key not in CYCLE_KEYS + ('USE_TENSORBOARD',)} | {'USE_TRACKER': bool},
	'ENV': dict(OPTIMAL_SCHEMA['ENV'], N_PLAYERS=int),
}
CHOICES = dict(OPTIMAL_CHOICES, LEG_REWARD=('simple', 'q_vals', 'info', 'reward'))
VERSIONS = ('v1', 'v2')


def load_config(path):
	return check_obs_layout(load_toml_config(path, CONFIG_SCHEMA, dict(CHOICES, VERSION=VERSIONS), allow_empty_seeds=True, optional=OPTIONAL),
	                        ('v2',))


def legible_exploration(config, n_foods_spawn):
	"""Exploration schedule (type, decay): one food spawned always uses a log schedule with 0.175 decay."""
	return ('log', 0.175) if n_foods_spawn == 1 else (config.EPS_TYPE, config.EPS_DECAY)


def legible_args(config):
	"""Flags of the legible trainers only, shared by the NumPy and JAX legible launchers."""
	return (" --n-agents %d --n-players %d --n-leg-agents %d --beta %f --reward %s --legibility-temp %f"
			% (config.N_AGENTS, config.N_PLAYERS, config.N_LEG_AGENTS, config.BETA, config.LEG_REWARD, config.TEMP) +
			(" --use-opt-vdn" if config.OPT_VDN else "") + (" --tracker" if config.USE_TRACKER else ""))


def build_command(config, n_foods_spawn):
	args = legible_args(config) + common_args(config, n_foods_spawn, *legible_exploration(config, n_foods_spawn)) + numpy_args(config)
	return trainer_command(TRAINERS_DIR / ('train_lb_legible_dqn%s.py' % ('_' + config.VERSION if config.VERSION != 'v1' else '')), args, config)


def main():
	launch('Launch legible LB-Foraging VDN DQN training from a TOML configuration.', load_config, build_command)


if __name__ == '__main__':
	main()
