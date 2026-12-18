#! /usr/bin/env python
"""
Launch the end-to-end MAPPO baseline trainer for Pursuit (src/trainers/train_pursuit_mappo_jax.py) from a TOML configuration, once per
number of preys in ENV.LIMITS. Examples: scripts/env_configs/pursuit_mappo_jax_{local,slurm}.toml.
The run loop and command builder are those of run_train_lb_vdn_single_dqn.py, the tables shared by every environment are in mappo_config.py.
"""
if __package__:
	from .lb_dqn_config import load_config as load_toml_config
	from .mappo_config import GOAL_ACCESS, check_mappo_config, mappo_schema, shared_args
	from .run_train_lb_vdn_single_dqn import TRAINERS_DIR, trainer_command, main as launch
else:
	from lb_dqn_config import load_config as load_toml_config
	from mappo_config import GOAL_ACCESS, check_mappo_config, mappo_schema, shared_args
	from run_train_lb_vdn_single_dqn import TRAINERS_DIR, trainer_command, main as launch


TRAINER = 'train_pursuit_mappo_jax.py'
PREYS_LABEL = '%s preys'
CONFIG_SCHEMA = mappo_schema({
	'FIELD_LEN': int, 'EPISODE_STEPS': int, 'N_CATCH': int, 'CATCH_REWARD': float, 'PREY_TYPE': str, 'LIMITS': list,
}, {'N_AGENTS': int})
CHOICES = {'GOAL_ACCESS': GOAL_ACCESS, 'PREY_TYPE': ('idle', 'greedy', 'random')}


def check_config(config):
	check_mappo_config(config)
	if not 1 <= config.LIMITS[0] <= config.LIMITS[1]:
		raise ValueError('ENV.LIMITS must be [MIN, MAX] with 1 <= MIN <= MAX')
	if not 1 <= config.N_CATCH <= min(4, config.N_AGENTS):
		raise ValueError('ENV.N_CATCH must be between 1 and MAPPO.N_AGENTS (at most 4)')
	return config


def mappo_args(config, n_preys):
	"""Trainer flags, shared with run_train_pursuit_mappo_legible_jax.py."""
	return (shared_args(config) + " --n-hunters %d --n-preys %d --prey-type %s --field-size %d --n-hunters-catch %d --catch-reward %f --steps-episode %d"
			% (config.N_AGENTS, n_preys, config.PREY_TYPE, config.FIELD_LEN, config.N_CATCH, config.CATCH_REWARD, config.EPISODE_STEPS))



def load_config(path):
	return check_config(load_toml_config(path, CONFIG_SCHEMA, CHOICES))


def build_command(config, n_preys):
	return trainer_command(TRAINERS_DIR / TRAINER, mappo_args(config, n_preys), config)


def main():
	launch('Launch the Pursuit end-to-end MAPPO baseline training (JAX) from a TOML configuration.', load_config, build_command,
	       label=PREYS_LABEL)


if __name__ == '__main__':
	main()
