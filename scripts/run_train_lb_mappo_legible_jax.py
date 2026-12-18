#! /usr/bin/env python
"""
Launch the training of MAPPO teams with a legible leader for LB-Foraging (src/trainers/train_lb_mappo_jax.py --legible) from a TOML
configuration, once per number of foods spawned in ENV.LIMITS. The best reference leader (LEGIBILITY.REFERENCE variant) must already be
trained for the same configurations with run_train_lb_mappo_jax.py. The schema is that launcher's plus a [LEGIBILITY] table. Examples:
scripts/env_configs/lb_mappo_legible_jax_{local,slurm}.toml.
"""
if __package__:
	from .lb_dqn_config import load_config as load_toml_config
	from .run_train_lb_mappo_jax import TRAINER, CONFIG_SCHEMA as MAPPO_SCHEMA, CHOICES as MAPPO_CHOICES, check_config as check_mappo_config, mappo_args
	from .run_train_lb_vdn_single_dqn import TRAINERS_DIR, trainer_command, main as launch
else:
	from lb_dqn_config import load_config as load_toml_config
	from run_train_lb_mappo_jax import TRAINER, CONFIG_SCHEMA as MAPPO_SCHEMA, CHOICES as MAPPO_CHOICES, check_config as check_mappo_config, mappo_args
	from run_train_lb_vdn_single_dqn import TRAINERS_DIR, trainer_command, main as launch


CONFIG_SCHEMA = dict(MAPPO_SCHEMA, LEGIBILITY={'LEG_REWARD': str, 'BETA': float, 'TEMP': float, 'REFERENCE': str})
CHOICES = dict(MAPPO_CHOICES, GOAL_ACCESS=('leader',), LEG_REWARD=('simple', 'reward', 'info'), REFERENCE=('both', 'leader'))


def load_config(path):
	config = check_mappo_config(load_toml_config(path, CONFIG_SCHEMA, CHOICES))
	if config.BETA <= 0 or config.TEMP <= 0:
		raise ValueError('LEGIBILITY.BETA and LEGIBILITY.TEMP must be positive')
	return config


def build_command(config, n_foods_spawn):
	args = (" --legible --reward %s --beta %f --legibility-temp %f --reference %s" % (config.LEG_REWARD, config.BETA, config.TEMP, config.REFERENCE) +
			mappo_args(config, n_foods_spawn))
	return trainer_command(TRAINERS_DIR / TRAINER, args, config)


def main():
	launch('Launch the training of LB-Foraging MAPPO teams with a legible leader (JAX) from a TOML configuration.', load_config, build_command)


if __name__ == '__main__':
	main()
