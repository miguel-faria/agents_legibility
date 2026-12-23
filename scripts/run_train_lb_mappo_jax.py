#! /usr/bin/env python
"""
Launch the end-to-end MAPPO baseline trainer for LB-Foraging (src/trainers/train_lb_mappo_jax.py) from a TOML configuration, once per
number of foods spawned in ENV.LIMITS. Examples: scripts/env_configs/lb_mappo_jax_{local,slurm}.toml.
The run loop and command builder are those of run_train_lb_vdn_single_dqn.py, the tables shared by every environment are in mappo_config.py.
"""
if __package__:
	from .mappo_config import GOAL_ACCESS, check_mappo_config, load_toml_config, mappo_schema, shared_args
	from .run_train_lb_vdn_single_dqn import OBS_LAYOUTS, TRAINERS_DIR, trainer_command, main as launch
	from .run_train_lb_vdn_single_dqn_jax import OPTIONAL, food_layout_args
else:
	from mappo_config import GOAL_ACCESS, check_mappo_config, load_toml_config, mappo_schema, shared_args
	from run_train_lb_vdn_single_dqn import OBS_LAYOUTS, TRAINERS_DIR, trainer_command, main as launch
	from run_train_lb_vdn_single_dqn_jax import OPTIONAL, food_layout_args


TRAINER = 'train_lb_mappo_jax.py'
CONFIG_SCHEMA = mappo_schema({
	'N_FOODS': int, 'FIELD_LEN': int, 'EPISODE_STEPS': int, 'PLAYER_LEVEL': int, 'FOOD_LVL': int, 'LIMITS': list, 'NO_FORCE_COOP': bool, 'OBS_LAYOUT': str,
}, {'N_AGENTS': int})
CHOICES = {'GOAL_ACCESS': GOAL_ACCESS, 'OBS_LAYOUT': OBS_LAYOUTS}


def load_config(path):
	return check_mappo_config(load_toml_config(path, CONFIG_SCHEMA, CHOICES, OPTIONAL))


def mappo_args(config, n_foods_spawn):
	"""Trainer flags, shared with run_train_lb_mappo_legible_jax.py."""
	return (shared_args(config) +
			" --nagents %d --obs-layout %s --player-level %d --field-size %d --n-food %d --food-level %d --steps-episode %d --n-foods-spawn %d"
			% (config.N_AGENTS, config.OBS_LAYOUT, config.PLAYER_LEVEL, config.FIELD_LEN, config.N_FOODS, config.FOOD_LVL, config.EPISODE_STEPS,
			   n_foods_spawn) + (" --no-force-coop" if config.NO_FORCE_COOP else "") + food_layout_args(config))


def build_command(config, n_foods_spawn):
	return trainer_command(TRAINERS_DIR / TRAINER, mappo_args(config, n_foods_spawn), config)


def main():
	launch('Launch the LB-Foraging end-to-end MAPPO baseline training (JAX) from a TOML configuration.', load_config, build_command)


if __name__ == '__main__':
	main()
