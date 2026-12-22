#! /usr/bin/env python
"""
Launch the training of MAPPO teams with a legible leader for Overcooked (src/trainers/train_overcooked_mappo_jax.py --legible) from a TOML
configuration, once per layout in ENV.LAYOUTS. The best reference leader (LEGIBILITY.REFERENCE variant) must already be
trained for the same configurations with run_train_overcooked_mappo_jax.py. The schema is that launcher's plus a [LEGIBILITY] table. Examples:
scripts/env_configs/overcooked_mappo_legible_jax_{local,slurm}.toml. --recipes custom uses the custom recipe lists
(data/configs/overcooked/custom_recipes.yaml); the reference leader must have been trained with them too.
"""
if __package__:
	from .mappo_config import load_legible_config, legibility_args
	from .run_train_overcooked_mappo_jax import TRAINER, CONFIG_SCHEMA, CHOICES, LAYOUT_LABEL, check_config, layouts, mappo_args
	from .overcooked_recipes import main as launch
	from .run_train_lb_vdn_single_dqn import TRAINERS_DIR, trainer_command
else:
	from mappo_config import load_legible_config, legibility_args
	from run_train_overcooked_mappo_jax import TRAINER, CONFIG_SCHEMA, CHOICES, LAYOUT_LABEL, check_config, layouts, mappo_args
	from overcooked_recipes import main as launch
	from run_train_lb_vdn_single_dqn import TRAINERS_DIR, trainer_command


def load_config(path):
	return load_legible_config(path, CONFIG_SCHEMA, CHOICES, check_config)


def build_command(config, layout):
	return trainer_command(TRAINERS_DIR / TRAINER, legibility_args(config) + mappo_args(config, layout), config)


def main():
	launch('Launch the training of Overcooked MAPPO teams with a legible leader (JAX) from a TOML configuration.', load_config, build_command, layouts, LAYOUT_LABEL)


if __name__ == '__main__':
	main()
