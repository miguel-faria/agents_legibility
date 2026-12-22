#! /usr/bin/env python
"""
Launch the vectorised pure-JAX Overcooked legible DQN trainer (src/trainers/train_overcooked_legible_dqn_jax.py) from a TOML configuration, once
per layout in ENV.LAYOUTS. The best optimal models (run_train_overcooked_single_vdn_dqn_jax.py) of the same layouts, view size and architecture
must already be in models/overcooked_single[_vdn]_dqn_jax/.../best/: those of every recipe, or the all-recipes one with ENV.ALL_RECIPES.
Examples: scripts/env_configs/overcooked_vdn_legible_dqn_jax_{local,slurm}.toml. The schema is the optimal launcher's plus the legibility
settings in [DQN]. --recipes custom trains with the custom recipe lists (data/configs/overcooked/custom_recipes.yaml), whose optimal models
must have been trained with --recipes custom too.
"""
if __package__:
	from .lb_dqn_config import load_config as load_toml_config
	from .overcooked_recipes import main as launch
	from .run_train_lb_vdn_single_dqn import TRAINERS_DIR, trainer_command
	from .run_train_overcooked_single_vdn_dqn_jax import CHOICES, CONFIG_SCHEMA as OPTIMAL_SCHEMA, LAYOUT_LABEL, check_config, common_args, layouts
else:
	from lb_dqn_config import load_config as load_toml_config
	from overcooked_recipes import main as launch
	from run_train_lb_vdn_single_dqn import TRAINERS_DIR, trainer_command
	from run_train_overcooked_single_vdn_dqn_jax import CHOICES, CONFIG_SCHEMA as OPTIMAL_SCHEMA, LAYOUT_LABEL, check_config, common_args, layouts


TRAINER = 'train_overcooked_legible_dqn_jax.py'
CONFIG_SCHEMA = dict(OPTIMAL_SCHEMA, DQN=dict(OPTIMAL_SCHEMA['DQN'], N_LEG_AGENTS=int, BETA=float, TEMP=float, LEG_REWARD=str, OPT_VDN=bool))


def load_config(path):
	config = check_config(load_toml_config(path, CONFIG_SCHEMA, dict(CHOICES, LEG_REWARD=('simple', 'reward', 'q_vals', 'info'))))
	if config.N_LEG_AGENTS < 1:
		raise ValueError('DQN.N_LEG_AGENTS must be positive')
	if config.TEMP <= 0:
		raise ValueError('DQN.TEMP must be positive')
	return config


def build_command(config, layout):
	args = (common_args(config, layout) +
			" --n-leg-agents %d --beta %f --legibility-temp %f --reward %s" % (config.N_LEG_AGENTS, config.BETA, config.TEMP, config.LEG_REWARD) +
			(" --use-opt-vdn" if config.OPT_VDN else "") + (" --tracker" if config.USE_TRACKER else ""))
	return trainer_command(TRAINERS_DIR / TRAINER, args, config)


def main():
	launch('Launch the Overcooked legible DQN training (JAX) from a TOML configuration.', load_config, build_command, layouts, LAYOUT_LABEL)


if __name__ == '__main__':
	main()
