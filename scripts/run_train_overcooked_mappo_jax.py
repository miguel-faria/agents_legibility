#! /usr/bin/env python
"""
Launch the end-to-end MAPPO baseline trainer for Overcooked (src/trainers/train_overcooked_mappo_jax.py) from a TOML configuration, once per
layout in ENV.LAYOUTS. Examples: scripts/env_configs/overcooked_mappo_jax_{local,slurm}.toml.
The run loop and command builder are those of run_train_lb_vdn_single_dqn.py, the tables shared by every environment are in mappo_config.py.
--recipes custom trains with the layouts' recipe lists in data/configs/overcooked/custom_recipes.yaml instead of their own (overcooked_recipes.py).
"""
import shlex

if __package__:
	from .mappo_config import GOAL_ACCESS, check_mappo_config, load_toml_config, mappo_schema, shared_args
	from .overcooked_recipes import main as launch, recipes_flag
	from .run_train_lb_vdn_single_dqn import TRAINERS_DIR, trainer_command
else:
	from mappo_config import GOAL_ACCESS, check_mappo_config, load_toml_config, mappo_schema, shared_args
	from overcooked_recipes import main as launch, recipes_flag
	from run_train_lb_vdn_single_dqn import TRAINERS_DIR, trainer_command


TRAINER = 'train_overcooked_mappo_jax.py'
LAYOUT_LABEL = 'layout %s'
CONFIG_SCHEMA = mappo_schema({
	'LAYOUTS': list, 'EPISODE_STEPS': int, 'AGENT_VIEW_SIZE': int, 'SHAPED_REWARD': float, 'SHAPED_REWARD_FINAL': float, 'SHAPED_REWARD_STEPS': int,
	'NEGATIVE_REWARDS': bool, 'START_COOKING_INTERACTION': bool, 'RANDOM_AGENT_POSITIONS': bool, 'FIXED_TEST_POSITIONS': bool,
})
CHOICES = {'GOAL_ACCESS': GOAL_ACCESS}


def check_config(config):
	check_mappo_config(config)
	if not config.LAYOUTS or any(type(layout) is not str for layout in config.LAYOUTS):
		raise ValueError('ENV.LAYOUTS must be a non-empty list of OvercookedV2 layout names')
	if config.AGENT_VIEW_SIZE < 0 or config.SHAPED_REWARD_STEPS < 0:
		raise ValueError('ENV.AGENT_VIEW_SIZE and ENV.SHAPED_REWARD_STEPS cannot be negative')
	if config.SHAPED_REWARD_FINAL != config.SHAPED_REWARD and config.SHAPED_REWARD_STEPS == 0:
		raise ValueError('ENV.SHAPED_REWARD_FINAL different from ENV.SHAPED_REWARD needs ENV.SHAPED_REWARD_STEPS')
	return config


def layouts(config):
	return config.LAYOUTS


def mappo_args(config, layout):
	"""Trainer flags, shared with run_train_overcooked_mappo_legible_jax.py."""
	return (shared_args(config) + " --layout %s --steps-episode %d --shaped-reward %f --shaped-reward-final %f --shaped-reward-steps %d"
			% (shlex.quote(layout), config.EPISODE_STEPS, config.SHAPED_REWARD, config.SHAPED_REWARD_FINAL, config.SHAPED_REWARD_STEPS) +
			recipes_flag(config, layout) + (" --agent-view-size %d" % config.AGENT_VIEW_SIZE if config.AGENT_VIEW_SIZE > 0 else "") +
			(" --negative-rewards" if config.NEGATIVE_REWARDS else "") +
			(" --start-cooking-interaction" if config.START_COOKING_INTERACTION else "") +
			(" --random-agent-positions" if config.RANDOM_AGENT_POSITIONS else "") +
			(" --fixed-test-positions" if config.FIXED_TEST_POSITIONS else ""))



def load_config(path):
	return check_config(load_toml_config(path, CONFIG_SCHEMA, CHOICES))


def build_command(config, layout):
	return trainer_command(TRAINERS_DIR / TRAINER, mappo_args(config, layout), config)


def main():
	launch('Launch the Overcooked end-to-end MAPPO baseline training (JAX) from a TOML configuration.', load_config, build_command,
	       layouts, LAYOUT_LABEL)


if __name__ == '__main__':
	main()
