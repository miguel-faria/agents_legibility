#! /usr/bin/env python
"""
Launch the vectorised pure-JAX Overcooked optimal DQN trainer (src/trainers/train_overcooked_single_dqn_jax.py) from a TOML configuration, once
per layout in ENV.LAYOUTS. Each run trains one model per recipe of the layout (or only those in ENV.GOALS), or one for all recipes with
ENV.ALL_RECIPES. Examples: scripts/env_configs/overcooked_vdn_single_dqn_jax_{local,slurm}.toml.
--recipes custom trains with the layouts' recipe lists in data/configs/overcooked/custom_recipes.yaml instead of their own (overcooked_recipes.py).
The run loop and command builder are those of run_train_lb_vdn_single_dqn.py.
"""
import shlex

if __package__:
	from .lb_dqn_config import load_config as load_toml_config
	from .overcooked_recipes import main as launch, recipes_flag
	from .run_train_lb_vdn_single_dqn import TRAINERS_DIR, trainer_command
else:
	from lb_dqn_config import load_config as load_toml_config
	from overcooked_recipes import main as launch, recipes_flag
	from run_train_lb_vdn_single_dqn import TRAINERS_DIR, trainer_command


TRAINER = 'train_overcooked_single_dqn_jax.py'
LAYOUT_LABEL = 'layout %s'
CONFIG_SCHEMA = {
	'DQN': {
		'ARCHITECTURE': str, 'BUFFER_SIZE': int, 'GAMMA': float, 'USE_DUELING': bool, 'USE_DDQN': bool, 'USE_CNN': bool, 'USE_VDN': bool,
		'BUFFER_SMART_ADD': bool,
	},
	'TRAIN': {
		'ITERATIONS': int, 'BATCH_SIZE': int, 'TRAIN_FREQ': int, 'TARGET_FREQ': int, 'ONLINE_LR': float, 'TARGET_LR': float, 'START_EPS': float,
		'FINAL_EPS': float, 'EPS_DECAY': float, 'EPS_TYPE': str, 'TEST_EPS': float, 'USE_GPU': bool, 'USE_TRACKER': bool, 'RESTART': bool,
		'RESTART_DIR': str, 'RESTART_MODEL': str, 'DEBUG': bool, 'PRECOMP_FRAC': float, 'SEEDS': list, 'WARMUP': int, 'USE_SHELL': bool,
		'DATA_DIR': str, 'TRACKER_DIR': str, 'LOGS_DIR': str, 'MODELS_DIR': str, 'TRAIN_THRESH': float, 'USE_ALL_RECIPES_CURRICULUM': bool,
		'IMPROVE_TRAINED_MODEL': bool, 'CURRICULUM_PATH': str,
	},
	'JAX': {'N_ENVS': int, 'CHUNK_STEPS': int, 'GRAD_STEPS': int, 'EPS_STEPS': int},
	'ENV': {
		'LAYOUTS': list, 'ALL_RECIPES': bool, 'GOALS': list, 'EPISODE_STEPS': int, 'AGENT_VIEW_SIZE': int, 'SHAPED_REWARD': float,
		'SHAPED_REWARD_FINAL': float, 'SHAPED_REWARD_STEPS': int, 'NEGATIVE_REWARDS': bool, 'START_COOKING_INTERACTION': bool,
		'RANDOM_AGENT_POSITIONS': bool, 'FIXED_TEST_POSITIONS': bool,
	},
}
CHOICES = {'EPS_TYPE': ('linear', 'log', 'exp', 'epoch')}


def check_config(config):
	"""Checks shared by the optimal and legible Overcooked DQN launchers."""
	if min(config.N_ENVS, config.CHUNK_STEPS, config.GRAD_STEPS, config.EPS_STEPS) < 1:
		raise ValueError('JAX.N_ENVS, JAX.CHUNK_STEPS, JAX.GRAD_STEPS and JAX.EPS_STEPS must be positive')
	if config.EPS_DECAY <= 0:
		raise ValueError('TRAIN.EPS_DECAY must be positive')
	if not 0 <= config.TEST_EPS <= 1:
		raise ValueError('TRAIN.TEST_EPS must be between 0 and 1')
	if not config.LAYOUTS or any(type(layout) is not str for layout in config.LAYOUTS):
		raise ValueError('ENV.LAYOUTS must be a non-empty list of OvercookedV2 layout names')
	if any(type(goal) is not int or goal < 0 for goal in config.GOALS):
		raise ValueError('ENV.GOALS must be a list of recipe indices (empty for every recipe)')
	if config.ALL_RECIPES and config.GOALS:
		raise ValueError('ENV.GOALS must be empty with ENV.ALL_RECIPES, which trains one model for every recipe')
	if config.AGENT_VIEW_SIZE < 0 or config.SHAPED_REWARD_STEPS < 0:
		raise ValueError('ENV.AGENT_VIEW_SIZE and ENV.SHAPED_REWARD_STEPS cannot be negative')
	if config.SHAPED_REWARD_FINAL != config.SHAPED_REWARD and config.SHAPED_REWARD_STEPS == 0:
		raise ValueError('ENV.SHAPED_REWARD_FINAL different from ENV.SHAPED_REWARD needs ENV.SHAPED_REWARD_STEPS')
	if config.RESTART and not (config.RESTART_DIR and config.RESTART_MODEL):
		raise ValueError('TRAIN.RESTART needs TRAIN.RESTART_DIR and TRAIN.RESTART_MODEL')
	return config


def load_config(path):
	return check_config(load_toml_config(path, CONFIG_SCHEMA, CHOICES))


def layouts(config):
	return config.LAYOUTS


def common_args(config, layout):
	"""Trainer flags shared by the optimal and legible Overcooked DQN trainers, for one layout."""
	args = (" --layout %s --architecture %s --buffer %d --gamma %f --iterations %d --batch %d --train-freq %d --target-freq %d --alpha %f --tau %f "
			"--init-eps %f --final-eps %f --eps-decay %f --eps-type %s --test-eps %f --warmup-steps %d --steps-episode %d --shaped-reward %f "
			"--shaped-reward-final %f --shaped-reward-steps %d --n-envs %d --chunk-steps %d --grad-steps %d --eps-steps %d --fraction %f"
			% (shlex.quote(layout), shlex.quote(config.ARCHITECTURE), config.BUFFER_SIZE, config.GAMMA, config.ITERATIONS, config.BATCH_SIZE,
			   config.TRAIN_FREQ, config.TARGET_FREQ, config.ONLINE_LR, config.TARGET_LR, config.START_EPS, config.FINAL_EPS, config.EPS_DECAY,
			   config.EPS_TYPE, config.TEST_EPS, config.WARMUP, config.EPISODE_STEPS, config.SHAPED_REWARD, config.SHAPED_REWARD_FINAL,
			   config.SHAPED_REWARD_STEPS, config.N_ENVS, config.CHUNK_STEPS, config.GRAD_STEPS, config.EPS_STEPS, config.PRECOMP_FRAC))
	flags = (('--dueling', config.USE_DUELING), ('--ddqn', config.USE_DDQN), ('--cnn', config.USE_CNN), ('--vdn', config.USE_VDN),
			 ('--buffer-smart-add', config.BUFFER_SMART_ADD), ('--gpu', config.USE_GPU), ('--debug', config.DEBUG), ('--all-recipes', config.ALL_RECIPES),
			 ('--use-all-recipes-model', config.USE_ALL_RECIPES_CURRICULUM), ('--improve-trained-model', config.IMPROVE_TRAINED_MODEL),
			 ('--negative-rewards', config.NEGATIVE_REWARDS), ('--start-cooking-interaction', config.START_COOKING_INTERACTION),
			 ('--random-agent-positions', config.RANDOM_AGENT_POSITIONS), ('--fixed-test-positions', config.FIXED_TEST_POSITIONS))
	args += ''.join(' ' + flag for flag, used in flags if used)
	directories = (('--models-dir', config.MODELS_DIR), ('--data-dir', config.DATA_DIR), ('--logs-dir', config.LOGS_DIR), ('--tracker-dir', config.TRACKER_DIR))
	args += ''.join(' %s %s' % (flag, shlex.quote(directory)) for flag, directory in directories if directory)
	return (args + recipes_flag(config, layout) + (" --goals %s" % ' '.join(str(goal) for goal in config.GOALS) if config.GOALS else "") +
			(" --agent-view-size %d" % config.AGENT_VIEW_SIZE if config.AGENT_VIEW_SIZE > 0 else "") +
			(" --restart --restart-info %s %s" % (shlex.quote(config.RESTART_DIR), shlex.quote(config.RESTART_MODEL)) if config.RESTART else "") +
			(" --use-general-model --curriculum-path %s" % shlex.quote(config.CURRICULUM_PATH) if config.CURRICULUM_PATH else "") +
			(" --train-performance %f" % config.TRAIN_THRESH if config.TRAIN_THRESH is not None else ""))


def build_command(config, layout):
	return trainer_command(TRAINERS_DIR / TRAINER, common_args(config, layout) + (" --tensorboard" if config.USE_TRACKER else ""), config)


def main():
	launch('Launch the Overcooked optimal DQN training (JAX) from a TOML configuration.', load_config, build_command, layouts, LAYOUT_LABEL)


if __name__ == '__main__':
	main()
