#! /usr/bin/env python
"""
Launch the end-to-end MAPPO baseline trainer for LB-Foraging (src/trainers/train_lb_mappo_jax.py) from a TOML configuration, once per
number of foods spawned in ENV.LIMITS. Examples: scripts/env_configs/lb_mappo_jax_{local,slurm}.toml.
The run loop and command builder are those of run_train_lb_vdn_single_dqn.py.
"""
import shlex

if __package__:
	from .lb_dqn_config import load_config as load_toml_config
	from .run_train_lb_vdn_single_dqn import OBS_LAYOUTS, TRAINERS_DIR, trainer_command, main as launch
else:
	from lb_dqn_config import load_config as load_toml_config
	from run_train_lb_vdn_single_dqn import OBS_LAYOUTS, TRAINERS_DIR, trainer_command, main as launch


TRAINER = 'train_lb_mappo_jax.py'
GOAL_ACCESS = ('leader', 'both', 'none')
CONFIG_SCHEMA = {
	'MAPPO': {
		'N_AGENTS': int, 'ARCHITECTURE': str, 'CRITIC_ARCHITECTURE': str, 'GOAL_ACCESS': str, 'GRU_SIZE': int, 'LEADER_GRU': bool,
		'FOLLOWER_GRU': bool, 'USE_CNN': bool, 'GAMMA': float, 'GAE_LAMBDA': float, 'CLIP_EPS': float, 'VF_COEF': float, 'ENT_COEF': float,
		'ENT_COEF_FINAL': float, 'MAX_GRAD_NORM': float, 'EPOCHS': int, 'MINIBATCHES': int, 'VALUE_NORM': bool,
	},
	'TRAIN': {
		'TOTAL_STEPS': int, 'ONLINE_LR': float, 'ANNEAL_LR': bool, 'OBJECTIVES': int, 'TEST_SAMPLE': bool, 'EVAL_EVERY': int, 'USE_GPU': bool,
		'USE_TENSORBOARD': bool, 'RESTART': bool, 'CHECKPOINT_DIR': str, 'DEBUG': bool, 'PRECOMP_FRAC': float, 'SEEDS': list,
		'USE_SHELL': bool, 'DATA_DIR': str, 'TRACKER_DIR': str, 'LOGS_DIR': str, 'MODELS_DIR': str, 'TRAIN_THRESH': float,
	},
	'JAX': {
		'N_ENVS': int, 'ROLLOUT_STEPS': int, 'UPDATES_PER_CHUNK': int,
	},
	'ENV': {
		'N_FOODS': int, 'FIELD_LEN': int, 'EPISODE_STEPS': int, 'PLAYER_LEVEL': int, 'FOOD_LVL': int, 'LIMITS': list, 'NO_FORCE_COOP': bool,
		'OBS_LAYOUT': str,
	},
}
CHOICES = {'GOAL_ACCESS': GOAL_ACCESS, 'OBS_LAYOUT': OBS_LAYOUTS}


def check_config(config):
	if min(config.N_ENVS, config.ROLLOUT_STEPS, config.UPDATES_PER_CHUNK, config.EPOCHS, config.MINIBATCHES, config.TOTAL_STEPS) < 1:
		raise ValueError('JAX.N_ENVS, JAX.ROLLOUT_STEPS, JAX.UPDATES_PER_CHUNK, MAPPO.EPOCHS, MAPPO.MINIBATCHES and TRAIN.TOTAL_STEPS must be positive')
	if config.N_ENVS % config.MINIBATCHES != 0:
		raise ValueError('JAX.N_ENVS must be a multiple of MAPPO.MINIBATCHES')
	if config.N_AGENTS < 2:
		raise ValueError('MAPPO.N_AGENTS must be at least 2 (a leader and a follower)')
	if config.OBJECTIVES < 0 or config.EVAL_EVERY < 0:
		raise ValueError('TRAIN.OBJECTIVES and TRAIN.EVAL_EVERY cannot be negative')
	if config.RESTART and not config.CHECKPOINT_DIR:
		raise ValueError('TRAIN.RESTART needs TRAIN.CHECKPOINT_DIR')
	return config


def load_config(path):
	return check_config(load_toml_config(path, CONFIG_SCHEMA, CHOICES))


def mappo_args(config, n_foods_spawn):
	"""Trainer flags, shared with run_train_lb_mappo_legible_jax.py."""
	args = (" --nagents %d --architecture %s --goal-access %s --gru-size %d --gamma %f --gae-lambda %f --alpha %f --clip-eps %f --vf-coef %f "
			"--ent-coef %f --ent-coef-final %f --max-grad-norm %f --epochs %d --minibatches %d --total-steps %d --n-envs %d --rollout-steps %d "
			"--updates-per-chunk %d --objectives %d --eval-every %d --obs-layout %s --player-level %d --field-size %d --n-food %d --food-level %d "
			"--steps-episode %d --n-foods-spawn %d --fraction %f"
			% (config.N_AGENTS, shlex.quote(config.ARCHITECTURE), config.GOAL_ACCESS, config.GRU_SIZE, config.GAMMA, config.GAE_LAMBDA, config.ONLINE_LR,
			   config.CLIP_EPS, config.VF_COEF, config.ENT_COEF, config.ENT_COEF_FINAL, config.MAX_GRAD_NORM, config.EPOCHS, config.MINIBATCHES,
			   config.TOTAL_STEPS, config.N_ENVS, config.ROLLOUT_STEPS, config.UPDATES_PER_CHUNK, config.OBJECTIVES, config.EVAL_EVERY,
			   config.OBS_LAYOUT, config.PLAYER_LEVEL, config.FIELD_LEN, config.N_FOODS, config.FOOD_LVL, config.EPISODE_STEPS, n_foods_spawn,
			   config.PRECOMP_FRAC))
	args += ((" --critic-architecture %s" % shlex.quote(config.CRITIC_ARCHITECTURE) if config.CRITIC_ARCHITECTURE else "") +
			 (" --leader-gru" if config.LEADER_GRU else "") + ("" if config.FOLLOWER_GRU else " --no-follower-gru") +
			 (" --cnn" if config.USE_CNN else "") + ("" if config.VALUE_NORM else " --no-value-norm") + (" --anneal-lr" if config.ANNEAL_LR else "") +
			 (" --test-sample" if config.TEST_SAMPLE else "") + (" --gpu" if config.USE_GPU else "") +
			 (" --tensorboard" if config.USE_TENSORBOARD else "") + (" --debug" if config.DEBUG else "") +
			 (" --restart --restart-info %s" % shlex.quote(config.CHECKPOINT_DIR) if config.RESTART else "") +
			 (" --models-dir %s" % shlex.quote(config.MODELS_DIR) if config.MODELS_DIR else "") +
			 (" --data-dir %s" % shlex.quote(config.DATA_DIR) if config.DATA_DIR else "") +
			 (" --logs-dir %s" % shlex.quote(config.LOGS_DIR) if config.LOGS_DIR else "") +
			 (" --tracker-dir %s" % shlex.quote(config.TRACKER_DIR) if config.TRACKER_DIR else "") +
			 (" --train-performance %f" % config.TRAIN_THRESH if config.TRAIN_THRESH is not None else "") +
			 (" --no-force-coop" if config.NO_FORCE_COOP else ""))
	return args


def build_command(config, n_foods_spawn):
	return trainer_command(TRAINERS_DIR / TRAINER, mappo_args(config, n_foods_spawn), config)


def main():
	launch('Launch the LB-Foraging end-to-end MAPPO baseline training (JAX) from a TOML configuration.', load_config, build_command)


if __name__ == '__main__':
	main()
