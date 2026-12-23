"""
TOML tables, checks and trainer flags shared by the MAPPO launchers (run_train_{lb,pursuit,overcooked}_mappo[_legible]_jax.py): the
arguments of add_mappo_args in src/trainers/mappo_jax_training.py. Each launcher adds its [ENV] table and environment flags.
"""
import shlex

from types import SimpleNamespace

if __package__:
	from .lb_dqn_config import load_config
else:
	from lb_dqn_config import load_config


GOAL_ACCESS = ('leader', 'both', 'none')
MAPPO_TABLE = {
	'ARCHITECTURE': str, 'CRITIC_ARCHITECTURE': str, 'GOAL_ACCESS': str, 'GRU_SIZE': int, 'LEADER_GRU': bool, 'FOLLOWER_GRU': bool, 'USE_CNN': bool,
	'GAMMA': float, 'GAE_LAMBDA': float, 'CLIP_EPS': float, 'VF_COEF': float, 'ENT_COEF': float, 'ENT_COEF_FINAL': float, 'MAX_GRAD_NORM': float,
	'EPOCHS': int, 'MINIBATCHES': int, 'VALUE_NORM': bool,
}
TRAIN_TABLE = {
	'TOTAL_STEPS': int, 'ONLINE_LR': float, 'ANNEAL_LR': bool, 'OBJECTIVES': int, 'TEST_SAMPLE': bool, 'EVAL_EVERY': int, 'USE_GPU': bool,
	'USE_TENSORBOARD': bool, 'RESTART': bool, 'CHECKPOINT_DIR': str, 'DEBUG': bool, 'PRECOMP_FRAC': float, 'SEEDS': list,
	'USE_SHELL': bool, 'DATA_DIR': str, 'TRACKER_DIR': str, 'LOGS_DIR': str, 'MODELS_DIR': str, 'TRAIN_THRESH': float,
}
JAX_TABLE = {'N_ENVS': int, 'ROLLOUT_STEPS': int, 'UPDATES_PER_CHUNK': int}
# Keys of [TRAIN] that may be left out, with their defaults
CURRICULUM_KEYS = {'CURRICULUM': (str, 'none'), 'CURRICULUM_PATH': (str, ''), 'CRITIC_WARMUP': (int, 10)}
CURRICULUM_CHOICES = {'CURRICULUM': ('none', 'optimal', 'best', 'path')}
LEGIBILITY_TABLE = {'LEG_REWARD': str, 'BETA': float, 'TEMP': float, 'REFERENCE': str}
LEGIBILITY_CHOICES = {'GOAL_ACCESS': ('leader',), 'LEG_REWARD': ('simple', 'reward', 'info'), 'REFERENCE': ('both', 'leader')}


def mappo_schema(env_table: dict, mappo_table: dict = None) -> dict:
	"""Schema of a launcher: the shared tables plus [ENV] and the environment's own keys of [MAPPO]."""
	return {'MAPPO': {**MAPPO_TABLE, **(mappo_table or {})}, 'TRAIN': TRAIN_TABLE, 'JAX': JAX_TABLE, 'ENV': env_table}


def load_toml_config(path, schema: dict, choices: dict, optional: dict = None) -> SimpleNamespace:
	"""
	Configuration of a MAPPO launcher: lb_dqn_config.load_config with the optional curriculum settings. optional: the environment's own
	optional settings, as in load_config.
	"""
	return load_config(path, schema, {**choices, **CURRICULUM_CHOICES}, optional={'TRAIN': CURRICULUM_KEYS, **(optional or {})})


def check_mappo_config(config: SimpleNamespace) -> SimpleNamespace:
	if min(config.N_ENVS, config.ROLLOUT_STEPS, config.UPDATES_PER_CHUNK, config.EPOCHS, config.MINIBATCHES, config.TOTAL_STEPS) < 1:
		raise ValueError('JAX.N_ENVS, JAX.ROLLOUT_STEPS, JAX.UPDATES_PER_CHUNK, MAPPO.EPOCHS, MAPPO.MINIBATCHES and TRAIN.TOTAL_STEPS must be positive')
	if config.N_ENVS % config.MINIBATCHES != 0:
		raise ValueError('JAX.N_ENVS must be a multiple of MAPPO.MINIBATCHES')
	if getattr(config, 'N_AGENTS', 2) < 2:
		raise ValueError('MAPPO.N_AGENTS must be at least 2 (a leader and a follower)')
	if config.OBJECTIVES < 0 or config.EVAL_EVERY < 0:
		raise ValueError('TRAIN.OBJECTIVES and TRAIN.EVAL_EVERY cannot be negative')
	if config.RESTART and not config.CHECKPOINT_DIR:
		raise ValueError('TRAIN.RESTART needs TRAIN.CHECKPOINT_DIR')
	if (config.CURRICULUM == 'path') != bool(config.CURRICULUM_PATH):
		raise ValueError('TRAIN.CURRICULUM = "path" and TRAIN.CURRICULUM_PATH must be used together')
	if config.CURRICULUM != 'none' and config.RESTART:
		raise ValueError('TRAIN.CURRICULUM sets the initial models, it cannot be used with TRAIN.RESTART')
	if config.CRITIC_WARMUP < 0:
		raise ValueError('TRAIN.CRITIC_WARMUP cannot be negative')
	return config


def load_legible_config(path, schema: dict, choices: dict, check, optional: dict = None) -> SimpleNamespace:
	"""Configuration of a legible launcher: the baseline's schema, choices and check, plus the [LEGIBILITY] table."""
	config = check(load_toml_config(path, dict(schema, LEGIBILITY=LEGIBILITY_TABLE), {**choices, **LEGIBILITY_CHOICES}, optional))
	if config.BETA <= 0 or config.TEMP <= 0:
		raise ValueError('LEGIBILITY.BETA and LEGIBILITY.TEMP must be positive')
	return config


def legibility_args(config: SimpleNamespace) -> str:
	return " --legible --reward %s --beta %f --legibility-temp %f --reference %s" % (config.LEG_REWARD, config.BETA, config.TEMP, config.REFERENCE)


def shared_args(config: SimpleNamespace) -> str:
	"""Trainer flags of the [MAPPO] (but N_AGENTS), [TRAIN] (but SEEDS) and [JAX] tables."""
	args = (" --architecture %s --goal-access %s --gru-size %d --gamma %f --gae-lambda %f --alpha %f --clip-eps %f --vf-coef %f "
			"--ent-coef %f --ent-coef-final %f --max-grad-norm %f --epochs %d --minibatches %d --total-steps %d --n-envs %d --rollout-steps %d "
			"--updates-per-chunk %d --objectives %d --eval-every %d --fraction %f"
			% (shlex.quote(config.ARCHITECTURE), config.GOAL_ACCESS, config.GRU_SIZE, config.GAMMA, config.GAE_LAMBDA, config.ONLINE_LR, config.CLIP_EPS,
			   config.VF_COEF, config.ENT_COEF, config.ENT_COEF_FINAL, config.MAX_GRAD_NORM, config.EPOCHS, config.MINIBATCHES, config.TOTAL_STEPS,
			   config.N_ENVS, config.ROLLOUT_STEPS, config.UPDATES_PER_CHUNK, config.OBJECTIVES, config.EVAL_EVERY, config.PRECOMP_FRAC))
	args += ((" --critic-architecture %s" % shlex.quote(config.CRITIC_ARCHITECTURE) if config.CRITIC_ARCHITECTURE else "") +
			 (" --leader-gru" if config.LEADER_GRU else "") + ("" if config.FOLLOWER_GRU else " --no-follower-gru") +
			 (" --cnn" if config.USE_CNN else "") + ("" if config.VALUE_NORM else " --no-value-norm") + (" --anneal-lr" if config.ANNEAL_LR else "") +
			 (" --test-sample" if config.TEST_SAMPLE else "") + (" --gpu" if config.USE_GPU else "") +
			 (" --tensorboard" if config.USE_TENSORBOARD else "") + (" --debug" if config.DEBUG else "") +
			 (" --restart --restart-info %s" % shlex.quote(config.CHECKPOINT_DIR) if config.RESTART else "") +
			 (" --curriculum %s --critic-warmup %d" % (config.CURRICULUM, config.CRITIC_WARMUP) if config.CURRICULUM != 'none' else "") +
			 (" --curriculum-path %s" % shlex.quote(config.CURRICULUM_PATH) if config.CURRICULUM_PATH else "") +
			 (" --models-dir %s" % shlex.quote(config.MODELS_DIR) if config.MODELS_DIR else "") +
			 (" --data-dir %s" % shlex.quote(config.DATA_DIR) if config.DATA_DIR else "") +
			 (" --logs-dir %s" % shlex.quote(config.LOGS_DIR) if config.LOGS_DIR else "") +
			 (" --tracker-dir %s" % shlex.quote(config.TRACKER_DIR) if config.TRACKER_DIR else "") +
			 (" --train-performance %f" % config.TRAIN_THRESH if config.TRAIN_THRESH is not None else ""))
	return args
