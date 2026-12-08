#! /usr/bin/env python
"""
Launch the vectorised pure-JAX Pursuit legible DQN trainer (src/trainers/train_pursuit_legible_dqn_jax.py) from a TOML configuration,
once per number of preys spawned in ENV.LIMITS. The optimal models (train_pursuit_single_dqn_jax.py) for the same field, hunters, prey
type and number of preys must already be in models/pursuit_single[_vdn]_dqn_jax/.../best/. Examples:
scripts/env_configs/pursuit_vdn_legible_dqn_jax_local.toml and scripts/env_configs/pursuit_vdn_legible_dqn_jax_slurm.toml.
"""
import argparse
import shlex
import sys
from pathlib import Path

if __package__:
	from .lb_dqn_config import load_config as load_toml_config
	from .run_train_pursuit_single_vdn_dqn_jax import CONFIG_SCHEMA as OPTIMAL_SCHEMA, CHOICES, check_config, common_args, run
else:
	from lb_dqn_config import load_config as load_toml_config
	from run_train_pursuit_single_vdn_dqn_jax import CONFIG_SCHEMA as OPTIMAL_SCHEMA, CHOICES, check_config, common_args, run


SCRIPT_DIR = Path(__file__).resolve().parent
TRAINER = SCRIPT_DIR.parent / 'src' / 'trainers' / 'train_pursuit_legible_dqn_jax.py'
CONFIG_SCHEMA = {
	'DQN': dict(OPTIMAL_SCHEMA['DQN'], N_LEG_AGENTS=int, BETA=float, TEMP=float, LEG_REWARD=str, OPT_VDN=bool),
	'TRAIN': {key: value for key, value in OPTIMAL_SCHEMA['TRAIN'].items() if key != 'USE_TENSORBOARD'} | {'USE_TRACKER': bool},
	'JAX': OPTIMAL_SCHEMA['JAX'],
	'ENV': OPTIMAL_SCHEMA['ENV'],
}


def load_config(path):
	config = check_config(load_toml_config(path, CONFIG_SCHEMA, dict(CHOICES, LEG_REWARD=('simple', 'q_vals', 'info', 'reward')),
	                                       allow_empty_seeds=True))
	if not 0 <= config.N_LEG_AGENTS <= config.N_AGENTS:
		raise ValueError('DQN.N_LEG_AGENTS must be between 0 and DQN.N_AGENTS')
	return config


def build_command(config, n_preys):
	args = (common_args(config, n_preys, config.START_EPS) +
			" --n-leg-agents %d --beta %f --legibility-temp %f --reward %s" % (config.N_LEG_AGENTS, config.BETA, config.TEMP, config.LEG_REWARD) +
			(" --use-opt-vdn" if config.OPT_VDN else "") + (" --tracker" if config.USE_TRACKER else ""))
	return shlex.quote(sys.executable) + " " + shlex.quote(str(TRAINER)) + args


def main():
	parser = argparse.ArgumentParser(description='Launch Pursuit legible DQN training with the vectorised JAX trainer from a TOML configuration.')
	parser.add_argument('--config', type=Path, required=True, help='Path to a .toml configuration file')
	cli = parser.parse_args()
	try:
		config = load_config(cli.config)
	except ValueError as exc:
		parser.error(str(exc))
	run(config, build_command)


if __name__ == '__main__':
	main()
