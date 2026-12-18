#! /usr/bin/env python
"""
Code shared by the collaboration evaluations of the MAPPO pairs (tests/test_{lb,pursuit,overcooked}_mappo_collaboration.py): the command
line options that choose the team, its models and the checks on them, the loop that plays every run at once, and the results files.

Team: --leader-model and --follower-model select each agent's models ('best' or a training seed, whose latest run is used); a different
follower seed gives cross-play. --goal-access / --legible select the variant of the team, --follower-variant takes the follower from a
team of another variant (mixed pair); each agent sees the goal only if it did in its own training.
"""

import argparse
import logging
import numpy as np
import jax
import jax.numpy as jnp

from trainers.mappo_jax_common import GOAL_ACCESS, GoalSequenceEnv, MAPPONetworks, SeqState, load_model_config, load_models
from trainers.mappo_jax_training import LEGIBLE, VARIANT_SUFFIX
from utilities.tests.legible_collaboration import append_results_file, make_test_logger, timestamp, write_results_file
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple


LEADER_ID = 0
FOLLOWER_ID = 1
NO_PRIORITY = 1 << 20
# --follower-variant -> variant of the models (goal access, or LEGIBLE), as in VARIANT_SUFFIX
FOLLOWER_VARIANTS = {'baseline': 'leader', 'informed': 'both', 'blind': 'none', 'legible': LEGIBLE}


#################
### ARGUMENTS ###
#################
def add_pair_arguments(parser: argparse.ArgumentParser) -> None:
	"""Arguments of every MAPPO evaluation; the environment's are added by each script."""
	parser.add_argument('--runs', dest='nruns', type=int, required=True, help='Runs start-run .. runs - 1 are played')
	parser.add_argument('--start-run', dest='start_run', type=int, default=0, help='First run (0 writes a new results file, later runs append to it)')
	parser.add_argument('--goal-access', dest='goal_access', type=str, default='leader', choices=GOAL_ACCESS,
	                    help='MAPPO variant: leader (baseline), both (follower also sees the goal), none (no actor sees it)')
	parser.add_argument('--legible', dest='legible', action='store_true', help='Teams trained with a legible leader (needs --goal-access leader)')
	parser.add_argument('--follower-variant', dest='follower_variant', type=str, default='', choices=['', *FOLLOWER_VARIANTS],
	                    help='Take the follower from a team of this variant (default: the same as the leader\'s team): baseline (--goal-access '
	                         'leader), informed (both), blind (none) or legible (--legible)')
	parser.add_argument('--leader-model', dest='leader_model', type=str, default='best', help='Leader models: best, or a training seed (its latest run)')
	parser.add_argument('--follower-model', dest='follower_model', type=str, default='',
	                    help='Follower models: best or a training seed (default: the leader\'s; another seed gives cross-play)')
	parser.add_argument('--sample-actions', dest='sample_actions', action='store_true', help='Sample the actions instead of taking the greedy ones')
	parser.add_argument('--use_gpu', dest='gpu', action='store_true', help='Use gpu for matrix computations')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='', help='Models directory (default <repo>/models)')
	parser.add_argument('--data-dir', dest='data_dir', type=str, default='', help='Data directory (default <repo>/data)')
	parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Logs directory (default <repo>/logs)')


def check_pair_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Tuple[str, str, str]:
	"""(variant, follower variant, follower model), leaving through parser.error when the options are invalid."""
	follower_model = args.follower_model or args.leader_model
	for name, value in (('--leader-model', args.leader_model), ('--follower-model', follower_model)):
		if value != 'best' and not value.isdigit():
			parser.error('%s must be best or a training seed, got %s' % (name, value))
	if not 0 <= args.start_run < args.nruns:
		parser.error('--start-run must be at least 0 and smaller than --runs')
	if args.legible and args.goal_access != 'leader':
		parser.error('--legible needs --goal-access leader')
	variant = LEGIBLE if args.legible else args.goal_access
	follower_variant = FOLLOWER_VARIANTS[args.follower_variant] if args.follower_variant else variant
	try:
		pair_goal_access(variant, follower_variant)
	except ValueError as error:
		parser.error(str(error))
	return variant, follower_variant, follower_model


##############
### MODELS ###
##############
def model_run_dir(config_dir: Path, model: str) -> Path:
	"""best/, or the latest run (<seed>/<timestamp>/) of a training seed."""
	if model == 'best':
		return config_dir / 'best'
	runs = sorted(run for run in (config_dir / model).iterdir() if (run / 'mappo_leader.model').is_file()) if (config_dir / model).is_dir() else []
	if not runs:
		raise FileNotFoundError('No MAPPO run of seed %s in %s' % (model, config_dir / model))
	return runs[-1]


NETWORK_KEYS = ('n_layers', 'layer_sizes', 'critic_n_layers', 'critic_layer_sizes', 'cnn', 'cnn_properties', 'obs_layout', 'agent_view_size', 'n_actions')


def load_team(leader_dir: Path, follower_dir: Path, sample_obs) -> Tuple[MAPPONetworks, Dict, Dict[str, Dict]]:
	"""Networks, parameters and configuration of each role of a team: the leader's from leader_dir, the follower's from follower_dir."""
	leader_config, follower_config = load_model_config(leader_dir), load_model_config(follower_dir)
	different = [key for key in NETWORK_KEYS if leader_config.get(key) != follower_config.get(key)]
	if different:
		raise ValueError('The leader (%s) and follower (%s) models differ in %s' % (leader_dir, follower_dir, ', '.join(different)))
	nets = MAPPONetworks(leader_config['n_actions'], leader_config['n_layers'], leader_config['layer_sizes'], leader_config['critic_n_layers'],
	                     leader_config['critic_layer_sizes'], leader_config['leader_gru'], follower_config['follower_gru'],
	                     leader_config['cnn_properties'] if leader_config['cnn'] else None)
	template = nets.init_params(jax.random.PRNGKey(0), sample_obs)
	params = {'leader': load_models(leader_dir, template, roles=('leader',))['leader'],
	          'follower': load_models(follower_dir, template, roles=('follower',))['follower'],
	          'critic': template['critic']}
	return nets, params, {'leader': leader_config, 'follower': follower_config}


def variant_goal_access(variant: str) -> str:
	"""Goal access a variant was trained with (a legible leader's team has the baseline's)."""
	return 'leader' if variant == LEGIBLE else variant


def pair_goal_access(leader_variant: str, follower_variant: str) -> str:
	"""Goal access that shows each agent what its own variant saw in training."""
	leader_sees, follower_sees = variant_goal_access(leader_variant) != 'none', variant_goal_access(follower_variant) == 'both'
	if follower_sees and not leader_sees:
		raise ValueError('An informed follower cannot be paired with a blind leader')
	return 'both' if follower_sees else 'leader' if leader_sees else 'none'


def check_config(role: str, config: Dict, expected: Dict, preferred: Dict, logger: logging.Logger) -> None:
	"""Error when the models were trained without an `expected` setting of the test, warning for a different `preferred` one."""
	wrong = ['%s (model %s, test %s)' % (key, config.get(key), value) for key, value in expected.items() if config.get(key) != value]
	if wrong:
		raise ValueError('The MAPPO %s models were trained for a different setting: %s' % (role, ', '.join(wrong)))
	different = ['%s %s (test %s)' % (key, config.get(key), value) for key, value in preferred.items() if config.get(key) != value]
	if different:
		logger.warning('%s models trained with a different setting: %s' % (role.capitalize(), ', '.join(different)))


def load_checked_team(leader_dir: Path, follower_dir: Path, seq_env: GoalSequenceEnv, leader_variant: str, follower_variant: str, expected: Dict,
                      preferred: Dict, logger: logging.Logger, reset_arg=None) -> Tuple[MAPPONetworks, Dict]:
	"""Networks and parameters of the pair for seq_env, after check_config for both roles (with the goal access of their variant)."""
	for role, run_dir, variant in (('leader', leader_dir, leader_variant), ('follower', follower_dir, follower_variant)):
		check_config(role, load_model_config(run_dir), dict(expected, goal_access=variant_goal_access(variant)), preferred, logger)
	sample_obs, _ = seq_env.reset(jax.random.PRNGKey(0), reset_arg)
	return load_team(leader_dir, follower_dir, sample_obs)[:2]


##################
### EVALUATION ###
##################
def first_active(priority: jax.Array, objectives_done: jax.Array, candidates: jax.Array) -> jax.Array:
	"""next_goal of make_play: the candidate with the lowest priority value."""
	return jnp.argmin(jnp.where(candidates, priority, NO_PRIORITY + 1)).astype(jnp.int32)


def make_play(seq_env: GoalSequenceEnv, nets: MAPPONetworks, greedy: bool = True, next_goal: Callable = first_active,
              measure: Optional[Callable] = None, count: Optional[Callable] = None):
	"""
	play(params, states, run_data, key, env_keys=None): every run until it ends or times out.

	:param next_goal:	next_goal(run_data, objectives_done, candidate mask) -> index of the goal after the objectives_done-th one
	:param measure:		measure(SeqState) -> {name: value}, recorded before each step
	:param count:		count(env state, new env state, team reward, goal reached) -> {name: int}, recorded after each step
	:return:			per-step records (steps, runs): alive, success, picked (goal reached) and the measured and counted values (counts
						are 0 once the run is over). env_keys (runs, key): each run's key, split at every step into the next one and the
						key of the environment's step
	"""

	def env_step(env_key, state: SeqState, run_data, actions):
		env_key, key_step = jax.random.split(env_key)
		obs, new_state, reward, done, success, reached = seq_env.advance(
				key_step, state, actions, lambda candidates: next_goal(run_data, state.objectives_done + 1, candidates))
		return env_key, obs, new_state, done, success, reached, count(state.env, new_state.env, reward, reached) if count is not None else {}

	@jax.jit
	def play(params, states: SeqState, run_data, key: jax.Array, env_keys: Optional[jax.Array] = None):
		n_runs = states.objectives_done.shape[0]
		if env_keys is None:
			env_keys = jax.random.split(jax.random.fold_in(key, 1), n_runs)
		obs = jax.vmap(lambda s: seq_env.observe(s, on_reset=True))(states)
		h_leader, h_follower = nets.init_hidden(n_runs, seq_env.n_agents)

		def body(carry, k):
			obs, states, env_keys, h_leader, h_follower, first, alive = carry
			h_leader, h_follower, logits = nets.policy_logits(params, h_leader, h_follower, obs.actors[None], jnp.full((1, n_runs), first))
			logits = logits[0]
			actions = (jnp.argmax(logits, axis=-1) if greedy else jax.random.categorical(k, logits)).astype(jnp.int32)
			measures = jax.vmap(measure)(states) if measure is not None else {}
			env_keys, next_obs, next_states, done, success, reached, counts = jax.vmap(env_step)(env_keys, states, run_data, actions)
			keep = lambda new, old: jnp.where(alive.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)
			record = {'alive': alive, 'success': alive & success, 'picked': alive & reached, **measures,
			          **{name: jnp.where(alive, value, 0) for name, value in counts.items()}}
			carry = (jax.tree_util.tree_map(keep, next_obs, obs), jax.tree_util.tree_map(keep, next_states, states), env_keys, h_leader, h_follower,
			         jnp.bool_(False), alive & ~done)
			return carry, record

		init = (obs, states, env_keys, h_leader, h_follower, jnp.bool_(True), jnp.ones(n_runs, jnp.bool_))
		_, records = jax.lax.scan(body, init, jax.random.split(key, seq_env.max_steps + 1))
		return records

	return play


def summarize_steps(records: Dict[str, np.ndarray], idx: int) -> Tuple[int, bool, List[int]]:
	"""(steps, success, steps of each goal, with those spent on the unfinished one of a failed run) of run idx."""
	n_steps = int(records['alive'][:, idx].sum())
	picks = np.nonzero(records['picked'][:n_steps, idx])[0] + 1
	success = bool(records['success'][:, idx].any())
	steps_goal = np.diff(np.concatenate([[0], picks])).tolist()
	if not success:
		steps_goal.append(n_steps - (int(picks[-1]) if len(picks) else 0))
	return n_steps, success, steps_goal


def pair_name(variant: str, setting: str, leader_model: str, follower_model: str, greedy: bool, follower_variant: Optional[str] = None) -> str:
	"""
	Name of the results file of a pair. variant, follower_variant: the goal access of the leader's and follower's models, or LEGIBLE
	(follower_variant None: the leader's).
	"""
	if follower_variant is not None and follower_variant != variant:
		follower_model = {value: name for name, value in FOLLOWER_VARIANTS.items()}[follower_variant] + '-' + follower_model
	return 'mappo%s_%s_L%s_F%s%s' % (VARIANT_SUFFIX[variant], setting, leader_model, follower_model, '' if greedy else '_sampled')


def run_evaluation(name: str, log_prefix: str, config_dirs: Tuple[Path, Path], leader_model: str, follower_model: str, runs: List[int],
                   evaluate: Callable[[Path, Path, logging.Logger], Dict[int, Dict]], results_dir: Path, log_dir: Path, columns: Dict[str, str]) -> int:
	"""
	Find the models, play the runs with evaluate(leader_dir, follower_dir, logger) and store a CSV row per run.

	:param config_dirs:	model directories of this configuration for the leader's and the follower's variant
	:return:			exit code (1 when the models are missing or cannot play this test)
	"""
	log_dir.mkdir(parents=True, exist_ok=True)
	logger = make_test_logger(log_prefix, log_dir / (log_prefix + '_' + name + '_' + timestamp() + '.log'))
	try:
		leader_dir, follower_dir = model_run_dir(config_dirs[0], leader_model), model_run_dir(config_dirs[1], follower_model)
		for role, run_dir in (('leader', leader_dir), ('follower', follower_dir)):
			if not (run_dir / ('mappo_%s.model' % role)).is_file():
				raise FileNotFoundError('MAPPO %s model not found in %s' % (role, run_dir))
		logger.info('Leader models: %s, follower models: %s' % (leader_dir, follower_dir))
		results = evaluate(leader_dir, follower_dir, logger)
	except (FileNotFoundError, ValueError) as error:
		logger.error(str(error))
		print(error)
		return 1

	results_dir.mkdir(parents=True, exist_ok=True)
	for run in runs:
		if run < 1:
			write_results_file(results_dir, name, {run: results[run]}, logger, columns)
		else:
			append_results_file(results_dir, name, results[run], logger, run, columns)
		logger.info('Run %d results: %s' % (run, str(results[run])))
	message = 'Success rate %.3f over %d runs, results in %s' % (np.mean([results[run]['success'] for run in runs]), len(runs), results_dir / (name + '.csv'))
	logger.info(message)
	print(message)
	return 0
