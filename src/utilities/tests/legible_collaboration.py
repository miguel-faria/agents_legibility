#! /usr/bin/env python
"""
Code shared by the legible-collaboration evaluation scripts tests/test_lb_legible_collaboration.py and
tests/test_pursuit_legible_collaboration.py: command line options, setup of the test (JAX, directories, architecture, logger), team
composition, deadlock detection, result files and the (optionally parallel) loop over the test runs. The scenario-specific parts (model
loading, one test run, agent coordination) stay in each script and are passed in as functions.
"""
import argparse
import csv
import filecmp
import logging
import multiprocessing as mp
import os

import jax
import yaml

from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Type
from gymnasium.spaces import MultiBinary
from agents.agent import Agent
from agents.tom_agent import TomAgent


LEADER_ID = 0
TOM_ID = 1
RNG_SEED = 20240729
CONF = 1.0
MODEL_SUFFIX = '_single_model'
LOG_FORMAT = '%(name)s %(asctime)s %(levelname)s:\t%(message)s'
HOME_DIR = Path(__file__).resolve().parents[3]
BEST_MODEL = 'best'


# ----------------------------------------------------------------------------------------------------------------------------------
# Command line and test setup
# ----------------------------------------------------------------------------------------------------------------------------------
def add_test_arguments(parser: argparse.ArgumentParser) -> None:
	"""Test configuration options of both evaluation scripts."""
	parser.add_argument('--mode', dest='mode', type=int, required=True, choices=[0, 1, 2, 3],
	                    help='Team composition mode:'
	                         '\n\t0 - Optimal agent controls interaction with an optimal follower '
	                         '\n\t1 - Legible agent controls interaction with a legible follower '
	                         '\n\t2 - Legible agent controls interaction with an optimal follower'
	                         '\n\t3 - Optimal agent controls interaction with a legible follower')
	parser.add_argument('--runs', dest='nruns', type=int, required=True, help='Number of trial runs to obtain eval')
	parser.add_argument('--render', dest='render', action='store_true', help='Activate the render to see the interaction')
	parser.add_argument('--paralell', dest='paralell', action='store_true',
	                    help='Use paralell computing to speed the evaluation process. (Can\'t be used with render or gpu active)')
	parser.add_argument('--use_gpu', dest='gpu', action='store_true', help='Use gpu for matrix computations')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='',
	                    help='Directory to store trained models and load optimal models, if left blank stored in default location')
	parser.add_argument('--data-dir', dest='data_dir', type=str, default='',
	                    help='Directory to retrieve data regarding configs and model performances, if left blank using default location')
	parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Directory to store logs, if left blank stored in default location')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
	parser.add_argument('--start-run', dest='start_run', type=int, default=0, help='Starting test run number')


def follower_model_arg(value: str) -> str:
	"""argparse type of --follower-model: best or a training seed."""
	if value != BEST_MODEL and not (value.isascii() and value.isdigit()):
		raise argparse.ArgumentTypeError('must be best or a training seed, got %s' % value)
	return value


def add_agent_arguments(parser: argparse.ArgumentParser) -> None:
	"""Agent (DQN model) options of both evaluation scripts."""
	parser.add_argument('--n-leg-agents', dest='n_leg_agents', type=int, default=1, help='Number of legible agents in the environment')
	parser.add_argument('--follower-model', dest='follower_model', type=follower_model_arg, default=BEST_MODEL,
	                    help='Models of the followers: best (default), or a training seed for cross-play: the seed\'s latest models, in '
	                         '<seed>/<run>/ next to best/, of the follower type of --mode. The leader always uses the best models. Results '
	                         'saved with a "_F<seed>" suffix')
	add_model_arguments(parser)


def add_model_arguments(parser: argparse.ArgumentParser, architecture: str = None) -> None:
	"""DQN model options (architecture from data/configs/q_network_architectures.yaml, required unless a default is given)."""
	parser.add_argument('--architecture', dest='architecture', type=str, required=architecture is None, default=architecture,
	                    help='DQN architecture to use from the architectures yaml')
	parser.add_argument('--gamma', dest='gamma', type=float, required=False, default=0.99, help='Discount factor for agent\'s future rewards')
	parser.add_argument('--cnn', dest='use_cnn', action='store_true', help='Flag that signals the use of a CNN as entry for the DQN architecture')
	parser.add_argument('--dueling', dest='dueling_dqn', action='store_true', help='Flag that signals the use of a Dueling DQN architecture')
	parser.add_argument('--ddqn', dest='use_ddqn', action='store_true', help='Flag that signals the use of a Double DQN')
	parser.add_argument('--vdn', dest='use_vdn', action='store_true', help='Flag that signals the use of a VDN DQN architecture')


def setup_jax(fraction: str, use_gpu: bool) -> None:
	os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = fraction
	if not use_gpu:
		jax.config.update('jax_platform_name', 'cpu')


def field_size_and_sight(field_lengths: List[int]) -> Optional[Tuple[Tuple[int, int], int]]:
	"""(field size, agents' sight) from --field-size (one length for a square field, or two), None (after logging the error) otherwise."""
	if len(field_lengths) == 1:
		return (field_lengths[0], field_lengths[0]), field_lengths[0]
	if len(field_lengths) == 2:
		return (field_lengths[0], field_lengths[1]), max(field_lengths[0], field_lengths[1])
	logging.error('[ARGS ERROR] Field size must either be composed of only 1 or 2 arguments; %d were given. Exiting program' % len(field_lengths))
	return None


def resolve_dirs(args: argparse.Namespace) -> Tuple[Path, Path, Path]:
	"""(logs, data, models) directories: the command line ones, or <repo>/logs, <repo>/data and <repo>/models when left blank."""
	log_dir = Path(args.logs_dir) if args.logs_dir != '' else HOME_DIR / 'logs'
	data_dir = Path(args.data_dir) if args.data_dir != '' else HOME_DIR / 'data'
	models_dir = Path(args.models_dir) if args.models_dir != '' else HOME_DIR / 'models'
	return log_dir, data_dir, models_dir


def timestamp() -> str:
	return datetime.now().strftime("%Y%m%d-%H%M%S")


def load_architecture(data_dir: Path, architecture: str) -> Tuple[int, List[int], List]:
	"""(number of layers, layer sizes, CNN properties) of an architecture in data/configs/q_network_architectures.yaml."""
	with open(data_dir / 'configs' / 'q_network_architectures.yaml') as architecture_file:
		arch_data = yaml.safe_load(architecture_file)
	if architecture not in arch_data:
		raise KeyError('Architecture %s not found in %s' % (architecture, data_dir / 'configs' / 'q_network_architectures.yaml'))
	arch = arch_data[architecture]
	cnn_properties = [arch['n_cnn_layers'], arch['cnn_size'], [tuple(elem) for elem in arch['cnn_kernel']], [tuple(elem) for elem in arch['pool_window']]]
	return arch['n_layers'], arch['layer_sizes'], cnn_properties


def make_test_logger(logger_name: str, log_file: Path) -> logging.Logger:
	"""The test logger, writing to log_file only (the root handlers are removed)."""
	for handler in list(logging.root.handlers):
		logging.root.removeHandler(handler)
	logger = logging.getLogger(logger_name)
	logger.setLevel(logging.INFO)
	file_handler = logging.FileHandler(log_file)
	file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
	file_handler.setLevel(logging.INFO)
	logger.addHandler(file_handler)
	return logger


def cnn_input_shape(env, use_cnn: bool) -> Tuple:
	"""Model input shape of one agent's observation of a NumPy env (channels last), or (0,) for vector observations."""
	if isinstance(env.observation_space, MultiBinary):
		obs_space = MultiBinary([*env.observation_space.shape[1:]])
	else:
		obs_space = env.observation_space[0]
	return (0,) if not use_cnn else (*obs_space.shape[1:], obs_space.shape[0])


# ----------------------------------------------------------------------------------------------------------------------------------
# Team composition and interaction
# ----------------------------------------------------------------------------------------------------------------------------------
def team_model_dirs(test_mode: int, opt_models_dir: Path, leg_models_dir: Path) -> Tuple[Path, Path]:
	"""(leader, followers) model directories for a team composition mode."""
	return opt_models_dir if test_mode in (0, 1) else leg_models_dir, opt_models_dir if test_mode in (0, 2) else leg_models_dir


def follower_suffix(follower_model: str) -> str:
	"""Suffix of the results and log files of cross-play tests."""
	return '' if follower_model == BEST_MODEL else '_F' + follower_model


def select_model_file(config_dir: Path, model: str, find_name: Callable[[List[str]], str]) -> Path:
	"""
	Model file of a configuration, from best/ or from the runs of a training seed (<seed>/<timestamp>/). A run can hold only some of the
	models (e.g. one run per number of preys), so a seed's file comes from its latest run that has it.

	:param find_name:	picks the model among a directory's file names ('' when it is not there)
	"""
	if model == BEST_MODEL:
		run_dirs = [config_dir / BEST_MODEL]
	else:
		run_dirs = sorted((run for run in (config_dir / model).iterdir() if run.is_dir()), reverse=True) if (config_dir / model).is_dir() else []
	for run_dir in run_dirs:
		name = find_name([file.name for file in run_dir.iterdir() if file.is_file() and file.suffix == '.model']) if run_dir.is_dir() else ''
		if name != '':
			return run_dir / name
	raise FileNotFoundError('Model not found in %s' % (config_dir / model))


def warn_if_best(model_file: Path, config_dir: Path, logger: logging.Logger) -> None:
	"""Log a warning when a cross-play follower's model is the best model itself (best/ is a copy of some seed's model)."""
	best_file = config_dir / BEST_MODEL / model_file.name
	if best_file != model_file and best_file.is_file() and filecmp.cmp(model_file, best_file, shallow=False):
		logger.warning('No cross-play for this model: %s is the same as the one in best/' % model_file)


def check_follower_models(find_files: Dict[str, Callable[[], Path]]) -> None:
	"""Exit when a follower model needed at any point of the tests is missing; find_files maps each model's description to its lookup."""
	missing = []
	for name, find_file in find_files.items():
		try:
			find_file()
		except FileNotFoundError as e:
			missing.append('%s: %s' % (name, e))
	if missing:
		raise SystemExit('Missing follower models:\n  ' + '\n  '.join(missing))


def make_team(leader_models: Dict, follower_models: Dict, n_followers: int, rng_seed: int,
              tom_class: Type[TomAgent] = TomAgent) -> Tuple[Agent, List[TomAgent]]:
	"""Leader and ToM followers (ids TOM_ID, TOM_ID + 1, ...), which act and infer the goal with the same models."""
	return (Agent(LEADER_ID, leader_models, rng_seed),
	        [tom_class(TOM_ID + idx, follower_models, follower_models, rng_seed, 1) for idx in range(n_followers)])


def set_team_models(leader_agent: Agent, tom_agents: List[TomAgent], leader_models: Dict, follower_models: Dict) -> None:
	"""Swap the decision models of the team (after a capture)."""
	leader_agent.goal_models = leader_models
	for tom_agent in tom_agents:
		tom_agent.goal_models = follower_models
		tom_agent.sample_models = follower_models


def is_deadlock(history: List, new_state: str, last_actions: Tuple) -> bool:
	"""The team is in a deadlock when new_state already appears 3 times in the recent history of states."""
	if len(history) < 3:
		return False
	return sum(1 for state in history if new_state == state) >= 3


def log_run_summary(logger: logging.Logger, run_n: int, start_state: str, joint_actions: List[Tuple[str, ...]]) -> None:
	"""One log record per run with its starting state and the joint actions sent to the environment at each step."""
	actions_str = '\n'.join(['step %d: %s' % (step + 1, ', '.join(actions)) for step, actions in enumerate(joint_actions)])
	logger.info('Run number %d starting state:\n%s\nRun number %d joint actions:\n%s' % (run_n + 1, start_state, run_n + 1, actions_str))


# ----------------------------------------------------------------------------------------------------------------------------------
# Result files
# ----------------------------------------------------------------------------------------------------------------------------------
def results_row(test_nr: int, results: Dict, columns: Dict[str, str]) -> Dict:
	"""CSV row of a test run; columns maps each CSV column to its key in the results of the run."""
	return {'test_nr': test_nr, **{column: results[key] for column, key in columns.items()}}


def write_results_file(data_dir: Path, filename: str, results: Dict, logger: logging.Logger, columns: Dict[str, str]) -> None:
	try:
		with open(data_dir / (filename + '.csv'), 'w') as results_file:
			writer = csv.DictWriter(results_file, fieldnames=['test_nr', *columns], delimiter=',', lineterminator='\n')
			writer.writeheader()
			for key in results.keys():
				writer.writerow(results_row(key, results[key], columns))

	except IOError as e:
		logger.error("I/O error: " + str(e))


def append_results_file(data_dir: Path, filename: str, results: Dict, logger: logging.Logger, test_nr: int, columns: Dict[str, str]) -> None:
	try:
		with open(data_dir / (filename + '.csv'), 'a') as results_file:
			writer = csv.DictWriter(results_file, fieldnames=['test_nr', *columns], delimiter=',', lineterminator='\n')
			writer.writerow(results_row(test_nr, results, columns))

	except IOError as e:
		logger.error("I/O error: " + str(e))


# ----------------------------------------------------------------------------------------------------------------------------------
# Test runs
# ----------------------------------------------------------------------------------------------------------------------------------
def parallel_worker_init() -> None:
	"""Parallel test workers run on CPU: a GPU memory pool per worker would not fit on the device."""
	os.environ['JAX_PLATFORMS'] = 'cpu'


def worker_logger(logger_name: str, log_file: str) -> logging.Logger:
	"""The test logger inside a spawned worker, appending to the log file of the main process."""
	logger = logging.getLogger(logger_name)
	if not logger.handlers:
		logger.setLevel(logging.INFO)
		file_handler = logging.FileHandler(log_file)
		file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
		file_handler.setLevel(logging.INFO)
		logger.addHandler(file_handler)
	return logger


def parallel_test_run(load_fn: Callable, run_fn: Callable, load_kwds: Dict, run_kwds: Dict, act_name: str, logger_name: str, log_file: str) -> Dict:
	"""
	One test run in a spawned worker. Models, loggers and the activation function cannot be pickled, so the worker rebuilds the
	logger, resolves the activation by name in jax.nn and loads its own models with load_fn; load_kwds and run_kwds hold the other arguments.
	"""
	logger = worker_logger(logger_name, log_file)
	act_function = getattr(jax.nn, act_name)
	leader_models, follower_models = load_fn(logger, act_function=act_function, **load_kwds)
	if not leader_models or not follower_models:
		raise RuntimeError('Could not load the leader and follower models in run %d' % run_kwds['run_n'])
	return run_fn(leader_models, follower_models, logger, act_function=act_function, **run_kwds)


def run_parallel(load_fn: Callable, run_fn: Callable, load_kwds: Dict, runs_kwds: Dict[int, Dict], act_function: Callable,
                 logger: logging.Logger) -> Dict[int, Dict]:
	"""Run the tests in runs_kwds (test number -> run_fn arguments) in a pool of spawned workers; JAX is not safe to fork."""
	log_file = next(handler.baseFilename for handler in logger.handlers if isinstance(handler, logging.FileHandler))
	n_procs = max(1, min(len(runs_kwds), int(0.75 * mp.cpu_count())))
	with mp.get_context('spawn').Pool(n_procs, initializer=parallel_worker_init) as pool:
		pool_results = {run: pool.apply_async(parallel_test_run, args=(load_fn, run_fn, load_kwds, run_kwds, act_function.__name__, logger.name, log_file))
		                for run, run_kwds in runs_kwds.items()}
		return {run: pool_result.get() for run, pool_result in pool_results.items()}


def run_tests(load_fn: Callable, run_fn: Callable, load_kwds: Dict, run_kwds: Callable[[int], Dict], leader_models: Dict, follower_models: Dict,
              start_run: int, n_runs: int, act_function: Callable, logger: logging.Logger, results_dir: Path, results_name: str,
              columns: Dict[str, str], parallel: bool = False) -> None:
	"""
	Test runs start_run .. n_runs - 1, each a call run_fn(leader_models, follower_models, logger, act_function=..., **run_kwds(run)), in
	parallel workers (which load their own models with load_fn(logger, act_function=..., **load_kwds)) or one after the other. Results
	go to results_dir/results_name.csv: a new file when the tests start from run 0, appended to the existing one otherwise.
	"""
	if parallel:
		results = run_parallel(load_fn, run_fn, load_kwds, {run: run_kwds(run) for run in range(start_run, n_runs)}, act_function, logger)
		if start_run < 1:
			write_results_file(results_dir, results_name, results, logger, columns)

		else:
			for run in sorted(results):
				append_results_file(results_dir, results_name, results[run], logger, run, columns)

		for run in sorted(results):
			logger.info('Run %d results: ' % run + str(results[run]))

	else:
		for run in range(start_run, n_runs):
			results = run_fn(leader_models, follower_models, logger, act_function=act_function, **run_kwds(run))

			if run < 1:
				write_results_file(results_dir, results_name, {run: results}, logger, columns)

			else:
				append_results_file(results_dir, results_name, results, logger, run, columns)

			logger.info('Run %d results: ' % run + str(results))
