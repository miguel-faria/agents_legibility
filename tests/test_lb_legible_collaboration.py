#! /usr/bin/env python

import numpy as np
import argparse
import jax
import logging

from functools import partial
from pathlib import Path
from typing import List, Tuple, Dict, Callable, Optional, Union
from agents.agent import Agent
from agents.tom_agent import TomAgent, OracleInference, OracleTomAgent
from utilities.tests.legible_collaboration import (LEADER_ID, TOM_ID, RNG_SEED, CONF, MODEL_SUFFIX, BEST_MODEL, add_agent_arguments, add_test_arguments, check_follower_models,
                                                   cnn_input_shape, field_size_and_sight, follower_suffix, is_deadlock, load_architecture, log_run_summary, make_team, make_test_logger,
                                                   resolve_dirs, run_tests, select_model_file, set_team_models, setup_jax, team_model_dirs,
                                                   timestamp, warn_if_best)
from dl_envs.lb_foraging.food_layouts import DEFAULT_FOOD_LAYOUT, add_food_layout_argument, food_layout_suffix, load_food_locs
from dl_envs.lb_foraging.lb_foraging_coop import FoodCOOPLBForaging
from dl_envs.lb_foraging.lb_foraging import Action, Direction
from dl_algos.dqn import DQNetwork
from flax.linen import relu
from logging import Logger

# Location-agnostic (v3) models: one model per number of foods spawned, the target food is read from the observation
ALL_FOODS_MODEL = 'all_foods'


class TargetObsTomAgent(TomAgent):
	"""
	ToM agent for location-agnostic (v3) models. Its observations and the leader samples are dicts task -> observation with that
	task's food as the target, so each goal is evaluated on the observation it was trained with and the agent never reads the
	leader's true target from its own observation.
	"""

	def sample_log_likelihood(self, obs: Dict[str, np.ndarray], a: int, conf: float) -> jax.Array:
		goals_log_likelihood = []
		for task_id in self._tasks:
			model = self._sample_models[task_id]
			q = jax.device_get(model.q_network.apply(model.online_state.params, obs[task_id])[0])
			goals_log_likelihood += [self.action_log_likelihood(q, a, conf)]
		return jax.numpy.array(goals_log_likelihood)

	def get_actions(self, task_id: str, obs: Union[Dict[str, np.ndarray], np.ndarray], logger: Logger = None) -> int:
		return super().get_actions(task_id, obs[task_id] if isinstance(obs, dict) else obs, logger)

	def sub_acting(self, obs: Dict[str, np.ndarray], logger: Optional[Logger], act_try: int, sample: Tuple[Dict, int], conf: float, task: str = '') -> int:
		if task == '':
			self._predict_task, _ = self.bayesian_task_inference(sample, conf, logger)
		return Agent.sub_acting(self, obs[self._predict_task], logger, act_try, sample, conf, self._predict_task)


class OracleTargetObsTomAgent(OracleInference, TargetObsTomAgent):
	"""Oracle follower for location-agnostic (v3) models: knows the leader's true target and acts on its observation of it."""
	pass


def follower_class(version: str, oracle: bool) -> type:
	"""Follower class of a test: ToM follower (Bayesian goal inference) or oracle follower (told the true goal), per model version."""
	if version == 'v3':
		return OracleTargetObsTomAgent if oracle else TargetObsTomAgent
	return OracleTomAgent if oracle else TomAgent


def results_suffix(obs_layout: str, version: str, use_jax: bool, oracle: bool, follower_model: str = BEST_MODEL,
                   food_layout: str = DEFAULT_FOOD_LAYOUT) -> str:
	"""Suffix of the results CSV of a test, so tests with different models or followers never share a file."""
	return (('' if obs_layout == 'legacy' else '_fixed-obs') + food_layout_suffix(food_layout) + ('_v3' if version == 'v3' else '') + ('_jax' if use_jax else '') +
	        ('_oracle' if oracle else '') + follower_suffix(follower_model))


def target_observations(env: FoodCOOPLBForaging, targets: List[Tuple], agent_idx: int, use_cnn: bool, cnn_shape: Tuple, at_reset: bool = False) -> Dict[str, np.ndarray]:
	"""Observation of agent agent_idx with each target food as the objective (the same encoding the env returns at reset or step)."""
	objective = env.obj_food
	target_obs = {}
	for target in targets:
		env.set_objective(target)
		if at_reset:
			obs = env.make_reset_obs()[0]
		else:
			obs = env.make_gym_obs()[0] if use_cnn else env.make_obs_dqn_array()[0]
		target_obs[str(target)] = obs[agent_idx].reshape((1, *cnn_shape)) if use_cnn else obs[agent_idx]
	env.set_objective(objective)
	return target_obs


def find_model_file(model_names: List[str], loc: Tuple) -> str:
	"""food_<r>x<c>_single_model.model, else the first model whose name contains '<r>x<c>' (as the trainers' lookup)."""
	exact = 'food_%dx%d%s.model' % (loc[0], loc[1], MODEL_SUFFIX)
	if exact in model_names:
		return exact
	for name in sorted(model_names):
		if name.find("%sx%s" % (loc[0], loc[1])) != -1:
			return name
	return ''


# CSV column -> key in the results of a test run
RESULT_COLUMNS = {'num_steps': 'n_steps', 'pred_steps': 'pred_steps', 'average_pred_steps': 'avg_pred_steps', 'num_caught_foods': 'caught_foods',
                  'food_steps': 'steps_food', 'num_deadlocks': 'deadlocks', 'pred_errors': 'pred_errors', 'average_pred_errors': 'avg_pred_errors'}


def coordinate_agents(env: FoodCOOPLBForaging, predict_task: str, actions: Tuple[int, int]) -> Tuple[int, int]:
	
	objective = env.obj_food
	player_pos = [player.position for player in env.players]
	objective_adj = env.get_adj_pos(objective[0], objective[1])
	
	if all([pos in objective_adj for pos in player_pos]):
		if predict_task == str(objective):
			return Action.LOAD, Action.LOAD
		else:
			return actions
	
	else:
		leader_pos = player_pos[LEADER_ID]
		tom_pos = player_pos[TOM_ID]
		lead_direction = Direction[Action(actions[LEADER_ID]).name].value
		tom_direction = Direction[Action(actions[TOM_ID]).name].value
		next_lead_pos = (leader_pos[0] + lead_direction[0], leader_pos[1] + lead_direction[1])
		next_tom_pos = (tom_pos[0] + tom_direction[0], tom_pos[1] + tom_direction[1])
		if next_lead_pos == next_tom_pos or all([act == Action.LOAD for act in actions]):
			return actions[LEADER_ID], Action.NONE.value
		else:
			return actions
	

def goal_model_file(models_dir: Path, n_foods_spawn: int, foods_lvl: int, loc: Tuple, version: str, model: str) -> Path:
	"""File of the goal model of a food location (v3: of every location), from best/ or a training seed's runs."""
	all_foods_name = ALL_FOODS_MODEL + MODEL_SUFFIX + '.model'

	def find_name(names: List[str]) -> str:
		if version == 'v3':
			return all_foods_name if all_foods_name in names else ''
		return find_model_file(names, loc)

	return select_model_file(models_dir / ('%d-foods_%d-food-level' % (n_foods_spawn, foods_lvl)), model, find_name)


def load_models(logger: logging.Logger, leader_models_dir: Path, follower_models_dir: Path, n_foods_spawn: int, food_locs: List[Tuple], foods_lvl: int, num_layers: int, act_function: Callable,
                layer_sizes: List[int], gamma: float, use_cnn: bool, use_dueling: bool, use_ddqn: bool, cnn_shape: Tuple, cnn_properties: List = None,
                version: str = 'v2', follower_model: str = BEST_MODEL) -> Tuple[Dict, Dict]:
	"""
	Goal models of the leader (the best ones) and of the follower (the best ones, or a training seed's) keyed by str(food location).
	v2: one model per food location; v3: the location-agnostic all_foods model, shared by every location.
	"""
	def load_goal_models(models_dir: Path, model: str) -> Dict[str, DQNetwork]:
		loaded = {}		# model file -> model (v3: the same file for every location)
		goal_models = {}
		for loc in food_locs:
			model_file = goal_model_file(models_dir, n_foods_spawn, foods_lvl, loc, version, model)
			if model_file not in loaded:
				dqn = DQNetwork(len(Action), num_layers, act_function, layer_sizes, gamma, use_dueling, use_ddqn, use_cnn, cnn_properties)
				dqn.load_model(model_file.name, model_file.parent, logger, cnn_shape, True)
				if model != BEST_MODEL:
					warn_if_best(model_file, models_dir / ('%d-foods_%d-food-level' % (n_foods_spawn, foods_lvl)), logger)
				loaded[model_file] = dqn
			goal_models[str(loc)] = loaded[model_file]
		return goal_models

	try:
		leader_models = load_goal_models(leader_models_dir, BEST_MODEL)
		if follower_models_dir == leader_models_dir and follower_model == BEST_MODEL:
			return leader_models, leader_models
		return leader_models, load_goal_models(follower_models_dir, follower_model)

	except FileNotFoundError as e:
		logger.error(e)
		return {}, {}


def run_test_iteration(start_leader_models: Dict, start_follower_models: Dict, logger: logging.Logger, run_n: int, n_agents: int, player_level: int, field_dims: Tuple[int, int],
                       max_foods: int, player_sight: int, max_steps: int, foods_lvl: int, rng_seed: int, food_locs: List[Tuple], use_render: bool, use_cnn: bool,
                       max_foods_spawn: int, leader_models_dir: Path, follower_models_dir: Path, gamma: float, num_layers: int, act_function: Callable, layer_sizes: List[int],
                       use_dueling: bool, use_ddqn: bool, cnn_properties: List = None, obs_layout: str = 'legacy', version: str = 'v2',
                       oracle: bool = False, follower_model: str = BEST_MODEL) -> Dict:

	# Initialize the agents for the interaction (v3: the ToM agent works on per-target observations; oracle: the follower is told
	# the true target instead of inferring it, the upper bound of the team)
	location_agnostic = version == 'v3'
	leader_agent, (tom_agent, ) = make_team(start_leader_models, start_follower_models, 1, rng_seed, follower_class(version, oracle))
	loc_by_task = {str(loc): loc for loc in food_locs}

	env = FoodCOOPLBForaging(n_agents, player_level, field_dims, max_foods, player_sight, max_steps, True, foods_lvl, rng_seed, food_locs, use_render=use_render,
	                         use_encoding=True, agent_center=True, grid_observation=use_cnn, obs_layout=obs_layout)
	it_results = {}
	rng_gen = np.random.default_rng(rng_seed)
	spawned_foods = [food_locs[idx] for idx in rng_gen.choice(max_foods, size=max_foods_spawn, replace=False)]
	foods_left = spawned_foods.copy()
	n_foods_left = max_foods_spawn
	start_obj = foods_left.pop(rng_gen.integers(max_foods_spawn))
	task = str(start_obj)
	
	# Setup agents for test
	tasks = [str(food) for food in spawned_foods]
	tasks.sort()
	leader_agent.init_interaction(tasks)
	if oracle:
		tom_agent.set_true_task(task)
	tom_agent.init_interaction(tasks)
	
	# Setup environment for test
	env.food_spawn_pos = spawned_foods
	env.n_food_spawn = max_foods_spawn
	env.set_objective(start_obj)
	env.spawn_players()
	env.spawn_food(max_foods_spawn, foods_lvl)
	cnn_shape = cnn_input_shape(env, use_cnn)
	obs, *_ = env.reset()
	
	recent_states = [''.join([''.join(str(x) for x in p.position) for p in env.players]) + ''.join([''.join(str(x) for x in f.position) for f in env.foods])]
	if use_cnn:
		leader_obs = obs[0].reshape((1, *cnn_shape))
		tom_obs = obs[1].reshape((1, *cnn_shape))
	else:
		leader_obs = obs[0]
		tom_obs = obs[1]
	leader_sample_obs = leader_obs
	if location_agnostic:
		task_locs = [loc_by_task[t] for t in tom_agent.tasks]
		leader_sample_obs = target_observations(env, task_locs, LEADER_ID, use_cnn, cnn_shape, at_reset=True)
		tom_obs = target_observations(env, task_locs, TOM_ID, use_cnn, cnn_shape, at_reset=True)
	actions = (leader_agent.action(leader_obs, (leader_sample_obs, Action.NONE), CONF, logger, task),
	           tom_agent.action(tom_obs, (leader_sample_obs, Action.NONE), CONF, logger, tom_agent.predict_task))
	
	timeout = False
	n_steps = 0
	n_pred_steps = []
	steps_food = []
	deadlock_states = []
	n_deadlocks = 0
	act_try = 0
	later_error = 0
	later_food_step = 0
	n_errors = 0                # steps of the current objective in which a follower predicted the wrong objective
	pred_errors = []            # n_errors of each objective
	joint_actions = []
	
	if use_render:
		env.render()
	
	logger.info('Started run number %d:' % (run_n + 1))
	start_state = 'Target: %s\n%s' % (task, env.get_full_env_log())
	logger.info(env.get_full_env_log())
	while n_foods_left > 1 and not timeout:
		logger.info('Run number %d, step %d: remaining %d foods, predicted objective %s and real objective %s from ' % (run_n + 1, n_steps + 1, n_foods_left, tom_agent.predict_task, task) + str(foods_left))
		n_steps += 1
		tasks_changed = False
		last_leader_sample = (leader_sample_obs, actions[0])
		if task != tom_agent.predict_task:
			later_error = n_steps
			n_errors += 1
		joint_actions.append(tuple(Action(action).name for action in actions))
		obs, _, _, timeout, _ = env.step(actions)
		if use_render:
			env.render()
		current_food_count = np.sum([not food.picked for food in env.foods])
		
		if use_cnn:
			leader_obs = obs[0].reshape((1, *cnn_shape))
			tom_obs = obs[1].reshape((1, *cnn_shape))
		else:
			leader_obs = obs[0]
			tom_obs = obs[1]
		leader_sample_obs = leader_obs

		if timeout:
			n_pred_steps += [later_error - later_food_step]
			pred_errors += [n_errors]
			steps_food += [n_steps - later_food_step]
			break
		
		elif current_food_count < n_foods_left:
			n_foods_left = current_food_count
			n_pred_steps += [later_error - later_food_step]
			pred_errors += [n_errors]
			steps_food += [n_steps - later_food_step]
			later_food_step = n_steps
			later_error = n_steps
			n_errors = 0
			
			if current_food_count > 0:
				# Update tasks remaining and samples
				tasks = [str(food) for food in foods_left]
				tasks.sort()
				tom_agent.reset_inference(tasks)
				last_leader_sample = (leader_obs, Action.NONE)
				tasks_changed = True
				recent_states = []
				
				# Update decision models
				leader_models, follower_models = load_models(logger, leader_models_dir, follower_models_dir, n_foods_left, food_locs, foods_lvl, num_layers, act_function, layer_sizes,
				                                             gamma, use_cnn, use_dueling, use_ddqn, cnn_shape, cnn_properties, version, follower_model)
				if not leader_models or not follower_models:
					logger.error('Could not load the models for %d foods, ending the run' % n_foods_left)
					break
				set_team_models(leader_agent, [tom_agent], leader_models, follower_models)
				
				# Get next objective
				next_obj = foods_left.pop(rng_gen.integers(n_foods_left))
				task = str(next_obj)
				env.set_objective(next_obj)
				if oracle:
					tom_agent.set_true_task(task)

		if location_agnostic:
			# The leader acts on its observation of the current target, the ToM agent and its samples on one observation per remaining task
			task_locs = [loc_by_task[t] for t in tom_agent.tasks]
			leader_obs = target_observations(env, [env.obj_food], LEADER_ID, use_cnn, cnn_shape)[str(env.obj_food)]
			leader_sample_obs = target_observations(env, task_locs, LEADER_ID, use_cnn, cnn_shape)
			tom_obs = target_observations(env, task_locs, TOM_ID, use_cnn, cnn_shape)
			if tasks_changed:
				last_leader_sample = (leader_sample_obs, Action.NONE)

		current_state = ''.join([''.join(str(x) for x in p.position) for p in env.players]) + ''.join([''.join(str(x) for x in f.position) for f in env.foods])
		if is_deadlock(recent_states, current_state, actions):
			n_deadlocks += 1
			if current_state not in deadlock_states:
				deadlock_states.append(current_state)
			act_try += 1
			actions = (leader_agent.sub_acting(leader_obs, logger, act_try, last_leader_sample, CONF, task),
			           tom_agent.sub_acting(tom_obs, logger, act_try, last_leader_sample, CONF))
			# actions = (leader_agent.action(leader_obs, last_leader_sample, CONF, logger, task), tom_agent.sub_acting(tom_obs, logger, act_try, last_leader_sample, CONF))
		else:
			act_try = 0
			actions = (leader_agent.action(leader_obs, last_leader_sample, CONF, logger, task), tom_agent.action(tom_obs, last_leader_sample, CONF, logger))
		
		actions = coordinate_agents(env, tom_agent.predict_task, actions)
		
		recent_states.append(current_state)
		if len(recent_states) > 3:
			recent_states.pop(0)
	
	env.close()
	logger.info('Run Over!!')
	log_run_summary(logger, run_n, start_state, joint_actions)
	it_results['n_steps'] = n_steps
	it_results['pred_steps'] = n_pred_steps
	it_results['avg_pred_steps'] = np.mean(n_pred_steps) if len(n_pred_steps) > 0 else 0
	it_results['caught_foods'] = max_foods_spawn - n_foods_left
	it_results['steps_food'] = steps_food
	it_results['deadlocks'] = n_deadlocks
	it_results['pred_errors'] = pred_errors
	it_results['avg_pred_errors'] = np.mean(pred_errors) if len(pred_errors) > 0 else 0
	
	return it_results


def eval_legibility(n_runs: int, test_mode: int, logger: logging.Logger, opt_models_dir: Path, leg_models_dir: Path, field_dims: Tuple[int, int], n_agents: int,
                    player_level: int, player_sight: int, max_foods: int, max_foods_spawn: int, food_locs: List[Tuple], foods_lvl: int, max_steps: int, gamma: float,
                    num_layers: int, act_function: Callable, layer_sizes: List[int], use_cnn: bool, use_dueling: bool, use_ddqn: bool, data_dir: Path,
                    cnn_properties: List = None, run_paralell: bool = False, use_render: bool = False, start_run: int = 0, obs_layout: str = 'legacy',
                    version: str = 'v2', use_jax: bool = False, oracle: bool = False, follower_model: str = BEST_MODEL, food_layout: str = DEFAULT_FOOD_LAYOUT):

	# Results of the location-agnostic (v3) models, of the JAX-trained models, of the oracle follower and of cross-play go to their own files
	layout_suffix = results_suffix(obs_layout, version, use_jax, oracle, follower_model, food_layout)
	leader_models_dir, follower_models_dir = team_model_dirs(test_mode, opt_models_dir, leg_models_dir)
	if follower_model != BEST_MODEL:
		# The models are reloaded for the foods left after each pick: a missing one would otherwise cut the runs short
		check_follower_models({'%d foods, location %s' % (n_foods, str(loc)): partial(goal_model_file, follower_models_dir, n_foods, foods_lvl, loc, version, follower_model)
		                       for n_foods in range(1, max_foods_spawn + 1) for loc in food_locs})
	env = FoodCOOPLBForaging(n_agents, player_level, field_dims, max_foods, player_sight, max_steps, True, foods_lvl, RNG_SEED, food_locs, use_render=use_render,
	                         use_encoding=True, agent_center=True, grid_observation=use_cnn, obs_layout=obs_layout)
	cnn_shape = cnn_input_shape(env, use_cnn)
	
	load_kwds = dict(leader_models_dir=leader_models_dir, follower_models_dir=follower_models_dir, n_foods_spawn=max_foods_spawn, food_locs=food_locs, foods_lvl=foods_lvl,
	                 num_layers=num_layers, layer_sizes=layer_sizes, gamma=gamma, use_cnn=use_cnn, use_dueling=use_dueling, use_ddqn=use_ddqn, cnn_shape=cnn_shape,
	                 cnn_properties=cnn_properties, version=version, follower_model=follower_model)
	leader_models, follower_models = load_models(logger, act_function=act_function, **load_kwds)
	if not leader_models or not follower_models:
		logger.error('Could not load the leader and follower models, exiting')
		return
	
	def run_kwds(run: int) -> Dict:
		"""Arguments of run_test_iteration other than the models, the logger and the activation function."""
		return dict(run_n=run, n_agents=n_agents, player_level=player_level, field_dims=field_dims, max_foods=max_foods, player_sight=player_sight,
		            max_steps=max_steps, foods_lvl=foods_lvl, rng_seed=RNG_SEED + run, food_locs=food_locs, use_render=use_render, use_cnn=use_cnn,
		            max_foods_spawn=max_foods_spawn, leader_models_dir=leader_models_dir, follower_models_dir=follower_models_dir, gamma=gamma, num_layers=num_layers,
		            layer_sizes=layer_sizes, use_dueling=use_dueling, use_ddqn=use_ddqn, cnn_properties=cnn_properties, obs_layout=obs_layout, version=version,
		            oracle=oracle, follower_model=follower_model)
	
	results_dir = data_dir / 'performances' / 'lb_foraging'
	results_name = 'test_mode-%d_field_%d-%d_foods-%d_agents-%d%s' % (test_mode, field_dims[0], field_dims[1], max_foods_spawn, n_agents, layout_suffix)
	run_tests(load_models, run_test_iteration, load_kwds, run_kwds, leader_models, follower_models, start_run, n_runs, act_function, logger, results_dir, results_name,
	          RESULT_COLUMNS, run_paralell)


def main():
	
	parser = argparse.ArgumentParser(description='Testing level based foraging with different legible agent configurations.')
	
	# Test configuration
	add_test_arguments(parser)
	
	# Environment configuration
	parser.add_argument('--n-agents', dest='n_agents', type=int, required=True, help='Number of agents in the foraging environment')
	parser.add_argument('--player-level', dest='player_level', type=int, required=True, help='Level of the agents collecting food')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--n-food', dest='n_foods', type=int, required=True, help='Number of food items in the field')
	parser.add_argument('--food-level', dest='food_level', type=int, required=True, help='Level of the food items')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps an episode can to take')
	parser.add_argument('--n-foods-spawn', dest='n_foods_spawn', type=int, required=True, help='Number of foods to be spawned for training.')
	
	# Agent configuration
	add_agent_arguments(parser)
	parser.add_argument('--obs-layout', dest='obs_layout', type=str, default='legacy', choices=['legacy', 'fixed'],
						help='Observation layout the models were trained with; fixed reads models from the "_fixed-obs" directories')
	add_food_layout_argument(parser)
	parser.add_argument('--version', dest='version', type=str, default='v2', choices=['v2', 'v3'],
						help='Models to evaluate: v2 - one model per food location (train_lb_*_dqn_v2[_jax].py, train_lb_legible_dqn_jax.py); '
						     'v3 - location-agnostic all_foods models (train_lb_*_dqn_v3[_jax].py), results saved with a "_v3" suffix')
	parser.add_argument('--jax', dest='use_jax', action='store_true',
						help='Evaluate the models of the JAX trainers (models/lb_coop_{single,legible}_jax[_vdn]_dqn[_fixed-obs]/), results saved '
						     'with a "_jax" suffix; the models are played in the NumPy environment, as the NumPy ones')
	parser.add_argument('--oracle', dest='oracle', action='store_true',
						help='Oracle follower (upper bound): the follower is told the leader\'s true target instead of inferring it and acts with '
						     'its goal model for that target (the follower models of --mode); results saved with an "_oracle" suffix')

	args = parser.parse_args()
	food_layout = args.food_layout
	
	# Test parameter
	mode = args.mode
	n_runs = args.nruns
	use_render = args.render
	use_paralell = args.paralell
	use_gpu = args.gpu
	start_run = args.start_run
	
	# Environment parameters
	n_agents = args.n_agents
	player_level = args.player_level
	field_lengths = args.field_lengths
	n_foods = args.n_foods
	food_level = args.food_level
	steps_episode = args.max_steps
	n_foods_spawn = args.n_foods_spawn
	
	# Agents parameters
	n_leg_agents = args.n_leg_agents
	architecture = args.architecture
	gamma = args.gamma
	use_cnn = args.use_cnn
	use_dueling_dqn = args.dueling_dqn
	use_ddqn = args.use_ddqn
	use_vdn = args.use_vdn
	obs_layout = args.obs_layout
	version = args.version
	use_jax = args.use_jax
	oracle = args.oracle
	follower_model = args.follower_model
	layout_suffix = ('' if obs_layout == 'legacy' else '_fixed-obs') + food_layout_suffix(food_layout)
	# JAX-trained models are kept in their own directories, lb_coop_{single,legible}_jax[_vdn]_dqn[_fixed-obs] (as the JAX trainers save them)
	jax_tag = '_jax' if use_jax else ''
	
	setup_jax(args.fraction, use_gpu)
	field = field_size_and_sight(field_lengths)
	if field is None:
		return
	field_size, sight = field
	log_dir, data_dir, models_dir = resolve_dirs(args)
	log_filename = (('test_lb_coop_legibile%s%s_%dx%d-field_mode-%d_%d-foods_%d-food-level' % ('_jax' if use_jax else '', '_oracle' if oracle else '',
	                                                                                          field_size[0], field_size[1], mode, n_foods_spawn, food_level)) +
	                food_layout_suffix(food_layout) + follower_suffix(follower_model) + '_' + timestamp())
	leg_models_dir = models_dir / ('lb_coop_legible%s%s_dqn%s' % (jax_tag, '_vdn' if use_vdn else '', layout_suffix)) / ('%dx%d-field' % (field_size[0], field_size[1])) / ('%d-agents' % n_agents)
	opt_models_dir = models_dir / ('lb_coop_single%s%s_dqn%s' % (jax_tag, '_vdn' if use_vdn else '', layout_suffix)) / ('%dx%d-field' % (field_size[0], field_size[1])) / ('%d-agents' % n_agents)
	
	food_locs = load_food_locs(data_dir, field_size, food_layout)
	if len(food_locs) != n_foods:
		# with fewer foods the runs would only ever use the first ones of the layout
		parser.error('--n-food is %d but the %dx%d field has %d locations in the %s food layout' % (n_foods, *field_size, len(food_locs), food_layout))
	
	n_layers, layer_sizes, cnn_properties = load_architecture(data_dir, architecture)
	logger = make_test_logger('lb_coop_legible_mode_%d_start_%d_foods' % (mode, n_foods_spawn), log_dir / (log_filename + '.log'))
	
	eval_legibility(n_runs, mode, logger, opt_models_dir, leg_models_dir, field_size, n_agents, player_level, sight, n_foods, n_foods_spawn, food_locs, food_level,
	                steps_episode, gamma, n_layers, relu, layer_sizes, use_cnn, use_dueling_dqn, use_ddqn, data_dir, cnn_properties, use_paralell, use_render, start_run,
	                obs_layout=obs_layout, version=version, use_jax=use_jax, oracle=oracle, follower_model=follower_model, food_layout=food_layout)
	
	return 0


if __name__ == '__main__':
	main()
