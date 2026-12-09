#! /usr/bin/env python

import numpy as np
import argparse
import yaml
import jax
import logging
import os
import multiprocessing as mp
import csv
import jax.numpy as jnp

from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Dict, Callable
from gymnasium.spaces import MultiBinary
from agents.agent import Agent
from dl_envs.pursuit.pursuit_env import TargetPursuitEnv, Action, ActionDirection
from dl_envs.pursuit.agents.random_prey import RandomPrey
from dl_envs.pursuit.agents.greedy_prey import GreedyPrey
from dl_envs.pursuit.agents.agent import Agent as PreyAgent
from dl_envs.pursuit_jax import PursuitJax, Action as JaxAction, ACTION_DELTAS as JAX_ACTION_DELTAS
from dl_algos.dqn import DQNetwork
from flax.linen import relu
from logging import Logger


LEADER_ID = 0
TOM_ID = 1
RNG_SEED = 20240729
CONF = 1.0
DEADLOCK_HIST_SIZE = 15
PREY_TYPES = {'idle': 0, 'greedy': 1, 'random': 2}
MODEL_SUFFIX = '_single_model'


class TomAgent(Agent):
	
	_goal_prob: jnp.ndarray
	_sample_models: Dict[str, DQNetwork]
	_interaction_likelihoods: jnp.ndarray
	_sign: float
	_predict_task: str
	
	def __init__(self, agent_id: int, goal_models: Dict[str, DQNetwork], sample_models: Dict[str, DQNetwork], rng_seed: int = 1234567890, sign: float = -1):
		
		super().__init__(agent_id, goal_models, rng_seed)
		self._sample_models = sample_models
		self._goal_prob = jnp.array([])
		self._interaction_likelihoods = jnp.array([])
		self._sign = sign
		self._predict_task = ''
	
	@property
	def goal_prob(self) -> jnp.ndarray:
		return self._goal_prob
	
	@property
	def interaction_likelihoods(self) -> jnp.ndarray:
		return self._interaction_likelihoods
	
	@property
	def predict_task(self) -> str:
		return self._predict_task
	
	@property
	def sample_models(self) -> Dict[str, DQNetwork]:
		return self._sample_models
	
	@goal_prob.setter
	def goal_prob(self, goal_prob: jnp.ndarray) -> None:
		self._goal_prob = goal_prob
	
	@sample_models.setter
	def sample_models(self, sample_models: Dict[str, DQNetwork]) -> None:
		self._sample_models = sample_models
	
	def add_sample_model(self, task: str, model: DQNetwork) -> None:
		self._sample_models[task] = model
	
	def remove_sample_model(self, task: str) -> None:
		self._sample_models.pop(task)
	
	def init_interaction(self, interaction_tasks: List[str]):
		self._tasks = interaction_tasks.copy()
		self._n_tasks = len(interaction_tasks)
		self._goal_prob = jnp.ones(self._n_tasks) / self._n_tasks
		self._interaction_likelihoods = jnp.ones(self._n_tasks)
		# self._goal_prob = jnp.log(jnp.ones(self._n_tasks) / self._n_tasks)
		# self._interaction_likelihoods = jnp.zeros(self._n_tasks)
		self._predict_task = interaction_tasks[0]
	
	def reset_inference(self, tasks: List = None):
		if tasks:
			self._tasks = tasks.copy()
			self._n_tasks = len(self._tasks)
		self._goal_prob = jnp.ones(self._n_tasks) / self._n_tasks
		self._interaction_likelihoods = jnp.ones(self._n_tasks)
		# self._goal_prob = jnp.log(jnp.ones(self._n_tasks) / self._n_tasks)
		# self._interaction_likelihoods = jnp.zeros(self._n_tasks)
		self._predict_task = self._tasks[0]
	
	def sample_probability(self, obs: jnp.ndarray, a: int, conf: float, logger: Logger = None) -> jnp.ndarray:
		goals_likelihood = []
		model_id = list(self._goal_models.keys())[0]

		for task_idx in range(self._n_tasks):
			q = jax.device_get(self._sample_models[model_id].q_network.apply(self._sample_models[model_id].online_state.params, obs[task_idx])[0])
			if logger is not None:
				logger.info('Task %d q-values: %s advantage: %s action %s Q: %s Advantage: %s' % (task_idx, str(q), str(q - q.max()), Action(a).name, str(q[a]), str(q[a] - q.max())))
				logger.info('Task %d sample prob: %f \t %f' % (task_idx, jnp.exp(self._sign * conf * (q[a] - q.max())), jnp.sum(jnp.exp(self._sign * conf * (q - q.max())))))
			goals_likelihood += [jnp.exp(self._sign * conf * (q[a] - q.max())) / jnp.sum(jnp.exp(self._sign * conf * (q - q.max())))]
		
		goals_likelihood = jnp.array(goals_likelihood)
		return goals_likelihood
	
	def task_inference(self, logger: Logger) -> str:
		if not self._tasks:
			logger.info('[ERROR]: List of possible tasks not defined!!')
			return ''
		
		if len(self._interaction_likelihoods) > 0:
			likelihoods = jnp.cumprod(jnp.array(self._interaction_likelihoods), axis=0)[-1]
		else:
			likelihoods = jnp.zeros(self._n_tasks)
		goals_prob = self._goal_prob * likelihoods
		# likelihoods = jnp.cumsum(self._interaction_likelihoods, axis=0)[-1]
		# goals_prob = likelihoods + self._goal_prob
		goals_prob_sum = goals_prob.sum()
		if goals_prob_sum == 0:
			p_max = jnp.ones(self._n_tasks) / self._n_tasks
		elif goals_prob_sum < 1e-24:
			p_max = jnp.log(goals_prob) - jnp.log(goals_prob_sum)
		else:
			p_max = goals_prob / goals_prob_sum
			# p_max = goals_prob - goals_prob_sum
		high_likelihood = jnp.argwhere(p_max == jnp.amax(p_max)).ravel()
		self._rng_key, subkey = jax.random.split(self._rng_key)
		return self._tasks[jax.random.choice(subkey, high_likelihood)]
	
	def bayesian_task_inference(self, sample: Tuple[jnp.ndarray, int], conf: float, logger: Logger) -> Tuple[str, float]:
		
		if not self._tasks:
			logger.info('[ERROR]: List of possible tasks not defined!!')
			return '', -1
		
		states, action = sample
		sample_prob = self.sample_probability(states, action, conf)
		self._interaction_likelihoods = jnp.vstack((self._interaction_likelihoods, sample_prob))
		
		likelihoods = jnp.cumprod(self._interaction_likelihoods, axis=0)[-1]
		goals_prob = likelihoods * self._goal_prob
		# likelihoods = jnp.cumsum(self._interaction_likelihoods, axis=0)[-1]
		# goals_prob = likelihoods + self._goal_prob
		goals_prob_sum = goals_prob.sum()
		if goals_prob_sum == 0:
			p_max = jnp.ones(self._n_tasks) / self._n_tasks
		elif goals_prob_sum < 1e-24:
			p_max = jnp.log(goals_prob) - jnp.log(goals_prob_sum)
		else:
			p_max = goals_prob / goals_prob_sum
			# p_max = goals_prob - goals_prob_sum
		max_idx = jnp.argwhere(p_max == jnp.amax(p_max)).ravel()
		self._rng_key, subkey = jax.random.split(self._rng_key)
		max_task_prob = jax.random.choice(subkey, max_idx)
		task_conf = float(p_max[max_task_prob])
		task_id = self._tasks[max_task_prob]
		
		return task_id, task_conf
	
	def get_actions(self, task_id: str, obs: jnp.ndarray, logger: Logger = None) -> int:
		model_id = list(self._goal_models.keys())[0]
		q = jax.device_get(self._goal_models[model_id].q_network.apply(self._goal_models[model_id].online_state.params, obs)[0])
		if logger is not None:
			logger.info("Agent %d, task %s, Q-values: %s" % (self._agent_id, task_id, str(q)))
		pol = jnp.isclose(q, q.max(), rtol=1e-10, atol=1e-10).astype(int)
		pol = pol / pol.sum()
		# print(self._agent_id, task_id, q, q - q.max(), pol)
		
		self._rng_key, subkey = jax.random.split(self._rng_key)
		return int(jax.random.choice(subkey, len(q), p=pol))
	
	def action(self, obs: jnp.ndarray, sample: Tuple[jnp.ndarray, int], conf: float, logger: Logger, task: str = '') -> int:
		predict_task, predict_conf = self.bayesian_task_inference(sample, conf, logger)
		self._predict_task = predict_task
		return self.get_actions(self._predict_task if task == '' else task, obs)
	
	def sub_acting(self, obs: jnp.ndarray, logger: Logger, act_try: int, sample: Tuple[jnp.ndarray, int], conf: float, task: str = '') -> int:
		predict_task, predict_conf = self.bayesian_task_inference(sample, conf, logger)
		self._predict_task = predict_task
		return super().sub_acting(obs, logger, act_try, sample, conf, self._predict_task if task == '' else task)


# CSV column -> key in the results of a test run
RESULT_COLUMNS = {'num_steps': 'n_steps', 'pred_steps': 'pred_steps', 'average_pred_steps': 'avg_pred_steps', 'num_caught_foods': 'preys_captured',
                  'food_steps': 'steps_capture', 'num_deadlocks': 'deadlocks', 'pred_errors': 'pred_errors', 'average_pred_errors': 'avg_pred_errors'}


def results_row(test_nr: int, results: Dict) -> Dict:
	return {'test_nr': test_nr, **{column: results[key] for column, key in RESULT_COLUMNS.items()}}


def write_results_file(data_dir: Path, filename: str, results: Dict, logger: logging.Logger) -> None:
	try:
		with open(data_dir / (filename + '.csv'), 'w') as results_file:
			writer = csv.DictWriter(results_file, fieldnames=['test_nr', *RESULT_COLUMNS], delimiter=',', lineterminator='\n')
			writer.writeheader()
			for key in results.keys():
				writer.writerow(results_row(key, results[key]))

	except IOError as e:
		logger.error("I/O error: " + str(e))


def append_results_file(data_dir: Path, filename: str, results: Dict, logger: logging.Logger, test_nr: int) -> None:
	try:
		with open(data_dir / (filename + '.csv'), 'a') as results_file:
			writer = csv.DictWriter(results_file, fieldnames=['test_nr', *RESULT_COLUMNS], delimiter=',', lineterminator='\n')
			writer.writerow(results_row(test_nr, results))

	except IOError as e:
		logger.error("I/O error: " + str(e))


def log_run_summary(logger: logging.Logger, run_n: int, start_state: str, joint_actions: List[Tuple[str, ...]]) -> None:
	"""One log record per run with its starting state and the joint actions sent to the environment at each step."""
	actions_str = '\n'.join(['step %d: %s' % (step + 1, ', '.join(actions)) for step, actions in enumerate(joint_actions)])
	logger.info('Run number %d starting state:\n%s\nRun number %d joint actions:\n%s' % (run_n + 1, start_state, run_n + 1, actions_str))


def is_deadlock(history: List, new_state: str, last_actions: Tuple) -> bool:
	
	if len(history) < 3:
		return False
	
	deadlock = True
	state_repitition = 0
	for state in history:
		if new_state == state:
			state_repitition += 1
	if state_repitition < 3:
		deadlock = False
	
	return deadlock


def coordinate_agents(env: TargetPursuitEnv, predict_task: str, actions: Tuple[int], n_tom_agents: int) -> Tuple[int]:
	
	objective = env.target
	hunter_pos = [env.agents[h_id].pos for h_id in env.hunter_ids]
	objective_adj = env.adj_pos(env.agents[objective].pos)
	
	if sum([pos in objective_adj for pos in hunter_pos]) >= env.n_catch:
		if predict_task == str(objective):
			return tuple([Action.STAY] * env.n_hunters)
		else:
			return actions
	
	else:
		leader_pos = hunter_pos[LEADER_ID]
		lead_direction = ActionDirection[Action(actions[LEADER_ID]).name].value
		next_lead_pos = (leader_pos[0] + lead_direction[0], leader_pos[1] + lead_direction[1])
		tom_pos = []
		tom_directions = []
		next_tom_pos = []
		for idx in range(n_tom_agents):
			tom_pos.append(hunter_pos[TOM_ID + idx])
			tom_directions.append(ActionDirection[Action(actions[TOM_ID + idx]).name].value)
			next_tom_pos.append((tom_pos[-1][0] + tom_directions[-1][0], tom_pos[-1][1] + tom_directions[-1][1]))
			
		coord_acts = actions
		for idx in range(n_tom_agents):
			if next_tom_pos[idx] == next_lead_pos or (idx > 0 and next_tom_pos[idx] == next_tom_pos[idx - 1]):
				coord_acts = coord_acts[:TOM_ID + idx] + (Action.STAY.value, ) + coord_acts[TOM_ID + idx + 1:]
				
		return coord_acts
	

def find_prey_model(model_names: List[str], n_preys: int) -> str:
	"""<n>-preys_single_model.model, else the first model whose name starts with '<n>-preys' (the old lookup matched '1' in '10-preys')."""
	exact = '%d-preys%s.model' % (n_preys, MODEL_SUFFIX)
	if exact in model_names:
		return exact
	for name in sorted(model_names):
		if name.startswith('%d-preys' % n_preys):
			return name
	return ''


def team_models(test_mode: int, optim_models: Dict, leg_models: Dict) -> Tuple[Dict, Dict, Dict]:
	"""(leader goal models, ToM goal models, ToM sample models) for a team composition mode."""
	if test_mode == 0:
		return optim_models, optim_models, optim_models
	elif test_mode == 1:
		return optim_models, leg_models, optim_models
	elif test_mode == 2:
		return leg_models, optim_models, leg_models
	return leg_models, leg_models, leg_models


def make_agents(test_mode: int, optim_models: Dict, leg_models: Dict, n_tom_hunters: int, rng_seed: int) -> Tuple[Agent, List[TomAgent]]:
	"""Leader and ToM followers for a team composition mode."""
	leader_models, tom_goal_models, tom_sample_models = team_models(test_mode, optim_models, leg_models)
	return (Agent(LEADER_ID, leader_models, rng_seed),
	        [TomAgent(TOM_ID + idx, tom_goal_models, tom_sample_models, rng_seed, 1) for idx in range(n_tom_hunters)])


def set_agent_models(test_mode: int, leader_agent: Agent, tom_agents: List[TomAgent], optim_models: Dict, leg_models: Dict) -> None:
	"""Swap the decision models of the team (after a capture)."""
	leader_models, tom_goal_models, tom_sample_models = team_models(test_mode, optim_models, leg_models)
	leader_agent.goal_models = leader_models
	for tom_agent in tom_agents:
		tom_agent.goal_models = tom_goal_models
		tom_agent.sample_models = tom_sample_models


def load_models(logger: logging.Logger, opt_models_dir: Path, leg_models_dir: Path, n_hunters: int, prey_type: str, n_preys_alive: int, num_layers: int, act_function: Callable,
                layer_sizes: List[int], gamma: float, use_cnn: bool, use_dueling: bool, use_ddqn: bool, cnn_shape: Tuple, cnn_properties: List = None) -> Tuple[Dict, Dict]:
	optim_models = {}
	leg_models = {}
	try:
		opt_model_names = [fname.name for fname in (opt_models_dir / ('%d-hunters' % n_hunters) / ('%s-prey' % prey_type) / 'best').iterdir() if fname.is_file() and fname.suffix == '.model']
		leg_model_names = [fname.name for fname in (leg_models_dir / ('%d-hunters' % n_hunters) / ('%s-prey' % prey_type) / 'best').iterdir() if fname.is_file() and fname.suffix == '.model']
		# Find the optimal model name for the food location
		logger.info('Loading optimal model')
		model_name = find_prey_model(opt_model_names, n_preys_alive)
		assert model_name != '', 'Optimal model for %d preys not found' % n_preys_alive
		logger.info('Found model for %d preys alive: %s' % (n_preys_alive, model_name))
		opt_dqn = DQNetwork(len(Action), num_layers, act_function, layer_sizes, gamma, use_dueling, use_ddqn, use_cnn, cnn_properties)
		opt_dqn.load_model(model_name, opt_models_dir / ('%d-hunters' % n_hunters) / ('%s-prey' % prey_type)  / 'best', logger, cnn_shape, True)
		optim_models['p%d' % n_preys_alive] = opt_dqn
		
		# Find the legible model name for the food location
		logger.info('Loading legible model')
		model_name = find_prey_model(leg_model_names, n_preys_alive)
		assert model_name != '', 'Legible model for %d preys not found' % n_preys_alive
		logger.info('Found model for %d preys alive: %s' % (n_preys_alive, model_name))
		leg_dqn = DQNetwork(len(Action), num_layers, act_function, layer_sizes, gamma, use_dueling, use_ddqn, use_cnn, cnn_properties)
		leg_dqn.load_model(model_name, leg_models_dir / ('%d-hunters' % n_hunters) / ('%s-prey' % prey_type) / 'best', logger, cnn_shape, True)
		leg_models['p%d' % n_preys_alive] = leg_dqn
		
		return optim_models, leg_models
	
	except (AssertionError, FileNotFoundError) as e:
		logger.error(e)
		return {}, {}


def run_test_iteration(start_optim_models: Dict, start_leg_models: Dict, logger: logging.Logger, test_mode: int, run_n: int, hunters: List[Tuple[str, int]], preys: List[Tuple[str, int]],
					   field_dims: Tuple[int, int], player_sight: int, prey_ids: List[str], prey_type: str, require_catch: bool, catch_reward: float, max_steps: int, rng_seed: int,
					   use_render: bool, use_cnn: bool, opt_models_dir: Path, leg_models_dir: Path, gamma: float, num_layers: int, act_function: Callable, layer_sizes: List[int],
                       use_dueling: bool, use_ddqn: bool, cnn_properties: List = None) -> Dict:
	
	# Initialize the agents for the interaction
	n_hunters = len(hunters)
	n_tom_hunters = n_hunters - 1
	n_preys = len(preys)
	if test_mode == 0:
		leader_agent = Agent(LEADER_ID, start_optim_models, rng_seed)
		tom_agents = [TomAgent(TOM_ID + idx, start_optim_models, start_optim_models, rng_seed, 1) for idx in range(n_tom_hunters)]
	elif test_mode == 1:
		leader_agent = Agent(LEADER_ID, start_optim_models, rng_seed)
		tom_agents = [TomAgent(TOM_ID + idx, start_leg_models, start_optim_models, rng_seed, 1) for idx in range(n_tom_hunters)]
	elif test_mode == 2:
		leader_agent = Agent(LEADER_ID, start_leg_models, rng_seed)
		tom_agents = [TomAgent(TOM_ID + idx, start_optim_models, start_leg_models, rng_seed, 1) for idx in range(n_tom_hunters)]
	else:
		leader_agent = Agent(LEADER_ID, start_leg_models, rng_seed)
		tom_agents = [TomAgent(TOM_ID + idx, start_leg_models, start_leg_models, rng_seed, 1) for idx in range(n_tom_hunters)]
	
	env = TargetPursuitEnv(hunters, preys, field_dims, player_sight, prey_ids[0], require_catch, max_steps, use_layer_obs=True, agent_centered=True, catch_reward=catch_reward)
	env.seed(rng_seed)
	it_results = {}
	rng_gen = np.random.default_rng(rng_seed)
	
	# Setup agents for test
	preys_left = prey_ids.copy()
	task = preys_left.pop(rng_gen.integers(n_preys))
	tasks = prey_ids.copy()
	tasks.sort()
	leader_agent.init_interaction(tasks)
	for idx in range(n_tom_hunters):
		tom_agents[idx].init_interaction(tasks)
	prey_agents = {}
	for i, prey_id in enumerate(prey_ids):
		if prey_type == 'random':
			prey_agents[prey_id] = RandomPrey(prey_id, 2, 0, rng_seed + i)
		elif prey_type == 'greedy':
			prey_agents[prey_id] = GreedyPrey(prey_id, 2, 0, rng_seed + i)
		else:
			prey_agents[prey_id] = PreyAgent(prey_id, 2, 0, rng_seed + i)
	
	# Setup environment for test
	env.reset_init_pos()
	env.target = task
	if isinstance(env.observation_space, MultiBinary):
		obs_space = MultiBinary([*env.observation_space.shape[1:]])
	else:
		obs_space = env.observation_space[0]
	cnn_shape = (0,) if not use_cnn else (*obs_space.shape[1:], obs_space.shape[0])
	n_preys_alive = n_preys
	obs, *_ = env.reset()
	
	# print(cnn_shape)
	recent_states = [''.join([''.join(str(x) for x in env.agents[a_id].pos) for a_id in env.agents.keys() if env.agents[a_id].alive])]
	if use_cnn:
		leader_obs = obs[0].reshape((1, *cnn_shape))
		leader_sample = [env.make_target_grid_obs(prey)[LEADER_ID].reshape((1, *cnn_shape)) for prey in env.prey_alive_ids]
		tom_obs = [[env.make_target_grid_obs(prey)[idx + 1].reshape((1, *cnn_shape)) for prey in env.prey_alive_ids if prey == tom_agents[idx].predict_task][0] for idx in range(n_tom_hunters)]
	else:
		leader_obs = obs[0]
		leader_sample = [env.make_target_grid_obs(prey)[LEADER_ID] for prey in env.prey_alive_ids]
		tom_obs = [[env.make_target_grid_obs(prey)[idx + 1] for prey in env.prey_alive_ids if prey == tom_agents[idx].predict_task][0] for idx in range(n_tom_hunters)]
	actions = (leader_agent.action(leader_obs, (leader_sample, Action.STAY), CONF, logger, 'p%d' % n_preys_alive),
	           *[tom_agents[idx].action(tom_obs[idx], (leader_sample, Action.STAY), CONF, logger, 'p%d' % n_preys_alive) for idx in range(n_tom_hunters)])
					
	for prey_id in env.prey_alive_ids:
		actions += (prey_agents[prey_id].act(env), )
	
	timeout = False
	n_steps = 0
	n_pred_steps = []
	steps_capture = []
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
	while n_preys_alive > 1 and not timeout:
		predicted_objectives = ','.join(['%s for tom agent %d' % (tom_agents[idx].predict_task, tom_agents[idx].agent_id) for idx in range(n_tom_hunters)])
		logger.info('Run number %d, step %d: remaining %d preys, predicted objective %s and real objective %s from ' % (run_n + 1, n_steps + 1, env.n_preys_alive,
																														predicted_objectives, task) + ', '.join(env.prey_alive_ids))
		n_steps += 1
		if use_cnn:
			last_leader_sample = ([env.make_target_grid_obs(prey)[LEADER_ID].reshape((1, *cnn_shape)) for prey in env.prey_alive_ids].copy(), actions[LEADER_ID])
		else:
			last_leader_sample = ([env.make_target_grid_obs(prey)[LEADER_ID] for prey in env.prey_alive_ids].copy(), actions[LEADER_ID])
		
		if any([task != tom_agents[idx].predict_task for idx in range(n_tom_hunters)]):
			later_error = n_steps
			n_errors += 1
		logger.info('Actions: %s' % ', '.join([str(Action(action).name) for action in actions]))
		# Hunter and prey actions
		joint_actions.append(tuple(Action(action).name for action in actions))
		obs, _, _, timeout, _ = env.step(actions)
		if use_render:
			env.render()
		
		if timeout:
			n_pred_steps += [later_error - later_food_step]
			pred_errors += [n_errors]
			steps_capture += [n_steps - later_food_step]
			break
		
		elif env.n_preys_alive < n_preys_alive:
			n_preys_alive = env.n_preys_alive
			n_pred_steps += [later_error - later_food_step]
			pred_errors += [n_errors]
			steps_capture += [n_steps - later_food_step]
			later_food_step = n_steps
			later_error = n_steps
			n_errors = 0
			
			if env.n_preys_alive > 0:
				# Update tasks remaining and samples
				tasks = env.prey_alive_ids.copy()
				tasks.sort()
				for idx in range(n_tom_hunters):
					tom_agents[idx].init_interaction(tasks)
				if use_cnn:
					last_leader_sample = ([env.make_target_grid_obs(prey)[LEADER_ID].reshape((1, *cnn_shape)) for prey in env.prey_alive_ids].copy(), Action.STAY)
				else:
					last_leader_sample = ([env.make_target_grid_obs(prey)[LEADER_ID] for prey in env.prey_alive_ids].copy(), Action.STAY)
				recent_states = []
				
				# Update decision models
				optim_models, leg_models = load_models(logger, opt_models_dir, leg_models_dir, n_hunters, prey_type, n_preys_alive, num_layers, act_function, layer_sizes,
				                                       gamma, use_cnn, use_dueling, use_ddqn, cnn_shape, cnn_properties)
				if test_mode == 0:
					leader_agent.goal_models = optim_models
					for idx in range(n_tom_hunters):
						tom_agents[idx].goal_models = optim_models
						tom_agents[idx].sample_models = optim_models
				elif test_mode == 1:
					leader_agent.goal_models = optim_models
					for idx in range(n_tom_hunters):
						tom_agents[idx].goal_models = leg_models
						tom_agents[idx].sample_models = optim_models
				elif test_mode == 2:
					leader_agent.goal_models = leg_models
					for idx in range(n_tom_hunters):
						tom_agents[idx].goal_models = optim_models
						tom_agents[idx].sample_models = leg_models
				else:
					leader_agent.goal_models = leg_models
					for idx in range(n_tom_hunters):
						tom_agents[idx].goal_models = leg_models
						tom_agents[idx].sample_models = leg_models
				
				# Get next objective
				preys_left = env.prey_alive_ids.copy()
				task = preys_left.pop(rng_gen.integers(n_preys_alive))
				env.target = task
		logger.info(env.get_env_log())
		
		# Update leader and ToM agents' observations
		logger.info('Preys alive: %s' % ', '.join([str(prey) for prey in env.prey_alive_ids]))
		if use_cnn:
			leader_obs = obs[0].reshape((1, *cnn_shape))
			for idx in range(n_tom_hunters):
				for prey in env.prey_alive_ids:
					if prey == tom_agents[idx].predict_task:
						tom_obs[idx] = env.make_target_grid_obs(prey)[idx + 1].reshape((1, *cnn_shape))
		else:
			leader_obs = obs[0]
			for idx in range(n_tom_hunters):
				for prey in env.prey_alive_ids:
					if prey == tom_agents[idx].predict_task:
						tom_obs[idx] = env.make_target_grid_obs(prey)[idx + 1].reshape((1, *cnn_shape))
		
		current_state = ''.join([''.join(str(x) for x in env.agents[a_id].pos) for a_id in env.agents.keys() if env.agents[a_id].alive])
		if is_deadlock(recent_states, current_state, actions):
			logger.info('Deadlock detected at step %d in state %s, executing sub-action' % (n_steps, current_state))
			n_deadlocks += 1
			if current_state not in deadlock_states:
				deadlock_states.append(current_state)
			act_try += 1
			actions = (leader_agent.sub_acting(leader_obs, logger, act_try - 1, last_leader_sample, CONF, 'p%d' % n_preys_alive),
			           *[tom_agents[idx].sub_acting(tom_obs[idx], logger, act_try, last_leader_sample, CONF, 'p%d' % n_preys_alive) for idx in range(n_tom_hunters)])
			# actions = (leader_agent.action(leader_obs, last_leader_sample, CONF, logger, task), tom_agent.sub_acting(tom_obs, logger, act_try, last_leader_sample, CONF))
		else:
			act_try = 0
			actions = (leader_agent.action(leader_obs, last_leader_sample, CONF, logger, 'p%d' % n_preys_alive),
					   *[tom_agents[idx].action(tom_obs[idx], last_leader_sample, CONF, logger, 'p%d' % n_preys_alive) for idx in range(n_tom_hunters)])
		
		actions = coordinate_agents(env, [tom_agents[idx].predict_task for idx in range(n_tom_hunters)], actions, n_tom_hunters)
		for prey_id in env.prey_ids:
			actions += (prey_agents[prey_id].act(env) if prey_id in env.prey_alive_ids else Action.STAY.value, )
		
		recent_states.append(current_state)
		if len(recent_states) > DEADLOCK_HIST_SIZE:
			recent_states.pop(0)
	
	env.close()
	logger.info('Run Over!!')
	log_run_summary(logger, run_n, start_state, joint_actions)
	it_results['n_steps'] = n_steps
	it_results['pred_steps'] = n_pred_steps
	it_results['avg_pred_steps'] = np.mean(n_pred_steps) if len(n_pred_steps) > 0 else 0
	it_results['preys_captured'] = n_preys - n_preys_alive
	it_results['steps_capture'] = steps_capture
	it_results['deadlocks'] = n_deadlocks
	it_results['pred_errors'] = pred_errors
	it_results['avg_pred_errors'] = np.mean(pred_errors) if len(pred_errors) > 0 else 0
	
	return it_results


def coordinate_agents_jax(state, prey_ids: List[str], predict_tasks: List[str], actions: Tuple[int, ...], n_tom_agents: int, n_catch: int) -> Tuple[int, ...]:
	"""
	coordinate_agents for PursuitJax states: every hunter stays when enough hunters surround the target and all followers predict it;
	otherwise a follower that would move onto the leader's (or the previous follower's) next cell stays.
	"""
	hunter_pos = np.asarray(state.hunter_pos)
	target = int(state.target)
	target_pos = np.asarray(state.prey_pos)[target]
	n_adjacent = int(np.sum(np.abs(hunter_pos - target_pos).sum(axis=-1) == 1))
	if n_adjacent >= n_catch:
		if all([task == prey_ids[target] for task in predict_tasks]):
			return tuple([int(JaxAction.STAY)] * len(actions))
		return actions

	next_pos = hunter_pos + JAX_ACTION_DELTAS[np.asarray(actions, dtype=np.int32)]
	coord_acts = list(actions)
	for idx in range(n_tom_agents):
		h_idx = TOM_ID + idx
		if np.array_equal(next_pos[h_idx], next_pos[LEADER_ID]) or (idx > 0 and np.array_equal(next_pos[h_idx], next_pos[h_idx - 1])):
			coord_acts[h_idx] = int(JaxAction.STAY)
	return tuple(coord_acts)


def jax_state_str(state) -> str:
	"""Positions of the hunters and live preys, for deadlock detection."""
	alive = np.asarray(state.prey_alive)
	positions = list(np.asarray(state.hunter_pos)) + [pos for pos, live in zip(np.asarray(state.prey_pos), alive) if live]
	return ''.join([''.join(str(x) for x in pos) for pos in positions])


def run_test_iteration_jax(start_optim_models: Dict, start_leg_models: Dict, logger: logging.Logger, test_mode: int, run_n: int, n_hunters: int, prey_ids: List[str],
                           prey_type: str, field_dims: Tuple[int, int], player_sight: int, require_catch: int, catch_reward: float, max_steps: int, rng_seed: int,
                           use_cnn: bool, opt_models_dir: Path, leg_models_dir: Path, gamma: float, num_layers: int, act_function: Callable, layer_sizes: List[int],
                           use_dueling: bool, use_ddqn: bool, cnn_properties: List = None) -> Dict:
	"""
	run_test_iteration with the PursuitJax environment, for models trained with train_pursuit_{single,legible}_dqn_jax.py. The leader acts
	on its observation of the true target; the ToM followers act on their observation of the prey they predict and infer the target
	from the leader's observations of each live prey (goal_obs). Preys follow their policies inside step. A new target is drawn when
	the current one is caught (PursuitJax can also catch other preys), and the decision models switch to the ones trained with the
	number of preys still alive.
	"""
	n_tom_hunters = n_hunters - 1
	n_preys = len(prey_ids)
	leader_agent, tom_agents = make_agents(test_mode, start_optim_models, start_leg_models, n_tom_hunters, rng_seed)

	env = PursuitJax(n_hunters, [prey_type] * n_preys, field_dims, player_sight, require_catch, max_steps, catch_reward, grid_observation=use_cnn)
	cnn_shape = env.obs_shape if use_cnn else (0,)
	step_fn = jax.jit(env.step)
	goal_obs_fn = jax.jit(env.goal_obs)
	key = jax.random.PRNGKey(rng_seed)
	rng_gen = np.random.default_rng(rng_seed)
	it_results = {}

	def hunter_obs(state, prey_id: str, h_idx: int) -> np.ndarray:
		"""Observation of hunter h_idx with prey_id as the target, with a batch dimension for the agents' models."""
		return np.asarray(goal_obs_fn(state, prey_ids.index(prey_id)))[h_idx][None]

	def leader_sample_obs(state, tasks: List[str]) -> List[np.ndarray]:
		"""The leader's observation for each task, in the order of the followers' task list (TomAgent.sample_probability)."""
		return [hunter_obs(state, prey_id, LEADER_ID) for prey_id in tasks]

	# Setup agents and environment for the test
	preys_left = prey_ids.copy()
	task = preys_left.pop(rng_gen.integers(n_preys))
	tasks = sorted(prey_ids)
	leader_agent.init_interaction(tasks)
	for idx in range(n_tom_hunters):
		tom_agents[idx].init_interaction(tasks)
	key, key_reset = jax.random.split(key)
	obs, state = env.reset(key_reset, prey_ids.index(task))
	n_preys_alive = n_preys
	model_task = 'p%d' % n_preys_alive

	recent_states = [jax_state_str(state)]
	leader_obs = np.asarray(obs)[LEADER_ID][None]
	leader_sample = leader_sample_obs(state, tasks)
	tom_obs = [hunter_obs(state, tom_agents[idx].predict_task, TOM_ID + idx) for idx in range(n_tom_hunters)]
	actions = (leader_agent.action(leader_obs, (leader_sample, int(JaxAction.STAY)), CONF, logger, model_task),
	           *[tom_agents[idx].action(tom_obs[idx], (leader_sample, int(JaxAction.STAY)), CONF, logger, model_task) for idx in range(n_tom_hunters)])

	timeout = False
	n_steps = 0
	n_pred_steps = []
	steps_capture = []
	deadlock_states = []
	n_deadlocks = 0
	act_try = 0
	later_error = 0
	later_food_step = 0
	n_errors = 0                # steps of the current objective in which a follower predicted the wrong objective
	pred_errors = []            # n_errors of each objective
	joint_actions = []

	logger.info('Started run number %d:' % (run_n + 1))
	start_state = 'Target: %s\n%s' % (task, env.render_text(state))
	logger.info(start_state)
	while n_preys_alive > 1 and not timeout:
		predicted_objectives = ','.join(['%s for tom agent %d' % (tom_agents[idx].predict_task, tom_agents[idx].agent_id) for idx in range(n_tom_hunters)])
		logger.info('Run number %d, step %d: remaining %d preys, predicted objective %s and real objective %s from ' % (run_n + 1, n_steps + 1, n_preys_alive,
		                                                                                                                predicted_objectives, task) + ', '.join(tasks))
		n_steps += 1
		last_leader_sample = (leader_sample_obs(state, tasks), actions[LEADER_ID])
		if any([task != tom_agents[idx].predict_task for idx in range(n_tom_hunters)]):
			later_error = n_steps
			n_errors += 1
		logger.info('Actions: %s' % ', '.join([JaxAction(action).name for action in actions]))
		key, key_step = jax.random.split(key)
		# Hunter actions; the preys move by their policies inside step
		joint_actions.append(tuple(JaxAction(action).name for action in actions))
		obs, state, _, _, timeout = step_fn(key_step, state, jnp.asarray(actions, dtype=jnp.int32))
		timeout = bool(timeout)
		prey_alive = np.asarray(state.prey_alive)

		if timeout:
			n_pred_steps += [later_error - later_food_step]
			pred_errors += [n_errors]
			steps_capture += [n_steps - later_food_step]
			break

		elif int(prey_alive.sum()) < n_preys_alive:
			n_preys_alive = int(prey_alive.sum())
			n_pred_steps += [later_error - later_food_step]
			pred_errors += [n_errors]
			steps_capture += [n_steps - later_food_step]
			later_food_step = n_steps
			later_error = n_steps
			n_errors = 0

			if n_preys_alive > 0:
				# Update tasks remaining and samples
				alive_ids = [prey_id for prey_id, alive in zip(prey_ids, prey_alive) if alive]
				tasks = sorted(alive_ids)
				for idx in range(n_tom_hunters):
					tom_agents[idx].init_interaction(tasks)
				recent_states = []

				# Update decision models
				optim_models, leg_models = load_models(logger, opt_models_dir, leg_models_dir, n_hunters, prey_type, n_preys_alive, num_layers, act_function, layer_sizes,
				                                       gamma, use_cnn, use_dueling, use_ddqn, cnn_shape, cnn_properties)
				if not optim_models or not leg_models:
					logger.error('Could not load the models for %d preys, ending the run' % n_preys_alive)
					break
				set_agent_models(test_mode, leader_agent, tom_agents, optim_models, leg_models)
				model_task = 'p%d' % n_preys_alive

				# Get next objective when the target was caught
				if not prey_alive[prey_ids.index(task)]:
					preys_left = alive_ids.copy()
					task = preys_left.pop(rng_gen.integers(n_preys_alive))
					state = state.replace(target=jnp.int32(prey_ids.index(task)))
					obs = goal_obs_fn(state, state.target)
				last_leader_sample = (leader_sample_obs(state, tasks), int(JaxAction.STAY))
		logger.info('Target: %s\n%s' % (task, env.render_text(state)))

		# Update leader and ToM agents' observations
		leader_obs = np.asarray(obs)[LEADER_ID][None]
		tom_obs = [hunter_obs(state, tom_agents[idx].predict_task, TOM_ID + idx) for idx in range(n_tom_hunters)]

		current_state = jax_state_str(state)
		if is_deadlock(recent_states, current_state, actions):
			logger.info('Deadlock detected at step %d in state %s, executing sub-action' % (n_steps, current_state))
			n_deadlocks += 1
			if current_state not in deadlock_states:
				deadlock_states.append(current_state)
			act_try += 1
			actions = (leader_agent.sub_acting(leader_obs, logger, act_try - 1, last_leader_sample, CONF, model_task),
			           *[tom_agents[idx].sub_acting(tom_obs[idx], logger, act_try, last_leader_sample, CONF, model_task) for idx in range(n_tom_hunters)])
		else:
			act_try = 0
			actions = (leader_agent.action(leader_obs, last_leader_sample, CONF, logger, model_task),
			           *[tom_agents[idx].action(tom_obs[idx], last_leader_sample, CONF, logger, model_task) for idx in range(n_tom_hunters)])

		actions = coordinate_agents_jax(state, prey_ids, [tom_agents[idx].predict_task for idx in range(n_tom_hunters)], actions, n_tom_hunters, env.n_catch)

		recent_states.append(current_state)
		if len(recent_states) > DEADLOCK_HIST_SIZE:
			recent_states.pop(0)

	logger.info('Run Over!!')
	log_run_summary(logger, run_n, start_state, joint_actions)
	it_results['n_steps'] = n_steps
	it_results['pred_steps'] = n_pred_steps
	it_results['avg_pred_steps'] = np.mean(n_pred_steps) if len(n_pred_steps) > 0 else 0
	it_results['preys_captured'] = n_preys - n_preys_alive
	it_results['steps_capture'] = steps_capture
	it_results['deadlocks'] = n_deadlocks
	it_results['pred_errors'] = pred_errors
	it_results['avg_pred_errors'] = np.mean(pred_errors) if len(pred_errors) > 0 else 0

	return it_results


def parallel_worker_init() -> None:
	"""Parallel test workers run on CPU: a GPU memory pool per worker would not fit on the device."""
	os.environ['JAX_PLATFORMS'] = 'cpu'


def worker_logger(logger_name: str, log_file: str) -> logging.Logger:
	"""The test logger inside a spawned worker, appending to the log file of the main process."""
	logger = logging.getLogger(logger_name)
	if not logger.handlers:
		logger.setLevel(logging.INFO)
		file_handler = logging.FileHandler(log_file)
		file_handler.setFormatter(logging.Formatter('%(name)s %(asctime)s %(levelname)s:\t%(message)s'))
		file_handler.setLevel(logging.INFO)
		logger.addHandler(file_handler)
	return logger


def parallel_test_run(run_fn: Callable, load_kwds: Dict, run_kwds: Dict, act_name: str, logger_name: str, log_file: str) -> Dict:
	"""
	One test run in a spawned worker. Models, loggers and the activation function cannot be pickled, so the worker rebuilds the
	logger, resolves the activation by name in jax.nn and loads its own models; load_kwds and run_kwds hold the other arguments.
	"""
	logger = worker_logger(logger_name, log_file)
	act_function = getattr(jax.nn, act_name)
	optim_models, leg_models = load_models(logger, act_function=act_function, **load_kwds)
	if not optim_models or not leg_models:
		raise RuntimeError('Could not load the optimal and legible models in run %d' % run_kwds['run_n'])
	return run_fn(optim_models, leg_models, logger, act_function=act_function, **run_kwds)


def run_parallel(run_fn: Callable, load_kwds: Dict, runs_kwds: Dict[int, Dict], act_function: Callable, logger: logging.Logger) -> Dict[int, Dict]:
	"""Run the tests in runs_kwds (test number -> run_fn arguments) in a pool of spawned workers; JAX is not safe to fork."""
	log_file = next(handler.baseFilename for handler in logger.handlers if isinstance(handler, logging.FileHandler))
	n_procs = max(1, min(len(runs_kwds), int(0.75 * mp.cpu_count())))
	with mp.get_context('spawn').Pool(n_procs, initializer=parallel_worker_init) as pool:
		pool_results = {run: pool.apply_async(parallel_test_run, args=(run_fn, load_kwds, run_kwds, act_function.__name__, logger.name, log_file))
		                for run, run_kwds in runs_kwds.items()}
		return {run: pool_result.get() for run, pool_result in pool_results.items()}


def eval_legibility(n_runs: int, test_mode: int, logger: logging.Logger, opt_models_dir: Path, leg_models_dir: Path, field_dims: Tuple[int, int], hunters: List[Tuple[str, int]],
                    preys: List[Tuple[str, int]], player_sight: int, prey_ids: List[str], prey_type: str, require_catch: int, catch_reward: float, max_steps: int, gamma: float,
                    num_layers: int, act_function: Callable, layer_sizes: List[int], use_cnn: bool, use_dueling: bool, use_ddqn: bool, data_dir: Path,
                    cnn_properties: List = None, run_paralell: bool = False, use_render: bool = False, start_run: int = 0, use_jax: bool = False):
	
	n_hunters = len(hunters)
	if use_jax:
		# Grid observations are channels-last, so the observation shape is the CNN input shape; vector models infer their input size
		jax_env = PursuitJax(n_hunters, [prey_type] * len(prey_ids), field_dims, player_sight, require_catch, max_steps, catch_reward, grid_observation=use_cnn)
		cnn_shape = jax_env.obs_shape if use_cnn else (0,)
		n_preys = jax_env.n_preys
	else:
		env = TargetPursuitEnv(hunters, preys, field_dims, player_sight, prey_ids[0], require_catch, max_steps, use_layer_obs=True, agent_centered=True, catch_reward=catch_reward)
		if isinstance(env.observation_space, MultiBinary):
			obs_space = MultiBinary([*env.observation_space.shape[1:]])
		else:
			obs_space = env.observation_space[0]
		cnn_shape = (0,) if not use_cnn else (*obs_space.shape[1:], obs_space.shape[0])
		n_hunters, n_preys = env.n_hunters, env.n_preys
	
	load_kwds = dict(opt_models_dir=opt_models_dir, leg_models_dir=leg_models_dir, n_hunters=n_hunters, prey_type=prey_type, n_preys_alive=n_preys,
	                 num_layers=num_layers, layer_sizes=layer_sizes, gamma=gamma, use_cnn=use_cnn, use_dueling=use_dueling, use_ddqn=use_ddqn, cnn_shape=cnn_shape,
	                 cnn_properties=cnn_properties)
	optim_models, leg_models = load_models(logger, act_function=act_function, **load_kwds)
	if not optim_models or not leg_models:
		logger.error('Could not load the optimal and legible models, exiting')
		return
	
	def run_kwds(run: int) -> Dict:
		"""Arguments of the run function other than the models, the logger and the activation function."""
		kwds = dict(test_mode=test_mode, run_n=run, field_dims=field_dims, player_sight=player_sight, prey_type=prey_type, require_catch=require_catch,
		            catch_reward=catch_reward, max_steps=max_steps, rng_seed=RNG_SEED + run, use_cnn=use_cnn, opt_models_dir=opt_models_dir,
		            leg_models_dir=leg_models_dir, gamma=gamma, num_layers=num_layers, layer_sizes=layer_sizes, use_dueling=use_dueling, use_ddqn=use_ddqn,
		            cnn_properties=cnn_properties)
		if use_jax:
			kwds.update(n_hunters=n_hunters, prey_ids=prey_ids)
		else:
			kwds.update(hunters=hunters, preys=preys, prey_ids=prey_ids, use_render=use_render)
		return kwds
	
	run_iteration = run_test_iteration_jax if use_jax else run_test_iteration
	results_dir = data_dir / 'performances' / 'pursuit'
	# Results of the JAX models go to their own files
	results_name = 'test_mode-%d_field_%d-%d_hunters-%d_%s-prey%s' % (test_mode, field_dims[0], field_dims[1], n_hunters, prey_type, '_jax' if use_jax else '')
	if run_paralell:
		results = run_parallel(run_iteration, load_kwds, {run: run_kwds(run) for run in range(start_run, n_runs)}, act_function, logger)
		if start_run < 1:
			write_results_file(results_dir, results_name, results, logger)

		else:
			for run in sorted(results):
				append_results_file(results_dir, results_name, results[run], logger, run)

		for run in sorted(results):
			logger.info('Run %d results: ' % run + str(results[run]))

	else:
		for run in range(start_run, n_runs):
			results = run_iteration(optim_models, leg_models, logger, act_function=act_function, **run_kwds(run))

			if run < 1:
				write_results_file(results_dir, results_name, {run: results}, logger)

			else:
				append_results_file(results_dir, results_name, results, logger, run)

			logger.info('Run %d results: ' % run + str(results))


def main():
	
	parser = argparse.ArgumentParser(description='Testing level based foraging with different legible agent configurations.')
	
	# Test configuration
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
	
	# Environment configuration
	parser.add_argument('--catch-reward', dest='catch_reward', type=float, required=False, default=5.0, help='Catch reward for catching a prey')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--hunter-classes', dest='hunter_class', type=int, required=True, help='Class of agent to use for the hunters')
	parser.add_argument('--hunter-ids', dest='hunter_ids', type=str, nargs='+', required=True, help='List with the hunter ids in the environment')
	parser.add_argument('--n-hunters-catch', dest='require_catch', type=int, required=True, help='Minimum number of hunters required to catch a prey')
	parser.add_argument('--prey-ids', dest='prey_ids', type=str, nargs='+', required=True, help='List with the prey ids in the environment')
	parser.add_argument('--prey-type', dest='prey_type', type=str, required=True, choices=['idle', 'greedy', 'random'],
						help='Type of prey in the environment, possible types: idle, greedy or random')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps an episode can to take')
	
	# Agent configuration
	parser.add_argument('--n-leg-agents', dest='n_leg_agents', type=int, default=1, help='Number of legible agents in the environment')
	parser.add_argument('--architecture', dest='architecture', type=str, required=True, help='DQN architecture to use from the architectures yaml')
	parser.add_argument('--gamma', dest='gamma', type=float, required=False, default=0.99, help='Discount factor for agent\'s future rewards')
	parser.add_argument('--cnn', dest='use_cnn', action='store_true', help='Flag that signals the use of a CNN as entry for the DQN architecture')
	parser.add_argument('--dueling', dest='dueling_dqn', action='store_true', help='Flag that signals the use of a Dueling DQN architecture')
	parser.add_argument('--ddqn', dest='use_ddqn', action='store_true', help='Flag that signals the use of a Double DQN')
	parser.add_argument('--vdn', dest='use_vdn', action='store_true', help='Flag that signals the use of a VDN DQN architecture')
	parser.add_argument('--jax', dest='use_jax', action='store_true',
	                    help='Evaluate the models of the JAX trainers (models/pursuit_{single,legible}[_vdn]_dqn_jax/) in the PursuitJax environment; '
	                         'needs --cnn and saves the results with a "_jax" suffix')
	
	args = parser.parse_args()
	
	# Test parameter
	mode = args.mode
	n_runs = args.nruns
	use_render = args.render
	use_paralell = args.paralell
	use_gpu = args.gpu
	start_run = args.start_run
	
	# Environment parameters
	hunter_ids = args.hunter_ids
	prey_ids = args.prey_ids
	field_lengths = args.field_lengths
	steps_episode = args.max_steps
	require_catch = args.require_catch
	hunter_class = args.hunter_class
	prey_type = args.prey_type
	catch_reward = args.catch_reward
	
	# Agents parameters
	n_leg_agents = args.n_leg_agents
	architecture = args.architecture
	gamma = args.gamma
	use_cnn = args.use_cnn
	use_dueling_dqn = args.dueling_dqn
	use_ddqn = args.use_ddqn
	use_vdn = args.use_vdn
	use_jax = args.use_jax
	if use_jax and not use_cnn:
		# Vector observations have one entry per prey, so they cannot feed the models trained with fewer preys used after each capture
		logging.error('[ARGS ERROR] --jax needs --cnn: vector observations change size with the number of preys. Exiting program')
		return
	
	os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = args.fraction
	if not use_gpu:
		jax.config.update('jax_platform_name', 'cpu')
	
	hunters = []
	preys = []
	n_hunters = len(hunter_ids)
	n_preys = len(prey_ids)
	for idx in range(n_hunters):
		hunters += [(hunter_ids[idx], hunter_class)]
	for idx in range(n_preys):
		preys += [(prey_ids[idx], PREY_TYPES[prey_type])]
	# print(gamma, initial_eps, final_eps, eps_decay, eps_type, warmup, learn_rate, target_learn_rate)
	field_dims = len(field_lengths)
	if 2 >= field_dims > 0:
		if field_dims == 1:
			field_size = (field_lengths[0], field_lengths[0])
			sight = field_lengths[0]
		else:
			field_size = (field_lengths[0], field_lengths[1])
			sight = max(field_lengths[0], field_lengths[1])
	else:
		logging.error('[ARGS ERROR] Field size must either be composed of only 1 or 2 arguments; %d were given. Exiting program' % field_dims)
		return
	
	now = datetime.now()
	home_dir = Path(__file__).parent.absolute().parent.absolute()
	log_dir = Path(args.logs_dir) if args.logs_dir != '' else home_dir / 'logs'
	data_dir = Path(args.data_dir) if args.data_dir != '' else home_dir / 'data'
	models_dir = Path(args.models_dir) if args.models_dir != '' else home_dir / 'models'
	jax_suffix = '_jax' if use_jax else ''
	log_filename = (('test_pursuit_coop_legibile%s_%dx%d-field_mode-%d_%d-hunters_%s-preys' % (jax_suffix, field_size[0], field_size[1], mode, n_hunters, prey_type)) +
	                '_' + now.strftime("%Y%m%d-%H%M%S"))
	leg_models_dir = models_dir / ('pursuit_legible%s_dqn%s' % ('_vdn' if use_vdn else '', jax_suffix)) / ('%dx%d-field' % (field_size[0], field_size[1]))
	opt_models_dir = models_dir / ('pursuit_single%s_dqn%s' % ('_vdn' if use_vdn else '', jax_suffix)) / ('%dx%d-field' % (field_size[0], field_size[1]))
	
	with open(data_dir / 'configs' / 'q_network_architectures.yaml') as architecture_file:
		arch_data = yaml.safe_load(architecture_file)
		if architecture in arch_data.keys():
			n_layers = arch_data[architecture]['n_layers']
			layer_sizes = arch_data[architecture]['layer_sizes']
			n_conv_layers = arch_data[architecture]['n_cnn_layers']
			cnn_size = arch_data[architecture]['cnn_size']
			cnn_kernel = [tuple(elem) for elem in arch_data[architecture]['cnn_kernel']]
			pool_window = [tuple(elem) for elem in arch_data[architecture]['pool_window']]
			cnn_properties = [n_conv_layers, cnn_size, cnn_kernel, pool_window]
	
	if len(logging.root.handlers) > 0:
		for handler in logging.root.handlers:
			logging.root.removeHandler(handler)
	
	logger = logging.getLogger('pursuit_coop_legible_mode_%d_%s_preys' % (mode, prey_type))
	logger.setLevel(logging.INFO)
	file_handler = logging.FileHandler(log_dir / (log_filename + '.log'))
	file_handler.setFormatter(logging.Formatter('%(name)s %(asctime)s %(levelname)s:\t%(message)s'))
	file_handler.setLevel(logging.INFO)
	logger.addHandler(file_handler)
	
	logger.info('Starting pursuit testing')
	eval_legibility(n_runs, mode, logger, opt_models_dir, leg_models_dir, field_size, hunters, preys, sight, prey_ids, prey_type, require_catch, catch_reward,
	                steps_episode, gamma, n_layers, relu, layer_sizes, use_cnn, use_dueling_dqn, use_ddqn, data_dir, cnn_properties, use_paralell, use_render, start_run,
	                use_jax=use_jax)
	
	return 0


if __name__ == '__main__':
	main()
