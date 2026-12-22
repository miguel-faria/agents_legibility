#! /usr/bin/env python

import numpy as np
import argparse
import jax
import logging
import jax.numpy as jnp

from functools import partial
from pathlib import Path
from typing import List, Tuple, Dict, Callable
from agents.agent import Agent
from agents.tom_agent import TomAgent
from utilities.tests.legible_collaboration import (LEADER_ID, TOM_ID, RNG_SEED, CONF, MODEL_SUFFIX, BEST_MODEL, add_agent_arguments, add_test_arguments, check_follower_models,
                                                   cnn_input_shape, field_size_and_sight, follower_suffix, is_deadlock, load_architecture, log_run_summary, make_team, make_test_logger,
                                                   resolve_dirs, run_tests, select_model_file, set_team_models, setup_jax, team_model_dirs,
                                                   timestamp, warn_if_best)
from dl_envs.pursuit.pursuit_env import TargetPursuitEnv, Action, ActionDirection
from dl_envs.pursuit.agents.random_prey import RandomPrey
from dl_envs.pursuit.agents.greedy_prey import GreedyPrey
from dl_envs.pursuit.agents.agent import Agent as PreyAgent
from dl_envs.pursuit_jax import PursuitJax, Action as JaxAction, ACTION_DELTAS as JAX_ACTION_DELTAS
from dl_algos.dqn import DQNetwork
from flax.linen import relu
from logging import Logger


DEADLOCK_HIST_SIZE = 15
PREY_TYPES = {'idle': 0, 'greedy': 1, 'random': 2}


class PursuitTomAgent(TomAgent):
	"""
	ToM follower for Pursuit. Its goal and sample models hold one decision model each (for the number of preys alive), so every candidate
	prey is evaluated with that model on the leader's observation of it: the leader samples are lists of observations in the order of the
	task list. The follower updates its inference at every step and then acts with the task it is given (the model key) or, without one,
	with its prediction.
	"""

	def _model_id(self) -> str:
		return next(iter(self._goal_models))

	def sample_probability(self, obs: List[jnp.ndarray], a: int, conf: float) -> jnp.ndarray:
		model = self._sample_models[self._model_id()]
		goals_likelihood = []
		for task_idx in range(self._n_tasks):
			q = jax.device_get(model.q_network.apply(model.online_state.params, obs[task_idx])[0])
			goals_likelihood += [jnp.exp(self._sign * conf * (q[a] - q.max())) / jnp.sum(jnp.exp(self._sign * conf * (q - q.max())))]
		return jnp.array(goals_likelihood)

	def get_actions(self, task_id: str, obs: jnp.ndarray, logger: Logger = None) -> int:
		return super().get_actions(self._model_id(), obs, logger)

	def action(self, obs: jnp.ndarray, sample: Tuple[List[jnp.ndarray], int], conf: float, logger: Logger, task: str = '') -> int:
		self._predict_task, _ = self.bayesian_task_inference(sample, conf, logger)
		return self.get_actions(self._predict_task if task == '' else task, obs)

	def sub_acting(self, obs: jnp.ndarray, logger: Logger, act_try: int, sample: Tuple[List[jnp.ndarray], int], conf: float, task: str = '') -> int:
		self._predict_task, _ = self.bayesian_task_inference(sample, conf, logger)
		return Agent.sub_acting(self, obs, logger, act_try, sample, conf, self._predict_task if task == '' else task)


# CSV column -> key in the results of a test run
RESULT_COLUMNS = {'num_steps': 'n_steps', 'pred_steps': 'pred_steps', 'average_pred_steps': 'avg_pred_steps', 'num_caught_foods': 'preys_captured',
                  'food_steps': 'steps_capture', 'num_deadlocks': 'deadlocks', 'pred_errors': 'pred_errors', 'average_pred_errors': 'avg_pred_errors'}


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


def prey_model_file(models_dir: Path, n_hunters: int, prey_type: str, n_preys_alive: int, model: str) -> Path:
	"""File of the model for a number of preys alive, from best/ or a training seed's runs."""
	return select_model_file(models_dir / ('%d-hunters' % n_hunters) / ('%s-prey' % prey_type), model, partial(find_prey_model, n_preys=n_preys_alive))


def load_models(logger: logging.Logger, leader_models_dir: Path, follower_models_dir: Path, n_hunters: int, prey_type: str, n_preys_alive: int, num_layers: int, act_function: Callable,
                layer_sizes: List[int], gamma: float, use_cnn: bool, use_dueling: bool, use_ddqn: bool, cnn_shape: Tuple, cnn_properties: List = None,
                follower_model: str = BEST_MODEL) -> Tuple[Dict, Dict]:
	"""Models of the leader (the best one) and of the followers (the best one, or a training seed's) for the number of preys alive."""
	def load_prey_model(models_dir: Path, model: str) -> Dict[str, DQNetwork]:
		model_file = prey_model_file(models_dir, n_hunters, prey_type, n_preys_alive, model)
		logger.info('Found model for %d preys alive: %s' % (n_preys_alive, model_file))
		dqn = DQNetwork(len(Action), num_layers, act_function, layer_sizes, gamma, use_dueling, use_ddqn, use_cnn, cnn_properties)
		dqn.load_model(model_file.name, model_file.parent, logger, cnn_shape, True)
		if model != BEST_MODEL:
			warn_if_best(model_file, models_dir / ('%d-hunters' % n_hunters) / ('%s-prey' % prey_type), logger)
		return {'p%d' % n_preys_alive: dqn}

	try:
		leader_models = load_prey_model(leader_models_dir, BEST_MODEL)
		if follower_models_dir == leader_models_dir and follower_model == BEST_MODEL:
			return leader_models, leader_models
		return leader_models, load_prey_model(follower_models_dir, follower_model)

	except FileNotFoundError as e:
		logger.error(e)
		return {}, {}


def run_test_iteration(start_leader_models: Dict, start_follower_models: Dict, logger: logging.Logger, run_n: int, hunters: List[Tuple[str, int]], preys: List[Tuple[str, int]],
					   field_dims: Tuple[int, int], player_sight: int, prey_ids: List[str], prey_type: str, require_catch: bool, catch_reward: float, max_steps: int, rng_seed: int,
					   use_render: bool, use_cnn: bool, leader_models_dir: Path, follower_models_dir: Path, gamma: float, num_layers: int, act_function: Callable, layer_sizes: List[int],
                       use_dueling: bool, use_ddqn: bool, cnn_properties: List = None, follower_model: str = BEST_MODEL) -> Dict:
	
	# Initialize the agents for the interaction
	n_hunters = len(hunters)
	n_tom_hunters = n_hunters - 1
	n_preys = len(preys)
	leader_agent, tom_agents = make_team(start_leader_models, start_follower_models, n_tom_hunters, rng_seed, PursuitTomAgent)
	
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
	cnn_shape = cnn_input_shape(env, use_cnn)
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
				leader_models, follower_models = load_models(logger, leader_models_dir, follower_models_dir, n_hunters, prey_type, n_preys_alive, num_layers, act_function, layer_sizes,
				                                             gamma, use_cnn, use_dueling, use_ddqn, cnn_shape, cnn_properties, follower_model)
				set_team_models(leader_agent, tom_agents, leader_models, follower_models)
				if follower_model == BEST_MODEL:
					# From the first capture on, the followers infer the target with the leader's models (in cross-play, always with their own)
					for tom_agent in tom_agents:
						tom_agent.sample_models = leader_models
				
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
			actions = (leader_agent.sub_acting(leader_obs, logger, act_try, last_leader_sample, CONF, 'p%d' % n_preys_alive),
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


def run_test_iteration_jax(start_leader_models: Dict, start_follower_models: Dict, logger: logging.Logger, run_n: int, n_hunters: int, prey_ids: List[str],
                           prey_type: str, field_dims: Tuple[int, int], player_sight: int, require_catch: int, catch_reward: float, max_steps: int, rng_seed: int,
                           use_cnn: bool, leader_models_dir: Path, follower_models_dir: Path, gamma: float, num_layers: int, act_function: Callable, layer_sizes: List[int],
                           use_dueling: bool, use_ddqn: bool, cnn_properties: List = None, follower_model: str = BEST_MODEL) -> Dict:
	"""
	run_test_iteration with the PursuitJax environment, for models trained with train_pursuit_{single,legible}_dqn_jax.py. The leader acts
	on its observation of the true target; the ToM followers act on their observation of the prey they predict and infer the target
	from the leader's observations of each live prey (goal_obs). Preys follow their policies inside step. A new target is drawn when
	the current one is caught (PursuitJax can also catch other preys), and the decision models switch to the ones trained with the
	number of preys still alive.
	"""
	n_tom_hunters = n_hunters - 1
	n_preys = len(prey_ids)
	leader_agent, tom_agents = make_team(start_leader_models, start_follower_models, n_tom_hunters, rng_seed, PursuitTomAgent)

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
				leader_models, follower_models = load_models(logger, leader_models_dir, follower_models_dir, n_hunters, prey_type, n_preys_alive, num_layers, act_function, layer_sizes,
				                                             gamma, use_cnn, use_dueling, use_ddqn, cnn_shape, cnn_properties, follower_model)
				if not leader_models or not follower_models:
					logger.error('Could not load the models for %d preys, ending the run' % n_preys_alive)
					break
				set_team_models(leader_agent, tom_agents, leader_models, follower_models)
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
			actions = (leader_agent.sub_acting(leader_obs, logger, act_try, last_leader_sample, CONF, model_task),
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


def eval_legibility(n_runs: int, test_mode: int, logger: logging.Logger, opt_models_dir: Path, leg_models_dir: Path, field_dims: Tuple[int, int], hunters: List[Tuple[str, int]],
                    preys: List[Tuple[str, int]], player_sight: int, prey_ids: List[str], prey_type: str, require_catch: int, catch_reward: float, max_steps: int, gamma: float,
                    num_layers: int, act_function: Callable, layer_sizes: List[int], use_cnn: bool, use_dueling: bool, use_ddqn: bool, data_dir: Path,
                    cnn_properties: List = None, run_paralell: bool = False, use_render: bool = False, start_run: int = 0, use_jax: bool = False,
                    follower_model: str = BEST_MODEL):
	
	n_hunters = len(hunters)
	leader_models_dir, follower_models_dir = team_model_dirs(test_mode, opt_models_dir, leg_models_dir)
	if follower_model != BEST_MODEL:
		# The models are reloaded for the preys left after each capture: a missing one would otherwise cut the runs short
		check_follower_models({'%d preys' % n: partial(prey_model_file, follower_models_dir, n_hunters, prey_type, n, follower_model) for n in range(1, len(prey_ids) + 1)})
	if use_jax:
		# Grid observations are channels-last, so the observation shape is the CNN input shape; vector models infer their input size
		jax_env = PursuitJax(n_hunters, [prey_type] * len(prey_ids), field_dims, player_sight, require_catch, max_steps, catch_reward, grid_observation=use_cnn)
		cnn_shape = jax_env.obs_shape if use_cnn else (0,)
		n_preys = jax_env.n_preys
	else:
		env = TargetPursuitEnv(hunters, preys, field_dims, player_sight, prey_ids[0], require_catch, max_steps, use_layer_obs=True, agent_centered=True, catch_reward=catch_reward)
		cnn_shape = cnn_input_shape(env, use_cnn)
		n_hunters, n_preys = env.n_hunters, env.n_preys
	
	load_kwds = dict(leader_models_dir=leader_models_dir, follower_models_dir=follower_models_dir, n_hunters=n_hunters, prey_type=prey_type, n_preys_alive=n_preys,
	                 num_layers=num_layers, layer_sizes=layer_sizes, gamma=gamma, use_cnn=use_cnn, use_dueling=use_dueling, use_ddqn=use_ddqn, cnn_shape=cnn_shape,
	                 cnn_properties=cnn_properties, follower_model=follower_model)
	leader_models, follower_models = load_models(logger, act_function=act_function, **load_kwds)
	if not leader_models or not follower_models:
		logger.error('Could not load the leader and follower models, exiting')
		return
	
	def run_kwds(run: int) -> Dict:
		"""Arguments of the run function other than the models, the logger and the activation function."""
		kwds = dict(run_n=run, field_dims=field_dims, player_sight=player_sight, prey_type=prey_type, require_catch=require_catch,
		            catch_reward=catch_reward, max_steps=max_steps, rng_seed=RNG_SEED + run, use_cnn=use_cnn, leader_models_dir=leader_models_dir,
		            follower_models_dir=follower_models_dir, gamma=gamma, num_layers=num_layers, layer_sizes=layer_sizes, use_dueling=use_dueling, use_ddqn=use_ddqn,
		            cnn_properties=cnn_properties, follower_model=follower_model)
		if use_jax:
			kwds.update(n_hunters=n_hunters, prey_ids=prey_ids)
		else:
			kwds.update(hunters=hunters, preys=preys, prey_ids=prey_ids, use_render=use_render)
		return kwds
	
	run_iteration = run_test_iteration_jax if use_jax else run_test_iteration
	results_dir = data_dir / 'performances' / 'pursuit'
	# Results of the JAX models and of cross-play go to their own files
	results_name = 'test_mode-%d_field_%d-%d_hunters-%d_%s-prey%s%s' % (test_mode, field_dims[0], field_dims[1], n_hunters, prey_type, '_jax' if use_jax else '',
	                                                                      follower_suffix(follower_model))
	run_tests(load_models, run_iteration, load_kwds, run_kwds, leader_models, follower_models, start_run, n_runs, act_function, logger, results_dir, results_name,
	          RESULT_COLUMNS, run_paralell)


def main():
	
	parser = argparse.ArgumentParser(description='Testing level based foraging with different legible agent configurations.')
	
	# Test configuration
	add_test_arguments(parser)
	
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
	add_agent_arguments(parser)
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
	
	setup_jax(args.fraction, use_gpu)
	
	hunters = []
	preys = []
	n_hunters = len(hunter_ids)
	n_preys = len(prey_ids)
	for idx in range(n_hunters):
		hunters += [(hunter_ids[idx], hunter_class)]
	for idx in range(n_preys):
		preys += [(prey_ids[idx], PREY_TYPES[prey_type])]
	field = field_size_and_sight(field_lengths)
	if field is None:
		return
	field_size, sight = field
	log_dir, data_dir, models_dir = resolve_dirs(args)
	jax_suffix = '_jax' if use_jax else ''
	log_filename = (('test_pursuit_coop_legibile%s_%dx%d-field_mode-%d_%d-hunters_%s-preys' % (jax_suffix, field_size[0], field_size[1], mode, n_hunters, prey_type)) +
	                follower_suffix(args.follower_model) + '_' + timestamp())
	leg_models_dir = models_dir / ('pursuit_legible%s_dqn%s' % ('_vdn' if use_vdn else '', jax_suffix)) / ('%dx%d-field' % (field_size[0], field_size[1]))
	opt_models_dir = models_dir / ('pursuit_single%s_dqn%s' % ('_vdn' if use_vdn else '', jax_suffix)) / ('%dx%d-field' % (field_size[0], field_size[1]))
	
	n_layers, layer_sizes, cnn_properties = load_architecture(data_dir, architecture)
	logger = make_test_logger('pursuit_coop_legible_mode_%d_%s_preys' % (mode, prey_type), log_dir / (log_filename + '.log'))
	
	logger.info('Starting pursuit testing')
	eval_legibility(n_runs, mode, logger, opt_models_dir, leg_models_dir, field_size, hunters, preys, sight, prey_ids, prey_type, require_catch, catch_reward,
	                steps_episode, gamma, n_layers, relu, layer_sizes, use_cnn, use_dueling_dqn, use_ddqn, data_dir, cnn_properties, use_paralell, use_render, start_run,
	                use_jax=use_jax, follower_model=args.follower_model)
	
	return 0


if __name__ == '__main__':
	main()
