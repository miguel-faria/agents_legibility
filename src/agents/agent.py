#! /usr/bin/env python

import jax.numpy as jnp
import jax
import numpy as np

from dl_algos.dqn import DQNetwork
from typing import Dict, List, Tuple, Optional
from logging import Logger


class Agent(object):
	
	_agent_id: int
	_goal_models: Dict[str, DQNetwork]
	_tasks: List[str]
	_n_tasks: int
	_rng_key: jax.random.PRNGKey
	
	def __init__(self, agent_id: int, goal_models: Dict[str, DQNetwork], rng_seed: int = 1234567890):
		self._agent_id = agent_id
		self._goal_models = goal_models
		self._tasks = []
		self._n_tasks = 0
		self._rng_key = jax.random.PRNGKey(rng_seed)
	
	@property
	def agent_id(self):
		return self._agent_id
	
	@property
	def goal_models(self) -> Dict[str, DQNetwork]:
		return self._goal_models
	
	@property
	def tasks(self) -> List[str]:
		return self._tasks
	
	@property
	def n_tasks(self) -> int:
		return self._n_tasks
	
	@n_tasks.setter
	def n_tasks(self, n_tasks: int) -> None:
		self._n_tasks = n_tasks
	
	@tasks.setter
	def tasks(self, tasks: List[str]) -> None:
		self._tasks = tasks.copy()
	
	@goal_models.setter
	def goal_models(self, new_models: Dict[str, DQNetwork]) -> None:
		self._goal_models = new_models
	
	def add_model(self, task: str, model: DQNetwork) -> None:
		self._goal_models[task] = model
	
	def remove_model(self, task: str) -> None:
		self._goal_models.pop(task)
	
	def init_interaction(self, interaction_tasks: List[str]):
		self._tasks = interaction_tasks.copy()
		self._n_tasks = len(interaction_tasks)
	
	def get_actions(self, task_id: str, obs: jnp.ndarray, logger: Logger = None) -> int:
		q = jax.device_get(self._goal_models[task_id].q_network.apply(self._goal_models[task_id].online_state.params, obs)[0])
		if logger is not None:
			logger.info("Agent %d, task %s, Q-values: %s", self._agent_id, task_id, str(q))
		pol = jnp.isclose(q, q.max(), rtol=1e-10, atol=1e-10).astype(int)
		pol = pol / pol.sum()
		# print(self._agent_id, task_id, q, q - q.max(), pol)
		
		self._rng_key, subkey = jax.random.split(self._rng_key)
		return int(jax.random.choice(subkey, len(q), p=pol))
	
	def action(self, obs: jnp.ndarray, sample: Tuple[jnp.ndarray, int], conf: float, logger: Optional[Logger], task: str = '') -> int:
		action = self.get_actions(task, obs)
		# print(self._agent_id, task, action)
		return action
	
	def sub_acting(self, obs: jnp.ndarray, logger: Optional[Logger], act_try: int, sample: Tuple[jnp.ndarray, int], conf: float, task: str = '') -> int:
		"""
		Fallback action when the team is stuck: attempt act_try (1, 2, ...) takes the act_try-th best action of the task's model, so
		successive attempts try every action once, best first (tied Q-values in action order); attempts past the number of actions are
		random. An act_try below 1 takes the best action.
		"""
		q_vals = np.asarray(jax.device_get(self._goal_models[task].q_network.apply(self._goal_models[task].online_state.params, obs)[0]))
		n_actions = len(q_vals)
		# Rank of the actions by decreasing Q-value; the stable sort keeps tied actions in action order, so each has its own rank
		ranking = np.argsort(-q_vals, kind='stable')

		self._rng_key, subkey = jax.random.split(self._rng_key)
		if act_try > n_actions:
			return int(jax.random.choice(subkey, n_actions))

		return int(ranking[max(act_try, 1) - 1])
