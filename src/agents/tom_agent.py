#! /usr/bin/env python

import jax.numpy as jnp
import jax

from dl_algos.dqn import DQNetwork
from agents.agent import Agent
from typing import Dict, List, Tuple, Optional
from logging import Logger


class TomAgent(Agent):
	"""
	Follower that infers the leader's task from its actions (Bayesian inference with Boltzmann likelihoods) and acts for the most likely one.
	The evidence is accumulated as a sum of log-likelihoods: the product of the likelihoods underflows to 0 for every task after about 50
	steps in float32, which would discard the belief and make every later prediction random.
	"""
	
	_goal_prob: jnp.ndarray
	_sample_models: Dict[str, DQNetwork]
	_log_likelihoods: jnp.ndarray		# per task, sum of the log-likelihoods of the leader's actions since the last reset
	_sign: float
	_predict_task: str
	
	def __init__(self, agent_id: int, goal_models: Dict[str, DQNetwork], sample_models: Dict[str, DQNetwork], rng_seed: int = 1234567890, sign: float = -1):
		
		super().__init__(agent_id, goal_models, rng_seed)
		self._sample_models = sample_models
		self._goal_prob = jnp.array([])
		self._log_likelihoods = jnp.array([])
		self._sign = sign
		self._predict_task = ''
	
	@property
	def goal_prob(self) -> jnp.ndarray:
		return self._goal_prob
	
	@property
	def log_likelihoods(self) -> jnp.ndarray:
		return self._log_likelihoods
	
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
		self._log_likelihoods = jnp.zeros(self._n_tasks)
		self._predict_task = interaction_tasks[0]
	
	def reset_inference(self, tasks: List = None):
		if tasks:
			self._tasks = tasks.copy()
			self._n_tasks = len(self._tasks)
		self._log_likelihoods = jnp.zeros(self._n_tasks)
		self._goal_prob = jnp.ones(self._n_tasks) / self._n_tasks
		self._predict_task = self._tasks[0]
	
	def action_log_likelihood(self, q: jnp.ndarray, a: int, conf: float) -> jnp.ndarray:
		"""Log-probability of action a under the Boltzmann policy of the Q-values q."""
		return jax.nn.log_softmax(self._sign * conf * jnp.asarray(q))[a]
	
	def sample_log_likelihood(self, obs: jnp.ndarray, a: int, conf: float) -> jnp.ndarray:
		"""Log-likelihood of the leader's action a for each task, in the order of the task list."""
		goals_log_likelihood = []
		
		for task_id in self._tasks:
			q = jax.device_get(self._sample_models[task_id].q_network.apply(self._sample_models[task_id].online_state.params, obs)[0])
			goals_log_likelihood += [self.action_log_likelihood(q, a, conf)]
		
		return jnp.array(goals_log_likelihood)
	
	def _most_likely_task(self) -> Tuple[str, float]:
		"""Task with the highest posterior (random among ties) and its probability."""
		log_posterior = jnp.log(self._goal_prob) + self._log_likelihoods
		max_idx = jnp.argwhere(log_posterior == jnp.amax(log_posterior)).ravel()
		self._rng_key, subkey = jax.random.split(self._rng_key)
		task_idx = int(jax.random.choice(subkey, max_idx))
		return self._tasks[task_idx], float(jax.nn.softmax(log_posterior)[task_idx])
	
	def task_inference(self, logger: Optional[Logger]) -> str:
		if logger is not None and not self._tasks:
			logger.info('[ERROR]: List of possible tasks not defined!!')
			return ''
		
		return self._most_likely_task()[0]
	
	def bayesian_task_inference(self, sample: Tuple[jnp.ndarray, int], conf: float, logger: Optional[Logger]) -> Tuple[str, float]:
		
		if logger is not None and not self._tasks:
			logger.info('[ERROR]: List of possible tasks not defined!!')
			return '', -1
		
		state, action = sample
		self._log_likelihoods = self._log_likelihoods + self.sample_log_likelihood(state, action, conf)
		
		return self._most_likely_task()
	
	def action(self, obs: jnp.ndarray, sample: Tuple[jnp.ndarray, int], conf: float, logger: Optional[Logger], task: str = '') -> int:
		if task == '':
			predict_task, predict_conf = self.bayesian_task_inference(sample, conf, logger)
			self._predict_task = predict_task
		return super().action(obs, sample, conf, logger, self._predict_task)
	
	def sub_acting(self, obs: jnp.ndarray, logger: Optional[Logger], act_try: int, sample: Tuple[jnp.ndarray, int], conf: float, task: str = '') -> int:
		if task == '':
			predict_task, predict_conf = self.bayesian_task_inference(sample, conf, logger)
			self._predict_task = predict_task
		return super().sub_acting(obs, logger, act_try, sample, conf, self._predict_task)


class OracleInference:
	"""
	Mixin for a TomAgent (or subclass) that is told the leader's true task instead of inferring it: the upper bound of a team
	with no uncertainty about the leader's goal. Inference returns the true task with probability 1, so every acting path of the
	base class (action, sub_acting) uses the goal model of the true task, and predict_task is always the true task. The true task
	must be given with set_true_task at the start of the interaction and after every task change.
	"""

	_true_task: str = ''

	@property
	def true_task(self) -> str:
		return self._true_task

	def set_true_task(self, task: str) -> None:
		self._true_task = task
		self._predict_task = task

	def init_interaction(self, interaction_tasks: List[str]):
		super().init_interaction(interaction_tasks)
		if self._true_task in interaction_tasks:
			self._predict_task = self._true_task

	def reset_inference(self, tasks: List = None):
		super().reset_inference(tasks)
		if self._true_task in self._tasks:
			self._predict_task = self._true_task

	def bayesian_task_inference(self, sample: Tuple[jnp.ndarray, int], conf: float, logger: Optional[Logger]) -> Tuple[str, float]:
		return self._true_task, 1.0

	def task_inference(self, logger: Optional[Logger]) -> str:
		return self._true_task


class OracleTomAgent(OracleInference, TomAgent):
	"""TomAgent that knows the leader's true task (see OracleInference)."""
	pass


