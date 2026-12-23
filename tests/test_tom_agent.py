#! /usr/bin/env python
"""
Unit tests of the goal inference of the ToM follower (src/agents/tom_agent.py) and of its subclasses in the LB-Foraging (v3 models) and
Pursuit collaboration tests: the posterior equals the product of the Boltzmann likelihoods on short interactions and does not underflow
on long ones. Run from the repo root with src and the root on PYTHONPATH:
	python -m unittest tests.test_tom_agent
"""
import unittest

import jax
import numpy as np

from agents.tom_agent import TomAgent
from tests.test_lb_legible_collaboration import TargetObsTomAgent
from tests.test_pursuit_legible_collaboration import PursuitTomAgent


TASKS = ['a', 'b', 'c', 'd', 'e', 'f']
N_ACTIONS = 6
STEPS_EPISODE = 600


class ObsModel:
	"""Stand-in for a DQNetwork (model.q_network.apply(model.online_state.params, obs)[0] -> q) whose Q-values are row idx of the observation."""

	def __init__(self, idx: int):
		self.q_network = self
		self.online_state = self
		self.params = None
		self._idx = idx

	def apply(self, params, obs):
		return np.asarray(obs, dtype=np.float32)[self._idx][None]


def make_agent(cls=TomAgent, seed: int = 0) -> TomAgent:
	"""Follower whose model of task i reads the Q-values of row i of the sample (of row 0 for the subclasses with one sample per task)."""
	models = {task: ObsModel(idx if cls is TomAgent else 0) for idx, task in enumerate(TASKS)}
	agent = cls(1, models, models, seed, 1)
	agent.init_interaction(TASKS)
	return agent


def make_sample(q: np.ndarray, action: int, cls=TomAgent):
	"""Leader sample for the Q-values q (n_tasks, n_actions), in the format of the class."""
	if cls is TargetObsTomAgent:
		return {task: q[idx][None] for idx, task in enumerate(TASKS)}, action
	if cls is PursuitTomAgent:
		return [q[idx][None] for idx in range(len(TASKS))], action
	return q, action


def flat_q(best_task: int, margin: float = 0.1) -> np.ndarray:
	"""Nearly equal Q-values: action 0 is slightly better for best_task only."""
	q = np.zeros((len(TASKS), N_ACTIONS))
	q[best_task, 0] = margin
	return q


class TomAgentInferenceTests(unittest.TestCase):

	def test_posterior_is_the_product_of_likelihoods(self):
		rng = np.random.default_rng(0)
		for cls in (TomAgent, TargetObsTomAgent, PursuitTomAgent):
			for conf in (1.0, 5.0):
				agent = make_agent(cls)
				posterior = np.full(len(TASKS), 1 / len(TASKS))
				for _ in range(20):
					q, action = rng.normal(size=(len(TASKS), N_ACTIONS)), int(rng.integers(N_ACTIONS))
					policy = np.exp(conf * q)
					posterior *= (policy / policy.sum(axis=1, keepdims=True))[:, action]
					posterior /= posterior.sum()
					task, prob = agent.bayesian_task_inference(make_sample(q, action, cls), conf, None)
					self.assertEqual(task, TASKS[int(posterior.argmax())])
					self.assertAlmostEqual(prob, posterior.max(), places=4)

	def test_belief_survives_a_whole_episode(self):
		for cls in (TomAgent, TargetObsTomAgent, PursuitTomAgent):
			agent = make_agent(cls)
			sample = make_sample(flat_q(2), 0, cls)
			confs = []
			for _ in range(STEPS_EPISODE):
				task, prob = agent.bayesian_task_inference(sample, 1.0, None)
				self.assertEqual(task, TASKS[2])
				confs.append(prob)
			self.assertTrue(np.all(np.diff(confs) >= -1e-4))
			self.assertGreater(confs[-1], 0.99)
			self.assertEqual(agent.task_inference(None), TASKS[2])

	def test_new_evidence_changes_an_old_belief(self):
		agent = make_agent()
		for _ in range(200):
			agent.bayesian_task_inference((flat_q(2), 0), 1.0, None)
		for _ in range(220):
			task, _ = agent.bayesian_task_inference((flat_q(4), 0), 1.0, None)
		self.assertEqual(task, TASKS[4])

	def test_extreme_q_values_stay_finite(self):
		agent = make_agent()
		q = np.zeros((len(TASKS), N_ACTIONS))
		q[:, 1] = 1000.0	# the leader takes an action of (numerically) zero probability for every task, the least unlikely for task 3
		q[3, 1] = 900.0
		task, prob = agent.bayesian_task_inference((q, 0), 1.0, None)
		self.assertTrue(np.all(np.isfinite(np.asarray(agent.log_likelihoods))))
		self.assertEqual((task, prob), (TASKS[3], 1.0))

	def test_ties_are_random_and_reset_clears_the_evidence(self):
		agent = make_agent()
		equal = (np.zeros((len(TASKS), N_ACTIONS)), 0)
		self.assertEqual({agent.bayesian_task_inference(equal, 1.0, None)[0] for _ in range(100)}, set(TASKS))
		agent.bayesian_task_inference((flat_q(1, 5.0), 0), 1.0, None)
		agent.reset_inference(TASKS[2:])
		self.assertEqual(agent.log_likelihoods.tolist(), [0.0] * 4)
		_, prob = agent.bayesian_task_inference(equal, 1.0, None)
		self.assertAlmostEqual(prob, 1 / 4, places=6)


if __name__ == '__main__':
	jax.config.update('jax_platforms', 'cpu')
	unittest.main()
