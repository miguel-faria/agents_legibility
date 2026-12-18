#! /usr/bin/env python
"""
Unit tests of the oracle follower of the LB-Foraging legible-collaboration test (tests/test_lb_legible_collaboration.py --oracle):
the follower is told the leader's true target instead of inferring it, so it never queries its sample models, always predicts the
true target and acts with its goal model for that target. Run from the repo root with src and the root on PYTHONPATH:
	python -m unittest tests.test_lb_oracle_collaboration
"""
import logging
import unittest

import numpy as np

from unittest.mock import patch
from flax.linen import relu
from agents.agent import Agent
from agents.tom_agent import OracleTomAgent, TomAgent
from dl_algos.dqn import DQNetwork
from dl_envs.lb_foraging.lb_foraging import Action
from dl_envs.lb_foraging.lb_foraging_coop import FoodCOOPLBForaging
from tests import test_lb_legible_collaboration as lb_test


class FakeModel:
	"""Stand-in for a DQNetwork with fixed Q-values (model.q_network.apply(model.online_state.params, obs)[0] -> q)."""

	def __init__(self, q_values):
		self.q_network = self
		self.online_state = self
		self.params = None
		self._q = np.asarray(q_values, dtype=np.float32)

	def apply(self, params, obs):
		return self._q[None]


class BatchedModel:
	"""A DQNetwork whose network gets a batch dimension added to single (vector) observations, as the CNN inputs of the test have."""

	def __init__(self, dqn: DQNetwork):
		self.online_state = dqn.online_state
		self.q_network = self
		self._dqn = dqn

	def apply(self, params, obs):
		return self._dqn.q_network.apply(params, np.asarray(obs)[None])


class FailingModel(FakeModel):
	"""Sample model that must never be queried by an oracle follower."""

	def __init__(self):
		super().__init__([0.0])

	def apply(self, params, obs):
		raise AssertionError('The oracle follower queried a sample model')


TASKS = ['(0, 2)', '(1, 7)', '(5, 4)']
# Each task's goal model prefers a different action
GOAL_MODELS = {task: FakeModel(np.eye(len(Action))[idx + 1]) for idx, task in enumerate(TASKS)}
SAMPLE_MODELS = {task: FailingModel() for task in TASKS}
OBS = np.zeros(4, dtype=np.float32)


class OracleFollowerTests(unittest.TestCase):

	def make_oracle(self, true_task: str, cls=OracleTomAgent) -> TomAgent:
		agent = cls(1, GOAL_MODELS, SAMPLE_MODELS, 7, 1)
		agent.set_true_task(true_task)
		agent.init_interaction(TASKS)
		return agent

	def test_predicts_true_task_from_start(self):
		for task in TASKS:
			self.assertEqual(self.make_oracle(task).predict_task, task)

	def test_inference_returns_true_task_without_sample_models(self):
		agent = self.make_oracle(TASKS[2])
		for action in range(len(Action)):
			self.assertEqual(agent.bayesian_task_inference((OBS, action), 1.0, None), (TASKS[2], 1.0))
		self.assertEqual(agent.task_inference(None), TASKS[2])

	def test_acts_with_true_task_model(self):
		for idx, task in enumerate(TASKS):
			agent = self.make_oracle(task)
			self.assertEqual(agent.action(OBS, (OBS, Action.NONE.value), 1.0, None), idx + 1)
			self.assertEqual(agent.predict_task, task)

	def test_sub_acting_uses_true_task_model(self):
		# only the true task's goal model may be queried when the team is stuck
		for task in TASKS:
			goal_models = {other: GOAL_MODELS[other] if other == task else FailingModel() for other in TASKS}
			agent = OracleTomAgent(1, goal_models, SAMPLE_MODELS, 7, 1)
			agent.set_true_task(task)
			agent.init_interaction(TASKS)
			for act_try in range(1, 4):
				self.assertIn(agent.sub_acting(OBS, None, act_try, (OBS, Action.NONE.value), 1.0), range(len(Action)))
			self.assertEqual(agent.predict_task, task)

	def test_sub_acting_ranks_actions(self):
		# act_try n -> the n-th best action of the model, then random once every action was tried
		q = [0.1, 0.9, 0.3, 0.5, 0.2, 0.7]
		agent = Agent(0, {'t': FakeModel(q)}, 7)
		ranking = list(np.argsort(q)[::-1])
		for act_try in range(1, len(q) + 1):
			self.assertEqual(agent.sub_acting(OBS, None, act_try, (OBS, Action.NONE.value), 1.0, 't'), ranking[act_try - 1])

	def test_sub_acting_tied_q_values(self):
		# tied actions get consecutive ranks in action order, so every action is tried exactly once before the random attempts
		q = [0.5, 0.9, 0.9, 0.1, 0.1, 0.3]
		agent = Agent(0, {'t': FakeModel(q)}, 7)
		tries = [agent.sub_acting(OBS, None, act_try, (OBS, Action.NONE.value), 1.0, 't') for act_try in range(1, len(q) + 1)]
		self.assertEqual(tries, [1, 2, 0, 5, 3, 4])
		all_tied = Agent(0, {'t': FakeModel(np.zeros(len(Action)))}, 7)
		tries = [all_tied.sub_acting(OBS, None, act_try, (OBS, Action.NONE.value), 1.0, 't') for act_try in range(1, len(Action) + 1)]
		self.assertEqual(tries, list(range(len(Action))))

	def test_sub_acting_random_after_all_actions(self):
		agent = Agent(0, {'t': FakeModel([0.5, 0.9, 0.9, 0.1, 0.1, 0.3])}, 7)
		picks = {agent.sub_acting(OBS, None, len(Action) + 1, (OBS, Action.NONE.value), 1.0, 't') for _ in range(60)}
		self.assertGreater(len(picks), 1)
		self.assertTrue(picks <= set(range(len(Action))))

	def test_follows_task_changes(self):
		agent = self.make_oracle(TASKS[0])
		remaining = TASKS[1:]
		agent.reset_inference(remaining)
		agent.set_true_task(TASKS[2])
		self.assertEqual(agent.predict_task, TASKS[2])
		self.assertEqual(agent.action(OBS, (OBS, Action.NONE.value), 1.0, None), 3)

	def test_reset_keeps_true_task_when_still_valid(self):
		agent = self.make_oracle(TASKS[1])
		agent.reset_inference(TASKS)
		self.assertEqual(agent.predict_task, TASKS[1])

	def test_location_agnostic_oracle(self):
		agent = self.make_oracle(TASKS[1], lb_test.OracleTargetObsTomAgent)
		obs = {task: OBS for task in TASKS}
		self.assertEqual(agent.action(obs, (obs, Action.NONE.value), 1.0, None), 2)
		self.assertEqual(agent.predict_task, TASKS[1])

	def test_follower_class(self):
		self.assertIs(lb_test.follower_class('v2', False), TomAgent)
		self.assertIs(lb_test.follower_class('v2', True), OracleTomAgent)
		self.assertIs(lb_test.follower_class('v3', False), lb_test.TargetObsTomAgent)
		self.assertIs(lb_test.follower_class('v3', True), lb_test.OracleTargetObsTomAgent)

	def test_results_suffix(self):
		self.assertEqual(lb_test.results_suffix('legacy', 'v2', False, False), '')
		self.assertEqual(lb_test.results_suffix('legacy', 'v2', False, True), '_oracle')
		self.assertEqual(lb_test.results_suffix('fixed', 'v3', True, True), '_fixed-obs_v3_jax_oracle')


class OracleRunTests(unittest.TestCase):
	"""A full test run with untrained models: the oracle follower never mispredicts the target."""

	FIELD = (8, 8)
	FOOD_LOCS = [(0, 2), (1, 7), (2, 7), (3, 0), (3, 1), (5, 4), (6, 6), (7, 1)]

	def setUp(self):
		env = FoodCOOPLBForaging(2, 1, self.FIELD, len(self.FOOD_LOCS), 8, 40, True, 2, 3, self.FOOD_LOCS, use_encoding=True,
		                         agent_center=True, grid_observation=False)
		obs, *_ = env.reset()
		env.close()
		dqn = DQNetwork(len(Action), 1, relu, [16], 0.9)
		dqn.init_network_states(3, obs[0], 0.001)
		model = BatchedModel(dqn)
		self.models = {str(loc): model for loc in self.FOOD_LOCS}
		self.logger = logging.getLogger('test_lb_oracle_collaboration')
		self.logger.addHandler(logging.NullHandler())
		self.logger.propagate = False

	def run_oracle_iteration(self, test_mode: int, seed: int):
		# the models are reloaded after each capture: return the in-memory ones; the oracle must never compute goal likelihoods
		with patch.object(lb_test, 'load_models', return_value=(self.models, self.models)), \
				patch.object(TomAgent, 'sample_probability', side_effect=AssertionError('sample model queried')):
			return lb_test.run_test_iteration(self.models, self.models, self.logger, test_mode, 0, 2, 1, self.FIELD, len(self.FOOD_LOCS), 8, 40, 2, seed,
			                                  self.FOOD_LOCS, False, False, 3, None, None, 0.9, 1, relu, [16], False, False, oracle=True)

	def test_deadlock_fallback_starts_at_best_action(self):
		# every step a deadlock: both agents fall back to sub_acting, starting from their best action (act_try 1) and moving down the ranking
		calls = []
		sub_acting = Agent.sub_acting

		def spy(agent, obs, logger, act_try, *args, **kwargs):
			calls.append((agent.agent_id, act_try))
			return sub_acting(agent, obs, logger, act_try, *args, **kwargs)

		with patch.object(lb_test, 'is_deadlock', return_value=True), patch.object(Agent, 'sub_acting', spy):
			self.run_oracle_iteration(2, 11)
		leader_tries = [act_try for agent_id, act_try in calls if agent_id == lb_test.LEADER_ID]
		follower_tries = [act_try for agent_id, act_try in calls if agent_id == lb_test.TOM_ID]
		self.assertGreater(len(leader_tries), 1)
		self.assertEqual(leader_tries[0], 1)
		self.assertEqual(leader_tries, follower_tries)
		self.assertEqual(leader_tries, list(range(1, len(leader_tries) + 1)))

	def test_oracle_run_has_no_prediction_errors(self):
		for test_mode in (0, 2):
			for seed in (11, 12):
				results = self.run_oracle_iteration(test_mode, seed)
				self.assertEqual(results['n_steps'] > 0, True)
				self.assertTrue(all(errors == 0 for errors in results['pred_errors']), results)
				self.assertTrue(all(steps == 0 for steps in results['pred_steps']), results)
				self.assertEqual(results['avg_pred_errors'], 0)


if __name__ == '__main__':
	unittest.main()
