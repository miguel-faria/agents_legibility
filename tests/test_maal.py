import unittest

import jax
import jax.numpy as jnp
import numpy as np

from dl_algos.ctde_policies import DQNPolicy, MAALTransition, PPOPolicy
from dl_algos.dqn import DQNetwork
from dl_algos.maal import BayesianInference, GoalLSTM, MAAL, RNNInference


class RecordingPolicy:
    def __init__(self):
        self.inputs = []
        self.transitions = []

    def ensure_input_size(self, input_size):
        self.input_size = input_size

    def act_agent(self, agent_id, observation, deterministic=True):
        return 0

    def act_joint(self, observations, deterministic):
        self.inputs = [observation.copy() for observation in observations]
        return np.array([0, 0]), None

    def learn_episode(self, transitions):
        self.transitions = list(transitions)

    def export_actor(self, agent_id):
        return None


class OneStepEnv:
    def reset(self):
        return [np.array([1.0]), np.array([2.0])], {}

    def step(self, actions):
        return [np.array([3.0]), np.array([4.0])], [1.0, 2.0], True, False, {}


class ContinuingEnv:
    def reset(self):
        return [np.array([1.0]), np.array([2.0])], {}

    def step(self, actions):
        return [np.array([3.0]), np.array([4.0])], [1.0, 2.0], False, False, {}


class MAALTests(unittest.TestCase):
    def test_bayesian_posterior_and_impossible_evidence(self):
        inference = BayesianInference(lambda obs, action, observer, subject: [0.8, 0.2])
        first = inference.update(np.array([0.5, 0.5]), None, 0, 0, 1)
        np.testing.assert_allclose(first, [0.8, 0.2])
        np.testing.assert_allclose(
            inference.update(first, None, 0, 0, 1), [16 / 17, 1 / 17]
        )
        impossible = BayesianInference(lambda *args: [0, 0])
        with self.assertRaises(ValueError):
            impossible.update(first, None, 0, 0, 1)

    def test_episode_shaping_and_policy_inputs(self):
        inference = BayesianInference(
            lambda obs, action, observer, subject:
            [0.8, 0.2] if action == 0 else [0.2, 0.8]
        )
        policy = RecordingPolicy()
        maal = MAAL(2, 2, inference, beta=2, policy=policy)
        returns = maal.run_episode(OneStepEnv(), [0, 1], 3)
        np.testing.assert_allclose(
            returns,
            [1 + 2 * np.log(0.8 / 0.5), 2 + 2 * np.log(0.2 / 0.5)],
        )
        np.testing.assert_allclose(
            policy.transitions[0].observations[0], [1, 1, 0, 0.5, 0.5]
        )
        np.testing.assert_allclose(
            policy.transitions[0].next_observations[0], [3, 1, 0, 0.8, 0.2]
        )
        self.assertTrue(policy.transitions[0].terminated)
        maal.reset([1, 0])
        np.testing.assert_allclose(maal.beliefs[0, 1], [0.5, 0.5])

    def test_multi_observer_softmax_uses_incoming_beliefs(self):
        weights = np.array([[0, 2, 1], [1, 0, 1], [1, 1, 0]])
        maal = MAAL(
            3, 2, BayesianInference(lambda *args: [0.5, 0.5]), weights=weights
        )
        maal.reset([0, 1, 0])
        maal.beliefs[1, 0] = [0.9, 0.1]
        maal.beliefs[2, 0] = [0.2, 0.8]
        scores = np.array([2 * 0.9 + 0.2, 2 * 0.1 + 0.8])
        expected = np.exp(scores) / np.exp(scores).sum()
        np.testing.assert_allclose(maal.perceived_belief(0), expected)

    def test_rnn_training_histories_and_episode_reset(self):
        model = GoalLSTM(input_size=1, hidden_size=8, n_goals=2)
        inference = RNNInference(
            model, lambda obs, action, observer, subject: [action], seed=7, learning_rate=0.05
        )
        sequences = [np.array([[0.0], [0.0]]), np.array([[1.0], [1.0]])]
        for _ in range(20):
            inference.train_batch(sequences, [0, 1])
        p0 = inference.update(np.array([0.5, 0.5]), None, 0, 0, 1)
        p1 = inference.update(np.array([0.5, 0.5]), None, 1, 1, 0)
        self.assertGreater(p0[0], p0[1])
        self.assertGreater(p1[1], p1[0])
        inference.update(p0, None, 0, 0, 1)
        self.assertEqual(len(inference.histories[(0, 1)]), 2)
        self.assertEqual(len(inference.histories[(1, 0)]), 1)
        inference.reset()
        self.assertEqual(inference.histories, {})

    def test_rnn_inference_integrates_and_resets_with_episodes(self):
        inference = RNNInference(
            GoalLSTM(1, 4, 2), lambda obs, action, observer, subject: [action], seed=2
        )
        policy = RecordingPolicy()
        maal = MAAL(2, 2, inference, policy=policy)
        maal.run_episode(ContinuingEnv(), [0, 1], max_steps=2)
        self.assertEqual(len(inference.histories[(0, 1)]), 2)
        self.assertTrue(policy.transitions[-1].truncated)
        self.assertFalse(policy.transitions[-1].terminated)
        maal.run_episode(OneStepEnv(), [0, 1], max_steps=2)
        self.assertEqual(len(inference.histories[(0, 1)]), 1)

    def test_vdn_dqn_central_training_and_local_action(self):
        maal = MAAL(
            2, 2, BayesianInference(lambda *args: [0.6, 0.4]),
            policy="dqn", action_dim=2,
            policy_kwargs={"hidden_sizes": (8,), "batch_size": 1, "updates_per_episode": 1},
        )
        returns = maal.run_episode(OneStepEnv(), [0, 1], max_steps=1)
        policy = maal.decision_policy
        self.assertIsInstance(policy, DQNPolicy)
        self.assertEqual(len(returns), 2)
        self.assertEqual(policy.update_count, 1)
        self.assertTrue(all(isinstance(net, DQNetwork) for net in policy.networks))
        self.assertTrue(all(int(net.online_state.step) == 1 for net in policy.networks))
        action = maal.act_agent(0, [1.0], 0, [[0.5, 0.5]])
        self.assertIn(action, (0, 1))
        local_actor = maal.export_agent_policy(0)
        self.assertIn(local_actor.act([1, 1, 0, 0.5, 0.5]), (0, 1))

    def test_mappo_uses_central_critic_and_local_actors(self):
        maal = MAAL(
            2, 2, BayesianInference(lambda *args: [0.6, 0.4]),
            policy="ppo", action_dim=2,
            policy_kwargs={"hidden_sizes": (8,), "ppo_epochs": 1, "batch_size": 1},
        )
        maal.act_agent(0, [1.0], 0, [[0.5, 0.5]])
        policy = maal.decision_policy
        self.assertIsInstance(policy, PPOPolicy)
        before = policy.state.params
        returns = maal.run_episode(OneStepEnv(), [0, 1], max_steps=1)
        self.assertEqual(len(returns), 2)
        self.assertEqual(policy.input_size, 5)
        self.assertEqual(policy.state.params["critic"]["params"]["Dense_0"]["kernel"].shape[0], 10)
        self.assertEqual(policy.update_count, 1)
        for key in ("actors", "critic"):
            delta = jax.tree.map(lambda x, y: jnp.max(jnp.abs(x - y)), before[key], policy.state.params[key])
            self.assertGreater(max(float(x) for x in jax.tree.leaves(delta)), 0.0)
        action = maal.act_agent(1, [2.0], 1, [[0.5, 0.5]])
        self.assertIn(action, (0, 1))
        local_actor = maal.export_agent_policy(1)
        self.assertIn(local_actor.act([2, 0, 1, 0.5, 0.5]), (0, 1))

    def test_vdn_joint_loss_updates_each_agent_and_target(self):
        policy = DQNPolicy(2, 2, hidden_sizes=(8,), batch_size=1, epsilon=0, tau=0.5)
        policy.ensure_input_size(5)
        before = [net.online_state.params for net in policy.networks]
        old_targets = [net.target_params for net in policy.networks]
        policy.learn_episode([MAALTransition(
            observations=np.ones((2, 5), dtype=np.float32),
            actions=np.array([0, 1]), rewards=np.array([10.0, 5.0]),
            next_observations=np.ones((2, 5), dtype=np.float32),
            terminated=True, truncated=False,
        )])
        for old, old_target, net in zip(before, old_targets, policy.networks):
            differences = jax.tree.map(lambda a, b: jnp.max(jnp.abs(a - b)), old, net.online_state.params)
            self.assertGreater(max(float(x) for x in jax.tree.leaves(differences)), 0.0)
            target_diff = jax.tree.map(
                lambda a, b: jnp.max(jnp.abs(a - b)), old_target, net.target_params
            )
            self.assertGreater(max(float(x) for x in jax.tree.leaves(target_diff)), 0.0)

    def test_seeded_ppo_and_exported_actor(self):
        first = PPOPolicy(2, 3, hidden_sizes=(8,), seed=4)
        second = PPOPolicy(2, 3, hidden_sizes=(8,), seed=4)
        observations = [np.arange(5, dtype=np.float32), np.zeros(5, dtype=np.float32)]
        for _ in range(3):
            actions1, probs1 = first.act_joint(observations, deterministic=False)
            actions2, probs2 = second.act_joint(observations, deterministic=False)
            np.testing.assert_array_equal(actions1, actions2)
            np.testing.assert_allclose(probs1, probs2)
        local = first.export_actor(0)
        self.assertEqual(local.act(observations[0]), first.act_agent(0, observations[0]))
        self.assertEqual(local.act(observations[0], deterministic=False, seed=3),
                         local.act(observations[0], deterministic=False, seed=3))
        with self.assertRaises(ValueError):
            local.act(observations[0], deterministic=False)


if __name__ == "__main__":
    unittest.main()
