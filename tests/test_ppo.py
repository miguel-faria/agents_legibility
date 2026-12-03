import logging
import tempfile
import unittest
from pathlib import Path

import flax
import flax.linen as nn
import jax
import numpy as np

from dl_algos.dqn import DQNetwork
from dl_algos.ppo import PPONetwork, RolloutStorage, compute_gae
from dl_algos.single_model_mappo import SingleModelMAPPO, LegibleSingleMAPPO

LOGGER = logging.getLogger("test_ppo")


def assert_trees_equal(test, first, second):
    first_leaves, first_structure = jax.tree_util.tree_flatten(first)
    second_leaves, second_structure = jax.tree_util.tree_flatten(second)
    test.assertEqual(first_structure, second_structure)
    for left, right in zip(first_leaves, second_leaves):
        np.testing.assert_array_equal(left, right)


class MatchTargetEnv:
    """Each agent observes a one-hot target and is rewarded for choosing that action. Episodes time out after ``horizon`` steps."""

    def __init__(self, n_agents=2, n_actions=3, horizon=5, seed=0):
        self.n_agents, self.n_actions, self.horizon = n_agents, n_actions, horizon
        self.rng = np.random.default_rng(seed)
        self.targets = None
        self.t = 0

    def _obs(self):
        return np.eye(self.n_actions, dtype=np.float32)[self.targets]

    def reset(self):
        self.t = 0
        self.targets = self.rng.integers(self.n_actions, size=self.n_agents)
        return self._obs(), {}

    def step(self, actions):
        rewards = (np.asarray(actions) == self.targets).astype(np.float32)
        self.t += 1
        self.targets = self.rng.integers(self.n_actions, size=self.n_agents)
        return self._obs(), rewards, False, self.t >= self.horizon, {}


def ppo_network(**kwargs):
    return PPONetwork(3, 1, nn.relu, [16], 0.9, **kwargs)


class GAETests(unittest.TestCase):
    def test_lambda_one_gives_discounted_returns_cut_at_episode_end(self):
        rewards = np.array([[1.0], [1.0], [1.0]])
        values = np.zeros((3, 1))
        ends = np.array([[0.0], [1.0], [0.0]])
        advantages, returns = compute_gae(rewards, values, ends, np.array([10.0]), gamma=0.5, gae_lambda=1.0)
        np.testing.assert_allclose(returns[:, 0], [1.5, 1.0, 6.0])
        np.testing.assert_allclose(advantages, returns - values)

    def test_lambda_zero_gives_one_step_td_error(self):
        rewards = np.array([[1.0], [2.0]])
        values = np.array([[0.5], [1.0]])
        advantages, _ = compute_gae(rewards, values, np.zeros((2, 1)), np.array([4.0]), gamma=0.9, gae_lambda=0.0)
        np.testing.assert_allclose(advantages[:, 0], [1.0 + 0.9 * 1.0 - 0.5, 2.0 + 0.9 * 4.0 - 1.0], rtol=1e-6)

    def test_rollout_storage_flattens_time_and_agents(self):
        storage = RolloutStorage(2, 2, (3,))
        for step in range(2):
            storage.add(np.full((2, 3), step), [step, step + 1], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0], False)
        self.assertTrue(storage.full)
        with self.assertRaises(RuntimeError):
            storage.add(np.zeros((2, 3)), [0, 0], [0, 0], [0, 0], [0, 0], False)
        advantages, returns = storage.compute_returns_and_advantages(np.zeros(2), 0.9, 0.95)
        data = storage.get_training_data(advantages, returns)
        self.assertEqual(data['observations'].shape, (4, 3))
        np.testing.assert_array_equal(data['actions'], [0, 1, 1, 2])


class PPONetworkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.obs = np.array([0.2, 0.3, 0.5], dtype=np.float32)
        self.ppo = ppo_network()
        self.ppo.init_network_states(3, self.obs, 0.01)

    def test_dense_network_supports_unbatched_and_batched_inputs(self):
        logits, value = self.ppo.evaluate(self.obs)
        self.assertEqual(logits.shape, (3,))
        self.assertEqual(value.shape, ())
        actions, log_probs, values = self.ppo.act(np.stack([self.obs] * 4))
        self.assertEqual(actions.shape, (4,))
        self.assertTrue(np.all(log_probs <= 0))
        self.assertEqual(values.shape, (4,))

    def test_cnn_network_shapes(self):
        ppo = PPONetwork(4, 1, nn.relu, [8], 0.9, cnn_layer=True, cnn_properties=[1, [4], [(3, 3)], [(2, 2)]])
        obs = np.zeros((1, 6, 6, 2), dtype=np.float32)
        ppo.init_network_states(0, obs, 0.01)
        logits, values = ppo.evaluate(np.zeros((5, 6, 6, 2), dtype=np.float32))
        self.assertEqual(logits.shape, (5, 4))
        self.assertEqual(values.shape, (5,))

    def test_update_follows_positive_advantages(self):
        observations = np.stack([self.obs] * 32)
        actions = np.full(32, 1)
        ppo = ppo_network(normalize_advantages=False)
        ppo.init_network_states(3, self.obs, 0.01)
        logits, _ = ppo.evaluate(observations)
        old_log_probs = np.asarray(jax.nn.log_softmax(logits)[:, 1])
        advantages = np.ones(32, dtype=np.float32)
        before = float(ppo.action_probabilities(self.obs)[1])
        for _ in range(10):
            metrics = ppo.update_online_model(observations, actions, old_log_probs, advantages, np.ones(32))
        self.assertGreater(float(ppo.action_probabilities(self.obs)[1]), before)
        self.assertEqual(set(metrics), {'loss', 'policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_fraction'})

    def test_inference_model_round_trip_and_shape_inference(self):
        self.ppo.save_model("agent", self.path, None, False)
        data = flax.serialization.msgpack_restore((self.path / "agent.model").read_bytes())
        self.assertEqual(set(data), {"params"})
        other = ppo_network()
        other.load_model("agent.model", self.path, None, (0,), False)
        self.assertFalse(other.ppo_initialized)
        for left, right in zip(self.ppo.evaluate(self.obs), other.evaluate(self.obs)):
            np.testing.assert_allclose(left, right)
        other.init_network_states(0, self.obs, 0.01)
        assert_trees_equal(self, self.ppo.online_state.params, other.online_state.params)

    def test_warm_start_from_model_file(self):
        self.ppo.save_model("agent", self.path, None, False)
        other = ppo_network()
        other.init_network_states(9, self.obs, 0.01, self.path / "agent.model")
        assert_trees_equal(self, self.ppo.online_state.params, other.online_state.params)
        self.assertEqual(int(other.online_state.step), 0)

    def test_checkpoint_restores_state_and_hyper_parameters(self):
        ppo = ppo_network(clip_eps=0.1, ent_coef=0.05)
        ppo.init_network_states(3, self.obs, 0.02)
        ppo.update_online_model(np.stack([self.obs] * 4), np.zeros(4), np.full(4, -1.0), np.ones(4), np.ones(4))
        ppo.save_checkpoint(self.path / "ckpt", 1)
        other = ppo_network()
        other.load_checkpoint(self.path / "ckpt", obs_shape=self.obs.shape)
        self.assertTrue(other.ppo_initialized)
        self.assertEqual((other.clip_eps, other.ent_coef, other.learning_rate), (0.1, 0.05, 0.02))
        assert_trees_equal(self, flax.serialization.to_state_dict(ppo.online_state), flax.serialization.to_state_dict(other.online_state))
        batch = (np.stack([self.obs] * 4), np.ones(4), np.full(4, -1.0), np.ones(4), np.ones(4))
        ppo.update_online_model(*batch)
        other.update_online_model(*batch)
        assert_trees_equal(self, ppo.online_state.params, other.online_state.params)
        with self.assertRaises(ValueError):
            ppo_network().load_checkpoint(self.path / "ckpt", obs_shape=(4,))


class SingleModelMAPPOTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_learns_cooperative_matching_task(self):
        env = MatchTargetEnv()
        mappo = SingleModelMAPPO(2, 3, 1, nn.relu, [32], 0.9, rollout_length=64, n_epochs=4, ent_coef=0.0)
        mappo.train_ppo(env, 150, 32, 0.01, 0, LOGGER, (0,))
        actions, *_ = mappo.select_actions(np.eye(3, dtype=np.float32), greedy=True)
        np.testing.assert_array_equal(actions, [0, 1, 2])

    def test_timeout_bootstraps_with_next_value(self):
        mappo = SingleModelMAPPO(2, 3, 1, nn.relu, [8], 0.9, rollout_length=4)
        obs = np.eye(3, dtype=np.float32)[:2]
        mappo.initialize_network((0,), LOGGER, obs, 0.01, 0)
        _, next_values = mappo.agent_ppo.evaluate(obs)
        mappo.store_transition(obs, [0, 1], [0.0, 0.0], [0.0, 0.0], np.ones(2), False, True, obs)
        np.testing.assert_allclose(mappo.rollout.rewards[0], 1.0 + 0.9 * np.asarray(next_values), rtol=1e-6)
        np.testing.assert_array_equal(mappo.rollout.episode_ends[0], [1.0, 1.0])
        mappo.store_transition(obs, [0, 1], [0.0, 0.0], [0.0, 0.0], np.ones(2), True, False, obs)
        np.testing.assert_array_equal(mappo.rollout.rewards[1], [1.0, 1.0])

    def test_shared_reward_uses_team_mean(self):
        mappo = SingleModelMAPPO(2, 3, 1, nn.relu, [8], 0.9, shared_reward=True)
        np.testing.assert_array_equal(mappo.compute_rewards(None, None, [1.0, 0.0], False), [0.5, 0.5])

    def test_model_and_checkpoint_file_names(self):
        mappo = SingleModelMAPPO(2, 3, 1, nn.relu, [8], 0.9)
        obs = np.eye(3, dtype=np.float32)[:2]
        mappo.initialize_network((0,), LOGGER, obs, 0.01, 0)
        mappo.save_model("food_1x1", self.path, LOGGER)
        mappo.save_checkpoint("food_1x1", self.path, LOGGER)
        self.assertTrue((self.path / "food_1x1_single_model.model").is_file())
        self.assertTrue((self.path / "food_1x1_single_model.checkpoints").is_dir())
        other = SingleModelMAPPO(2, 3, 1, nn.relu, [8], 0.9)
        other.load_checkpoint("food_1x1", self.path, LOGGER, (3,))
        assert_trees_equal(self, mappo.agent_ppo.online_state.params, other.agent_ppo.online_state.params)
        with self.assertRaises(FileNotFoundError):
            other.load_checkpoint("missing", self.path, LOGGER)


class LegibleSingleMAPPOTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.obs = np.eye(3, dtype=np.float32)[:2]
        names = {}
        for idx, goal in enumerate(['g0', 'g1']):
            dqn = DQNetwork(3, 1, nn.relu, [8], 0.9, dueling_dqn=True)
            dqn.init_network_states(idx, self.obs[0], 0.01)
            dqn.save_model(goal, self.path, None, False)
            names[goal] = goal + '.model'
        self.names = names

    def make(self, **kwargs):
        return LegibleSingleMAPPO(2, 3, 1, nn.relu, [8], 0.9, 1.0, self.path, self.names, 'g0', (3,), **kwargs)

    def test_legible_reward_is_goal_posterior(self):
        mappo = self.make()
        actions = np.array([2, 0])
        scores = [mappo.optimal_scores(goal, self.obs)[0, 2] for goal in mappo.goal_ids]
        expected = np.exp(scores[0]) / np.exp(scores).sum()
        np.testing.assert_allclose(mappo.legible_rewards(self.obs, actions), [expected], rtol=1e-5)
        mappo.goal = 'g1'
        np.testing.assert_allclose(mappo.legible_rewards(self.obs, actions), [1 - expected], rtol=1e-5)
        with self.assertRaises(ValueError):
            mappo.goal = 'unknown'

    def test_only_legible_agents_are_trained_and_teammates_follow_optimal(self):
        mappo = self.make(task_reward_weight=0.5, rollout_length=2)
        mappo.initialize_network((0,), LOGGER, self.obs, 0.01, 0)
        actions, log_probs, values = mappo.select_actions(self.obs)
        self.assertEqual(actions[1], mappo.optimal_scores('g0', self.obs[1:]).argmax())
        rewards = mappo.compute_rewards(self.obs, actions, [1.0, 1.0], False)
        np.testing.assert_allclose(rewards[0], mappo.legible_rewards(self.obs, actions)[0] + 0.5, rtol=1e-6)
        terminal = mappo.compute_rewards(self.obs, actions, [0.0, 0.0], True)
        np.testing.assert_allclose(terminal[0], mappo.legible_rewards(self.obs, actions)[0] / 0.1, rtol=1e-5)
        mappo.store_transition(self.obs, actions, log_probs, values, rewards, False, False, self.obs)
        self.assertEqual(mappo.rollout.actions.shape, (2, 1))
        self.assertTrue(mappo.store_transition(self.obs, actions, log_probs, values, rewards, False, False, self.obs))
        metrics = mappo.update_model(self.obs, 2)
        self.assertIn('policy_loss', metrics)
        self.assertEqual(mappo.rollout.size, 0)

    def test_ppo_optimal_models(self):
        names = {}
        for idx, goal in enumerate(['p0', 'p1']):
            ppo = PPONetwork(3, 1, nn.relu, [8], 0.9)
            ppo.init_network_states(idx, self.obs[0], 0.01)
            ppo.save_model(goal, self.path, None, False)
            names[goal] = goal + '.model'
        mappo = LegibleSingleMAPPO(2, 3, 1, nn.relu, [8], 0.9, 1.0, self.path, names, 'p0', (3,), optimal_model_type='ppo')
        probs = [np.asarray(jax.nn.softmax(PPONetworkFromFile(self.path, names[g]).evaluate(self.obs[0])[0]))[1] for g in ['p0', 'p1']]
        np.testing.assert_allclose(mappo.legible_rewards(self.obs, np.array([1, 0])), [probs[0] / sum(probs)], rtol=1e-5)


def PPONetworkFromFile(path, name):
    ppo = PPONetwork(3, 1, nn.relu, [8], 0.9)
    ppo.load_model(name, path, None, (3,), False)
    return ppo


if __name__ == '__main__':
    unittest.main()
