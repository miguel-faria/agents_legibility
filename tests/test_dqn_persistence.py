import tempfile
import unittest
import logging
import os
from pathlib import Path

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium.spaces import Box, Discrete

from dl_algos.dqn import DQNetwork
from dl_algos.multi_model_madqn import MultiAgentDQN
from dl_algos.single_model_madqn import SingleModelMADQN, LegibleSingleMADQN, CentralizedMADQN


def network():
    return DQNetwork(3, 1, nn.relu, [4], 0.9)


def assert_trees_equal(test, first, second):
    first_leaves, first_structure = jax.tree_util.tree_flatten(first)
    second_leaves, second_structure = jax.tree_util.tree_flatten(second)
    test.assertEqual(first_structure, second_structure)
    for left, right in zip(first_leaves, second_leaves):
        np.testing.assert_array_equal(left, right)


class DQNPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.dqn = network()
        self.obs = np.array([0.2, 0.3], dtype=np.float32)
        self.dqn.init_network_states(4, self.obs, 0.03)
        gradient = jax.tree_util.tree_map(jnp.ones_like, self.dqn.online_state.params)
        self.dqn.online_state = self.dqn.online_state.apply_gradients(grads=gradient)

    def test_inference_model_contains_only_parameters(self):
        self.dqn.save_model("agent", self.path, None, False)
        data = flax.serialization.msgpack_restore((self.path / "agent.model").read_bytes())
        self.assertEqual(set(data), {"params"})
        other = network()
        other.load_model("agent.model", self.path, None, self.obs.shape, False)
        np.testing.assert_allclose(self.dqn.q_network.apply(self.dqn.online_state.params, self.obs),
                                   other.q_network.apply(other.online_state.params, self.obs))
        self.assertEqual(int(other.online_state.step), 0)
        self.assertFalse(other.dqn_initialized)

    def test_checkpoint_restores_optimizer_target_and_next_update(self):
        self.dqn.save_checkpoint(self.path, 7)
        other = network()
        other.load_checkpoint(self.path, obs_shape=self.obs.shape)
        self.assertTrue(other.dqn_initialized)
        assert_trees_equal(self, flax.serialization.to_state_dict(self.dqn.online_state),
                           flax.serialization.to_state_dict(other.online_state))
        assert_trees_equal(self, self.dqn.target_params, other.target_params)
        gradient = jax.tree_util.tree_map(jnp.ones_like, self.dqn.online_state.params)
        original_next = self.dqn.online_state.apply_gradients(grads=gradient)
        resumed_next = other.online_state.apply_gradients(grads=gradient)
        assert_trees_equal(self, flax.serialization.to_state_dict(original_next),
                           flax.serialization.to_state_dict(resumed_next))
        observations = jnp.stack([self.obs, self.obs])
        actions = jnp.array([[0], [1]])
        rewards = jnp.array([[1.0], [0.0]])
        dones = jnp.zeros((2, 1))
        self.dqn.update_online_model(observations, actions, observations, rewards, dones)
        other.update_online_model(observations, actions, observations, rewards, dones)
        self.dqn.update_target_model(0.5)
        other.update_target_model(0.5)
        assert_trees_equal(self, flax.serialization.to_state_dict(self.dqn.online_state),
                           flax.serialization.to_state_dict(other.online_state))
        assert_trees_equal(self, self.dqn.target_params, other.target_params)
        with self.assertRaises(ValueError):
            network().load_checkpoint(self.path, obs_shape=(3,))
        by_epoch = network()
        by_epoch.load_checkpoint(self.path, epoch=7)
        self.assertEqual(int(by_epoch.online_state.step), 1)

    def test_legacy_model_detection_and_explicit_loader(self):
        (self.path / "old.model").write_bytes(flax.serialization.to_bytes(self.dqn.online_state))
        other = network()
        with self.assertWarnsRegex(UserWarning, "legacy TrainState"):
            other.load_model("old.model", self.path, None, self.obs.shape, False)
        assert_trees_equal(self, self.dqn.online_state.params, other.online_state.params)
        self.assertEqual(int(other.online_state.step), 0)
        other.load_model_legacy("old.model", self.path, None, self.obs.shape, False)
        self.assertEqual(int(other.online_state.step), 1)

    def test_warm_start_uses_new_model_format(self):
        self.dqn.save_model("agent", self.path, None, False)
        other = network()
        other.init_network_states(6, self.obs, 0.05, self.path / "agent.model")
        assert_trees_equal(self, self.dqn.online_state.params, other.online_state.params)
        assert_trees_equal(self, flax.core.freeze(other.online_state.params), other.target_params)
        self.assertEqual(int(other.online_state.step), 0)

    def test_missing_checkpoint_raises(self):
        with self.assertRaises(FileNotFoundError):
            network().load_checkpoint(self.path / "missing")

    def test_relative_checkpoint_path(self):
        relative = Path(os.path.relpath(self.path / "relative"))
        self.dqn.save_checkpoint(relative, 1)
        other = network()
        other.load_checkpoint(relative)
        assert_trees_equal(self, self.dqn.target_params, other.target_params)

    def test_legacy_training_restore_and_inference_rejection(self):
        legacy = self.path / "old.model"
        legacy.write_bytes(flax.serialization.to_bytes(self.dqn.online_state))
        other = network()
        with self.assertWarnsRegex(UserWarning, "target network is not saved"):
            other.load_checkpoint(legacy, obs_shape=self.obs.shape, learning_rate=0.03)
        assert_trees_equal(self, flax.serialization.to_state_dict(self.dqn.online_state),
                           flax.serialization.to_state_dict(other.online_state))
        assert_trees_equal(self, flax.core.freeze(other.online_state.params), other.target_params)
        self.dqn.save_model("inference", self.path, None, False)
        with self.assertRaisesRegex(ValueError, "inference parameters"):
            network().load_checkpoint(self.path / "inference.model", obs_shape=self.obs.shape, learning_rate=0.03)

    def test_wrapper_checkpoint_and_goal_model_loading(self):
        action_space, observation_space = Discrete(3), Box(-1, 1, shape=(2,), dtype=np.float32)
        logger = logging.getLogger("test_dqn_persistence")
        args = (2, 3, 1, nn.relu, [4], 20, 0.9, action_space, observation_space, False)
        source = SingleModelMADQN(*args)
        source.agent_dqn.init_network_states(4, self.obs, 0.03)
        source.agent_dqn.online_state = self.dqn.online_state
        source.save_model("goal", self.path, logger)
        source.save_checkpoint("goal", self.path, logger)
        other = SingleModelMADQN(*args)
        other.load_checkpoint("goal_single_model.model", self.path, logger, self.obs.shape, 0.1)
        assert_trees_equal(self, flax.serialization.to_state_dict(source.agent_dqn.online_state),
                           flax.serialization.to_state_dict(other.agent_dqn.online_state))
        legacy = self.path / "old.model"
        legacy.write_bytes(flax.serialization.to_bytes(self.dqn.online_state))
        with self.assertWarnsRegex(UserWarning, "legacy TrainState"):
            legible = LegibleSingleMADQN(2, 3, 1, nn.relu, [4], 20, 0.9, 0.1,
                                         action_space, observation_space, False, False, self.path,
                                         {"new": "goal_single_model.model", "old": "old.model"}, "new")
        assert_trees_equal(self, self.dqn.online_state.params, legible.optimal_model("new").params)
        assert_trees_equal(self, self.dqn.online_state.params, legible.optimal_model("old").params)
        joint_obs = Box(-1, 1, shape=(2, 2), dtype=np.float32)
        legible_vdn = LegibleSingleMADQN(2, 3, 1, nn.relu, [4], 20, 0.9, 0.1,
                                         action_space, joint_obs, False, False, self.path,
                                         {"new": "goal_single_model.model"}, "new", use_vdn=True)
        assert_trees_equal(self, self.dqn.online_state.params, legible_vdn.optimal_model("new").params)

    def test_incompatible_model_shape_is_rejected(self):
        self.dqn.save_model("agent", self.path, None, False)
        with self.assertRaisesRegex(ValueError, "architecture or observation shape"):
            network().load_model("agent.model", self.path, None, (3,), False)
        other = network()
        other.load_model("agent.model", self.path, None, (0,), False)
        assert_trees_equal(self, self.dqn.online_state.params, other.online_state.params)

    def test_multi_agent_models_are_saved_separately(self):
        action_space, observation_space = Discrete(3), Box(-1, 1, shape=(2,), dtype=np.float32)
        args = (2, ["a", "b"], 3, 1, nn.relu, [4], 20, 0.9, action_space, observation_space, False)
        source = MultiAgentDQN(*args)
        for index, dqn in enumerate(source.agent_dqns.values()):
            dqn.init_network_states(index, self.obs, 0.03)
        source.save_models("team", self.path)
        source.save_checkpoints("team", self.path)
        other = MultiAgentDQN(*args)
        other.load_models("team", self.path, logging.getLogger("test_dqn_persistence"), self.obs.shape)
        for agent_id in source.agent_ids:
            assert_trees_equal(self, source.agent_dqns[agent_id].online_state.params,
                               other.agent_dqns[agent_id].online_state.params)
        other.load_checkpoints("team", self.path, obs_shape=self.obs.shape)
        for agent_id in source.agent_ids:
            assert_trees_equal(self, source.agent_dqns[agent_id].target_params,
                               other.agent_dqns[agent_id].target_params)

    def test_cnn_inference_and_goal_models(self):
        action_space = Discrete(3)
        observation_space = Box(-1, 1, shape=(2, 4, 4), dtype=np.float32)
        cnn_properties = [1, [4], [(3, 3)], [(2, 2)]]
        cnn_obs = np.zeros((1, 4, 4, 2), dtype=np.float32)
        source = DQNetwork(3, 1, nn.relu, [4], 0.9, cnn_layer=True, cnn_properties=cnn_properties)
        source.init_network_states(4, cnn_obs, 0.03)
        source.save_model("cnn", self.path, None, False)
        other = DQNetwork(3, 1, nn.relu, [4], 0.9, cnn_layer=True, cnn_properties=cnn_properties)
        other.load_model("cnn.model", self.path, None, cnn_obs.shape[1:], False)
        assert_trees_equal(self, source.online_state.params, other.online_state.params)
        legible = LegibleSingleMADQN(2, 3, 1, nn.relu, [4], 20, 0.9, 0.1,
                                     action_space, observation_space, False, False, self.path,
                                     {"goal": "cnn.model"}, "goal", use_cnn=True,
                                     cnn_properties=cnn_properties)
        assert_trees_equal(self, source.online_state.params, legible.optimal_model("goal").params)
        joint_obs = Box(-1, 1, shape=(2, 2, 4, 4), dtype=np.float32)
        legible_vdn = LegibleSingleMADQN(2, 3, 1, nn.relu, [4], 20, 0.9, 0.1,
                                         action_space, joint_obs, False, False, self.path,
                                         {"goal": "cnn.model"}, "goal", use_vdn=True, use_cnn=True,
                                         cnn_properties=cnn_properties)
        assert_trees_equal(self, source.online_state.params, legible_vdn.optimal_model("goal").params)

    def test_centralized_wrapper_persistence(self):
        action_space = Discrete(3)
        observation_space = Box(-1, 1, shape=(2, 4, 4, 2), dtype=np.float32)
        cnn_properties = [1, [4], [(3, 3)], [(2, 2)]]
        args = (2, 3, 1, lambda action: action, nn.relu, [4], 20, 0.9,
                action_space, observation_space, False)
        source = CentralizedMADQN(*args, use_cnn=True, cnn_properties=cnn_properties)
        obs = np.zeros((1, 2, 4, 4, 2), dtype=np.float32)
        source.madqn.init_network_states(4, obs, 0.03)
        logger = logging.getLogger("test_dqn_persistence")
        source.save_model("central", self.path, logger)
        source.save_checkpoint("central", self.path, logger)
        other = CentralizedMADQN(*args, use_cnn=True, cnn_properties=cnn_properties)
        other.load_model("central_ctce.model", self.path, logger, obs.shape)
        assert_trees_equal(self, source.madqn.online_state.params, other.madqn.online_state.params)
        other.load_checkpoint("central_ctce.model", self.path, logger, obs.shape, 0.03)
        assert_trees_equal(self, source.madqn.target_params, other.madqn.target_params)


if __name__ == "__main__":
    unittest.main()
