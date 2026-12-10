import unittest
from unittest.mock import Mock, patch
from pathlib import Path

import numpy as np

from scripts import maal_training
from scripts.maal_training import parser
from dl_algos.ctde_policies import DQNPolicy, PPOPolicy
from dl_algos.maal import BayesianInference, RNNInference
from trainers.train_maal import ForagingAdapter, PursuitAdapter, action_likelihoods
from dl_envs.lb_foraging.lb_foraging_coop import FoodCOOPLBForaging
from dl_envs.pursuit.pursuit_env import Action
from dl_envs.pursuit.team_pursuit_env import TeamPursuitEnv


class MAALTrainingScriptTests(unittest.TestCase):
    def test_argument_aliases(self):
        defaults = dict(policy="dqn", inference="bayesian", beta=0.01, episodes=1000,
                        max_steps=100, seed=0, output=Path("models"), agents=2, goals=2, size=8)
        for environment, agent_option, goal_option in (
            ("lb_foraging", "--players", "--foods"), ("pursuit", "--hunters", "--preys")
        ):
            with self.subTest(environment=environment):
                args = parser(environment, defaults).parse_args([
                    "--policy", "ppo", "--inference", "rnn", "--iterations", "7",
                    "--episode-steps", "4", agent_option, "3", goal_option, "2",
                    "--field-len", "9", "--beta", "0.5", "--seed", "12",
                    "--models-dir", "folder with spaces",
                ])
                self.assertEqual(
                    (args.policy, args.inference, args.episodes, args.max_steps, args.agents,
                     args.goals, args.size, args.beta, args.seed, args.output),
                    ("ppo", "rnn", 7, 4, 3, 2, 9, 0.5, 12, Path("folder with spaces")),
                )

    def test_scripts_initialize_environment_and_policy_before_training(self):
        cases = (
            ("lb_foraging", FoodCOOPLBForaging, "dqn", "bayesian", DQNPolicy, BayesianInference),
            ("pursuit", TeamPursuitEnv, "ppo", "rnn", PPOPolicy, RNNInference),
        )
        for environment, env_type, policy, inference, policy_type, inference_type in cases:
            with self.subTest(environment=environment):
                args = parser(environment, maal_training.DEFAULTS[environment]).parse_args([
                    "--policy", policy, "--inference", inference, "--episodes", "1",
                ])

                def check_initialized(passed_args, env, maal):
                    self.assertIs(passed_args, args)
                    self.assertIsInstance(env.env, env_type)
                    self.assertIsInstance(maal.inference, inference_type)
                    self.assertIsInstance(maal.decision_policy, policy_type)
                    env.set_goal(0)
                    observations, _ = env.reset()
                    maal.reset([0] * args.agents)
                    self.assertEqual(maal.decision_policy.input_size, len(maal.policy_inputs(observations)[0]))
                    self.assertIn(maal.export_agent_policy(0).act(maal.policy_inputs(observations)[0]),
                                  range(env.action_dim))

                with patch.object(maal_training, "train", side_effect=check_initialized) as training:
                    maal_training.main(environment, args)
                training.assert_called_once()

    def test_command_line_selects_the_environment(self):
        for environment, agent_option in (("lb_foraging", "--players"), ("pursuit", "--hunters")):
            with self.subTest(environment=environment):
                argv = ["maal_training.py", environment, agent_option, "3", "--episodes", "2"]
                adapter = Mock(side_effect=RuntimeError)
                with patch.object(maal_training.sys, "argv", argv), \
                     patch.dict(maal_training.ADAPTERS, {environment: adapter}), \
                     self.assertRaises(RuntimeError):
                    maal_training.main()
                # agents, goals, size, max steps, seed
                self.assertEqual(adapter.call_args.args, (3, 2, 8, 100, 0))
        for argv in (["maal_training.py"], ["maal_training.py", "unknown", "--episodes", "2"]):
            with self.subTest(argv=argv), patch.object(maal_training.sys, "argv", argv), self.assertRaises(SystemExit):
                maal_training.main()
        self.assertEqual(maal_training.DEFAULTS["pursuit"]["output"], Path("models/maal_pursuit"))


class MAALTrainingEnvironmentTests(unittest.TestCase):
    def test_foraging_goal_is_spawned_and_observation_excludes_objective(self):
        env = ForagingAdapter(2, 2, 8, 5, 1)
        try:
            env.set_goal(1)
            obs, _ = env.reset()
            self.assertEqual(env.env.obj_food, env.positions[1])
            self.assertEqual({food.position for food in env.env.foods}, set(env.positions))
            np.testing.assert_array_equal(obs[0], obs[1])
            self.assertEqual(obs.shape, (2, 8))
            result = env.step([0, 0])
            self.assertEqual(np.asarray(result[1]).shape, (2,))
        finally:
            env.env.close()

    def test_bayesian_model_prefers_movement_towards_candidate_goal(self):
        env = ForagingAdapter(2, 2, 8, 5, 1)
        try:
            env.previous = np.array([3, 3, 4, 4, 1, 3, 5, 3])
            likelihood = action_likelihoods(env, 1, 0)
            self.assertGreater(likelihood[0], likelihood[1])
            self.assertTrue(np.all((likelihood > 0) & (likelihood <= 1)))
        finally:
            env.env.close()

    def test_foraging_cooperative_load_completes_selected_goal(self):
        env = ForagingAdapter(2, 2, 8, 5, 1)
        try:
            env.set_goal(0)
            env.reset()
            env.env.field.fill(0)
            for food in env.env.foods:
                env.env.field[food.position] = 1
            env.env.spawn_players(player_levels=[1, 1], player_pos=[(1, 0), (1, 2)])
            _, rewards, terminated, _, _ = env.step([5, 5])
            self.assertTrue(terminated)
            np.testing.assert_array_equal(rewards, [5, 5])
        finally:
            env.env.close()

    def test_pursuit_reset_and_dead_prey_action_slots(self):
        env = PursuitAdapter(2, 2, 8, 5, 1)
        try:
            env.set_goal(1)
            obs, info = env.reset()
            self.assertEqual(env.env.team_objectives["team"], env.preys[1])
            self.assertEqual(info["preys_left"], 2)
            np.testing.assert_array_equal(obs[0], obs[1])
            env.env.agents[env.preys[0]].alive = False
            with patch.object(env.env.agents[env.preys[1]], "act", return_value=Action.RIGHT), \
                 patch.object(env.env, "step", return_value=(None, np.zeros(4), False, False, {})) as step:
                env.step([Action.UP, Action.DOWN])
            self.assertEqual(step.call_args.args[0], [Action.UP, Action.DOWN, Action.STAY, Action.RIGHT])
        finally:
            env.env.close()

    def test_pursuit_rewards_only_matching_team_for_capture(self):
        env = PursuitAdapter(2, 2, 8, 5, 1)
        try:
            env.set_goal(0)
            env.reset()
            env.env.agents[env.preys[0]].pos = (6, 6)
            env.env.agents[env.preys[1]].pos = (3, 3)
            env.env.agents[env.hunters[0]].pos = (3, 2)
            env.env.agents[env.hunters[1]].pos = (3, 4)
            env.env._n_preys_alive = 1
            rewards = env.env.get_rewards(env.env.field, [env.preys[1]])
            np.testing.assert_array_equal(rewards[:2], [0, 0])
            env.env.agents[env.preys[0]].pos = (3, 3)
            env.env._prey_alive_ids.remove(env.preys[0])
            rewards = env.env.get_rewards(env.env.field, [env.preys[0]])
            np.testing.assert_array_equal(rewards[:2], [1, 1])
        finally:
            env.env.close()

    def test_pursuit_target_capture_ends_team_episode(self):
        env = PursuitAdapter(2, 2, 8, 5, 1)
        try:
            env.set_goal(0)
            env.reset()
            positions = [(3, 2), (3, 4), (3, 3), (6, 6)]
            env.env.field.fill(0)
            for agent_id, position in zip(env.hunters + env.preys, positions):
                agent = env.env.agents[agent_id]
                agent.pos = position
                env.env.field[position] = agent.agent_type
            obs, rewards, terminated, _, _ = env.step([Action.STAY, Action.STAY])
            self.assertTrue(terminated)
            np.testing.assert_array_equal(rewards, [1, 1])
            np.testing.assert_array_equal(obs[0][-4:-2], [-1, -1])
        finally:
            env.env.close()


if __name__ == "__main__":
    unittest.main()
