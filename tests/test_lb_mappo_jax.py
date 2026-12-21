#! /usr/bin/env python
"""
Tests of the end-to-end MAPPO baseline for LB-Foraging (trainers/lb_jax_mappo_common.py, trainers/train_lb_mappo_jax.py and
scripts/run_train_lb_mappo_jax.py): goal-free follower observations, consecutive targets, recurrent actors, GAE, value normalisation,
updates, evaluation, persistence, the trainer end to end and the launcher; and of the legible leader (--legible): target posterior,
rewards, separate returns of the two roles, reference checks and scripts/run_train_lb_mappo_legible_jax.py; and of the curriculum learning
(--curriculum): initial parameters and critic warm-up.

Run from the repository root with src and the root on PYTHONPATH: python -m unittest tests.test_lb_mappo_jax
"""

import os
import shlex
import shutil
import tempfile
import unittest
import numpy as np
import jax
import jax.numpy as jnp
import yaml

os.environ.setdefault('WANDB_MODE', 'disabled')

from dl_envs.lb_foraging_jax import LBForagingJax
from dl_envs.lb_foraging_jax.lb_foraging_jax import Action, REWARD_PICK
from trainers.lb_jax_mappo_common import (SequentialObjectivesEnv, SeqState, MAPPONetworks, MAPPOConfig, compute_gae, init_value_norm,
                                          update_value_norm, normalize, denormalize, make_optimizer, make_update, make_train_chunk, init_runner,
                                          make_evaluate, save_models, load_models, save_checkpoint, load_checkpoint, LegibilityReward, LEADER_CRITIC)
from trainers import train_lb_mappo_jax
from scripts import run_train_lb_mappo_jax, run_train_lb_mappo_legible_jax
from scripts.mappo_config import CURRICULUM_KEYS
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
FOOD_LOCS = [(1, 1), (3, 3), (1, 3)]
CNN = (1, (4,), ((3, 3),), ((2, 2),))


def make_env(grid=False, obs_layout='fixed', max_steps=20, n_agents=2):
	# food_level == max_player_level * n_agents so that the legacy vector layout has the same size on reset and step
	return LBForagingJax(n_agents, 1, (5, 5), FOOD_LOCS, 5, max_steps, True, n_agents, grid_observation=grid, obs_layout=obs_layout)


def seq_state(env, agent_pos, objective, objectives_done=0, food_active=(True, True, True), timestep=0):
	return SeqState(env=env.make_state(agent_pos, [1] * env.n_agents, [env.n_agents] * 3, food_active, objective, n_spawn=3,
	                                     timestep=timestep),
	                objectives_done=jnp.int32(objectives_done))


def small_nets(env, leader_gru=0, follower_gru=8, cnn=None):
	return MAPPONetworks(env.n_actions, 1, [16], 1, [16], leader_gru, follower_gru, cnn)


def small_config(n_updates=2, **kwargs):
	values = dict(n_envs=4, rollout_steps=8, n_updates=n_updates, epochs=2, minibatches=2, gamma=0.99, gae_lambda=0.95, clip_eps=0.2, vf_coef=0.5,
	              ent_coef=0.01, ent_coef_final=0.0, value_norm=True)
	values.update(kwargs)
	return MAPPOConfig(**values)


class ObservationTests(unittest.TestCase):

	def test_follower_observation_is_goal_free(self):
		for grid, layout in ((False, 'legacy'), (False, 'fixed'), (True, 'legacy')):
			env = make_env(grid, layout)
			seq = SequentialObjectivesEnv(env, 2)
			for key in range(5):
				_, state = seq.reset(jax.random.PRNGKey(key), 3)
				for on_reset in (True, False):
					with self.subTest(grid=grid, layout=layout, key=key, on_reset=on_reset):
						blind = [np.asarray(seq.blind_obs(state.env.replace(objective=jnp.int32(k)), on_reset)) for k in range(3)]
						informed = [np.asarray(seq.informed_obs(state.env.replace(objective=jnp.int32(k)), on_reset)) for k in range(3)]
						for k in (1, 2):
							np.testing.assert_array_equal(blind[0], blind[k])
						self.assertTrue(any(not np.array_equal(informed[0], informed[k]) for k in (1, 2)))

	def test_goal_access_variants(self):
		env = make_env()
		state = seq_state(env, [[0, 0], [4, 4]], objective=1)
		informed = np.asarray(SequentialObjectivesEnv(env, 2).informed_obs(state.env))
		blind = np.asarray(SequentialObjectivesEnv(env, 2).blind_obs(state.env))
		for access, leader, follower in (('leader', informed, blind), ('both', informed, informed), ('none', blind, blind)):
			with self.subTest(access=access):
				obs = SequentialObjectivesEnv(env, 2, access).observe(state)
				np.testing.assert_array_equal(np.asarray(obs.actors[0]), leader[0])
				np.testing.assert_array_equal(np.asarray(obs.actors[1]), follower[1])
				# The critic always sees the goal-aware observations and the target
				np.testing.assert_array_equal(np.asarray(obs.state), informed.reshape(-1))
				np.testing.assert_array_equal(np.asarray(obs.extras[:3]), [0, 1, 0])

	def test_grid_state_stacks_agent_layers(self):
		env = make_env(grid=True)
		seq = SequentialObjectivesEnv(env, 2)
		obs, state = seq.reset(jax.random.PRNGKey(0), 3)
		self.assertEqual(obs.state.shape, (8, 11, 11))
		self.assertEqual(seq.state_shape, (8, 11, 11))
		np.testing.assert_array_equal(np.asarray(obs.actors[1, 3]), 0)
		self.assertGreater(float(obs.actors[0, 3].sum()), 0)

	def test_invalid_settings(self):
		with self.assertRaises(ValueError):
			SequentialObjectivesEnv(make_env(), 2, 'follower')
		with self.assertRaises(ValueError):
			SequentialObjectivesEnv(make_env(n_agents=1), 1)
		with self.assertRaises(ValueError):
			SequentialObjectivesEnv(make_env(), 0)


class SequentialObjectivesTests(unittest.TestCase):

	def setUp(self):
		self.env = make_env()
		self.seq = SequentialObjectivesEnv(self.env, 2)
		self.load = jnp.array([Action.LOAD, Action.LOAD])

	def test_picking_a_target_draws_a_new_one(self):
		state = seq_state(self.env, [[0, 1], [1, 0]], objective=0)
		for key in range(10):
			obs, new_state, reward, done, success, picked = self.seq.step(jax.random.PRNGKey(key), state, self.load)
			self.assertTrue(bool(picked))
			self.assertFalse(bool(done) or bool(success))
			self.assertEqual(int(new_state.objectives_done), 1)
			self.assertIn(int(new_state.env.objective), (1, 2))
			self.assertFalse(bool(new_state.env.food_active[0]))
			self.assertAlmostEqual(float(reward), 2 * REWARD_PICK)
			np.testing.assert_array_equal(np.asarray(obs.actors), np.asarray(self.seq.observe(new_state).actors))

	def test_last_objective_ends_in_success(self):
		state = seq_state(self.env, [[2, 3], [3, 2]], objective=1, objectives_done=1, food_active=(False, True, True))
		_, new_state, reward, done, success, picked = self.seq.step(jax.random.PRNGKey(0), state, self.load)
		self.assertTrue(bool(done) and bool(success) and bool(picked))
		self.assertEqual(int(new_state.objectives_done), 2)

	def test_wrong_food_keeps_the_target(self):
		state = seq_state(self.env, [[0, 3], [1, 2]], objective=0)
		_, new_state, reward, done, success, picked = self.seq.step(jax.random.PRNGKey(0), state, self.load)
		self.assertFalse(bool(picked) or bool(done))
		self.assertEqual(int(new_state.env.objective), 0)
		self.assertEqual(np.asarray(new_state.env.food_active).tolist(), [True, True, False])
		self.assertEqual(float(reward), 0.0)

	def test_timeout_ends_without_success(self):
		state = seq_state(self.env, [[4, 4], [4, 0]], objective=0, timestep=self.env.max_steps)
		_, _, _, done, success, _ = self.seq.step(jax.random.PRNGKey(0), state, jnp.array([Action.NONE, Action.NONE]))
		self.assertTrue(bool(done))
		self.assertFalse(bool(success))

	def test_autoreset_starts_a_new_episode(self):
		state = seq_state(self.env, [[2, 3], [3, 2]], objective=1, objectives_done=1, food_active=(False, True, True))
		obs, new_state, _, done, success, _ = self.seq.step_autoreset(jax.random.PRNGKey(0), state, self.load)
		self.assertTrue(bool(done) and bool(success))
		self.assertEqual(int(new_state.objectives_done), 0)
		self.assertEqual(int(new_state.env.timestep), 0)
		self.assertEqual(int(np.sum(np.asarray(new_state.env.food_active))), 3)
		self.assertTrue(bool(new_state.env.food_active[int(new_state.env.objective)]))


class NetworkTests(unittest.TestCase):

	def setUp(self):
		self.env = make_env(n_agents=3)
		self.seq = SequentialObjectivesEnv(self.env, 2)
		self.obs, _ = self.seq.reset(jax.random.PRNGKey(0), 3)
		self.actor_obs = jax.random.normal(jax.random.PRNGKey(1), (4, 2, 3, *self.env.obs_shape))

	def test_followers_map_to_their_environment_and_agent(self):
		nets = small_nets(self.env)
		params = nets.init_params(jax.random.PRNGKey(2), self.obs)
		h_leader, h_follower = nets.init_hidden(2, 3)
		resets = jnp.zeros((4, 2), bool)
		_, _, logits = nets.policy_logits(params, h_leader, h_follower, self.actor_obs, resets)
		self.assertEqual(logits.shape, (4, 2, 3, self.env.n_actions))
		for e in range(2):
			_, leader = nets.leader.apply(params['leader'], jnp.zeros((1, 1)), self.actor_obs[:, e:e + 1, 0], resets[:, :1])
			np.testing.assert_allclose(np.asarray(logits[:, e, 0]), np.asarray(leader[:, 0]), rtol=1e-5, atol=1e-6)
			for f in (1, 2):
				_, follower = nets.follower.apply(params['follower'], jnp.zeros((1, 8)), self.actor_obs[:, e:e + 1, f], resets[:, :1])
				np.testing.assert_allclose(np.asarray(logits[:, e, f]), np.asarray(follower[:, 0]), rtol=1e-5, atol=1e-6)

	def test_gru_reset_and_memory(self):
		nets = small_nets(self.env)
		params = nets.init_params(jax.random.PRNGKey(2), self.obs)
		h_leader, h_follower = nets.init_hidden(2, 3)
		no_reset = jnp.zeros((4, 2), bool)
		reset_at_2 = no_reset.at[2].set(True)
		_, _, plain = nets.policy_logits(params, h_leader, h_follower, self.actor_obs, no_reset)
		_, _, reset = nets.policy_logits(params, h_leader, h_follower, self.actor_obs, reset_at_2)
		_, _, fresh = nets.policy_logits(params, h_leader, h_follower, self.actor_obs[2:], no_reset[2:])
		np.testing.assert_allclose(np.asarray(reset[2:]), np.asarray(fresh), rtol=1e-5, atol=1e-6)
		np.testing.assert_allclose(np.asarray(reset[:2]), np.asarray(plain[:2]), rtol=1e-5, atol=1e-6)
		# The recurrent followers remember the past, the feed-forward leader does not
		self.assertFalse(np.allclose(np.asarray(plain[2:, :, 1:]), np.asarray(fresh[:, :, 1:])))
		np.testing.assert_allclose(np.asarray(plain[2:, :, 0]), np.asarray(fresh[:, :, 0]), rtol=1e-5, atol=1e-6)

	def test_cnn_networks(self):
		env = make_env(grid=True)
		seq = SequentialObjectivesEnv(env, 2)
		obs, _ = seq.reset(jax.random.PRNGKey(0), 3)
		nets = small_nets(env, leader_gru=4, cnn=CNN)
		params = nets.init_params(jax.random.PRNGKey(2), obs)
		h_leader, h_follower = nets.init_hidden(1, 2)
		h_leader, h_follower, logits = nets.policy_logits(params, h_leader, h_follower, obs.actors[None, None], jnp.ones((1, 1), bool))
		self.assertEqual(logits.shape, (1, 1, 2, env.n_actions))
		self.assertEqual(h_leader.shape, (1, 4))
		self.assertEqual(nets.value(params, obs.state[None, None], obs.extras[None, None]).shape, (1, 1))


class AlgorithmTests(unittest.TestCase):

	def test_gae_matches_reference(self):
		rng = np.random.default_rng(0)
		values, rewards = rng.normal(size=(6, 3)).astype(np.float32), rng.normal(size=(6, 3)).astype(np.float32)
		dones = rng.random((6, 3)) < 0.3
		last = rng.normal(size=3).astype(np.float32)
		gamma, lam = 0.9, 0.8
		adv = np.zeros_like(values)
		next_adv, next_value = np.zeros(3), last
		for t in reversed(range(6)):
			delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
			next_adv = delta + gamma * lam * (1 - dones[t]) * next_adv
			adv[t], next_value = next_adv, values[t]
		advantages, returns = compute_gae(jnp.asarray(values), jnp.asarray(rewards), jnp.asarray(dones), jnp.asarray(last), gamma, lam)
		np.testing.assert_allclose(np.asarray(advantages), adv, rtol=1e-5, atol=1e-5)
		np.testing.assert_allclose(np.asarray(returns), adv + values, rtol=1e-5, atol=1e-5)

	def test_value_norm_tracks_all_batches(self):
		rng = np.random.default_rng(1)
		batches = [rng.normal(3.0, 2.0, size=50).astype(np.float32) for _ in range(4)]
		norm = init_value_norm()
		for batch in batches:
			norm = update_value_norm(norm, jnp.asarray(batch))
		data = np.concatenate(batches)
		self.assertAlmostEqual(float(norm.mean), data.mean(), places=3)
		self.assertAlmostEqual(float(norm.var), data.var(), places=2)
		x = jnp.asarray([0.5, 4.0])
		np.testing.assert_allclose(np.asarray(denormalize(norm, normalize(norm, x))), np.asarray(x), rtol=1e-5)

	def make_runner(self, n_updates=2, value_norm=True):
		env = make_env()
		seq = SequentialObjectivesEnv(env, 2)
		nets = small_nets(env)
		config = small_config(n_updates, value_norm=value_norm)
		tx = make_optimizer(1e-3, 0.5)
		runner = init_runner(seq, nets, tx, config.n_envs, 3, jax.random.PRNGKey(0))
		return seq, nets, config, tx, runner

	def test_train_chunk_stops_at_the_number_of_updates(self):
		seq, nets, config, _, runner = self.make_runner()
		params0 = jax.device_get(runner.train_state.params)
		chunk = make_train_chunk(make_update(seq, nets, config, jnp.int8), 3, config.n_updates)
		runner, metrics = chunk(runner, jax.random.PRNGKey(1))
		metrics = jax.device_get(metrics)
		self.assertEqual(int(runner.update_idx), 2)
		self.assertEqual(int(runner.env_steps), 2 * config.n_envs * config.rollout_steps)
		self.assertTrue(np.all(np.isfinite(metrics['pg_loss'][:2])))
		self.assertTrue(np.isnan(metrics['pg_loss'][2]))
		self.assertEqual(int(metrics['episodes_done'][2]), 0)
		self.assertGreater(float(runner.value_norm.count), 1.0)
		changed = jax.tree_util.tree_map(lambda a, b: not np.allclose(a, b), params0, jax.device_get(runner.train_state.params))
		self.assertTrue(all(any(jax.tree_util.tree_leaves(changed[role])) for role in ('leader', 'follower', 'critic')))
		# Episodes are counted once: completed episodes in the metrics = runner counter
		self.assertEqual(int(metrics['episodes_done'].sum()), int(runner.episodes))

	def test_critic_warmup(self):
		seq, nets, config, _, runner = self.make_runner(n_updates=3)
		config = config.replace(critic_warmup=2, epochs=1, minibatches=1)		# one gradient step per update
		chunk = make_train_chunk(make_update(seq, nets, config, jnp.int8), 1, config.n_updates)
		step = lambda a, b, role: max(float(np.abs(x - y).max()) for x, y in zip(jax.tree_util.tree_leaves(a[role]), jax.tree_util.tree_leaves(b[role])))
		params = [jax.device_get(runner.train_state.params)]
		for key in range(3):
			runner, _ = chunk(runner, jax.random.PRNGKey(key))
			params.append(jax.device_get(runner.train_state.params))
		for before, after in zip(params[:2], params[1:3]):
			self.assertEqual((step(before, after, 'leader'), step(before, after, 'follower')), (0.0, 0.0))
			self.assertGreater(step(before, after, 'critic'), 0.0)
		# Then a normal first Adam step: at most the learning rate (make_runner's 1e-3)
		for role in ('leader', 'follower'):
			self.assertGreater(step(params[2], params[3], role), 0.0)
			self.assertLessEqual(step(params[2], params[3], role), 1.01e-3)

	def test_evaluation(self):
		seq, nets, config, _, runner = self.make_runner()
		evaluate = make_evaluate(seq, nets, 6)
		first = jax.device_get(evaluate(runner.train_state.params, jax.random.PRNGKey(3), jnp.int32(3)))
		second = jax.device_get(evaluate(runner.train_state.params, jax.random.PRNGKey(3), jnp.int32(3)))
		for a, b in zip(first, second):
			np.testing.assert_array_equal(a, b)
		success, length, objectives, returns, first_targets = first
		self.assertEqual(success.shape, (6,))
		self.assertTrue(np.all(objectives <= 2))
		self.assertTrue(np.all(objectives[success] == 2))
		self.assertTrue(np.all(length[~success] == seq.max_steps + 1))
		self.assertTrue(np.all((0 <= first_targets) & (first_targets < 3)))

	def test_models_and_checkpoint_round_trip(self):
		seq, nets, config, tx, runner = self.make_runner()
		runner, _ = make_train_chunk(make_update(seq, nets, config, jnp.int8), 1, 1)(runner, jax.random.PRNGKey(1))
		with tempfile.TemporaryDirectory() as tmp:
			params = jax.device_get(runner.train_state.params)
			save_models(params, Path(tmp), {'goal_access': 'leader'})
			save_checkpoint(runner, Path(tmp))
			template = nets.init_params(jax.random.PRNGKey(9), jax.tree_util.tree_map(lambda x: x[0], runner.obs))
			loaded = load_models(Path(tmp), template)
			for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(loaded)):
				np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
			with open(Path(tmp) / 'mappo_config.yaml') as file:
				self.assertEqual(yaml.safe_load(file), {'goal_access': 'leader'})
			fresh = init_runner(seq, nets, tx, config.n_envs, 3, jax.random.PRNGKey(5))
			restored = load_checkpoint(fresh, Path(tmp) / 'mappo.checkpoint')
			for a, b in zip(jax.tree_util.tree_leaves(runner.train_state), jax.tree_util.tree_leaves(restored.train_state)):
				np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
			self.assertEqual(float(restored.value_norm.mean), float(runner.value_norm.mean))


class LegibilityTests(unittest.TestCase):

	def make_reward(self, env, reward_type='simple', beta=1.0, temp=1.0, gamma=0.99):
		nets = small_nets(env)
		obs, _ = SequentialObjectivesEnv(env, 2).reset(jax.random.PRNGKey(0), 3)
		# Larger weights than at initialisation, so that the reference's probabilities differ between targets
		params = jax.tree_util.tree_map(lambda x: x * 3, nets.init_params(jax.random.PRNGKey(1), obs))['leader']
		params['params']['actor_out']['kernel'] = params['params']['actor_out']['kernel'] * 100
		return LegibilityReward(env, nets.leader, reward_type, beta, temp, gamma), nets, params

	def test_posterior_matches_the_definition(self):
		for grid, layout in ((False, 'legacy'), (False, 'fixed')):
			env = make_env(grid, layout)
			seq = SequentialObjectivesEnv(env, 2)
			reward, nets, params = self.make_reward(env, beta=0.7, temp=0.5)
			for active, timestep in (((True, True, True), 0), ((True, True, True), 3), ((True, False, True), 5)):
				with self.subTest(layout=layout, active=active, timestep=timestep):
					state = seq_state(env, [[0, 1], [4, 4]], 2, food_active=active, timestep=timestep).env
					scores = []
					for goal in range(3):
						obs = seq.informed_obs(state.replace(objective=jnp.int32(goal)), on_reset=timestep == 0)[0]
						logits = nets.leader.apply(params, jnp.zeros((1, 1)), jnp.asarray(obs, jnp.float32)[None, None], jnp.zeros((1, 1), bool))[1][0, 0]
						scores.append(0.7 * np.asarray(jax.nn.log_softmax(logits)) / 0.5)
					likelihood = np.exp(np.array(scores)) * np.array(active)[:, None]
					expected = likelihood[2] / likelihood.sum(axis=0)
					self.assertGreater(np.ptp(expected), 1e-3)
					batch = jax.tree_util.tree_map(lambda x: jnp.repeat(x[None], 6, axis=0), state)
					np.testing.assert_allclose(np.asarray(reward.target_posterior(params, batch, jnp.arange(6))), expected, rtol=1e-3, atol=1e-5)

	def test_a_single_candidate_is_certain(self):
		env = make_env()
		reward, _, params = self.make_reward(env)
		state = seq_state(env, [[0, 1], [4, 4]], 1, food_active=(False, True, False)).env
		batch = jax.tree_util.tree_map(lambda x: x[None], state)
		self.assertAlmostEqual(float(reward.target_posterior(params, batch, jnp.array([2]))[0]), 1.0, places=5)

	def test_reward_types(self):
		env = make_env()
		posterior, team, picked = jnp.array([0.5, 0.5, 0.25]), jnp.array([0.0, 2.0, 10.0]), jnp.array([False, False, True])
		for reward_type, expected in (('simple', [0.5, 0.5, 2.5]), ('reward', [0.0005, 1.0, 25.0]), ('info', [0.5, 2.5, 102.5])):
			with self.subTest(reward=reward_type):
				reward, *_ = self.make_reward(env, reward_type, gamma=0.9)
				np.testing.assert_allclose(np.asarray(reward.rewards(posterior, team, picked)), expected, rtol=1e-4)

	def test_invalid_rewards_and_recurrent_references(self):
		env = make_env()
		with self.assertRaises(ValueError):
			LegibilityReward(env, small_nets(env).leader, 'q_vals', 1.0, 1.0, 0.99)
		with self.assertRaises(ValueError):
			LegibilityReward(env, small_nets(env, leader_gru=4).leader, 'simple', 1.0, 1.0, 0.99)
		with self.assertRaises(ValueError):
			make_update(SequentialObjectivesEnv(env, 2), small_nets(env), small_config(), jnp.float32, self.make_reward(env)[0])

	def test_update_keeps_the_returns_of_the_roles_apart(self):
		env = make_env()
		seq = SequentialObjectivesEnv(env, 2)
		config = small_config()
		nets = MAPPONetworks(env.n_actions, 1, [16], 1, [16], 0, 8, legible=True)
		tx = make_optimizer(1e-3, 0.5)
		runners = {}
		for reward_type in ('simple', 'reward'):
			reward, _, ref_params = self.make_reward(env, reward_type)
			runner = init_runner(seq, nets, tx, config.n_envs, 3, jax.random.PRNGKey(0), ref_params=ref_params)
			before = jax.device_get((runner.train_state.params, runner.ref_params))
			runner, metrics = make_train_chunk(make_update(seq, nets, config, jnp.float32, reward), 1, 1)(runner, jax.random.PRNGKey(1))
			after = jax.device_get((runner.train_state.params, runner.ref_params))
			changed = {role: any(not np.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(before[0][role]), jax.tree_util.tree_leaves(after[0][role])))
			           for role in before[0]}
			self.assertEqual(changed, {'leader': True, 'follower': True, 'critic': True, LEADER_CRITIC: True})
			jax.tree_util.tree_map(np.testing.assert_array_equal, before[1], after[1])
			self.assertTrue(0 < float(metrics['posterior'][0]) < 1)
			runners[reward_type] = runner
		# The first rollout is the same for both rewards: same team returns, different legibility returns
		self.assertEqual(float(runners['simple'].value_norm.mean), float(runners['reward'].value_norm.mean))
		self.assertNotAlmostEqual(float(runners['simple'].leader_value_norm.mean), float(runners['reward'].leader_value_norm.mean))

		with tempfile.TemporaryDirectory() as tmp:
			save_checkpoint(runners['simple'], Path(tmp))
			restored = load_checkpoint(init_runner(seq, nets, tx, config.n_envs, 3, jax.random.PRNGKey(5), ref_params=ref_params), Path(tmp) / 'mappo.checkpoint')
			self.assertEqual(float(restored.leader_value_norm.mean), float(runners['simple'].leader_value_norm.mean))


class TrainerTests(unittest.TestCase):

	def setUp(self):
		self.tmp = Path(tempfile.mkdtemp())
		shutil.copytree(ROOT / 'data' / 'configs', self.tmp / 'data' / 'configs')

	def tearDown(self):
		shutil.rmtree(self.tmp, ignore_errors=True)

	def run_trainer(self, *extra):
		train_lb_mappo_jax.main(['--nagents', '2', '--architecture', 'v3', '--total-steps', '64', '--n-envs', '4', '--rollout-steps', '8',
		                         '--updates-per-chunk', '1', '--minibatches', '2', '--epochs', '1', '--gru-size', '8', '--player-level', '1',
		                         '--field-size', '8', '--n-food', '8', '--food-level', '2', '--steps-episode', '10', '--n-foods-spawn', '2',
		                         '--obs-layout', 'fixed', '--eval-every', '1', '--models-dir', str(self.tmp / 'models'), '--data-dir', str(self.tmp / 'data'),
		                         '--logs-dir', str(self.tmp / 'logs'), *extra])

	def test_trainer_end_to_end(self):
		self.run_trainer('--seeds', '1', '2')
		model_path = self.tmp / 'models' / 'lb_coop_mappo_jax_fixed-obs' / '8x8-field' / '2-agents' / '2-foods_2-food-level'
		for seed in ('1', '2'):
			runs = list((model_path / seed).iterdir())
			self.assertEqual(len(runs), 1)
			for name in ('mappo_leader.model', 'mappo_follower.model', 'mappo_critic.model', 'mappo_config.yaml', 'mappo.checkpoint'):
				self.assertTrue((runs[0] / name).is_file(), name)
		with open(runs[0] / 'mappo_config.yaml') as file:
			config = yaml.safe_load(file)
		self.assertEqual((config['goal_access'], config['n_objectives'], config['follower_gru'], config['leader_gru'], config['seed']), ('leader', 1, 8, 0, 2))
		perf_file = self.tmp / 'data' / 'performances' / 'lb_foraging' / 'train_performances_mappo_2a_fixed-obs_jax.yaml'
		with open(perf_file) as file:
			self.assertIn('2-food', yaml.safe_load(file)['8x8'])
		log = next((self.tmp / 'logs').iterdir()).read_text()
		self.assertIn('Chunk 2: updates 2/2', log)
		self.assertIn('Test at', log)

	def test_variant_directories(self):
		self.run_trainer('--goal-access', 'both', '--seeds', '1')
		self.assertTrue((self.tmp / 'models' / 'lb_coop_mappo_informed_jax_fixed-obs').is_dir())
		self.assertTrue((self.tmp / 'data' / 'performances' / 'lb_foraging' / 'train_performances_mappo_informed_2a_fixed-obs_jax.yaml').is_file())
		self.assertEqual(train_lb_mappo_jax.model_dir_name(False, 'none', 'legacy'), 'lb_coop_mixed_mappo_blind_jax')

	def test_legible_leader_needs_its_reference(self):
		self.run_trainer('--legible', '--seeds', '1')
		self.assertIn('Reference leader not found', next((self.tmp / 'logs').iterdir()).read_text())
		self.assertFalse((self.tmp / 'models' / 'lb_coop_mappo_legible_jax_fixed-obs').exists())

		self.run_trainer('--goal-access', 'both', '--seeds', '1')
		config = Path('8x8-field') / '2-agents' / '2-foods_2-food-level'
		informed = self.tmp / 'models' / 'lb_coop_mappo_informed_jax_fixed-obs' / config
		if not (informed / 'best').exists():
			shutil.copytree(next((informed / '1').iterdir()), informed / 'best')
		self.run_trainer('--legible', '--reward', 'simple', '--beta', '0.5', '--seeds', '1')
		run = next((self.tmp / 'models' / 'lb_coop_mappo_legible_jax_fixed-obs' / config / '1').iterdir())
		for role in ('leader', 'follower', 'critic', LEADER_CRITIC):
			self.assertTrue((run / ('mappo_%s.model' % role)).is_file(), role)
		with open(run / 'mappo_config.yaml') as file:
			saved = yaml.safe_load(file)
		self.assertEqual(saved['legible'], {'reward': 'simple', 'beta': 0.5, 'temp': 1.0, 'reference': 'both'})
		self.assertEqual(saved['goal_access'], 'leader')
		self.assertTrue((self.tmp / 'data' / 'performances' / 'lb_foraging' / 'train_performances_mappo_legible_2a_fixed-obs_jax.yaml').is_file())

		# A reference trained for another setting is refused
		config_file = informed / 'best' / 'mappo_config.yaml'
		config_file.write_text(config_file.read_text().replace('food_level: 2', 'food_level: 3'))
		for directory in (self.tmp / 'logs').iterdir():
			directory.unlink()
		self.run_trainer('--legible', '--seeds', '2')
		self.assertIn('trained for another setting', next((self.tmp / 'logs').iterdir()).read_text())

	def test_legible_leader_with_one_food_uses_the_task_reward(self):
		self.run_trainer('--legible', '--n-foods-spawn', '1', '--seeds', '1')
		run = next((self.tmp / 'models' / 'lb_coop_mappo_legible_jax_fixed-obs' / '8x8-field' / '2-agents' / '1-foods_2-food-level' / '1').iterdir())
		self.assertFalse((run / 'mappo_leader_critic.model').exists())

	def test_curriculum(self):
		config_dir = Path('8x8-field') / '2-agents' / '2-foods_2-food-level'
		optimal, legible = (self.tmp / 'models' / ('lb_coop_mappo%s_jax_fixed-obs' % suffix) / config_dir for suffix in ('', '_legible'))
		self.run_trainer('--seeds', '1')
		if not (optimal / 'best').exists():
			shutil.copytree(next((optimal / '1').iterdir()), optimal / 'best')
		curriculum = ('--legible', '--reference', 'leader', '--curriculum')

		# The learning rate 0 keeps the initial parameters: those of the optimal team, also in the leader's critic
		self.run_trainer(*curriculum, 'optimal', '--critic-warmup', '1', '--alpha', '0', '--seeds', '2')
		run = next((legible / '2').iterdir())
		for role, source in (('leader', 'leader'), ('follower', 'follower'), ('critic', 'critic'), (LEADER_CRITIC, 'critic')):
			self.assertEqual((run / ('mappo_%s.model' % role)).read_bytes(), (optimal / 'best' / ('mappo_%s.model' % source)).read_bytes(), role)
		saved = yaml.safe_load((run / 'mappo_config.yaml').read_text())['curriculum']
		self.assertEqual(saved, {'source': 'optimal', 'models': str(optimal / 'best'), 'critic_warmup': 1})

		# From a directory, relative to the models; another follower size only takes the layers that fit, refused by 'optimal'
		path = str(run.relative_to(self.tmp / 'models'))
		self.run_trainer(*curriculum, 'path', '--curriculum-path', path, '--critic-warmup', '0', '--alpha', '0', '--gru-size', '6', '--seeds', '3')
		other = next((legible / '3').iterdir())
		self.assertEqual((other / 'mappo_leader.model').read_bytes(), (run / 'mappo_leader.model').read_bytes())
		self.assertNotEqual((other / 'mappo_follower.model').read_bytes(), (run / 'mappo_follower.model').read_bytes())
		self.run_trainer(*curriculum, 'optimal', '--critic-warmup', '0', '--gru-size', '6', '--seeds', '4')
		self.run_trainer(*curriculum, 'path', '--curriculum-path', 'missing', '--critic-warmup', '0', '--seeds', '4')
		self.assertFalse((legible / '4').exists())

	def test_invalid_curriculum_does_not_train(self):
		for extra in (('path',), ('none', '--curriculum-path', 'x'), ('best', '--critic-warmup', '2'), ('best', '--restart', '--restart-info', 'x'), ('best', '--critic-warmup', '0')):
			with self.subTest(extra=extra):
				self.run_trainer('--curriculum', *extra)
				self.assertFalse((self.tmp / 'models').exists() and any((self.tmp / 'models').rglob('*.model')))

	def test_invalid_arguments_do_not_train(self):
		self.run_trainer('--legible', '--goal-access', 'both')
		self.run_trainer('--legible', '--legibility-temp', '0')
		self.run_trainer('--n-envs', '3')
		self.run_trainer('--objectives', '3')
		self.assertFalse((self.tmp / 'models').exists())


class LauncherTests(unittest.TestCase):

	def test_configs_build_valid_trainer_commands(self):
		for name in ('lb_mappo_jax_slurm.toml', 'lb_mappo_jax_local.toml'):
			with self.subTest(config=name):
				config = run_train_lb_mappo_jax.load_config(ROOT / 'scripts' / 'env_configs' / name)
				command = shlex.split(run_train_lb_mappo_jax.build_command(config, 4))
				self.assertTrue(command[1].endswith('train_lb_mappo_jax.py'))
				args = train_lb_mappo_jax.args_parser(command[2:])
				self.assertEqual((args.n_agents, args.n_foods_spawn, args.goal_access, args.obs_layout), (config.N_AGENTS, 4, config.GOAL_ACCESS,
				                                                                                          config.OBS_LAYOUT))
				self.assertEqual((args.use_cnn, args.no_follower_gru, args.leader_gru), (config.USE_CNN, not config.FOLLOWER_GRU, config.LEADER_GRU))
				self.assertEqual((args.total_steps, args.n_envs, args.rollout_steps, args.minibatches), (config.TOTAL_STEPS, config.N_ENVS,
				                                                                                         config.ROLLOUT_STEPS, config.MINIBATCHES))
				self.assertEqual(args.seeds, config.SEEDS)

	def test_legible_configs_follow_the_baseline_ones(self):
		configs = ROOT / 'scripts' / 'env_configs'
		allowed = {'LIMITS', *CURRICULUM_KEYS}
		for kind in ('local', 'slurm'):
			with self.subTest(config=kind):
				config = run_train_lb_mappo_legible_jax.load_config(configs / ('lb_mappo_legible_jax_%s.toml' % kind))
				baseline = vars(run_train_lb_mappo_jax.load_config(configs / ('lb_mappo_jax_%s.toml' % kind)))
				self.assertEqual({k: v for k, v in vars(config).items() if k in baseline and k not in allowed}, {k: v for k, v in baseline.items() if k not in allowed})
				args = train_lb_mappo_jax.args_parser(shlex.split(run_train_lb_mappo_legible_jax.build_command(config, 4))[2:])
				self.assertEqual((args.legible, args.legible_reward, args.beta, args.temp, args.reference, args.goal_access, args.seeds),
				                 (True, config.LEG_REWARD, config.BETA, config.TEMP, config.REFERENCE, 'leader', config.SEEDS))
		text = (configs / 'lb_mappo_legible_jax_local.toml').read_text()
		with tempfile.TemporaryDirectory() as tmp:
			for old, new in (('GOAL_ACCESS = "leader"', 'GOAL_ACCESS = "both"'), ('LEG_REWARD = "simple"', 'LEG_REWARD = "q_vals"'), ('TEMP = 1.0', 'TEMP = 0.0')):
				with self.subTest(change=new):
					self.assertIn(old, text)
					path = Path(tmp) / 'config.toml'
					path.write_text(text.replace(old, new))
					with self.assertRaises(ValueError):
						run_train_lb_mappo_legible_jax.load_config(path)

	def test_invalid_config(self):
		text = (ROOT / 'scripts' / 'env_configs' / 'lb_mappo_jax_local.toml').read_text()
		with tempfile.TemporaryDirectory() as tmp:
			for old, new in (('N_ENVS = 64', 'N_ENVS = 63'), ('GOAL_ACCESS = "leader"', 'GOAL_ACCESS = "follower"'), ('N_AGENTS = 2', 'N_AGENTS = 1')):
				with self.subTest(change=new):
					self.assertIn(old, text)
					path = Path(tmp) / 'config.toml'
					path.write_text(text.replace(old, new))
					with self.assertRaises(ValueError):
						run_train_lb_mappo_jax.load_config(path)


if __name__ == '__main__':
	unittest.main()
