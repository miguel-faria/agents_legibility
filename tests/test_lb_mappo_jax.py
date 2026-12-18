#! /usr/bin/env python
"""
Tests of the end-to-end MAPPO baseline for LB-Foraging (trainers/lb_jax_mappo_common.py, trainers/train_lb_mappo_jax.py and
scripts/run_train_lb_mappo_jax.py): goal-free follower observations, consecutive targets, recurrent actors, GAE, value normalisation,
updates, evaluation, persistence, the trainer end to end and the launcher.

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
                                          make_evaluate, save_models, load_models, save_checkpoint, load_checkpoint)
from trainers import train_lb_mappo_jax
from scripts import run_train_lb_mappo_jax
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

	def test_invalid_arguments_do_not_train(self):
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
