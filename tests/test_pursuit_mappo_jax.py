#! /usr/bin/env python
"""
Tests of the end-to-end MAPPO for Pursuit (trainers/pursuit_jax_mappo_common.py, trainers/train_pursuit_mappo_jax.py) and of its pair
evaluation (tests/test_pursuit_mappo_collaboration.py): goal-free follower observations, consecutive targets, legibility posterior, same
configurations as the DQN tests, and training and evaluation end to end. The algorithm itself is tested in test_lb_mappo_jax.py and the
launchers in test_mappo_launchers.py.

Run from the repository root with src and the root on PYTHONPATH: python -m unittest tests.test_pursuit_mappo_jax
"""

import csv
import os
import shutil
import tempfile
import unittest
import numpy as np
import jax
import jax.numpy as jnp
import yaml

os.environ.setdefault('WANDB_MODE', 'disabled')

from dl_envs.pursuit_jax import Action, PursuitJax
from trainers import train_pursuit_mappo_jax as trainer
from trainers.mappo_jax_common import GoalLegibilityReward, MAPPONetworks, SeqState
from trainers.pursuit_jax_mappo_common import SequentialPreysEnv
from tests import test_pursuit_mappo_collaboration as evaluation
from utilities.tests.mappo_collaboration import model_run_dir
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
STAY = jnp.array([Action.STAY, Action.STAY])


def make_env(grid=True, prey_type='idle', n_preys=3, max_steps=20):
	return PursuitJax(2, [prey_type] * n_preys, (6, 6), 6, 2, max_steps, 5.0, grid_observation=grid)


def make_state(env, hunters, preys, target=0, alive=None, objectives_done=0, timestep=0):
	_, state = env.reset(jax.random.PRNGKey(0), target)
	state = state.replace(hunter_pos=jnp.asarray(hunters, state.hunter_pos.dtype), prey_pos=jnp.asarray(preys, state.prey_pos.dtype),
	                      prey_alive=jnp.asarray(alive if alive is not None else [True] * len(preys)), timestep=jnp.asarray(timestep, state.timestep.dtype))
	return SeqState(env=state, objectives_done=jnp.int32(objectives_done))


class SequentialPreysTests(unittest.TestCase):

	def test_observations(self):
		for grid in (True, False):
			with self.subTest(grid=grid):
				env = make_env(grid)
				seq = SequentialPreysEnv(env, 2)
				obs, state = seq.reset(jax.random.PRNGKey(1))
				self.assertEqual(obs.actors.shape, (2, *seq.obs_shape))
				self.assertEqual(obs.state.shape, seq.state_shape)
				self.assertEqual(obs.extras.shape, (seq.n_extras,))
				blind = [np.asarray(seq.blind_obs(state.env.replace(target=jnp.int32(g)))) for g in range(3)]
				informed = [np.asarray(seq.informed_obs(state.env.replace(target=jnp.int32(g)))) for g in range(3)]
				for g in (1, 2):
					np.testing.assert_array_equal(blind[0], blind[g])
					self.assertFalse(np.array_equal(informed[0], informed[g]))
				env_obs = np.asarray(env.get_obs(state.env))
				np.testing.assert_array_equal(informed[int(state.env.target)], np.moveaxis(env_obs, -1, 1) if grid else env_obs)
				np.testing.assert_array_equal(np.asarray(obs.actors[0]), informed[int(state.env.target)][0])
				np.testing.assert_array_equal(np.asarray(obs.actors[1]), blind[0][1])
				np.testing.assert_array_equal(np.asarray(seq.leader_goal_obs(state.env)), np.stack([o[0] for o in informed]))

	def test_catching_the_target_draws_a_live_prey(self):
		env = make_env()
		seq = SequentialPreysEnv(env, 2)
		state = make_state(env, [[1, 2], [3, 2]], [[2, 2], [5, 5], [0, 5]])
		targets = set()
		for key in range(12):
			_, new, reward, done, success, caught = seq.step(jax.random.PRNGKey(key), state, STAY)
			self.assertTrue(bool(caught))
			self.assertFalse(bool(done) or bool(success))
			self.assertEqual(int(new.objectives_done), 1)
			self.assertEqual(float(reward), 10.0)
			targets.add(int(new.env.target))
		self.assertEqual(targets, {1, 2})

	def test_other_prey_keeps_the_target_and_last_objective_succeeds(self):
		env = make_env()
		seq = SequentialPreysEnv(env, 2)
		state = make_state(env, [[1, 2], [3, 2]], [[2, 2], [5, 5], [0, 5]], target=1)
		_, new, reward, done, _, caught = seq.step(jax.random.PRNGKey(0), state, STAY)
		self.assertFalse(bool(caught) or bool(done))
		self.assertEqual((int(new.env.target), int(new.objectives_done), float(reward)), (1, 0, 0.0))
		self.assertEqual(np.asarray(seq.candidates(new.env)).tolist(), [False, True, True])
		state = make_state(env, [[1, 2], [3, 2]], [[2, 2], [5, 5], [0, 5]], objectives_done=1)
		_, _, _, done, success, _ = seq.step(jax.random.PRNGKey(0), state, STAY)
		self.assertTrue(bool(done) and bool(success))

	def test_timeout_and_autoreset(self):
		env = make_env()
		seq = SequentialPreysEnv(env, 2)
		state = make_state(env, [[0, 0], [0, 1]], [[5, 5], [5, 3], [5, 1]], timestep=env.max_steps)
		_, new, _, done, success, _ = seq.step_autoreset(jax.random.PRNGKey(0), state, STAY)
		self.assertTrue(bool(done))
		self.assertFalse(bool(success))
		self.assertEqual((int(new.env.timestep), int(new.objectives_done)), (0, 0))

	def test_too_many_objectives(self):
		with self.assertRaises(ValueError):
			SequentialPreysEnv(make_env(), 4)

	def test_posterior_only_counts_live_preys(self):
		env = make_env()
		seq = SequentialPreysEnv(env, 2)
		obs, _ = seq.reset(jax.random.PRNGKey(0))
		nets = MAPPONetworks(env.n_actions, 1, [16], 1, [16], 0, 8, None)
		params = nets.init_params(jax.random.PRNGKey(1), obs)['leader']
		legibility = GoalLegibilityReward(seq, nets.leader, 'simple', 5.0, 1.0, 0.99)
		states = [make_state(env, [[1, 2], [3, 3]], [[2, 2], [5, 5], [0, 5]], target=1, alive=alive).env for alive in ([True] * 3, [False, True, True], [False, True, False])]
		batch = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *states)
		posterior = np.asarray(legibility.target_posterior(params, batch, jnp.array([2, 2, 2])))
		for i, (state, alive) in enumerate(zip(states, ([0, 1, 2], [1, 2], [1]))):
			log_p = []
			for goal in alive:
				_, logits = nets.leader.apply(params, jnp.zeros((1, 1)), seq.informed_obs(state.replace(target=jnp.int32(goal)))[None, :1], jnp.zeros((1, 1), bool))
				log_p.append(float(jax.nn.log_softmax(logits[0, 0])[2]))
			expected = np.exp(5.0 * np.array(log_p))
			self.assertAlmostEqual(float(posterior[i]), float((expected / expected.sum())[alive.index(1)]), places=4)
		self.assertAlmostEqual(float(posterior[2]), 1.0, places=6)


class FixedActions(object):
	"""Stand-in for MAPPONetworks whose hunters always take the same actions."""

	def __init__(self, actions):
		self._logits = jax.nn.one_hot(jnp.asarray(actions), 5)

	def init_hidden(self, n_envs, n_agents):
		return jnp.zeros((n_envs, 1)), jnp.zeros((n_envs * (n_agents - 1), 1))

	def policy_logits(self, params, h_leader, h_follower, actor_obs, resets):
		return h_leader, h_follower, jnp.broadcast_to(self._logits, (*actor_obs.shape[:3], 5))


class EvaluationTests(unittest.TestCase):

	def test_runs_follow_the_dqn_test(self):
		"""Same start, target and prey moves as the loop of run_test_iteration_jax in test_pursuit_legible_collaboration.py."""
		env = PursuitJax(2, ['random'] * 3, (6, 6), 6, 2, 8, 5.0)
		seq = SequentialPreysEnv(env, 2)
		runs = [0, 5]
		states, priorities, keys = evaluation.build_runs(runs, env)
		play = evaluation.make_pursuit_play(seq, FixedActions([0, 1]))
		records = jax.device_get(play(None, SeqState(env=states, objectives_done=jnp.zeros(2, jnp.int32)), priorities, jax.random.PRNGKey(0), keys))
		for idx, run in enumerate(runs):
			key = jax.random.PRNGKey(evaluation.RNG_SEED + run)
			rng_gen = np.random.default_rng(evaluation.RNG_SEED + run)
			preys_left = [0, 1, 2]
			task = preys_left.pop(rng_gen.integers(3))
			self.assertEqual(int(np.argmin(priorities[idx])), task)
			key, key_reset = jax.random.split(key)
			_, state = env.reset(key_reset, task)
			for t in range(8):
				if not records['alive'][t, idx] or records['picked'][:t, idx].any():
					break
				hunters, prey = np.asarray(state.hunter_pos), np.asarray(state.prey_pos[task])
				self.assertEqual(records['target_dist'][t, idx], np.abs(hunters[1] - prey).sum())
				self.assertEqual(records['leader_dist'][t, idx], np.abs(hunters[1] - hunters[0]).sum())
				key, key_step = jax.random.split(key)
				_, state, *_ = env.step(key_step, state, jnp.array([0, 1]))
			self.assertGreater(t, 2)

	def test_target_order_matches_the_dqn_draws(self):
		for run in range(5):
			rng_gen = np.random.default_rng(evaluation.RNG_SEED + run)
			left, drawn = ['p1', 'p2', 'p3', 'p4'], []
			while left:							# the DQN test pops from the list of preys alive
				drawn.append(left.pop(rng_gen.integers(len(left))))
			self.assertEqual(['p%d' % (i + 1) for i in evaluation.target_order(run, 4)], drawn)

	def test_summary(self):
		env = make_env(max_steps=6)
		seq = SequentialPreysEnv(env, 2)
		# Run 0 catches the target at once, run 1 another prey, then both time out
		states = [make_state(env, [[1, 2], [3, 2]], [[2, 2], [5, 5], [0, 5]], target=t) for t in (0, 1)]
		states = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *states)
		play = evaluation.make_pursuit_play(seq, FixedActions([Action.STAY, Action.STAY]))
		records = jax.device_get(play(None, states, jnp.array([[0, 2, 1], [1, 0, 2]]), jax.random.PRNGKey(0)))
		run0, run1 = evaluation.summarize_run(records, 0), evaluation.summarize_run(records, 1)
		self.assertEqual(run0, dict(run0, n_steps=7, success=False, caught_preys=1, wrong_preys=0, steps_prey=[1, 6], steps_one_left=''))
		self.assertEqual(run1, dict(run1, n_steps=7, success=False, caught_preys=0, wrong_preys=1, steps_prey=[7], steps_one_left=''))
		# The next target of run 0 is prey 2, at (0, 5)
		self.assertEqual(records['target_dist'][1, 0], 6)


class EndToEndTests(unittest.TestCase):

	def setUp(self):
		self.tmp = Path(tempfile.mkdtemp())
		self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
		shutil.copytree(ROOT / 'data' / 'configs', self.tmp / 'data' / 'configs')
		self.dirs = ['--models-dir', str(self.tmp / 'models'), '--data-dir', str(self.tmp / 'data'), '--logs-dir', str(self.tmp / 'logs')]

	def train(self, *extra):
		trainer.main(['--n-hunters', '2', '--n-preys', '3', '--prey-type', 'random', '--field-size', '6', '--n-hunters-catch', '2', '--steps-episode', '10',
		              '--architecture', 'v3', '--total-steps', '64', '--n-envs', '4', '--rollout-steps', '8', '--minibatches', '2', '--epochs', '1',
		              '--gru-size', '8', '--seeds', '11', *self.dirs, *extra])

	def evaluate(self, *extra):
		return evaluation.main(['--runs', '3', '--n-preys', '3', '--prey-type', 'random', '--field-size', '6', '--steps-episode', '20', *self.dirs, *extra])

	def test_training_and_evaluation(self):
		config_dir = Path('6x6-field') / '2-hunters' / 'random-prey' / '3-preys'
		models = self.tmp / 'models'
		self.train('--legible')												# no reference leader yet
		self.assertFalse((models / 'pursuit_mappo_legible_jax').is_dir() and any((models / 'pursuit_mappo_legible_jax').rglob('*.model')))
		self.train('--goal-access', 'both')
		informed = model_run_dir(models / 'pursuit_mappo_informed_jax' / config_dir, '11')
		shutil.copytree(informed, models / 'pursuit_mappo_informed_jax' / config_dir / 'best', dirs_exist_ok=True)
		self.train()
		self.train('--legible')
		(legible,) = [path.parent for path in (models / 'pursuit_mappo_legible_jax' / config_dir / '11').glob('*/mappo_leader_critic.model')]
		config = yaml.safe_load((legible / 'mappo_config.yaml').read_text())
		self.assertEqual((config['n_objectives'], config['n_preys'], config['prey_type'], config['legible']['reference']), (2, 3, 'random', 'both'))

		results = self.tmp / 'data' / 'performances' / 'pursuit'
		names = {(): 'mappo_%s_L11_F11', ('--legible',): 'mappo_legible_%s_L11_F11', ('--legible', '--follower-variant', 'baseline'): 'mappo_legible_%s_L11_Fbaseline-11',
		         ('--goal-access', 'both', '--sample-actions'): 'mappo_informed_%s_L11_F11_sampled'}
		for flags, name in names.items():
			with self.subTest(flags=flags):
				self.assertEqual(self.evaluate('--leader-model', '11', *flags), 0)
				with open(results / (name % 'field_6-6_hunters-2_3-random-preys' + '.csv')) as file:
					rows = list(csv.DictReader(file))
				self.assertEqual([row['test_nr'] for row in rows], ['0', '1', '2'])
				self.assertEqual(list(rows[0]), ['test_nr', *evaluation.RESULT_COLUMNS])
		self.assertEqual(self.evaluate('--leader-model', '99'), 1)
		self.assertEqual(self.evaluate('--leader-model', '11', '--n-hunters-catch', '1'), 1)

	def test_invalid_settings_do_not_train(self):
		for extra in (('--objectives', '4'), ('--n-hunters-catch', '3'), ('--n-hunters', '1'), ('--legible', '--goal-access', 'both'), ('--minibatches', '3')):
			with self.subTest(extra=extra):
				self.train(*extra)
				self.assertFalse((self.tmp / 'models').is_dir() and any((self.tmp / 'models').rglob('*.model')))


if __name__ == '__main__':
	unittest.main()
