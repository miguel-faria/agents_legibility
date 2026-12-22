#! /usr/bin/env python
"""
Tests of the end-to-end MAPPO for Overcooked (trainers/overcooked_jax_mappo_common.py, trainers/train_overcooked_mappo_jax.py) and of its
pair evaluation (tests/test_overcooked_mappo_collaboration.py): recipe-free follower observations, deliveries as goals, shaped reward
schedule, and training and evaluation end to end. The algorithm itself is tested in test_lb_mappo_jax.py and the launchers in
test_mappo_launchers.py. Needs jaxmarl.

Run from the repository root with src and the root on PYTHONPATH: python -m unittest tests.test_overcooked_mappo_jax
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

from dl_envs.overcooked_v2_jax import OvercookedV2Jax
from trainers import train_overcooked_mappo_jax as trainer
from trainers.mappo_jax_common import SeqState
from trainers.overcooked_jax_mappo_common import SequentialRecipesEnv
from tests import test_overcooked_mappo_collaboration as evaluation
from tests.test_overcooked_v2_jax import Action, delivery_state
from utilities.tests.mappo_collaboration import model_run_dir
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
LAYOUT = 'grounded_coord_simple'
DELIVER = jnp.array([Action.stay, Action.interact])			# agent 1 is on the side of the delivery cell


def make_env(**kwargs):
	return OvercookedV2Jax(LAYOUT, **dict(dict(max_steps=10, shaped_reward_scale=0.0), **kwargs))


def holding_dish(env, recipe, dish, objectives_done=0, clock=None):
	"""Agent 1 in front of a delivery cell with the dish of recipe `dish`, the goal being `recipe`."""
	_, state = env.reset(jax.random.PRNGKey(0), recipe)
	return SeqState(env=delivery_state(env, state, 1, dish), objectives_done=jnp.int32(objectives_done), clock=clock)


class SequentialRecipesTests(unittest.TestCase):

	def test_observations(self):
		env = make_env()
		seq = SequentialRecipesEnv(env)
		obs, state = seq.reset(jax.random.PRNGKey(0))
		self.assertEqual(obs.actors.shape, (2, *seq.obs_shape))
		self.assertEqual(obs.state.shape, seq.state_shape)
		self.assertEqual(obs.extras.shape, (seq.n_extras,))
		blind, informed = [], []
		for goal in range(env.n_goals):
			goal_state = seq.with_goal(state.env, jnp.int32(goal))
			blind.append(np.asarray(seq.blind_obs(goal_state)))
			informed.append(np.asarray(seq.informed_obs(goal_state)))
			np.testing.assert_array_equal(informed[-1], np.moveaxis(np.asarray(env.goal_obs(state.env, goal)), -1, 1))
		np.testing.assert_array_equal(blind[0], blind[1])
		self.assertFalse(np.array_equal(informed[0], informed[1]))
		np.testing.assert_array_equal(np.asarray(obs.actors[0]), informed[int(state.env.goal)][0])
		np.testing.assert_array_equal(np.asarray(obs.actors[1]), blind[0][1])
		np.testing.assert_array_equal(np.asarray(seq.leader_goal_obs(state.env)), np.stack([o[0] for o in informed]))
		self.assertEqual(seq.candidates(jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), state.env)).shape, (2, env.n_goals))

	def test_informed_agents_must_be_left_to_goal_access(self):
		with self.assertRaises(ValueError):
			SequentialRecipesEnv(make_env(informed_agents=[0]))

	def test_correct_delivery_ends_the_episode(self):
		env = make_env()
		seq = SequentialRecipesEnv(env)
		for goal in range(env.n_goals):
			_, _, reward, done, success, delivered = seq.step(jax.random.PRNGKey(0), holding_dish(env, goal, goal), DELIVER)
			self.assertTrue(bool(done) and bool(success) and bool(delivered))
			self.assertEqual(float(reward), 20.0)
			_, new, reward, done, _, delivered = seq.step(jax.random.PRNGKey(0), holding_dish(env, goal, 1 - goal), DELIVER)
			self.assertFalse(bool(done) or bool(delivered))
			self.assertEqual((float(reward), int(new.env.goal)), (0.0, goal))

	def test_new_recipe_after_each_delivery(self):
		env = make_env()
		seq = SequentialRecipesEnv(env, 2)
		recipes = set()
		for key in range(10):
			obs, new, _, done, _, delivered = seq.step(jax.random.PRNGKey(key), holding_dish(env, 0, 0), DELIVER)
			self.assertTrue(bool(delivered))
			self.assertFalse(bool(done))
			goal = int(new.env.goal)
			recipes.add(goal)
			self.assertEqual(int(new.env.env_state.recipe), int(env._recipe_codes[goal]))
			np.testing.assert_array_equal(np.asarray(obs.extras[:2]), np.eye(2)[goal])
			# The dish of the new recipe is the one that counts from now on
			again = SeqState(env=delivery_state(env, new.env, 1, goal), objectives_done=new.objectives_done)
			self.assertTrue(bool(seq.step(jax.random.PRNGKey(0), again, DELIVER)[4]))
		self.assertEqual(recipes, {0, 1})

	def test_shaped_reward_schedule(self):
		env = make_env()
		seq = SequentialRecipesEnv(env, 1, 'leader', 1.0, 0.0, 100, n_envs=10)
		state = holding_dish(env, 0, 0, clock=jnp.int32(0))
		self.assertEqual(float(seq.shaped_weight(state)), 1.0)
		self.assertAlmostEqual(float(seq.shaped_weight(state.replace(clock=jnp.int32(5)))), 0.5)
		self.assertEqual(float(seq.shaped_weight(state.replace(clock=jnp.int32(50)))), 0.0)
		# The clock goes on through auto-resets
		_, new, _, done, _, _ = seq.step_autoreset(jax.random.PRNGKey(0), state.replace(clock=jnp.int32(7)), DELIVER)
		self.assertTrue(bool(done))
		self.assertEqual((int(new.clock), int(new.env.timestep)), (8, 0))
		# Without a schedule there is no clock, and the reward weighs the shaped rewards of both agents
		constant = SequentialRecipesEnv(env, shaped_weight=0.5)
		_, state = constant.reset(jax.random.PRNGKey(3))
		self.assertIsNone(state.clock)
		seen = 0.0
		for key in jax.random.split(jax.random.PRNGKey(1), 200):
			actions = jax.random.randint(key, (2,), 0, env.n_actions)
			_, _, team, shaped, _, _ = env.step_split(key, state.env, actions)
			_, next_state, reward, _, _, _ = constant.advance(key, state, actions, lambda candidates: state.env.goal)
			self.assertAlmostEqual(float(reward), float(team[0] + 0.5 * shaped.sum()), places=5)
			seen += float(shaped.sum())
			state = next_state
		self.assertGreater(seen, 0.0)

	def test_timeout(self):
		seq = SequentialRecipesEnv(make_env(max_steps=2))
		_, state = seq.reset(jax.random.PRNGKey(0))
		stay = jnp.array([Action.stay, Action.stay])
		_, state, _, done, _, _ = seq.step(jax.random.PRNGKey(0), state, stay)
		self.assertFalse(bool(done))
		_, _, _, done, success, _ = seq.step(jax.random.PRNGKey(0), state, stay)
		self.assertTrue(bool(done))
		self.assertFalse(bool(success))


class Deliver(object):
	"""Stand-in for MAPPONetworks: agent 0 stays, agent 1 interacts."""

	def init_hidden(self, n_envs, n_agents):
		return jnp.zeros((n_envs, 1)), jnp.zeros((n_envs * (n_agents - 1), 1))

	def policy_logits(self, params, h_leader, h_follower, actor_obs, resets):
		return h_leader, h_follower, jnp.broadcast_to(jax.nn.one_hot(DELIVER, 6), (*actor_obs.shape[:3], 6))


class EvaluationTests(unittest.TestCase):

	def test_summary(self):
		env = make_env(negative_rewards=True)
		play = evaluation.make_overcooked_play(SequentialRecipesEnv(env, shaped_weight=0.0), Deliver())
		states = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), holding_dish(env, 0, 0), holding_dish(env, 1, 0))
		records = jax.device_get(play(None, states, jnp.array([[0], [1]]), jax.random.PRNGKey(0)))
		self.assertEqual(evaluation.summarize_run(records, 0, 0), {'n_steps': 1, 'success': True, 'deliveries': 1, 'wrong_deliveries': 0,
		                                                            'steps_delivery': [1], 'recipe': 0})
		self.assertEqual(evaluation.summarize_run(records, 1, 1), {'n_steps': 10, 'success': False, 'deliveries': 0, 'wrong_deliveries': 1,
		                                                            'steps_delivery': [10], 'recipe': 1})

	def test_recipe_sequence(self):
		env = make_env(negative_rewards=True)
		play = evaluation.make_overcooked_play(SequentialRecipesEnv(env, 2, shaped_weight=0.0), Deliver())
		records = jax.device_get(play(None, jax.tree_util.tree_map(lambda x: x[None], holding_dish(env, 0, 0)), jnp.array([[0, 1]]), jax.random.PRNGKey(0)))
		self.assertEqual(evaluation.summarize_run(records, 0, 0)['steps_delivery'], [1, 9])

	def test_runs_do_not_depend_on_the_batch(self):
		env = make_env(random_agent_positions=True)
		states, recipes, keys = evaluation.build_runs([0, 1, 2], env, 2)
		alone = evaluation.build_runs([2], env, 2)
		for batch, single in zip(jax.tree_util.tree_leaves((states, recipes, keys)), jax.tree_util.tree_leaves(alone)):
			np.testing.assert_array_equal(np.asarray(batch[2]), np.asarray(single[0]))
		np.testing.assert_array_equal(np.asarray(states.goal), np.asarray(recipes[:, 0]))


class EndToEndTests(unittest.TestCase):

	def setUp(self):
		self.tmp = Path(tempfile.mkdtemp())
		self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
		shutil.copytree(ROOT / 'data' / 'configs', self.tmp / 'data' / 'configs')
		self.dirs = ['--models-dir', str(self.tmp / 'models'), '--data-dir', str(self.tmp / 'data'), '--logs-dir', str(self.tmp / 'logs')]

	def train(self, *extra):
		trainer.main(['--layout', LAYOUT, '--steps-episode', '10', '--architecture', 'v3', '--total-steps', '64', '--n-envs', '4', '--rollout-steps', '8',
		              '--minibatches', '2', '--epochs', '1', '--gru-size', '8', '--seeds', '11', '--shaped-reward-final', '0', '--shaped-reward-steps', '32',
		              *self.dirs, *extra])

	def evaluate(self, *extra):
		return evaluation.main(['--runs', '3', '--layout', LAYOUT, '--steps-episode', '20', '--leader-model', '11', *self.dirs, *extra])

	def test_training_and_evaluation(self):
		config_dir = Path(LAYOUT) / '2-agents'
		models = self.tmp / 'models'
		self.train('--goal-access', 'both')
		informed = models / 'overcooked_mappo_informed_jax' / config_dir
		shutil.copytree(model_run_dir(informed, '11'), informed / 'best', dirs_exist_ok=True)
		self.train()
		self.train('--legible')
		(legible,) = [path.parent for path in (models / 'overcooked_mappo_legible_jax' / config_dir / '11').glob('*/mappo_leader_critic.model')]
		config = yaml.safe_load((legible / 'mappo_config.yaml').read_text())
		self.assertEqual((config['n_objectives'], config['layout'], config['recipes'], config['shaped_reward_steps']), (1, LAYOUT, [[0, 0, 0], [1, 1, 1]], 32))
		results = self.tmp / 'data' / 'performances' / 'overcooked'
		for flags, name in (((), 'mappo_%s_L11_F11'), (('--legible', '--follower-variant', 'baseline'), 'mappo_legible_%s_L11_Fbaseline-11'),
		                    (('--follower-variant', 'legible', '--fixed-positions'), 'mappo_%s_fixed-start_L11_Flegible-11')):
			with self.subTest(flags=flags):
				self.assertEqual(self.evaluate(*flags), 0)
				with open(results / (name % (LAYOUT + '_agents-2') + '.csv')) as file:
					rows = list(csv.DictReader(file))
				self.assertEqual(len(rows), 3)
				self.assertEqual(list(rows[0]), ['test_nr', *evaluation.RESULT_COLUMNS])
		self.assertEqual(self.evaluate('--goal-access', 'none'), 1)
		self.assertEqual(self.evaluate('--agent-view-size', '2'), 1)

	def test_custom_recipes(self):
		"""--recipes: models under <layout>_r<recipes> with the recipes in their config, evaluated with the same --recipes."""
		recipes = ['--recipes', '0,0,1', '0,1,2', '1,1,2']
		self.train(*recipes)
		(run,) = [path.parent for path in (self.tmp / 'models' / 'overcooked_mappo_jax' / (LAYOUT + '_r001-012-112') / '2-agents' / '11').glob('*/mappo_leader.model')]
		self.assertEqual(yaml.safe_load((run / 'mappo_config.yaml').read_text())['recipes'], [[0, 0, 1], [0, 1, 2], [1, 1, 2]])
		self.assertFalse((self.tmp / 'models' / 'overcooked_mappo_jax' / LAYOUT).exists())
		self.assertEqual(self.evaluate(*recipes), 0)
		with open(self.tmp / 'data' / 'performances' / 'overcooked' / ('mappo_%s_r001-012-112_agents-2_L11_F11.csv' % LAYOUT)) as file:
			rows = list(csv.DictReader(file))
		self.assertEqual(len(rows), 3)
		self.assertLessEqual({int(row['recipe']) for row in rows}, {0, 1, 2})
		self.assertEqual(self.evaluate(), 1)							# no models for the default recipes
		self.assertEqual(self.evaluate('--recipes', '0,0,1', '1,1,2', '0,1,2'), 1)	# another list (order) is another configuration

	def test_invalid_settings_do_not_train(self):
		for extra in (('--shaped-reward-steps', '0'), ('--agent-view-size', '0'), ('--minibatches', '3')):
			with self.subTest(extra=extra):
				self.train(*extra)
				self.assertFalse((self.tmp / 'models').is_dir() and any((self.tmp / 'models').rglob('*.model')))


if __name__ == '__main__':
	unittest.main()
