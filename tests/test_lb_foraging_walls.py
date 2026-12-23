#! /usr/bin/env python
"""Unit tests for LB-Foraging with walls: layouts, rules of LBForagingWalls and its step-by-step equivalence with LBForagingWallsJax."""

import unittest
import numpy as np
import jax
import jax.numpy as jnp
import yaml

from pathlib import Path

from dl_envs.lb_foraging.lb_foraging import Action, CellEntity
from dl_envs.lb_foraging.lb_foraging_coop import FoodCOOPLBForaging
from dl_envs.lb_foraging.lb_foraging_walls import LBForagingWalls
from dl_envs.lb_foraging.food_layouts import load_food_locs
from dl_envs.lb_foraging.wall_layouts import load_wall_layout, parse_layout, validate_walls
from dl_envs.lb_foraging_jax import LBForagingJax, LBForagingWallsJax


LAYOUTS_DIR = Path(__file__).parent.parent.absolute() / 'data' / 'configs' / 'layouts' / 'lb_foraging'
FOODS = [(0, 0), (0, 5), (1, 2), (3, 4), (5, 0), (5, 5)]
WALLS = [(1, 4), (2, 1), (3, 1), (3, 2), (4, 3)]
FIELD = (6, 6)


def make_env(walls=WALLS, n_agents=2, sight=6, max_steps=40, force_coop=True, food_level=2, player_level=1, seed=0, **kwargs):
	return LBForagingWalls(n_agents, player_level, FIELD, len(FOODS), sight, max_steps, force_coop, food_level, seed, FOODS, walls,
	                       use_encoding=True, agent_center=True, **kwargs)


def make_jax_env(walls=WALLS, n_agents=2, sight=6, max_steps=40, force_coop=True, food_level=2, player_level=1):
	return LBForagingWallsJax(n_agents, player_level, FIELD, FOODS, walls, sight, max_steps, force_coop, food_level)


def new_episode(env, objective, n_spawn, food_level):
	env.set_objective(objective)
	env.food_spawn_pos = None
	env.n_food_spawn = 0
	env.spawn_food(n_spawn, food_level)
	return env.reset()[0]


def mirror_state(jax_env, env):
	food_lvl = np.zeros(len(FOODS), dtype=np.int32)
	food_active = np.zeros(len(FOODS), dtype=bool)
	for food in env.foods:
		idx = FOODS.index(tuple(int(x) for x in food.position))
		food_lvl[idx] = food.level
		food_active[idx] = not food.picked
	return jax_env.make_state([p.position for p in env.players], [p.level for p in env.players], food_lvl, food_active,
	                          FOODS.index(tuple(env.obj_food)), timestep=env.timestep)


def guided_actions(env, rng):
	"""Random actions, with loads next to the target food so that foods are picked."""
	actions = []
	for player in env.players:
		diff = np.array(env.obj_food) - np.array(player.position)
		if np.abs(diff).sum() == 1 and rng.random() < 0.8:
			actions.append(int(Action.LOAD))
		elif rng.random() < 0.4:
			vertical = abs(diff[0]) >= abs(diff[1])
			actions.append(int((Action.SOUTH if diff[0] > 0 else Action.NORTH) if vertical else (Action.EAST if diff[1] > 0 else Action.WEST)))
		else:
			actions.append(int(rng.integers(0, 6)))
	return actions


class TestWallLayouts(unittest.TestCase):

	def test_parse_layout(self):
		self.assertEqual(parse_layout(['F.#', '#.F']), ((2, 3), [(0, 2), (1, 0)], [(0, 0), (1, 2)]))
		for rows in ([], ['..', '...'], ['.x']):
			with self.assertRaises(ValueError):
				parse_layout(rows)

	def test_validate_walls(self):
		self.assertEqual(validate_walls(FIELD, WALLS, FOODS, 2, 2), set(WALLS))
		self.assertEqual(validate_walls(FIELD, [], FOODS, 2, 2), set())
		cases = {'outside': [(6, 0)], 'unique': [(2, 2), (2, 2)], 'food locations': [(0, 0)], 'isolate': [(4, 4)],
		         'next to food': [(0, 1)]}
		for message, walls in cases.items():
			with self.subTest(message), self.assertRaisesRegex(ValueError, message):
				if message == 'isolate':
					walls = [(3, c) for c in range(6) if c != 4]		# the food at (3, 4) closes the last gap
				validate_walls(FIELD, walls, FOODS, 2, 2)
		validate_walls(FIELD, [(0, 1)], FOODS, 2, 1)		# one agent can load the food, so one free side is enough

	def test_stored_layouts(self):
		data_dir = LAYOUTS_DIR.parents[2]
		with open(LAYOUTS_DIR / 'field_configs.yaml') as file:
			food_configs = {field: {'default'} for field in yaml.safe_load(file)['food_locs'] if field != '8x8'}
		with open(LAYOUTS_DIR / 'food_layouts.yaml') as file:
			for food_layout, fields in yaml.safe_load(file).items():
				for field in set(fields) - {'8x8'}:
					food_configs.setdefault(field, set()).add(food_layout)
		with open(LAYOUTS_DIR / 'wall_layouts.yaml') as file:
			layouts = yaml.safe_load(file)
		self.assertEqual(set(layouts), set(food_configs))
		for field, food_layouts in food_configs.items():
			size = tuple(int(x) for x in field.split('x'))
			prefixes = {food_layout: '' if food_layout == 'default' else food_layout + '_' for food_layout in food_layouts}
			self.assertEqual(set(layouts[field]), {prefix + kind for prefix in prefixes.values() for kind in ('low_ambiguity', 'high_ambiguity')})
			for food_layout, prefix in prefixes.items():
				with self.subTest(field=field, food_layout=food_layout):
					n_walls = []
					for kind in ('low_ambiguity', 'high_ambiguity'):
						walls, foods = load_wall_layout(LAYOUTS_DIR / 'wall_layouts.yaml', size, prefix + kind)
						self.assertEqual(foods, sorted(tuple(x) for x in load_food_locs(data_dir, size, food_layout)))
						validate_walls(size, walls, foods, 2, 2)
						n_walls.append(len(walls))
					self.assertEqual(*n_walls)
		with self.assertRaises(ValueError):
			load_wall_layout(LAYOUTS_DIR / 'wall_layouts.yaml', (10, 10), 'missing')


class TestLBForagingWalls(unittest.TestCase):

	def test_moves_into_walls_are_blocked(self):
		env = make_env()
		new_episode(env, FOODS[0], len(FOODS), 2)
		moves = {Action.NORTH: (-1, 0), Action.SOUTH: (1, 0), Action.WEST: (0, -1), Action.EAST: (0, 1)}
		n_checked = 0
		for wall in WALLS:
			for action, (dr, dc) in moves.items():
				start = (wall[0] - dr, wall[1] - dc)
				if not (0 <= start[0] < 6 and 0 <= start[1] < 6) or start in WALLS or start in FOODS:
					continue
				other = next(cell for cell in ((5, 2), (5, 3)) if cell != start)
				env.spawn_food(len(FOODS), 2)
				env.spawn_players([1, 1], [start, other])
				env.step([action, Action.NONE])
				self.assertEqual(env.players[0].position, start)
				self.assertEqual(env.field[start], CellEntity.AGENT)
				self.assertEqual(env.field[wall], CellEntity.WALL)
				n_checked += 1
		self.assertGreater(n_checked, 8)

	def test_free_move(self):
		env = make_env()
		new_episode(env, FOODS[0], len(FOODS), 2)
		env.spawn_food(len(FOODS), 2)
		env.spawn_players([1, 1], [(2, 2), (5, 2)])
		env.step([Action.EAST, Action.NONE])
		self.assertEqual(env.players[0].position, (2, 3))

	def test_walls_persist_and_nothing_spawns_on_them(self):
		env = make_env()
		for ep in range(100):
			new_episode(env, FOODS[ep % len(FOODS)], 1 + ep % len(FOODS), 2)
			self.assertEqual([tuple(x) for x in np.argwhere(env.field == CellEntity.WALL)], env.walls)
			self.assertFalse({tuple(p.position) for p in env.players} & set(WALLS))
		with self.assertRaises(ValueError):
			env.spawn_players([1, 1], [WALLS[0], (5, 2)])

	def test_observations(self):
		env = make_env(sight=2)
		new_episode(env, FOODS[0], len(FOODS), 2)
		env.spawn_food(len(FOODS), 2)
		env.spawn_players([1, 1], [(2, 2), (5, 2)])
		for obs in (env.make_grid_observations(), env.make_target_grid_observations(FOODS[0])):
			self.assertEqual(obs.shape, (2, 4, 5, 5))
			# rows 0-4, columns 0-4 of the field: walls, foods and the agent itself are occupied
			expected = np.ones((5, 5))
			for cell in WALLS + FOODS + [(2, 2)]:
				if max(cell) < 5:
					expected[cell] = 0
			np.testing.assert_array_equal(obs[0, 2], expected)
			self.assertEqual(obs[0, 0].sum(), 1)
			self.assertEqual(obs[0, 1, 1, 4], 0)		# a wall is not a food

	def test_invalid_arguments(self):
		for make in (make_env, make_jax_env):
			with self.assertRaises(ValueError):
				make(walls=[FOODS[0]])
		with self.assertRaises(ValueError):
			make_env(grid_observation=False)
		with self.assertRaises(ValueError):
			LBForagingWallsJax(2, 1, FIELD, FOODS, WALLS, 6, 40, True, 2, grid_observation=False)
		env = make_env()
		with self.assertRaises(ValueError):
			env.food_pos = [WALLS[0]]

	def test_no_walls_equals_original(self):
		env = make_env(walls=[], seed=3)
		original = FoodCOOPLBForaging(2, 1, FIELD, len(FOODS), 6, 40, True, 2, 3, FOODS, use_encoding=True, agent_center=True, grid_observation=True)
		rng = np.random.default_rng(0)
		for ep in range(10):
			obs = [new_episode(e, FOODS[ep % len(FOODS)], 4, 2) for e in (env, original)]
			np.testing.assert_array_equal(*obs)
			done = False
			while not done:
				actions = guided_actions(env, rng)
				results = [e.step(actions) for e in (env, original)]
				for ours, theirs in zip(results[0][:4], results[1][:4]):
					np.testing.assert_array_equal(ours, theirs)
				done = results[0][2] or results[0][3]


class TestLBForagingWallsJax(unittest.TestCase):

	def run_comparison(self, n_spawn, seed, n_episodes=24, **config):
		env, jax_env = make_env(seed=seed, **config), make_jax_env(**config)
		step_fn, obs_fn = jax.jit(jax_env.step), jax.jit(jax_env.get_obs)
		rng, key = np.random.default_rng(seed), jax.random.PRNGKey(seed)
		n_terminated = n_blocked = 0
		for ep in range(n_episodes):
			obs = new_episode(env, FOODS[ep % len(FOODS)], n_spawn, config.get('food_level', 2))
			state = mirror_state(jax_env, env)
			np.testing.assert_array_equal(np.asarray(obs_fn(state)), obs)
			done = False
			while not done:
				actions = guided_actions(env, rng)
				n_blocked += sum(env._hits_wall(player.position, act) for player, act in zip(env.players, actions))
				obs, rewards, terminated, timeout, _ = env.step(actions)
				j_obs, state, j_rewards, j_term, j_timeout = step_fn(key, state, jnp.asarray(actions))
				msg = 'episode %d, step %d, actions %s' % (ep, env.timestep, actions)
				np.testing.assert_array_equal(np.asarray(state.agent_pos), np.array([p.position for p in env.players]), err_msg=msg)
				np.testing.assert_array_equal(np.asarray(j_obs), obs, err_msg=msg)
				np.testing.assert_allclose(np.asarray(j_rewards), rewards, rtol=1e-6, atol=1e-7, err_msg=msg)
				self.assertEqual((bool(j_term), bool(j_timeout)), (bool(terminated), bool(timeout)), msg)
				n_terminated += int(terminated)
				done = terminated or timeout
		self.assertGreater(n_blocked, 0)
		return n_terminated

	def test_equivalence_coop(self):
		self.assertGreater(self.run_comparison(n_spawn=6, seed=0), 0)

	def test_equivalence_limited_sight(self):
		self.assertGreater(self.run_comparison(n_spawn=3, seed=1, sight=2), 0)

	def test_equivalence_mixed_three_agents(self):
		self.assertGreater(self.run_comparison(n_spawn=6, seed=2, n_agents=3, player_level=2, force_coop=False, food_level=2, sight=3), 0)

	def test_no_walls_equals_original(self):
		ours, original = make_jax_env(walls=[]), LBForagingJax(2, 1, FIELD, FOODS, 6, 40, True, 2, grid_observation=True)
		key = jax.random.PRNGKey(0)
		results = [env.reset(key, 2, 4) for env in (ours, original)]
		steps = [jax.jit(env.step_autoreset) for env in (ours, original)]
		for i in range(60):
			key, k_act, k_step = jax.random.split(key, 3)
			actions = ours.sample_actions(k_act)
			outputs = [step(k_step, result[1], actions) for step, result in zip(steps, results)]
			jax.tree_util.tree_map(np.testing.assert_array_equal, *outputs)
			results = [output[:2] for output in outputs]

	def test_vmap_scan_autoreset(self):
		env, n_envs = make_jax_env(max_steps=15), 64
		walls = jnp.asarray(env.walls)

		def body(states, key):
			k_act, k_env = jax.random.split(key)
			actions = jax.vmap(env.sample_actions)(jax.random.split(k_act, n_envs))
			_, states, _, _, term, timeout = jax.vmap(env.step_autoreset)(jax.random.split(k_env, n_envs), states, actions)
			on_wall = jnp.any(jnp.all(states.agent_pos[:, :, None] == walls, axis=-1))
			return states, (on_wall, jnp.any(term | timeout))

		_, states = jax.vmap(env.reset, in_axes=(0, None, None))(jax.random.split(jax.random.PRNGKey(1), n_envs), 0, 6)
		self.assertFalse(bool(jnp.any(jnp.all(states.agent_pos[:, :, None] == walls, axis=-1))))
		_, (on_wall, done) = jax.jit(lambda s, k: jax.lax.scan(body, s, k))(states, jax.random.split(jax.random.PRNGKey(2), 150))
		self.assertFalse(np.any(on_wall))
		self.assertTrue(np.any(done))

	def test_render_text(self):
		env = make_jax_env()
		text = env.render_text(env.reset(jax.random.PRNGKey(0), 0, 6)[1]).split('\n')
		self.assertEqual([(r, c) for r in range(6) for c, cell in enumerate(text[r].split(' ')) if cell == '#'], env.walls)


if __name__ == '__main__':
	unittest.main()
