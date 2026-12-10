#! /usr/bin/env python
"""Unit tests for the pure-JAX Pursuit environment: a plain-Python reference of its rules, the fixes to the NumPy env and vmap/scan usage."""

import unittest
import numpy as np
import jax
import jax.numpy as jnp

from dl_envs.pursuit_jax import PursuitJax, Action, PreyType, ACTION_DELTAS


class Reference(object):
	"""Plain-Python implementation of the PursuitJax rules (see the module docstring)."""

	def __init__(self, env: PursuitJax):
		self.env = env
		self.rows, self.cols = env.field_size

	def clip(self, r, c):
		return min(max(r, 0), self.rows - 1), min(max(c, 0), self.cols - 1)

	def step(self, hunters, preys, alive, target, timestep, actions):
		n_h = len(hunters)
		pos = [tuple(p) for p in hunters] + [tuple(p) for p in preys]
		active = [True] * n_h + list(alive)
		nxt = [self.clip(p[0] + ACTION_DELTAS[a][0], p[1] + ACTION_DELTAS[a][1]) if act else p for p, a, act in zip(pos, actions, active)]
		# every agent of a collision goes back to its cell, then the new collisions this creates are resolved the same way
		while True:
			collided = [i for i in range(len(pos)) if active[i] and nxt[i] != pos[i] and
			            sum(active[j] and nxt[j] == nxt[i] for j in range(len(pos))) > 1]
			if not collided:
				break
			for i in collided:
				nxt[i] = pos[i]
		hunters, preys = nxt[:n_h], nxt[n_h:]
		alive = list(alive)
		free, catchers = set(range(n_h)), set()
		for p in [target] + list(range(len(preys))):
			if not alive[p]:
				continue
			catching = {h for h in free if abs(hunters[h][0] - preys[p][0]) + abs(hunters[h][1] - preys[p][1]) == 1}
			if len(catching) >= self.env.n_catch:
				alive[p] = False
				free -= catching
				if p == target:
					catchers = catching
		timestep += 1
		timeout = timestep > self.env.max_steps
		catch, touch = self.env._catch_reward, self.env._touch_reward
		if not alive[target] and catchers:
			rewards = [catch if h in catchers else 0.0 for h in range(n_h)]
		else:
			rewards = [touch if alive[target] and not timeout and
			           abs(hunters[h][0] - preys[target][0]) + abs(hunters[h][1] - preys[target][1]) == 1 else 0.0 for h in range(n_h)]
		return hunters, preys, alive, timestep, rewards, not alive[target], timeout

	def grid_obs(self, hunters, preys, alive, goal):
		s = self.env.sight
		window = 2 * s + 1
		obs = np.zeros((len(hunters), window, window, 4), dtype=np.float32)
		for h, (hr, hc) in enumerate(hunters):
			for i in range(window):
				for j in range(window):
					r, c = hr - s + i, hc - s + j
					has_hunter = (r, c) in [tuple(x) for x in hunters]
					has_prey = any(alive[p] and tuple(preys[p]) == (r, c) for p in range(len(preys)))
					obs[h, i, j, 0] = has_hunter
					obs[h, i, j, 1] = has_prey
					obs[h, i, j, 2] = 0 <= r < self.rows and 0 <= c < self.cols and not has_hunter and not has_prey
					obs[h, i, j, 3] = alive[goal] and tuple(preys[goal]) == (r, c)
		return obs

	def vector_obs(self, hunters, preys, alive, goal):
		prey_part = []
		for p in range(len(preys)):
			prey_part += (list(preys[p]) + [1]) if alive[p] else [-1, -1, 0]
		goal_part = list(preys[goal]) if alive[goal] else [-1, -1]
		obs = []
		for i in range(len(hunters)):
			order = [i] + [j for j in range(len(hunters)) if j != i]
			obs.append(sum([list(hunters[j]) for j in order], []) + prey_part + goal_part)
		return np.array(obs, dtype=np.float32)

	def greedy_candidates(self, hunters, prey):
		d2 = [(prey[0] - h[0]) ** 2 + (prey[1] - h[1]) ** 2 for h in hunters]
		closest = hunters[int(np.argmin(d2))]
		result = []
		for a in range(len(Action)):
			r, c = self.clip(prey[0] + ACTION_DELTAS[a][0], prey[1] + ACTION_DELTAS[a][1])
			result.append((r - closest[0]) ** 2 + (c - closest[1]) ** 2 >= min(d2))
		return result


def guided_actions(hunters, target_pos, rng):
	"""Random actions mixed with moves towards the target, so that touches, catches and collisions all happen."""
	actions = []
	for h in hunters:
		diff = np.array(target_pos) - np.array(h)
		u = rng.random()
		if np.abs(diff).sum() == 1 and u < 0.8:
			actions.append(int(Action.STAY))
		elif u < 0.7:
			if abs(diff[0]) >= abs(diff[1]):
				actions.append(int(Action.DOWN if diff[0] > 0 else Action.UP))
			else:
				actions.append(int(Action.RIGHT if diff[1] > 0 else Action.LEFT))
		else:
			actions.append(int(rng.integers(0, 5)))
	return actions


class TestAgainstReference(unittest.TestCase):

	def run_comparison(self, n_hunters, prey_types, field, sight, n_catch, grid=True, n_episodes=40, max_steps=30, seed=0):
		rng = np.random.default_rng(seed)
		env = PursuitJax(n_hunters, prey_types, field, sight, n_catch, max_steps, catch_reward=5.0, grid_observation=grid)
		ref = Reference(env)
		reset, step = jax.jit(env.reset), jax.jit(env.step)
		all_goals_obs, prey_actions, candidates_fn = jax.jit(env.all_goals_obs), jax.jit(env.prey_actions), jax.jit(env.greedy_candidates)
		key = jax.random.PRNGKey(seed)
		stats = {'caught': 0, 'timeout': 0, 'catch_reward': 0, 'touch_reward': 0, 'other_caught': 0}

		for _ in range(n_episodes):
			key, key_reset = jax.random.split(key)
			obs, state = reset(key_reset)
			while True:
				hunters = np.asarray(state.hunter_pos).tolist()
				preys = np.asarray(state.prey_pos).tolist()
				alive = np.asarray(state.prey_alive).tolist()
				target, timestep = int(state.target), int(state.timestep)
				goals = np.asarray(all_goals_obs(state))
				for g in range(len(preys)):
					expected = ref.grid_obs(hunters, preys, alive, g) if grid else ref.vector_obs(hunters, preys, alive, g)
					np.testing.assert_array_equal(goals[g], expected)
				np.testing.assert_array_equal(np.asarray(obs), goals[target])

				candidates = np.asarray(candidates_fn(state))
				key, key_prey = jax.random.split(key)
				policy = np.asarray(prey_actions(key_prey, state))
				for p, p_type in enumerate(prey_types):
					self.assertEqual(candidates[p].tolist(), ref.greedy_candidates(hunters, preys[p]))
					if p_type == PreyType.GREEDY:
						self.assertTrue(candidates[p, policy[p]])
					elif p_type == PreyType.IDLE:
						self.assertEqual(policy[p], Action.STAY)
				actions = guided_actions(hunters, preys[target], rng) + policy.tolist()

				exp = ref.step(hunters, preys, alive, target, timestep, actions)
				obs, state, rewards, term, timeout = step(jax.random.PRNGKey(0), state, jnp.array(actions))
				self.assertEqual(np.asarray(state.hunter_pos).tolist(), [list(p) for p in exp[0]])
				self.assertEqual(np.asarray(state.prey_pos).tolist(), [list(p) for p in exp[1]])
				self.assertEqual(np.asarray(state.prey_alive).tolist(), exp[2])
				self.assertEqual(int(state.timestep), exp[3])
				np.testing.assert_allclose(np.asarray(rewards), exp[4], rtol=1e-6)
				self.assertEqual((bool(term), bool(timeout)), (exp[5], exp[6]))

				stats['catch_reward'] += int(np.any(np.isclose(exp[4], 5.0)))
				stats['touch_reward'] += int(np.any(np.isclose(exp[4], 5.0 / max_steps)))
				stats['other_caught'] += sum(1 for p in range(len(preys)) if p != target and alive[p] and not exp[2][p])
				if exp[5] or exp[6]:
					stats['caught'] += int(exp[5])
					stats['timeout'] += int(exp[6] and not exp[5])
					break
		return stats

	def assert_coverage(self, stats, other_caught=False):
		for name in ('caught', 'timeout', 'catch_reward', 'touch_reward') + (('other_caught',) if other_caught else ()):
			self.assertGreater(stats[name], 0, name)

	def test_idle_preys(self):
		self.assert_coverage(self.run_comparison(3, [PreyType.IDLE] * 3, (5, 5), 5, 2, n_episodes=80), other_caught=True)

	def test_greedy_preys_limited_sight(self):
		self.assert_coverage(self.run_comparison(3, [PreyType.GREEDY, PreyType.GREEDY], (7, 7), 2, 2, seed=1))

	def test_random_preys_four_hunters(self):
		self.assert_coverage(self.run_comparison(4, [PreyType.RANDOM] * 3, (6, 6), 6, 2, seed=2))

	def test_mixed_preys_rectangular_field(self):
		self.assert_coverage(self.run_comparison(2, [PreyType.IDLE, PreyType.GREEDY, PreyType.RANDOM], (8, 5), 3, 2, seed=3))

	def test_vector_obs(self):
		self.assert_coverage(self.run_comparison(3, [PreyType.IDLE, PreyType.GREEDY], (5, 5), 5, 2, grid=False, seed=4))


class TestFixes(unittest.TestCase):
	"""Behaviours that differ from the NumPy TargetPursuitEnv."""

	def make(self, n_hunters=3, prey_types=(PreyType.IDLE, PreyType.IDLE), field=(5, 5), n_catch=3, max_steps=50, **kwargs):
		return PursuitJax(n_hunters, list(prey_types), field, 2, n_catch, max_steps, catch_reward=5.0, **kwargs)

	def stay(self, env):
		return jnp.full((env.n_hunters + env.n_preys,), Action.STAY, dtype=jnp.int32)

	def test_grid_obs_channels_last_and_free_layer_inside_field(self):
		env = self.make()
		state = env.make_state([[0, 0], [4, 4], [2, 0]], [[0, 4], [4, 0]], target=0)
		obs = np.asarray(env.get_obs(state))
		self.assertEqual(obs.shape, (3, 5, 5, 4))
		# hunter 1 sits in the bottom-right corner: the two rows/cols beyond the field are not free
		self.assertTrue(np.all(obs[1, 3:, :, 2] == 0) and np.all(obs[1, :, 3:, 2] == 0))
		self.assertTrue(np.all(obs[1, :2, :2, 2] == 1))

	def test_border_prey_own_cell_not_adjacent(self):
		# target on the top edge, 3 hunters around it; the NumPy env would also count a hunter in the prey's own cell
		env = self.make(n_catch=4, prey_types=(PreyType.IDLE,), field=(5, 5))
		state = env.make_state([[0, 1], [0, 3], [1, 2]], [[0, 2]], target=0)
		_, state, rewards, term, _ = env.step(jax.random.PRNGKey(0), state, self.stay(env))
		self.assertFalse(bool(term))
		env3 = self.make(n_catch=3, prey_types=(PreyType.IDLE,))
		_, state, rewards, term, _ = env3.step(jax.random.PRNGKey(0), env3.make_state([[0, 1], [0, 3], [1, 2]], [[0, 2]], target=0), self.stay(env3))
		self.assertTrue(bool(term))
		np.testing.assert_allclose(np.asarray(rewards), [5.0] * 3)

	def test_other_preys_caught_and_hunters_used_once(self):
		env = self.make(n_hunters=4, prey_types=(PreyType.IDLE, PreyType.IDLE, PreyType.IDLE), field=(7, 7), n_catch=2)
		# the target (prey 2) is caught by hunters 2, 3 and prey 1 by hunters 0, 1
		state = env.make_state([[0, 2], [2, 2], [5, 1], [5, 3]], [[5, 6], [1, 2], [5, 2]], target=2)
		_, state, rewards, term, _ = env.step(jax.random.PRNGKey(0), state, self.stay(env))
		self.assertEqual(np.asarray(state.prey_alive).tolist(), [True, False, False])
		self.assertTrue(bool(term))
		np.testing.assert_allclose(np.asarray(rewards), [0.0, 0.0, 5.0, 5.0])
		env = self.make(n_hunters=3, prey_types=(PreyType.IDLE, PreyType.IDLE), field=(7, 7), n_catch=2)
		state = env.make_state([[1, 1], [1, 3], [3, 3]], [[1, 2], [2, 3]], target=1)
		_, state, rewards, term, _ = env.step(jax.random.PRNGKey(0), state, self.stay(env))
		# target (1) caught by hunters 1, 2; prey 0 only keeps hunter 0 free
		self.assertEqual(np.asarray(state.prey_alive).tolist(), [True, False])
		np.testing.assert_allclose(np.asarray(rewards), [0.0, 5.0, 5.0])

	def test_non_target_catch_continues_episode(self):
		env = self.make(n_hunters=2, field=(5, 5), n_catch=2)
		state = env.make_state([[1, 1], [1, 3]], [[4, 4], [1, 2]], target=0)
		obs, state, rewards, term, _ = env.step(jax.random.PRNGKey(0), state, self.stay(env))
		self.assertFalse(bool(term))
		self.assertEqual(np.asarray(state.prey_alive).tolist(), [True, False])
		np.testing.assert_allclose(np.asarray(rewards), [0.0, 0.0])
		self.assertEqual(float(np.asarray(obs)[0, 2, 3, 1]), 0.0)

	def test_target_caught_on_timeout_is_rewarded(self):
		env = self.make(n_hunters=2, prey_types=(PreyType.IDLE, PreyType.IDLE), n_catch=2, max_steps=5)
		state = env.make_state([[1, 1], [1, 3]], [[1, 2], [4, 4]], target=0, timestep=5)
		obs, state, rewards, term, timeout = env.step(jax.random.PRNGKey(0), state, self.stay(env))
		self.assertTrue(bool(term) and bool(timeout))
		np.testing.assert_allclose(np.asarray(rewards), [5.0, 5.0])
		# the caught target no longer shows in the target layer
		self.assertEqual(float(np.asarray(obs)[..., 3].sum()), 0.0)

	def test_greedy_prey_clipped_to_field(self):
		env = self.make(n_hunters=1, prey_types=(PreyType.GREEDY,), field=(4, 6), n_catch=1)
		# prey in the bottom-right corner, hunter above-left: moving down or right does not move away from it
		state = env.make_state([[1, 3]], [[3, 5]], target=0)
		self.assertEqual(np.asarray(env.greedy_candidates(state))[0].tolist(), [False, True, False, True, True])
		state = env.make_state([[1, 3]], [[2, 4]], target=0)
		self.assertEqual(np.asarray(env.greedy_candidates(state))[0].tolist(), [False, True, False, True, True])
		state = env.make_state([[3, 3]], [[3, 2]], target=0)
		self.assertEqual(np.asarray(env.greedy_candidates(state))[0].tolist(), [True, True, True, False, True])

	def test_invalid_n_catch(self):
		with self.assertRaises(ValueError):
			self.make(n_catch=5)
		with self.assertRaises(ValueError):
			self.make(n_catch=4, field=(2, 5))


class TestNumpyEnvFixes(unittest.TestCase):
	"""Fixes to the NumPy pursuit envs themselves."""

	def test_preys_alive_after_reset(self):
		# n_preys_alive was only updated by step, so it read 0 (or the previous episode's count) right after reset
		from dl_envs.pursuit.pursuit_env import PursuitEnv, TargetPursuitEnv
		hunters, preys = [('hunter_1', 0), ('hunter_2', 0)], [('prey_%d' % idx, 0) for idx in range(1, 4)]
		for env in (PursuitEnv(hunters, preys, (7, 7), 7, 2, 10), TargetPursuitEnv(hunters, preys, (7, 7), 7, 'prey_1', 2, 10, use_layer_obs=True)):
			env.seed(3)
			for _ in range(2):
				_, info = env.reset()
				self.assertEqual(env.n_preys_alive, 3)
				self.assertEqual(info['preys_left'], 3)
				env.step([4] * 5)
				self.assertEqual(env.n_preys_alive, len(env.prey_alive_ids))

	def test_preys_alive_with_given_positions(self):
		# spawn_preys with given positions (a reset with freeze_pos) did not bring caught preys back into play
		from dl_envs.pursuit.pursuit_env import TargetPursuitEnv
		env = TargetPursuitEnv([('h1', 1), ('h2', 1)], [('p1', 0), ('p2', 0)], (7, 7), 7, 'p1', 2, 10, use_layer_obs=True, freeze_pos=True)
		env.seed(3)
		env.reset()
		env._prey_alive_ids.remove('p2')
		env._agents['p2'].alive = False
		env.reset()
		self.assertEqual(env.prey_alive_ids, ['p1', 'p2'])
		self.assertEqual(env.n_preys_alive, 2)


class TestJaxUsage(unittest.TestCase):

	def setUp(self):
		self.env = PursuitJax(4, ['idle', 'greedy', 'random'], (7, 7), 7, n_catch=4, max_steps=20, catch_reward=5.0)

	def test_reset_spawn(self):
		keys = jax.random.split(jax.random.PRNGKey(0), 256)
		obs, states = jax.jit(jax.vmap(self.env.reset))(keys)
		self.assertEqual(obs.shape, (256, 4, *self.env.obs_shape))
		pos = np.concatenate([np.asarray(states.hunter_pos), np.asarray(states.prey_pos)], axis=1)
		rows, cols = self.env.field_size
		for e in range(pos.shape[0]):
			cells = [tuple(p) for p in pos[e].tolist()]
			self.assertEqual(len(set(cells)), len(cells))
			for idx, (r, c) in enumerate(cells):
				adj = {(r + dr, c + dc) for dr, dc in ACTION_DELTAS[:4] if 0 <= r + dr < rows and 0 <= c + dc < cols}
				self.assertFalse(adj & set(cells[:idx]), 'agent %d spawned next to an earlier agent' % idx)
				if idx >= self.env.n_hunters:
					self.assertGreaterEqual(len(adj), self.env.n_catch)
		self.assertTrue(np.all(np.asarray(states.prey_alive)))
		self.assertEqual(set(np.asarray(states.target).tolist()), {0, 1, 2})
		self.assertTrue(np.all(np.asarray(states.reset_target) == -1))
		_, fixed = jax.vmap(lambda k: self.env.reset(k, 2))(keys[:8])
		self.assertTrue(np.all(np.asarray(fixed.target) == 2))

	def test_vmap_scan_autoreset(self):
		n_envs, n_steps = 8, 200
		keys = jax.random.split(jax.random.PRNGKey(1), n_envs)
		obs, states = jax.vmap(lambda k: self.env.reset(k, 1))(keys)

		def rollout_step(carry, key):
			obs, states = carry
			key_act, key_env = jax.random.split(key)
			actions = jax.vmap(self.env.sample_actions)(jax.random.split(key_act, n_envs))
			obs, states, next_obs, rewards, term, timeout = jax.vmap(self.env.step_autoreset)(jax.random.split(key_env, n_envs), states, actions)
			return (obs, states), (rewards, term, timeout, states.timestep, states.target)

		(_, final), (rewards, term, timeout, timesteps, targets) = jax.jit(lambda c, k: jax.lax.scan(rollout_step, c, k))(
				(obs, states), jax.random.split(jax.random.PRNGKey(2), n_steps))
		self.assertEqual(rewards.shape, (n_steps, n_envs, 4))
		self.assertTrue(np.all(np.asarray(timesteps) <= self.env.max_steps))
		self.assertGreater(int(np.asarray(timeout).sum()), 0)
		self.assertTrue(np.all(np.asarray(targets) == 1))

	def test_hunter_only_actions(self):
		_, start = self.env.reset(jax.random.PRNGKey(3), 0)
		state = start
		step = jax.jit(self.env.step)
		for i in range(10):
			_, state, *_ = step(jax.random.PRNGKey(i), state, jnp.full((4,), Action.STAY, dtype=jnp.int32))
		np.testing.assert_array_equal(np.asarray(state.prey_pos[0]), np.asarray(start.prey_pos[0]))
		with self.assertRaises(ValueError):
			self.env.step(jax.random.PRNGKey(0), state, jnp.zeros(5, dtype=jnp.int32))


if __name__ == '__main__':
	unittest.main()
