#! /usr/bin/env python
"""
Building blocks of the vectorised pure-JAX Overcooked DQN trainers (train_overcooked_single_dqn_jax.py and, with
trainers.overcooked_jax_legible_common, train_overcooked_legible_dqn_jax.py).

They use the training loop of the LB-Foraging JAX trainers (trainers.lb_jax_common): `--n-envs` copies of
`dl_envs.overcooked_v2_jax.OvercookedV2Jax` stepped together with `jax.vmap`, environments that reset themselves when an episode ends,
a replay buffer held in JAX arrays and `--chunk-steps` vectorised steps (acting, storing, gradient and target updates) per jitted
`jax.lax.scan` call. Training stops after exactly `--iterations` episodes.

The goal of an episode is the recipe (index into the layout's possible_recipes, or into the custom list given with --recipes). An optimal model is trained either for one recipe
(every reset keeps it, model `recipe-<i>`, as LB v2's one model per food) or for all of them (a uniformly random recipe at each reset,
model `all-recipes`, as LB v3's location-agnostic model, which needs agents that see the recipe). An episode succeeds when a correct dish
is delivered.

The agents' reward is the team (delivery) reward plus w * their shaped reward, with a weight w that goes linearly from `--shaped-reward`
to `--shaped-reward-final` over `--shaped-reward-steps` environment steps, and then stays there (constant without a schedule). The replay
buffer keeps the team and shaped rewards apart and the current weight is applied to every sampled transition, so old transitions are
not trained with the weight they were collected with.

Models are stored in models/overcooked_single[_vdn]_dqn_jax/<layout>[_r<recipes>][_view<k>]/<n>-agents/{<seed>/<time>,best}/<goal>_single_model.model
(with the checkpoints next to them) and the success rates in data/performances/overcooked/train_performances[_vdn]_jax.yaml (keys
<layout>[_r<recipes>][_view<k>] -> <n>-agents -> <goal>). _r<recipes> names a custom recipe list (layout_key), e.g. _r001-011-111.
"""

import argparse
import logging
import numpy as np
import jax
import jax.numpy as jnp
import flax
import flax.linen as nn
import optax

from dl_algos.dqn import DQNetwork
from dl_envs.overcooked_v2_jax import OvercookedV2Jax
from jaxmarl.environments.overcooked_v2 import overcooked_v2_layouts
from flax import struct
from flax.training.train_state import TrainState
from trainers.lb_jax_common import (BufferState, init_buffer, buffer_indices, buffer_add, make_q_values, greedy_random_ties, make_learning_step,
                                    counted_episodes, make_guarded_scan, run_train_chunks, init_train_state, MODEL_SUFFIX)
from functools import partial
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple


ALL_RECIPES = -1


###################
### ENVIRONMENT ###
###################
def make_envs(layout: str, max_steps: int, agent_view_size: Optional[int], informed_agents: Optional[Sequence[int]], shaped_reward_scale: float,
              negative_rewards: bool, start_cooking_interaction: bool, random_agent_positions: bool,
              test_random_positions: bool = True, test_shaped_reward_scale: Optional[float] = None,
              recipes: Optional[Sequence[Sequence[int]]] = None) -> Tuple[OvercookedV2Jax, OvercookedV2Jax]:
	"""
	Train and test environments (episodes terminate at the first correct delivery). The test returns weigh the shaped rewards with
	test_shaped_reward_scale (default shaped_reward_scale; the trainer uses the final weight of the schedule). The test environment has random agent positions (inside
	their room) and directions when random_agent_positions or test_random_positions is set: OvercookedV2 and a greedy policy are deterministic, so
	from the layout's fixed start every test would be the same episode. recipes replaces the layout's possible recipes (None keeps them).
	"""
	def make(random_positions: bool, scale: float) -> OvercookedV2Jax:
		return OvercookedV2Jax(layout, recipes=recipes, max_steps=max_steps, agent_view_size=agent_view_size, informed_agents=informed_agents, terminate_on_delivery=True,
		                       shaped_reward_scale=scale, negative_rewards=negative_rewards,
		                       start_cooking_interaction=start_cooking_interaction, random_agent_positions=random_positions)

	test_scale = shaped_reward_scale if test_shaped_reward_scale is None else test_shaped_reward_scale
	return make(random_agent_positions, shaped_reward_scale), make(random_agent_positions or test_random_positions, test_scale)


def reset_envs(env: OvercookedV2Jax, key: jax.Array, n_envs: int, goal):
	"""Reset n_envs environments with recipe `goal`, kept at every auto-reset; ALL_RECIPES (-1) draws a uniformly random recipe at each reset."""
	return jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(key, n_envs), goal)


def obs_storage_dtype():
	"""Observation layers hold 0/1 flags, ingredient counts (<= 3) and pot timers (<= 20)."""
	return jnp.int8


######################
### Q-NETWORK INPUT ###
######################
def network_shapes(env: OvercookedV2Jax, use_cnn: bool) -> Tuple[Tuple[int, ...], Optional[Tuple[int, ...]], Tuple[int, ...]]:
	"""
	(network input shape, cnn_shape, checkpoint obs shape). Grid observations are channels-last, so a CNN takes them as they are; an MLP takes
	them flattened.
	"""
	obs_shape = tuple(env.obs_shape)
	if use_cnn:
		return obs_shape, obs_shape, (1, *obs_shape)
	flat = (int(np.prod(obs_shape)),)
	return flat, None, flat


def make_overcooked_q_values(q_network: nn.Module, env: OvercookedV2Jax, use_cnn: bool) -> Callable:
	"""q_values(params, obs) for grid observations with any leading batch dims: (..., *env.obs_shape) -> (..., n_actions)."""
	obs_shape = tuple(env.obs_shape)
	net_shape, cnn_shape, _ = network_shapes(env, use_cnn)
	base = make_q_values(q_network, net_shape, cnn_shape)
	if use_cnn:
		return base
	n_dims = len(obs_shape)

	def q_values(params, obs):
		obs = jnp.asarray(obs)
		return base(params, obs.reshape(obs.shape[:obs.ndim - n_dims] + net_shape))

	return q_values


def check_cnn_fits(obs_shape: Tuple[int, ...], cnn_properties: List) -> Optional[str]:
	"""Error message when the CNN's 'VALID' max-pools shrink the observation grid to nothing, None if it fits."""
	height, width = obs_shape[0], obs_shape[1]
	for pool in cnn_properties[3][:cnn_properties[0]]:
		height, width = height // pool[0], width // pool[1]
		if height < 1 or width < 1:
			return ('The %d x %d observations are too small for the %d pooling layers of the architecture, choose one with fewer CNN layers'
			        % (obs_shape[0], obs_shape[1], cnn_properties[0]))
	return None


##################
### EVALUATION ###
##################
def greedy_argmax(q: jax.Array) -> jax.Array:
	"""Greedy test action (first maximum)."""
	return jnp.argmax(q, axis=-1).astype(jnp.int32)


def make_test_act(q_values: Callable, test_eps: float = 0.0) -> Callable:
	"""
	Test policy act(params, key, obs) -> actions (n_tests, n_agents): greedy (first maximum), or epsilon-greedy with test_eps, with one exploration
	draw per test episode and step (a joint random action of all agents, as in training). A small test_eps breaks the loops and blockings a
	deterministic greedy policy can get stuck in.
	"""
	if test_eps <= 0:
		return lambda params, key, obs: greedy_argmax(q_values(params, obs))

	def act(params, key, obs):
		key_explore, key_random = jax.random.split(key)
		greedy = greedy_argmax(q_values(params, obs))
		random_actions = jax.random.randint(key_random, greedy.shape, 0, q_values_n_actions(q_values, params, obs), dtype=jnp.int32)
		explore = jax.random.uniform(key_explore, greedy.shape[:1]) < test_eps
		return jnp.where(explore[:, None], random_actions, greedy)

	return act


def q_values_n_actions(q_values: Callable, params, obs) -> int:
	"""Number of actions of the Q-network (static, from the output shape)."""
	return jax.eval_shape(q_values, params, obs).shape[-1]


def make_evaluate(test_env: OvercookedV2Jax, act_fn: Callable, n_tests: int) -> Callable:
	"""
	evaluate(params, key, goal) -> (success, length, returns, goals): n_tests episodes in parallel with recipe `goal` (ALL_RECIPES: a uniformly random
	recipe per test), until all have ended. act_fn(params, key, obs) -> actions (n_tests, n_agents).
	"""

	@jax.jit
	def evaluate(params, key: jax.Array, goal: jax.Array):
		key_reset, key_run = jax.random.split(key)
		obs, states = reset_envs(test_env, key_reset, n_tests, goal)

		def body(carry, k):
			obs, states, alive, success, length, returns = carry
			k_act, k_env = jax.random.split(k)
			actions = act_fn(params, k_act, obs)
			next_obs, next_states, rewards, terminated, timeout = jax.vmap(test_env.step)(jax.random.split(k_env, n_tests), states, actions)
			keep = lambda new, old: jnp.where(alive.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)
			states = jax.tree_util.tree_map(keep, next_states, states)
			obs = keep(next_obs, obs)
			success = success | (alive & terminated)
			length = length + alive
			returns = returns + jnp.where(alive[:, None], rewards, 0.0)
			alive = alive & ~(terminated | timeout)
			return (obs, states, alive, success, length, returns), None

		init = (obs, states, jnp.ones(n_tests, jnp.bool_), jnp.zeros(n_tests, jnp.bool_), jnp.zeros(n_tests, jnp.int32),
		        jnp.zeros((n_tests, test_env.n_agents), jnp.float32))
		(_, _, _, success, length, returns), _ = jax.lax.scan(body, init, jax.random.split(key_run, test_env.max_steps))
		return success, length, returns, states.goal

	return evaluate


def log_tests(logger: logging.Logger, env: OvercookedV2Jax, success, length, returns, goals) -> int:
	for i in range(len(success)):
		logger.info('Test %d (recipe %d %s) %s in %d steps, accumulated reward: %s' % (i + 1, int(goals[i]), env.recipes[int(goals[i])].tolist(),
		                                                                             'finished in success' if success[i] else 'timed out', length[i],
		                                                                             ', '.join('%.2f' % r for r in returns[i])))
	return int(np.sum(success))


def run_tests(logger: logging.Logger, env: OvercookedV2Jax, evaluate: Callable, greedy_evaluate: Optional[Callable], params, goal: int, rng_seed: int,
              n_tests: int, test_eps: float) -> Tuple[float, dict]:
	"""
	Test a trained model with evaluate and, when given, also with greedy_evaluate (tests with --test-eps). Returns the success rate of evaluate and the
	metrics for the tracker, with the average number of steps of evaluate (timed out tests included) in test_average_steps.
	"""
	key = jax.random.PRNGKey(rng_seed)
	success, length, returns, goals = jax.device_get(evaluate(params, key, goal))
	tests_passed = log_tests(logger, env, success, length, returns, goals)
	logger.info('Passed %d tests out of %d%s' % (tests_passed, n_tests, (' with test epsilon %g' % test_eps) if test_eps > 0 else ''))
	logger.info('Average number of steps per test: %d' % np.mean(length))
	metrics = {'test_success_rate': tests_passed / n_tests, 'test_average_steps': float(np.mean(length))}
	if greedy_evaluate is not None:
		greedy_success, greedy_length = jax.device_get(greedy_evaluate(params, key, goal))[:2]
		logger.info('Greedy policy: passed %d tests out of %d, average number of steps per test: %d' % (int(greedy_success.sum()), n_tests, np.mean(greedy_length)))
		metrics['greedy_test_success_rate'] = float(greedy_success.mean())
	return tests_passed / n_tests, metrics


#############################
### SHAPED REWARD SCHEDULE ###
#############################
def make_shaped_weight_fn(initial: float, final: Optional[float] = None, n_steps: int = 0) -> Callable:
	"""
	weight(env_steps): weight of the shaped rewards, going linearly from initial to final over n_steps environment steps and staying at final
	afterwards; constant at initial when n_steps is 0 (final defaults to initial).
	"""
	final = initial if final is None else final
	if n_steps <= 0:
		return lambda env_steps: jnp.float32(initial)

	def weight(env_steps):
		progress = jnp.clip(jnp.asarray(env_steps, dtype=jnp.float32) / n_steps, 0.0, 1.0)
		return jnp.float32(initial) + jnp.float32(final - initial) * progress

	return weight


@struct.dataclass
class ShapedBuffer:
	base: BufferState		# rewards holds the team rewards
	shaped: jax.Array		# (capacity, n_agents) unweighted shaped rewards


def init_shaped_buffer(capacity: int, n_agents: int, obs_shape: Tuple[int, ...], obs_dtype) -> ShapedBuffer:
	return ShapedBuffer(base=init_buffer(capacity, n_agents, obs_shape, obs_dtype), shaped=jnp.zeros((capacity, n_agents), dtype=jnp.float32))


def shaped_buffer_add(buffer: ShapedBuffer, key: jax.Array, obs, next_obs, actions, team_rewards, shaped, dones, smart_add: bool) -> ShapedBuffer:
	idx = buffer_indices(buffer.base, key, dones.shape[0], smart_add)
	return ShapedBuffer(base=buffer_add(buffer.base, key, obs, next_obs, actions, team_rewards, dones, smart_add, idx=idx),
	                    shaped=buffer.shaped.at[idx].set(shaped))


def weighted_buffer(buffer: ShapedBuffer, weight: jax.Array) -> BufferState:
	"""The base buffer with rewards = team rewards + weight * shaped rewards, for the loss (trainers.lb_jax_common.make_update)."""
	return buffer.base.replace(rewards=buffer.base.rewards + weight * buffer.shaped)


######################
### OPTIMAL TRAIN ###
######################
@struct.dataclass
class ShapedCarry:
	q_state: TrainState
	target_params: flax.core.FrozenDict
	buffer: ShapedBuffer
	env_states: object
	obs: jax.Array
	ep_return: jax.Array		# per env, sum over steps of the agents' mean weighted reward
	ep_env_return: jax.Array	# per env, sum over steps of the team (delivery) reward
	ep_len: jax.Array
	ep_q: jax.Array
	vec_step: jax.Array
	env_steps: jax.Array
	episodes: jax.Array


def make_train_chunk(env: OvercookedV2Jax, q_values: Callable, update: Callable, n_envs: int, chunk_steps: int, grad_steps: int, warmup: int,
                     train_freq: int, target_freq: int, target_lr: float, eps_fn: Callable, smart_add: bool, shaped_weight_fn: Callable) -> Callable:
	"""
	Jitted train_chunk(carry, key, target), stopping once carry.episodes reaches target: trainers.lb_jax_common.make_train_chunk with the shaped
	rewards weighted by shaped_weight_fn(env_steps) when the buffer is sampled. The logged 'mean return' is the agents' mean weighted reward and
	'mean env return' the team (delivery) reward, per step.
	"""
	n_actions, n_agents = env.n_actions, env.n_agents
	learning_step = make_learning_step(update, grad_steps, warmup, train_freq, target_freq, target_lr)

	def train_step(carry: ShapedCarry, key: jax.Array, target: jax.Array):
		k_explore, k_random, k_greedy, k_env, k_buffer, k_update = jax.random.split(key, 6)

		# Act: one exploration draw per environment (joint random action), greedy with random ties otherwise
		eps = eps_fn(carry.episodes, carry.env_steps)
		q = q_values(carry.q_state.params, carry.obs)
		greedy = greedy_random_ties(k_greedy, q)
		random_actions = jax.random.randint(k_random, (n_envs, n_agents), 0, n_actions, dtype=jnp.int32)
		explore = jax.random.uniform(k_explore, (n_envs,)) < eps
		actions = jnp.where(explore[:, None], random_actions, greedy)
		q_taken = jnp.take_along_axis(q, actions[..., None], axis=-1)[..., 0].mean(axis=-1)
		ep_q = carry.ep_q + jnp.where(explore, 0.0, q_taken)

		# Environment step with auto-reset, store the true next observation and the team and shaped rewards apart
		obs, env_states, next_obs, team_rewards, shaped, terminated, timeout = jax.vmap(env.step_autoreset_split)(jax.random.split(k_env, n_envs),
		                                                                                                         carry.env_states, actions)
		buffer = shaped_buffer_add(carry.buffer, k_buffer, carry.obs, next_obs, actions, team_rewards, shaped, terminated, smart_add)

		# Online and target network updates, with the current shaped weight on every stored transition
		weight = shaped_weight_fn(carry.env_steps)
		q_state, target_params, loss = learning_step(carry.q_state, carry.target_params, weighted_buffer(buffer, weight), carry.vec_step,
		                                             carry.env_steps, k_update)

		# Episode statistics
		ep_return = carry.ep_return + (team_rewards + weight * shaped).mean(axis=-1)
		ep_env_return = carry.ep_env_return + team_rewards.mean(axis=-1)
		ep_len = carry.ep_len + 1
		done = terminated | timeout
		counted = counted_episodes(done, carry.episodes, target)
		metrics = {
				'episodes_done': counted.sum(),
				'successes': (counted & terminated).sum(),
				'return_per_step': jnp.where(counted, ep_return / ep_len, 0.0).sum(),
				'env_return_per_step': jnp.where(counted, ep_env_return / ep_len, 0.0).sum(),
				'q_per_step': jnp.where(counted, ep_q / ep_len, 0.0).sum(),
				'length': jnp.where(counted, ep_len, 0).sum(),
				'loss': loss,
				'eps': eps,
		}
		new_carry = carry.replace(
				q_state=q_state, target_params=target_params, buffer=buffer, env_states=env_states, obs=obs,
				ep_return=jnp.where(done, 0.0, ep_return), ep_env_return=jnp.where(done, 0.0, ep_env_return), ep_len=jnp.where(done, 0, ep_len),
				ep_q=jnp.where(done, 0.0, ep_q), vec_step=carry.vec_step + 1, env_steps=carry.env_steps + n_envs, episodes=carry.episodes + counted.sum())
		return new_carry, metrics

	scan_steps = make_guarded_scan(train_step, chunk_steps)

	@partial(jax.jit, donate_argnums=(0,))
	def train_chunk(carry: ShapedCarry, key: jax.Array, target: jax.Array):
		return scan_steps(carry, key, target)

	return train_chunk


def train_optimal_model(env: OvercookedV2Jax, agent_dqn: DQNetwork, q_network: nn.Module, train_chunk: Callable, goal: int, num_iterations: int,
                        buffer_size: int, online_lr: float, tx: optax.GradientTransformation, n_envs: int, rng_seed: int, logger: logging.Logger,
                        use_cnn: bool, initial_model_path: str = '', use_tracker: bool = False, tracker_panel: str = '', debug: bool = False,
                        final_eps: Optional[float] = None, make_buffer: Callable = init_shaped_buffer) -> int:
	"""
	Train agent_dqn (shared by all agents) for num_iterations episodes with recipe `goal` (ALL_RECIPES: random recipe at each reset), with
	make_train_chunk; returns the episodes done. make_buffer creates the replay buffer used by train_chunk (the legible trainer has its own).
	"""
	key = jax.random.PRNGKey(rng_seed)
	key, key_reset = jax.random.split(key)
	obs, env_states = reset_envs(env, key_reset, n_envs, goal)
	net_shape, cnn_shape, _ = network_shapes(env, use_cnn)
	sample_obs = obs[0, 0] if use_cnn else obs[0, 0].reshape(net_shape)
	q_state, target_params = init_train_state(agent_dqn, q_network, tx, sample_obs, online_lr, rng_seed, initial_model_path, logger, cnn_shape)
	zeros = jnp.zeros(n_envs, jnp.float32)
	carry = ShapedCarry(
			q_state=q_state, target_params=target_params, buffer=make_buffer(buffer_size, env.n_agents, env.obs_shape, obs_storage_dtype()),
			env_states=env_states, obs=obs, ep_return=zeros, ep_env_return=zeros, ep_len=jnp.zeros(n_envs, jnp.int32), ep_q=zeros,
			vec_step=jnp.int32(0), env_steps=jnp.int32(0), episodes=jnp.int32(0))
	# train_chunk donates the carry: give every leaf its own buffer (the target starts as the same arrays as the online params)
	carry = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), carry)
	carry = run_train_chunks(train_chunk, carry, key, num_iterations, logger, use_tracker, tracker_panel, make_debug_fn(env, debug), final_eps)
	agent_dqn.online_state = carry.q_state
	agent_dqn.target_params = flax.core.freeze(carry.target_params)
	return int(carry.episodes)


def make_debug_fn(env: OvercookedV2Jax, debug: bool) -> Optional[Callable]:
	return (lambda c: 'Environment 0 state:\n' + env.render_text(jax.tree_util.tree_map(lambda x: x[0], c.env_states))) if debug else None


#############################
### PATHS AND CURRICULUM ###
#############################
def goal_name(goal: int) -> str:
	"""Base name of a model and its checkpoints: recipe-<i> for a one-recipe model, all-recipes for a model trained with random recipes."""
	return 'all-recipes' if goal == ALL_RECIPES else 'recipe-%d' % goal


def recipes_tag(recipes: Optional[Sequence[Sequence[int]]]) -> str:
	"""
	'' for the layout's recipes, otherwise _r<recipe>-<recipe>-... with each recipe's ingredient indices in increasing order (e.g. _r001-011-111):
	the goals, and so the models, depend on the recipe list and its order.
	"""
	if recipes is None:
		return ''
	sorted_recipes = [sorted(int(i) for i in recipe) for recipe in recipes]
	sep = '' if all(i < 10 for recipe in sorted_recipes for i in recipe) else '.'
	return '_r' + '-'.join(sep.join(str(i) for i in recipe) for recipe in sorted_recipes)


def layout_key(layout: str, agent_view_size: Optional[int], recipes: Optional[Sequence[Sequence[int]]] = None) -> str:
	"""
	Layout name, with _r<recipes> for a custom recipe list (recipes_tag) and _view<k> when the agents only see a window (the observation
	shape, and so the model, depends on it).
	"""
	key = layout + recipes_tag(recipes)
	return key if agent_view_size is None else '%s_view%d' % (key, agent_view_size)


def models_root(models_dir: Path, agent_type: str, use_vdn: bool, layout: str, agent_view_size: Optional[int], n_agents: int,
                recipes: Optional[Sequence[Sequence[int]]] = None) -> Path:
	"""
	models/overcooked_<single|legible>[_vdn]_dqn_jax/<layout>[_r<recipes>][_view<k>]/<n>-agents (runs in <seed>/<time>/, best models in best/).
	"""
	return (models_dir / ('overcooked_%s%s_dqn_jax' % (agent_type, '_vdn' if use_vdn else '')) / layout_key(layout, agent_view_size, recipes) /
	        ('%d-agents' % n_agents))


def performance_file(data_dir: Path, legible: bool, use_vdn: bool) -> Path:
	return data_dir / 'performances' / 'overcooked' / ('train%s_performances%s_jax.yaml' % ('_legible' if legible else '', '_vdn' if use_vdn else ''))


def curriculum_model_path(best_dir: Path, goal: int, logger: logging.Logger, use_general_model: bool = False, general_path: str = '',
                          improve_trained_model: bool = False, use_all_recipes_model: bool = False) -> str:
	"""
	Initial weights: --curriculum-path, the best model of the same goal (--improve-trained-model) or, for a one-recipe model, the best
	all-recipes model (--use-all-recipes-model). Returns '' to train from scratch.
	"""
	if use_general_model:
		return general_path
	if improve_trained_model:
		name, found, missing = goal_name(goal), 'Improving the best %s model', 'Previously trained model not found, training from scratch'
	elif use_all_recipes_model and goal != ALL_RECIPES:
		name, found, missing = goal_name(ALL_RECIPES), 'Using the best %s model as a baseline', 'All-recipes model not found, training from scratch'
	else:
		logger.info('Training model from scratch')
		return ''
	path = best_dir / (name + MODEL_SUFFIX + '.model')
	if path.exists():
		logger.info(found % name)
		return str(path)
	logger.info(missing)
	return ''


##########################
### RUN DESCRIPTION ###
##########################
def log_settings(logger: logging.Logger, args: argparse.Namespace, env: OvercookedV2Jax, test_env: OvercookedV2Jax, net_shape: Tuple[int, ...],
                 shaped_final: float) -> None:
	logger.info('Layout %s, %d agents, recipes %s, observation shape per agent: %s (network input %s), %d parallel environments, %d steps per chunk'
	            % (args.layout, env.n_agents, env.recipes.tolist(), str(env.obs_shape), str(net_shape), args.n_envs, args.chunk_steps))
	if args.shaped_reward_steps > 0:
		logger.info('Shaped reward weight: %g, going linearly to %g over %d environment steps (tests weigh the shaped rewards with %g)'
		            % (args.shaped_reward_scale, shaped_final, args.shaped_reward_steps, shaped_final))
	else:
		logger.info('Shaped reward weight: %g' % args.shaped_reward_scale)
	logger.info('Test policy: %s' % ('epsilon-greedy with epsilon %g (the greedy success rate is logged too)' % args.test_eps if args.test_eps > 0 else 'greedy'))
	logger.info('Agents start from %s positions in training and from %s positions in the tests'
	            % tuple('random' if random else 'the layout\'s' for random in (args.random_agent_positions, test_env.random_agent_positions)))


def run_config(args: argparse.Namespace, env: OvercookedV2Jax, test_env: OvercookedV2Jax, name: str, seed: int, shaped_final: float) -> dict:
	"""wandb configuration of a run, shared by the optimal and legible trainers."""
	return {
			"layout": args.layout,
			"recipes": env.recipes.tolist(),
			"agent_view_size": args.agent_view_size,
			"agents": env.n_agents,
			"goal": name,
			"informed_agents": env.informed_agents.tolist(),
			"shaped_reward_scale": args.shaped_reward_scale,
			"shaped_reward_final": shaped_final,
			"shaped_reward_steps": args.shaped_reward_steps,
			"max_steps": args.max_steps,
			"random_agent_positions": args.random_agent_positions,
			"test_random_positions": test_env.random_agent_positions,
			"test_eps": args.test_eps,
			"online_learing_rate": args.learn_rate,
			"target_learning_rate": args.target_learn_rate,
			"discount": args.gamma,
			"eps_decay": args.eps_type,
			"eps_rate": args.eps_decay,
			"dqn_architecture": args.architecture,
			"iterations": args.n_iterations,
			"buffer_size": args.buffer_size,
			"buffer_add": "smart" if args.buffer_smart_add else "plain",
			"batch_size": args.batch_size,
			"seed": seed,
			"n_envs": args.n_envs,
			"chunk_steps": args.chunk_steps,
			"grad_steps": args.grad_steps,
			"trainer": "jax",
	}


###########
### CLI ###
###########
def add_goal_args(parser: argparse.ArgumentParser) -> None:
	goals = parser.add_mutually_exclusive_group()
	goals.add_argument('--goals', dest='goals', type=int, nargs='+', default=None,
	                   help='Recipes (indices into the environment\'s recipes) to train one model for, every recipe by default')
	goals.add_argument('--all-recipes', dest='all_recipes', action='store_true', help='Train one model with a uniformly random recipe at each reset')


def training_goals(args: argparse.Namespace, env: OvercookedV2Jax) -> Tuple[List[int], Optional[str]]:
	"""(goals to train a model for, error message or None) from the arguments of add_goal_args."""
	if args.all_recipes:
		return [ALL_RECIPES], None
	goals = list(range(env.n_goals)) if args.goals is None else args.goals
	bad = [g for g in goals if not 0 <= g < env.n_goals]
	if bad:
		return [], 'Goals %s do not exist, layout %s has %d recipes %s' % (bad, args.layout, env.n_goals, env.recipes.tolist())
	return goals, None


def parse_recipe(value: str) -> List[int]:
	"""One recipe of --recipes: its 3 ingredient indices separated by commas (e.g. 0,0,1)."""
	try:
		recipe = [int(i) for i in value.split(',')]
	except ValueError:
		raise argparse.ArgumentTypeError('a recipe is 3 ingredient indices separated by commas (e.g. 0,0,1), got %r' % value)
	if len(recipe) != 3 or min(recipe) < 0:
		raise argparse.ArgumentTypeError('a recipe is 3 non-negative ingredient indices separated by commas (e.g. 0,0,1), got %r' % value)
	return recipe


def add_recipes_arg(parser: argparse.ArgumentParser) -> None:
	parser.add_argument('--recipes', dest='recipes', type=parse_recipe, nargs='+', required=False, default=None,
	                    help='Custom recipes replacing the layout\'s, each as 3 ingredient indices separated by commas (e.g. --recipes 0,0,1 0,1,1 1,1,1); '
	                         'goal i is the i-th recipe. Models and performances are stored under <layout>_r<recipes>. Default: the layout\'s recipes')


def add_common_args(parser: argparse.ArgumentParser) -> None:
	"""Arguments of the Overcooked JAX trainers (names of the Pursuit JAX trainers where they exist)."""
	# DQN params
	parser.add_argument('--architecture', dest='architecture', type=str, required=True, help='DQN architecture to use from the architectures yaml')
	parser.add_argument('--buffer', dest='buffer_size', type=int, required=True, help='Size of the replay buffer in the DQN')
	parser.add_argument('--cnn', dest='use_cnn', action='store_true', help='CNN over the grid observations (an MLP over the flattened grid otherwise)')
	parser.add_argument('--ddqn', dest='use_ddqn', action='store_true', help='Flag that signals the use of a Double DQN')
	parser.add_argument('--dueling', dest='dueling_dqn', action='store_true', help='Flag that signals the use of a Dueling DQN architecture')
	parser.add_argument('--gamma', dest='gamma', type=float, required=False, default=0.99, help='Discount factor for agent\'s future rewards')
	parser.add_argument('--gpu', dest='use_gpu', action='store_true', help='Flag that signals the use of gpu for the training')
	parser.add_argument('--vdn', dest='use_vdn', action='store_true', help='Flag that signals the use of a VDN DQN architecture')

	# Train parameters
	parser.add_argument('--alpha', dest='learn_rate', type=float, required=False, default=2.5e-4, help='Learn rate for DQN\'s Q network')
	parser.add_argument('--batch', dest='batch_size', type=int, required=True, help='Number of samples in each training batch')
	parser.add_argument('--buffer-smart-add', dest='buffer_smart_add', action='store_true',
	                    help='Random replacement of samples once the replay buffer is full instead of first-in first-out')
	parser.add_argument('--data-dir', dest='data_dir', type=str, default='',
	                    help='Directory to retrieve data regarding configs and model performances, if left blank using default location')
	parser.add_argument('--debug', dest='debug', action='store_true', help='Log the state of the first environment after each chunk')
	parser.add_argument('--eps-decay', dest='eps_decay', type=float, required=False, default=0.5, help='Decay rate for the exploration update')
	parser.add_argument('--eps-type', dest='eps_type', type=str, required=False, default='log', choices=['linear', 'exp', 'log', 'epoch'],
	                    help='Type of exploration rate update to use: linear, exponential (exp), logarithmic (log), epoch based (epoch)')
	parser.add_argument('--final-eps', dest='final_eps', type=float, required=False, default=0.05, help='Minimum exploration rate for training')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
	parser.add_argument('--init-eps', dest='initial_eps', type=float, required=False, default=1., help='Exploration rate when training starts')
	parser.add_argument('--iterations', dest='n_iterations', type=int, required=True, help='Number of episodes to run training (per model)')
	parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Directory to store logs, if left blank stored in default location')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='', help='Directory to store trained models, if left blank stored in default location')
	parser.add_argument('--restart', dest='restart_train', action='store_true',
	                    help='Flag that signals that train is suppose to restart from a previously saved point.')
	parser.add_argument('--restart-info', dest='restart_info', type=str, nargs='+', required=False, default=None,
	                    help='List with the info required to recover previously saved model and restart from same point: '
	                         '<model_dirname: str> <model_filename: str> Use only in combination with --restart option')
	parser.add_argument('--target-freq', dest='target_freq', type=int, required=True, help='Number of (vectorised) steps between updates to target network')
	parser.add_argument('--tau', dest='target_learn_rate', type=float, required=False, default=2.5e-6, help='Learn rate for the target network')
	parser.add_argument('--train-freq', dest='train_freq', type=int, required=True, help='Number of (vectorised) steps between each training update')
	parser.add_argument('--train-performance', dest='min_train_performance', type=float, default=0.9, help='Minimum performance threshold to skip model train')
	parser.add_argument('--train-tags', dest='tags', type=str, nargs='+', required=False, default=None,
	                    help='List of tags for grouping in weights and biases, empty by default signaling not to train under a specific set of tags')
	parser.add_argument('--tracker-dir', dest='tracker_dir', type=str, default='', help='Path to the directory to store the tracker data')
	parser.add_argument('--improve-trained-model', dest='improve_trained_model', action='store_true',
	                    help='Curriculum learning to continue improving the best model of the same goal')
	parser.add_argument('--use-all-recipes-model', dest='use_all_recipes_model', action='store_true',
	                    help='Curriculum learning: start the one-recipe models from the best all-recipes model')
	parser.add_argument('--use-general-model', dest='use_general_model', action='store_true', help='Curriculum learning using --curriculum-path as initial weights')
	parser.add_argument('--curriculum-path', dest='curriculum_path', type=str, default='', help='Path to the curriculum model to use.')
	parser.add_argument('--warmup-steps', dest='warmup', type=int, required=False, default=10000, help='Number of transitions to collect before training starts')
	parser.add_argument('--seeds', dest='seeds', nargs='+', type=int, required=False, default=None, help='List of seeds to run the training with.')

	# Vectorised training parameters
	parser.add_argument('--n-envs', dest='n_envs', type=int, default=16, help='Number of environments stepped in parallel with vmap')
	parser.add_argument('--chunk-steps', dest='chunk_steps', type=int, default=1000,
	                    help='Number of vectorised steps run by lax.scan in each jitted call (logging happens between chunks)')
	parser.add_argument('--grad-steps', dest='grad_steps', type=int, default=1, help='Number of gradient updates at each training step')
	parser.add_argument('--eps-steps', dest='eps_steps', type=int, default=None,
	                    help='Follow the number of environment steps in the exploration schedule: every --eps-type (but epoch) reaches --final-eps '
	                         'after eps-decay * eps-steps steps. Default: the schedule follows completed episodes')

	# Environment parameters
	parser.add_argument('--layout', dest='layout', type=str, required=True, choices=sorted(overcooked_v2_layouts.keys()), help='OvercookedV2 layout')
	add_recipes_arg(parser)
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=False, default=400, help='Maximum number of steps of an episode')
	parser.add_argument('--agent-view-size', dest='agent_view_size', type=int, required=False, default=None,
	                    help='Radius of the agents\' observation window (full grid by default)')
	parser.add_argument('--informed-agents', dest='informed_agents', type=int, nargs='+', required=False, default=None,
	                    help='Agents that see the recipe (all by default); the recipe layers of the others are zeroed')
	parser.add_argument('--shaped-reward', dest='shaped_reward_scale', type=float, required=False, default=1.0,
	                    help='Initial weight of OvercookedV2\'s shaped rewards in the agents\' rewards (0 for the sparse delivery reward only)')
	parser.add_argument('--shaped-reward-final', dest='shaped_reward_final', type=float, required=False, default=None,
	                    help='Weight of the shaped rewards after --shaped-reward-steps environment steps (default: the initial weight)')
	parser.add_argument('--shaped-reward-steps', dest='shaped_reward_steps', type=int, required=False, default=0,
	                    help='Environment steps over which the shaped reward weight goes linearly from --shaped-reward to --shaped-reward-final '
	                         '(0: constant weight)')
	parser.add_argument('--negative-rewards', dest='negative_rewards', action='store_true',
	                    help='Negative rewards for wrong deliveries and useless pot placements')
	parser.add_argument('--start-cooking-interaction', dest='start_cooking_interaction', action='store_true',
	                    help='Pots start cooking only when an agent interacts with them (otherwise as soon as they are full)')
	parser.add_argument('--random-agent-positions', dest='random_agent_positions', action='store_true',
	                    help='Random agent positions (inside their room) and directions at each reset, in training and tests')
	parser.add_argument('--test-eps', dest='test_eps', type=float, required=False, default=0.0,
	                    help='Exploration rate of the test policy (0: greedy). The success rate with it picks the best model and is recorded; with '
	                         'test-eps > 0 the greedy success rate is logged too')
	parser.add_argument('--fixed-test-positions', dest='fixed_test_positions', action='store_true',
	                    help='Test from the layout\'s start positions when training from them (every greedy test is then the same episode); by default '
	                         'the tests start from random agent positions and directions')


def check_args(args: argparse.Namespace) -> Optional[str]:
	"""Error message for invalid argument combinations, None if they are valid."""
	values = dict(n_envs=args.n_envs, chunk_steps=args.chunk_steps, grad_steps=args.grad_steps, train_freq=args.train_freq, target_freq=args.target_freq,
	              batch=args.batch_size, buffer=args.buffer_size, iterations=args.n_iterations, steps_episode=args.max_steps)
	if args.eps_steps is not None:
		values['eps_steps'] = args.eps_steps
	if args.agent_view_size is not None:
		values['agent_view_size'] = args.agent_view_size
	bad = [name for name, value in values.items() if value < 1]
	if bad:
		return '%s must be positive' % ', '.join(bad)
	if args.eps_steps is not None and args.eps_decay <= 0:
		return '--eps-decay must be positive with --eps-steps'
	if not 0.0 <= args.test_eps <= 1.0:
		return '--test-eps must be between 0 and 1'
	if args.shaped_reward_steps < 0:
		return '--shaped-reward-steps must not be negative'
	if (args.shaped_reward_final is not None and args.shaped_reward_final != args.shaped_reward_scale and args.shaped_reward_steps == 0):
		return '--shaped-reward-final needs --shaped-reward-steps (the number of environment steps to reach it)'
	if args.restart_train and (args.restart_info is None or len(args.restart_info) < 2):
		return '--restart needs --restart-info <model_dirname> <model_filename>'
	return None
