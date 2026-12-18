#! /usr/bin/env python
"""
Legible-collaboration evaluation of the end-to-end MAPPO pairs of LB-Foraging (src/trainers/train_lb_mappo_jax.py).

Each test run starts from the same configuration as run <n> of tests/test_lb_legible_collaboration.py: the NumPy environment is built
and reset with seed RNG_SEED + n through the same calls, so agents, food levels, spawned foods and the target sequence are the ones the
DQN teams play, and the results can be paired by test_nr. That state is mirrored into the pure-JAX environment the MAPPO models were
trained on (same observations, see tests/test_lb_foraging_jax.py), where every run is played at once (vmap over runs, lax.scan over
steps) by the MAPPO leader (agent 0) and follower (agent 1):
	- the target sequence is the DQN test's: the starting target, then the spawned foods in the order the DQN test would draw them
	  (the next target is the first food of that order still on the field);
	- the run succeeds after foods spawned - 1 targets (the DQN test stops with one food left) and fails at the step limit;
	- the follower never sees the target (unless its models are the 'both' variant), the GRUs start from zero, actions are greedy
	  (--sample-actions samples them); there is no deadlock handling (the MAPPO agents act on their own).

Team: --leader-model and --follower-model select each agent's models ('best' or a training seed, whose latest run is used); a
different follower seed gives cross-play. --legible plays the teams trained with a legible leader (train_lb_mappo_jax.py --legible).
--follower-variant takes the follower from a team of another variant (mixed pair), e.g. --legible --follower-variant baseline plays a
legible leader with a follower trained with a baseline leader; each agent sees the target only if it did in its own training.
Results go to data/performances/lb_foraging/mappo[_informed|_blind|_legible]_field_<F>-<F>_foods-<n>_
agents-<N>[_fixed-obs]_L<leader>_F[<follower variant>-]<follower>[_sampled].csv (the variant only for mixed pairs), one row per run: steps, success, targets picked, wrong foods picked, steps
per target, and the follower's mean distance to the current target and to the leader (shadowing diagnostic).
"""

import argparse
import logging
import numpy as np
import jax
import jax.numpy as jnp
import yaml

from dl_envs.lb_foraging.lb_foraging_coop import FoodCOOPLBForaging
from dl_envs.lb_foraging_jax import LBForagingJax
from trainers.lb_jax_mappo_common import GOAL_ACCESS, ROLES, MAPPONetworks, SequentialObjectivesEnv, SeqState, load_model_config, load_models
from trainers.train_lb_mappo_jax import LEGIBLE, VARIANT_SUFFIX, model_dir_name
from utilities.tests.legible_collaboration import (RNG_SEED, field_size_and_sight, make_test_logger, resolve_dirs, setup_jax, timestamp,
                                                   write_results_file, append_results_file)
from pathlib import Path
from typing import Dict, List, Optional, Tuple


LEADER_ID = 0
FOLLOWER_ID = 1
# CSV column -> key in the results of a test run
RESULT_COLUMNS = {'num_steps': 'n_steps', 'success': 'success', 'num_caught_foods': 'caught_foods', 'num_wrong_foods': 'wrong_foods',
                  'food_steps': 'steps_food', 'follower_target_dist': 'follower_target_dist', 'follower_leader_dist': 'follower_leader_dist'}
NOT_SPAWNED = 1 << 20
# --follower-variant -> variant of the models (goal access, or LEGIBLE), as in VARIANT_SUFFIX
FOLLOWER_VARIANTS = {'baseline': 'leader', 'informed': 'both', 'blind': 'none', 'legible': LEGIBLE}


#####################
### CONFIGURATIONS ###
#####################
def initial_configuration(run: int, n_agents: int, player_level: int, field_size: Tuple[int, int], max_foods: int, sight: int, max_steps: int,
                          foods_lvl: int, food_locs: List[Tuple], n_spawn: int) -> Tuple[FoodCOOPLBForaging, List[Tuple]]:
	"""
	The NumPy environment reset as in run_test_iteration of test_lb_legible_collaboration.py, and the targets in the order that test
	draws them when every pick is the target's.
	"""
	rng_seed = RNG_SEED + run
	env = FoodCOOPLBForaging(n_agents, player_level, field_size, max_foods, sight, max_steps, True, foods_lvl, rng_seed, food_locs,
	                         use_encoding=True, agent_center=True)
	rng_gen = np.random.default_rng(rng_seed)
	spawned_foods = [food_locs[idx] for idx in rng_gen.choice(max_foods, size=n_spawn, replace=False)]
	foods_left = spawned_foods.copy()
	order = [foods_left.pop(rng_gen.integers(n_spawn))]
	env.food_spawn_pos = spawned_foods
	env.n_food_spawn = n_spawn
	env.set_objective(order[0])
	env.spawn_players()
	env.spawn_food(n_spawn, foods_lvl)
	env.reset()
	while foods_left:
		order.append(foods_left.pop(rng_gen.integers(len(foods_left))))
	return env, order


def mirror_state(jax_env: LBForagingJax, env: FoodCOOPLBForaging, food_locs: List[Tuple]):
	"""JAX state equal to the current state of the NumPy environment."""
	food_lvl = np.zeros(len(food_locs), dtype=np.int32)
	food_active = np.zeros(len(food_locs), dtype=bool)
	for food in env.foods:
		idx = food_locs.index(tuple(int(x) for x in food.position))
		food_lvl[idx] = food.level
		food_active[idx] = not food.picked
	return jax_env.make_state(agent_pos=[p.position for p in env.players], agent_lvl=[p.level for p in env.players], food_lvl=food_lvl,
	                          food_active=food_active, objective=food_locs.index(tuple(env.obj_food)), n_spawn=len(env.foods), timestep=env.timestep)


def target_priorities(order: List[Tuple], food_locs: List[Tuple]) -> np.ndarray:
	"""Position of each food location in the target order (NOT_SPAWNED for the others)."""
	priority = np.full(len(food_locs), NOT_SPAWNED, dtype=np.int32)
	for rank, loc in enumerate(order):
		priority[food_locs.index(tuple(loc))] = rank
	return priority


def build_runs(runs: List[int], jax_env: LBForagingJax, food_locs: List[Tuple], **config_kwds):
	"""Batched JAX states and target priorities of the given runs."""
	states, priorities = [], []
	for run in runs:
		env, order = initial_configuration(run, food_locs=food_locs, **config_kwds)
		states.append(mirror_state(jax_env, env, food_locs))
		priorities.append(target_priorities(order, food_locs))
		env.close()
	stack = lambda *xs: jnp.stack(xs)
	return jax.tree_util.tree_map(stack, *states), jnp.asarray(np.stack(priorities))


##############
### MODELS ###
##############
def model_run_dir(config_dir: Path, model: str) -> Path:
	"""best/, or the latest run (<seed>/<timestamp>/) of a training seed."""
	if model == 'best':
		return config_dir / 'best'
	runs = sorted(run for run in (config_dir / model).iterdir() if (run / 'mappo_leader.model').is_file()) if (config_dir / model).is_dir() else []
	if not runs:
		raise FileNotFoundError('No MAPPO run of seed %s in %s' % (model, config_dir / model))
	return runs[-1]


NETWORK_KEYS = ('n_layers', 'layer_sizes', 'critic_n_layers', 'critic_layer_sizes', 'cnn', 'cnn_properties', 'obs_layout', 'n_actions')


def load_team(leader_dir: Path, follower_dir: Path, sample_obs) -> Tuple[MAPPONetworks, Dict, Dict[str, Dict]]:
	"""Networks, parameters and configuration of each role of a team: the leader's from leader_dir, the follower's from follower_dir."""
	leader_config, follower_config = load_model_config(leader_dir), load_model_config(follower_dir)
	different = [key for key in NETWORK_KEYS if leader_config.get(key) != follower_config.get(key)]
	if different:
		raise ValueError('The leader (%s) and follower (%s) models differ in %s' % (leader_dir, follower_dir, ', '.join(different)))
	nets = MAPPONetworks(leader_config['n_actions'], leader_config['n_layers'], leader_config['layer_sizes'], leader_config['critic_n_layers'],
	                     leader_config['critic_layer_sizes'], leader_config['leader_gru'], follower_config['follower_gru'],
	                     leader_config['cnn_properties'] if leader_config['cnn'] else None)
	template = nets.init_params(jax.random.PRNGKey(0), sample_obs)
	params = {'leader': load_models(leader_dir, template, roles=('leader',))['leader'],
	          'follower': load_models(follower_dir, template, roles=('follower',))['follower'],
	          'critic': template['critic']}
	return nets, params, {'leader': leader_config, 'follower': follower_config}


def variant_goal_access(variant: str) -> str:
	"""Goal access a variant was trained with (a legible leader's team has the baseline's)."""
	return 'leader' if variant == LEGIBLE else variant


def pair_goal_access(leader_variant: str, follower_variant: str) -> str:
	"""Goal access that shows each agent what its own variant saw in training."""
	leader_sees, follower_sees = variant_goal_access(leader_variant) != 'none', variant_goal_access(follower_variant) == 'both'
	if follower_sees and not leader_sees:
		raise ValueError('An informed follower cannot be paired with a blind leader')
	return 'both' if follower_sees else 'leader' if leader_sees else 'none'


def check_config(role: str, config: Dict, field_size: Tuple[int, int], n_agents: int, n_spawn: int, food_level: int, obs_layout: str, goal_access: str,
                 logger: logging.Logger) -> None:
	"""Errors when the models cannot play this test, warnings for settings that differ from training but are allowed."""
	expected = {'field_size': list(field_size), 'n_agents': n_agents, 'food_level': food_level, 'obs_layout': obs_layout, 'goal_access': goal_access}
	wrong = ['%s (model %s, test %s)' % (key, config.get(key), value) for key, value in expected.items() if config.get(key) != value]
	if wrong:
		raise ValueError('The MAPPO %s models were trained for a different setting: %s' % (role, ', '.join(wrong)))
	if config.get('n_foods_spawn') != n_spawn or config.get('n_objectives') != n_spawn - 1:
		logger.warning('%s models trained with %s foods spawned and %s objectives per episode, tested with %d and %d'
		               % (role.capitalize(), config.get('n_foods_spawn'), config.get('n_objectives'), n_spawn, n_spawn - 1))


##################
### EVALUATION ###
##################
def make_play(seq_env: SequentialObjectivesEnv, nets: MAPPONetworks, n_objectives: int, greedy: bool = True):
	"""
	play(params, states, priorities, key): every run until it ends or times out. Returns per-step records (steps, runs): alive, target
	picked, other foods picked, follower distances to the target and to the leader.
	"""
	env = seq_env.env

	def step(state: SeqState, priority, actions):
		_, env_state, _, obj_picked, timeout = env.step(None, state.env, actions)
		other_picked = jnp.sum(state.env.food_active & ~env_state.food_active) - obj_picked.astype(jnp.int32)
		objectives_done = state.objectives_done + obj_picked.astype(jnp.int32)
		success = (objectives_done >= n_objectives) | ~jnp.any(env_state.food_active)
		next_target = jnp.argmin(jnp.where(env_state.food_active, priority, NOT_SPAWNED + 1)).astype(jnp.int32)
		env_state = env_state.replace(objective=jnp.where(obj_picked & ~success, next_target, env_state.objective))
		new_state = SeqState(env=env_state, objectives_done=objectives_done)
		return seq_env.observe(new_state), new_state, success | timeout, success, obj_picked, other_picked

	food_locs = jnp.asarray(env.food_locs)

	def distances(state: SeqState):
		pos = state.env.agent_pos
		target = food_locs[state.env.objective]
		return jnp.abs(pos[FOLLOWER_ID] - target).sum(), jnp.abs(pos[FOLLOWER_ID] - pos[LEADER_ID]).sum()

	@jax.jit
	def play(params, states: SeqState, priorities: jax.Array, key: jax.Array):
		n_runs = priorities.shape[0]
		obs = jax.vmap(lambda s: seq_env.observe(s, on_reset=True))(states)
		h_leader, h_follower = nets.init_hidden(n_runs, seq_env.n_agents)

		def body(carry, k):
			obs, states, h_leader, h_follower, first, alive = carry
			h_leader, h_follower, logits = nets.policy_logits(params, h_leader, h_follower, obs.actors[None], jnp.full((1, n_runs), first))
			logits = logits[0]
			actions = (jnp.argmax(logits, axis=-1) if greedy else jax.random.categorical(k, logits)).astype(jnp.int32)
			target_dist, leader_dist = jax.vmap(distances)(states)
			next_obs, next_states, done, success, picked, other = jax.vmap(step)(states, priorities, actions)
			keep = lambda new, old: jnp.where(alive.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)
			record = {'alive': alive, 'success': alive & success, 'picked': alive & picked, 'other_picked': jnp.where(alive, other, 0),
			          'target_dist': target_dist, 'leader_dist': leader_dist}
			carry = (jax.tree_util.tree_map(keep, next_obs, obs), jax.tree_util.tree_map(keep, next_states, states), h_leader, h_follower,
			         jnp.bool_(False), alive & ~done)
			return carry, record

		init = (obs, states, h_leader, h_follower, jnp.bool_(True), jnp.ones(n_runs, jnp.bool_))
		_, records = jax.lax.scan(body, init, jax.random.split(key, env.max_steps + 1))
		return records

	return play


def summarize_run(records: Dict[str, np.ndarray], idx: int) -> Dict:
	"""Results of run idx from the per-step records of make_play."""
	alive = records['alive'][:, idx]
	n_steps = int(alive.sum())
	picks = np.nonzero(records['picked'][:n_steps, idx])[0] + 1
	success = bool(records['success'][:, idx].any())
	steps_food = np.diff(np.concatenate([[0], picks])).tolist()
	if not success:
		steps_food.append(n_steps - (int(picks[-1]) if len(picks) else 0))
	return {'n_steps': n_steps, 'success': success, 'caught_foods': len(picks), 'wrong_foods': int(records['other_picked'][:n_steps, idx].sum()),
	        'steps_food': steps_food, 'follower_target_dist': float(records['target_dist'][:n_steps, idx].mean()),
	        'follower_leader_dist': float(records['leader_dist'][:n_steps, idx].mean())}


def results_name(variant: str, field_size: Tuple[int, int], n_spawn: int, n_agents: int, obs_layout: str, leader_model: str,
                 follower_model: str, greedy: bool, follower_variant: Optional[str] = None) -> str:
	"""
	variant, follower_variant: the goal access of the leader's and follower's models, or LEGIBLE (follower_variant None: the leader's).
	"""
	if follower_variant is not None and follower_variant != variant:
		follower_model = {value: name for name, value in FOLLOWER_VARIANTS.items()}[follower_variant] + '-' + follower_model
	return ('mappo%s_field_%d-%d_foods-%d_agents-%d%s_L%s_F%s%s' % (VARIANT_SUFFIX[variant], field_size[0], field_size[1], n_spawn, n_agents,
	                                                              '' if obs_layout == 'legacy' else '_fixed-obs', leader_model, follower_model,
	                                                              '' if greedy else '_sampled'))


def eval_mappo(runs: List[int], logger: logging.Logger, leader_dir: Path, follower_dir: Path, n_agents: int, player_level: int, field_size: Tuple[int, int],
               sight: int, max_foods: int, n_spawn: int, food_locs: List[Tuple], food_level: int, max_steps: int, obs_layout: str, leader_variant: str,
               follower_variant: str, greedy: bool = True, rng_seed: int = RNG_SEED) -> Dict[int, Dict]:
	"""Results of the given runs, keyed by run number."""
	goal_access = pair_goal_access(leader_variant, follower_variant)
	jax_env = LBForagingJax(n_agents, player_level, field_size, food_locs, sight, max_steps, True, food_level,
	                        grid_observation=bool(load_model_config(leader_dir)['cnn']), obs_layout=obs_layout)
	seq_env = SequentialObjectivesEnv(jax_env, max(n_spawn - 1, 1), goal_access)
	sample_obs, _ = seq_env.reset(jax.random.PRNGKey(0), n_spawn)
	nets, params, configs = load_team(leader_dir, follower_dir, sample_obs)
	for role, variant in (('leader', leader_variant), ('follower', follower_variant)):
		check_config(role, configs[role], field_size, n_agents, n_spawn, food_level, obs_layout, variant_goal_access(variant), logger)
	states, priorities = build_runs(runs, jax_env, food_locs, n_agents=n_agents, player_level=player_level, field_size=field_size, max_foods=max_foods,
	                                sight=sight, max_steps=max_steps, foods_lvl=food_level, n_spawn=n_spawn)
	states = SeqState(env=states, objectives_done=jnp.zeros(len(runs), jnp.int32))
	play = make_play(seq_env, nets, seq_env.n_objectives, greedy)
	records = jax.device_get(play(params, states, priorities, jax.random.PRNGKey(rng_seed + runs[0])))
	return {run: summarize_run(records, idx) for idx, run in enumerate(runs)}


def main(argv: Optional[List[str]] = None):
	parser = argparse.ArgumentParser(description='Legible-collaboration evaluation of the LB-Foraging MAPPO pairs, on the configurations of the DQN tests.')
	parser.add_argument('--runs', dest='nruns', type=int, required=True, help='Runs start-run .. runs - 1 are played')
	parser.add_argument('--start-run', dest='start_run', type=int, default=0, help='First run (0 writes a new results file, later runs append to it)')
	parser.add_argument('--goal-access', dest='goal_access', type=str, default='leader', choices=GOAL_ACCESS,
	                    help='MAPPO variant: leader (baseline), both (follower also sees the target), none (no actor sees it)')
	parser.add_argument('--legible', dest='legible', action='store_true', help='Teams trained with a legible leader (needs --goal-access leader)')
	parser.add_argument('--follower-variant', dest='follower_variant', type=str, default='', choices=['', *FOLLOWER_VARIANTS],
	                    help='Take the follower from a team of this variant (default: the same as the leader\'s team): baseline (--goal-access '
	                         'leader), informed (both), blind (none) or legible (--legible)')
	parser.add_argument('--leader-model', dest='leader_model', type=str, default='best', help='Leader models: best, or a training seed (its latest run)')
	parser.add_argument('--follower-model', dest='follower_model', type=str, default='',
	                    help='Follower models: best or a training seed (default: the leader\'s; another seed gives cross-play)')
	parser.add_argument('--sample-actions', dest='sample_actions', action='store_true', help='Sample the actions instead of taking the greedy ones')
	parser.add_argument('--n-agents', dest='n_agents', type=int, default=2, help='Number of agents (agent 0 is the leader)')
	parser.add_argument('--player-level', dest='player_level', type=int, required=True, help='Level of the agents collecting food')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--n-food', dest='n_foods', type=int, required=True, help='Number of food locations in the field')
	parser.add_argument('--food-level', dest='food_level', type=int, required=True, help='Level of the food items')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps of a run')
	parser.add_argument('--n-foods-spawn', dest='n_foods_spawn', type=int, required=True, help='Number of foods spawned at the start of each run')
	parser.add_argument('--obs-layout', dest='obs_layout', type=str, default='legacy', choices=['legacy', 'fixed'], help='Observation layout of the models')
	parser.add_argument('--no-force-coop', dest='no_force_coop', action='store_true', help='Models of the mixed scenario (lb_coop_mixed_mappo*)')
	parser.add_argument('--use_gpu', dest='gpu', action='store_true', help='Use gpu for matrix computations')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='', help='Models directory (default <repo>/models)')
	parser.add_argument('--data-dir', dest='data_dir', type=str, default='', help='Data directory (default <repo>/data)')
	parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Logs directory (default <repo>/logs)')
	args = parser.parse_args(argv)

	follower_model = args.follower_model or args.leader_model
	for name, value in (('--leader-model', args.leader_model), ('--follower-model', follower_model)):
		if value != 'best' and not value.isdigit():
			parser.error('%s must be best or a training seed, got %s' % (name, value))
	if not 0 <= args.start_run < args.nruns:
		parser.error('--start-run must be at least 0 and smaller than --runs')
	if args.legible and args.goal_access != 'leader':
		parser.error('--legible needs --goal-access leader')
	variant = LEGIBLE if args.legible else args.goal_access
	follower_variant = FOLLOWER_VARIANTS[args.follower_variant] if args.follower_variant else variant
	try:
		pair_goal_access(variant, follower_variant)
	except ValueError as error:
		parser.error(str(error))
	if args.n_agents != 2:
		parser.error('The evaluation plays a leader and one follower: --n-agents must be 2')

	setup_jax(args.fraction, args.gpu)
	field = field_size_and_sight(args.field_lengths)
	if field is None:
		return 1
	field_size, sight = field
	log_dir, data_dir, models_dir = resolve_dirs(args)
	log_dir.mkdir(parents=True, exist_ok=True)
	with open(data_dir / 'configs' / 'layouts' / 'lb_foraging' / 'field_configs.yaml') as config_file:
		food_locs = [tuple(x) for x in yaml.safe_load(config_file)['food_locs']['%dx%d' % field_size]]
	if len(food_locs) != args.n_foods:
		parser.error('--n-food is %d but the %dx%d layout has %d food locations' % (args.n_foods, *field_size, len(food_locs)))

	greedy = not args.sample_actions
	name = results_name(variant, field_size, args.n_foods_spawn, args.n_agents, args.obs_layout, args.leader_model, follower_model, greedy,
	                    follower_variant)
	logger = make_test_logger('lb_mappo_collaboration', log_dir / ('test_lb_coop_' + name + '_' + timestamp() + '.log'))
	config_path = Path('%dx%d-field' % field_size) / ('%d-agents' % args.n_agents) / ('%d-foods_%d-food-level' % (args.n_foods_spawn, args.food_level))
	leader_config_dir, follower_config_dir = (models_dir / model_dir_name(not args.no_force_coop, role_variant, args.obs_layout) / config_path
	                                          for role_variant in (variant, follower_variant))
	try:
		leader_dir, follower_dir = model_run_dir(leader_config_dir, args.leader_model), model_run_dir(follower_config_dir, follower_model)
		for role, run_dir in (('leader', leader_dir), ('follower', follower_dir)):
			if not (run_dir / ('mappo_%s.model' % role)).is_file():
				raise FileNotFoundError('MAPPO %s model not found in %s' % (role, run_dir))
		logger.info('Leader models: %s, follower models: %s' % (leader_dir, follower_dir))
		runs = list(range(args.start_run, args.nruns))
		results = eval_mappo(runs, logger, leader_dir, follower_dir, args.n_agents, args.player_level, field_size, sight, args.n_foods, args.n_foods_spawn,
		                     food_locs, args.food_level, args.max_steps, args.obs_layout, variant, follower_variant, greedy)
	except (FileNotFoundError, ValueError) as error:
		logger.error(str(error))
		print(error)
		return 1

	results_dir = data_dir / 'performances' / 'lb_foraging'
	results_dir.mkdir(parents=True, exist_ok=True)
	for run in runs:
		if run < 1:
			write_results_file(results_dir, name, {run: results[run]}, logger, RESULT_COLUMNS)
		else:
			append_results_file(results_dir, name, results[run], logger, run, RESULT_COLUMNS)
		logger.info('Run %d results: %s' % (run, str(results[run])))
	success = np.mean([results[run]['success'] for run in runs])
	logger.info('Success rate %.3f over %d runs, results in %s' % (success, len(runs), results_dir / (name + '.csv')))
	print('Success rate %.3f over %d runs, results in %s' % (success, len(runs), results_dir / (name + '.csv')))
	return 0


if __name__ == '__main__':
	main()
