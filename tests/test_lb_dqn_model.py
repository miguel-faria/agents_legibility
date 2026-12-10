#! /usr/bin/env python
"""
Test the multi-agent DQN models of LB-Foraging, one per objective food location: one DQN per agent (train_lb_dqn.py, models/lb_coop_dqn,
files food_<row>x<col>_<agent id>.model) or, with --centralized, one DQN over the joint action (train_lb_centralized_madqn.py,
models/lb_coop_central_dqn, files food_<row>x<col>_ctce.model). Each model plays --runs greedy episodes; the log records the steps and,
with --history, the observations and actions of every run.
"""
import argparse
import numpy as np

from itertools import product
from dl_envs.lb_foraging.lb_foraging_coop import FoodCOOPLBForaging
from utilities.tests.legible_collaboration import cnn_input_shape, field_size_and_sight, load_architecture, make_test_logger, resolve_dirs, setup_jax, timestamp
from utilities.tests.dqn_play import build_dqn, greedy_action, history_entry, lb_food_locs, load_dqn, q_values

RNG_SEED = 4072023


def main():
	parser = argparse.ArgumentParser(description='Test the multi-agent (one DQN per agent) or centralized DQN models of LB-Foraging.')

	# Models
	parser.add_argument('--centralized', action='store_true',
	                    help='Test the centralized models of train_lb_centralized_madqn.py instead of the per-agent models of train_lb_dqn.py')
	parser.add_argument('--nagents', dest='n_agents', type=int, required=True, help='Number of agents in the environment')
	parser.add_argument('--agent-ids', dest='agent_ids', type=str, nargs='+', default=None,
	                    help='IDs of the agents given to train_lb_dqn.py (required without --centralized)')
	parser.add_argument('--nlayers', dest='n_layers', type=int, required=True, help='Number of layers for the neural net in the DQN')
	parser.add_argument('--layer-sizes', dest='layer_sizes', type=int, required=True, nargs='+', help='Size of each layer of the DQN\'s neural net')
	parser.add_argument('--gamma', dest='gamma', type=float, default=0.99, help='Discount factor for agent\'s future rewards')
	parser.add_argument('--ddqn', dest='use_ddqn', action='store_true', help='Flag that signals the use of a Double DQN')
	parser.add_argument('--dueling', dest='dueling_dqn', action='store_true', help='Flag that signals the use of a Dueling DQN architecture')
	parser.add_argument('--cnn', dest='use_cnn', action='store_true', help='Grid observations, as train_lb_centralized_madqn.py --cnn (--centralized only)')
	parser.add_argument('--architecture', dest='architecture', type=str, default='v1',
	                    help='Architecture in the architectures yaml giving the convolutional layers of the centralized models (v1: one 128-filter 3x3 layer)')
	parser.add_argument('--model-dir', dest='model_dir', type=str, default='best',
	                    help='Directory of the models inside <models-dir>/<scenario>/<field>/<agents>/<foods> (a training timestamp, or best)')

	# Test parameters
	parser.add_argument('--runs', dest='n_runs', type=int, default=1, help='Number of test episodes for each objective food location')
	parser.add_argument('--history', action='store_true', help='Log the observations and actions of every run')
	parser.add_argument('--gpu', dest='use_gpu', action='store_true', help='Use the gpu')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='', help='Models directory, <repo>/models if left blank')
	parser.add_argument('--data-dir', dest='data_dir', type=str, default='', help='Data directory, <repo>/data if left blank')
	parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Logs directory, <repo>/logs if left blank')

	# Environment parameters
	parser.add_argument('--player-level', dest='player_level', type=int, required=True, help='Level of the agents collecting food')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--n-food', dest='n_foods', type=int, required=True, help='Number of food items in the field')
	parser.add_argument('--food-level', dest='food_level', type=int, required=True, help='Level of the food items')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps an episode can to take')
	parser.add_argument('--n-foods-spawn', dest='n_foods_spawn', type=int, required=True, help='Number of foods spawned in each episode')
	parser.add_argument('--render', dest='use_render', action='store_true', help='Render the field')

	args = parser.parse_args()
	if not args.centralized and (args.agent_ids is None or len(args.agent_ids) != args.n_agents):
		parser.error('--agent-ids needs one ID per agent without --centralized')
	if args.use_cnn and not args.centralized:
		parser.error('--cnn is only for --centralized models (train_lb_dqn.py trains on vector observations)')
	field = field_size_and_sight(args.field_lengths)
	if field is None:
		return
	field_size, sight = field
	setup_jax(args.fraction, args.use_gpu)
	n_agents, food_level, n_foods_spawn = args.n_agents, args.food_level, args.n_foods_spawn

	log_dir, data_dir, models_dir = resolve_dirs(args)
	scenario = 'lb_coop_central_dqn' if args.centralized else 'lb_coop_dqn'
	model_path = (models_dir / scenario / ('%dx%d-field' % field_size) / ('%d-agents' % n_agents) / ('%d-foods_%d-food-level' % (n_foods_spawn, food_level)) /
	              args.model_dir)
	log_dir.mkdir(parents=True, exist_ok=True)
	log_name = ('test_%s_%dx%d-field_%d-agents_%d-foods_%d-food-level_%s_%s' % ('lb_centralized_madqn' if args.centralized else 'lb_dqn', *field_size, n_agents,
	                                                                           n_foods_spawn, food_level, args.model_dir, timestamp()))
	logger = make_test_logger(scenario + '_test', log_dir / (log_name + '.log'))
	food_locs = lb_food_locs(data_dir, field_size)

	# Both trainers use encoded observations; the centralized one also agent-centred ones, grid observations with --cnn
	env_kwargs = dict(agent_center=True, grid_observation=args.use_cnn) if args.centralized else {}
	env = FoodCOOPLBForaging(n_agents, args.player_level, field_size, args.n_foods, sight, args.max_steps, True, food_level, RNG_SEED, food_locs,
	                         use_encoding=True, use_render=args.use_render, **env_kwargs)
	n_actions = env.action_space[0].n
	cnn_properties = load_architecture(data_dir, args.architecture)[2] if args.centralized else None
	cnn_shape = cnn_input_shape(env, args.use_cnn)
	joint_actions = list(product(range(n_actions), repeat=n_agents))				# train_lb_centralized_madqn.convert_joint_act's order
	logger.info('Testing %s models in %s' % ('centralized' if args.centralized else 'per-agent', model_path))

	steps_per_loc = {}
	for loc in food_locs:
		env.seed(RNG_SEED)
		env.set_objective(loc)
		env.food_spawn_pos = None
		env.spawn_food(n_foods_spawn, food_level)
		obs, *_ = env.reset()
		model_name = 'food_%dx%d' % (loc[0], loc[1])
		if args.centralized:
			madqn = load_dqn(build_dqn(n_actions ** n_agents, args.n_layers, args.layer_sizes, args.gamma, args.dueling_dqn, args.use_ddqn, args.use_cnn,
			                           cnn_properties, ma_obs=True, n_obs=n_agents), model_path, model_name + '_ctce', (1, *obs.shape))
		else:
			agent_dqns = [load_dqn(build_dqn(n_actions, args.n_layers, args.layer_sizes, args.gamma, args.dueling_dqn, args.use_ddqn, False), model_path,
			                       model_name + '_' + agent_id, (0,)) for agent_id in args.agent_ids]
		logger.info('Testing objective food (%d, %d)' % loc)

		steps_per_loc[loc] = []
		for run in range(args.n_runs):
			if run > 0:
				env.food_spawn_pos = None
				env.spawn_food(n_foods_spawn, food_level)
				obs, *_ = env.reset()
			logger.info('Run %d start:\n%s' % (run + 1, env.get_full_env_log()))
			history = []
			finished = timeout = False
			while not (finished or timeout):
				if args.centralized:
					actions = joint_actions[greedy_action(np.asarray(madqn.q_network.apply(madqn.online_state.params, obs.reshape((1, *obs.shape)))[0]))]
				else:
					actions = [greedy_action(q_values(agent_dqns[a_idx], obs[a_idx], cnn_shape)) for a_idx in range(n_agents)]
				next_obs, rewards, finished, timeout, info = env.step(list(actions))
				finished = bool(np.all(finished))
				history += [history_entry(obs, actions)]
				obs = next_obs
				if args.use_render:
					env.render()
			steps_per_loc[loc] += [len(history)]
			logger.info('Run %d: %s after %d steps' % (run + 1, 'finished' if finished else 'timeout', len(history)))
			if args.history:
				logger.info('Run %d history:\n%s' % (run + 1, '\n'.join(' | '.join(entry) for entry in history)))

	summary = ', '.join('(%d, %d): %.1f' % (*loc, np.mean(steps)) for loc, steps in steps_per_loc.items())
	logger.info('Average steps per objective food: ' + summary)
	print('Average steps per objective food: ' + summary)
	env.close()


if __name__ == '__main__':
	main()
