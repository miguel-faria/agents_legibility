#! /usr/bin/env python
"""
Play LB-Foraging step by step, each player controlled by a person (keyboard), the optimal or legible model of the objective food
(models/lb_coop_{single,legible}[_vdn]_dqn/.../best/food_<row>x<col>_single_model.model) or random actions. Models act greedily, breaking
ties at random.

Examples:
  a person leading with an optimal teammate:      --agents human optimal --cnn --dueling --ddqn --vdn
  watch two optimal models, showing Q-values:     --agents optimal optimal --show-q --step --cnn --dueling --ddqn --vdn
  legible leader and optimal follower, no render: --agents legible optimal --runs 10 --no-render --cnn --dueling --ddqn --vdn
  the legibility of a person's actions:           --agents human optimal --legibility --cnn --dueling --ddqn --vdn
  the environment alone:                          --agents random random --print-obs --step
"""
import argparse
import numpy as np

from pathlib import Path
from dl_envs.lb_foraging.lb_foraging_coop import FoodCOOPLBForaging
from utilities.tests.legible_collaboration import add_model_arguments, cnn_input_shape, load_architecture, setup_jax, HOME_DIR
from utilities.tests.dqn_play import build_dqn, greedy_action, lb_food_locs, load_dqn, q_values, read_key_action

np.set_printoptions(precision=5, threshold=10000)

ACTION_MAP = {0: 'None', 1: 'Up', 2: 'Down', 3: 'Left', 4: 'Right', 5: 'Load'}
KEY_MAP = {'q': 0, 'w': 1, 's': 2, 'a': 3, 'd': 4, 'e': 5}
CONTROLLERS = ('human', 'optimal', 'legible', 'random')
RNG_SEED = 25456789
TEMPS = [0.1, 0.15, 0.2, 0.25, 0.5, 1.0]


def legibility_report(env: FoodCOOPLBForaging, actions: list, goal_dqns: dict, cnn_shape: tuple, objective: tuple, beta: float) -> str:
	"""
	For each player, how much its action points to each food still on the field: exp(beta * (Q_g(a) - mean_a' Q_g(a')) / temp) under the
	optimal model of food g, normalised over the foods, for each temperature in TEMPS.
	"""
	live_foods = [food.position for food in env.foods if not food.picked]
	foods_obs = [env.make_target_grid_observations(food) for food in live_foods]
	lines = ['Legibility (objective %s, temperatures %s)' % (str(objective), str(TEMPS))]
	for p_idx, action in enumerate(actions):
		scores = np.zeros((len(live_foods), len(TEMPS)))
		for f_idx, food in enumerate(live_foods):
			q_vals = q_values(goal_dqns[food], foods_obs[f_idx][p_idx], cnn_shape)
			scores[f_idx] = np.exp([beta * (q_vals[action] - q_vals.mean()) / temp for temp in TEMPS])
		lines += ['Player %d, action %s:' % (p_idx + 1, ACTION_MAP[action])]
		lines += ['  %s: %s' % (str(food), str(row)) for food, row in zip(live_foods, scores / scores.sum(axis=0))]
	return '\n'.join(lines)


def main():
	parser = argparse.ArgumentParser(description='Play LB-Foraging with people, optimal or legible models and random agents.',
	                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)

	# Players and models
	parser.add_argument('--agents', nargs='+', choices=CONTROLLERS, default=['human', 'optimal'],
	                    help='Controller of each player (the number of players is the number of controllers)')
	add_model_arguments(parser, architecture='v3')
	parser.add_argument('--objective', type=int, nargs=2, default=None, help='Objective food location (row col); the first food location if not given')

	# Interaction
	parser.add_argument('--runs', type=int, default=250, help='Number of episodes')
	parser.add_argument('--seed', type=int, default=RNG_SEED, help='Seed of the environment and of the models\' tie breaking')
	parser.add_argument('--show-q', dest='show_q', action='store_true', help='Print the optimal and legible Q-values of every player at each step')
	parser.add_argument('--legibility', action='store_true', help='Print how much each player\'s action points to each food (needs --cnn)')
	parser.add_argument('--beta', type=float, default=0.9, help='Rationality of the --legibility scores')
	parser.add_argument('--step', action='store_true', help='Wait for Enter after every step (always the case with a person playing)')
	parser.add_argument('--print-obs', dest='print_obs', action='store_true', help='Print the first player\'s first observation')
	parser.add_argument('--no-render', dest='render', action='store_false', help='Do not render the field')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='', help='Models directory, <repo>/models if left blank')
	parser.add_argument('--data-dir', dest='data_dir', type=str, default='', help='Data directory, <repo>/data if left blank')

	# Environment
	parser.add_argument('--field-size', dest='field_size', type=int, default=8, help='Length of the (square) field')
	parser.add_argument('--n-food', dest='n_foods', type=int, default=8, help='Number of food locations in the field')
	parser.add_argument('--n-foods-spawn', dest='n_foods_spawn', type=int, default=2, help='Number of foods spawned in each episode')
	parser.add_argument('--food-level', dest='food_level', type=int, default=2, help='Level of the food items')
	parser.add_argument('--player-level', dest='player_level', type=int, default=1, help='Level of the players')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, default=600, help='Maximum number of steps of an episode')

	args = parser.parse_args()
	if args.legibility and not args.use_cnn:
		parser.error('--legibility uses the per-food grid observations of the optimal models (--cnn)')
	setup_jax('0.5', False)
	controllers = args.agents
	n_players = len(controllers)
	field_size = (args.field_size, args.field_size)
	data_dir = Path(args.data_dir) if args.data_dir else HOME_DIR / 'data'
	models_dir = Path(args.models_dir) if args.models_dir else HOME_DIR / 'models'
	food_locs = lb_food_locs(data_dir, field_size)
	objective = tuple(args.objective) if args.objective is not None else food_locs[0]
	if objective not in food_locs:
		parser.error('Objective %s is not one of the food locations %s' % (str(objective), str(food_locs)))

	env = FoodCOOPLBForaging(n_players, args.player_level, field_size, args.n_foods, args.field_size, args.max_steps, True, args.food_level, args.seed, food_locs,
	                         render_mode=['rgb_array', 'human'], use_encoding=True, agent_center=True, grid_observation=args.use_cnn, use_render=args.render)
	n_actions = env.action_space[0].n
	cnn_shape = cnn_input_shape(env, args.use_cnn)

	# Models: those of the objective food, plus the optimal model of every food for --legibility
	n_layers, layer_sizes, cnn_properties = load_architecture(data_dir, args.architecture)
	vdn = '_vdn' if args.use_vdn else ''
	model_dirs = {kind: (models_dir / ('lb_coop_%s%s_dqn' % (kind, vdn)) / ('%dx%d-field' % field_size) / ('%d-agents' % n_players) /
	                     ('%d-foods_%d-food-level' % (args.n_foods_spawn, args.food_level)) / 'best') for kind in ('single', 'legible')}

	def load(kind: str, food: tuple):
		return load_dqn(build_dqn(n_actions, n_layers, layer_sizes, args.gamma, args.dueling_dqn, args.use_ddqn, args.use_cnn, cnn_properties),
		                model_dirs[kind], 'food_%dx%d_single_model' % food, cnn_shape)

	models = {}
	if 'optimal' in controllers or args.show_q:
		models['optimal'] = load('single', objective)
	if 'legible' in controllers or args.show_q:
		models['legible'] = load('legible', objective)
	goal_dqns = {food: load('single', food) for food in food_locs} if args.legibility else {}
	wait = args.step or 'human' in controllers

	rng_gen = np.random.default_rng(args.seed)
	env.seed(seed=args.seed)
	env.set_objective(objective)
	env.spawn_food(args.n_foods_spawn, args.food_level)
	obs, *_ = env.reset(seed=args.seed)
	print('Players: ' + ', '.join('%d - %s' % (idx + 1, controller) for idx, controller in enumerate(controllers)))
	print('Food objective is (%d, %d)' % objective)
	print('Keys: ' + ', '.join('%s - %s' % (key, ACTION_MAP[action]) for key, action in KEY_MAP.items()))
	if args.print_obs:
		print('First observation of player 1 %s:\n%s' % (str(obs[0].shape), str(obs[0])))
	if args.render:
		env.render()
	finished_runs = timeout_runs = 0

	for run in range(args.runs):
		print('Run: %d' % (run + 1))
		print(env.get_full_env_log())
		steps = 0
		while True:
			actions = []
			for p_idx, controller in enumerate(controllers):
				if controller == 'human':
					actions.append(read_key_action('Action for player %d:\t' % (p_idx + 1), KEY_MAP))
				elif controller == 'random':
					actions.append(int(rng_gen.integers(n_actions)))
				else:
					actions.append(greedy_action(q_values(models[controller], obs[p_idx], cnn_shape), rng_gen))
				if args.show_q:
					print('Player %d Q-values: optimal %s, legible %s' % (p_idx + 1, q_values(models['optimal'], obs[p_idx], cnn_shape),
					                                                      q_values(models['legible'], obs[p_idx], cnn_shape)))

			print('Actions: ' + ' & '.join(ACTION_MAP[action] for action in actions))
			if args.legibility:
				print(legibility_report(env, actions, goal_dqns, cnn_shape, objective, args.beta))
			obs, rewards, finished, timeout, info = env.step(actions)
			finished = bool(np.all(finished))
			steps += 1
			print(env.get_env_log())
			print('Rewards: ' + str(rewards))
			if args.render:
				env.render()
			if finished or timeout:
				print('Result: %s after %d steps' % ('Finished!!' if finished else 'Timeout!!', steps))
				finished_runs += int(finished)
				timeout_runs += int(not finished)
				env.food_spawn_pos = None
				obs, *_ = env.reset()
				break
			if wait and 'human' not in controllers:
				input('Press Enter for the next step')

	print('Finished %d out of %d runs.\tTimeout %d out of %d runs.' % (finished_runs, args.runs, timeout_runs, args.runs))


if __name__ == '__main__':
	main()
