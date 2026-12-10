#! /usr/bin/env python
"""
Test the multi-agent Pursuit models of train_pursuit_dqn.py (one DQN per hunter, models/pursuit_dqn/<field>/<hunters>/<prey type>-prey/<dir>,
files <n catch>-catch_<hunter id>.model) in the environment they were trained in. Each run is a greedy episode; the log records the steps
and, with --history, the observations and actions of every run.
"""
import argparse
import numpy as np

from dl_envs.pursuit.pursuit_env import PursuitEnv, Action
from utilities.tests.legible_collaboration import field_size_and_sight, make_test_logger, resolve_dirs, setup_jax, timestamp
from utilities.tests.dqn_play import build_dqn, greedy_action, history_entry, load_dqn, q_values

RNG_SEED = 12072023
PREY_TYPES = {'idle': 0, 'greedy': 1, 'random': 2}


def prey_actions(env: PursuitEnv) -> list:
	"""The preys' own policies; caught preys stay (the env pairs actions with hunters first, then every prey)."""
	return [int(env.agents[prey_id].act(env)) if env.agents[prey_id].alive else int(Action.STAY) for prey_id in env.prey_ids]


def main():
	parser = argparse.ArgumentParser(description='Test the multi-agent (one DQN per hunter) models of Pursuit trained by train_pursuit_dqn.py.')

	# Models
	parser.add_argument('--nlayers', dest='n_layers', type=int, required=True, help='Number of layers for the neural net in the DQN')
	parser.add_argument('--layer-sizes', dest='layer_sizes', type=int, required=True, nargs='+', help='Size of each layer of the DQN\'s neural net')
	parser.add_argument('--gamma', dest='gamma', type=float, default=0.99, help='Discount factor for agent\'s future rewards')
	parser.add_argument('--ddqn', dest='use_ddqn', action='store_true', help='Flag that signals the use of a Double DQN')
	parser.add_argument('--dueling', dest='dueling_dqn', action='store_true', help='Flag that signals the use of a Dueling DQN architecture')
	parser.add_argument('--model-dir', dest='model_dir', type=str, default='best',
	                    help='Directory of the models inside <models-dir>/pursuit_dqn/<field>/<hunters>/<prey type>-prey (a training timestamp, or best)')

	# Test parameters
	parser.add_argument('--runs', dest='n_runs', type=int, default=1, help='Number of test episodes')
	parser.add_argument('--history', action='store_true', help='Log the observations and actions of every run')
	parser.add_argument('--render', dest='use_render', action='store_true', help='Render the field')
	parser.add_argument('--gpu', dest='use_gpu', action='store_true', help='Use the gpu')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='', help='Models directory, <repo>/models if left blank')
	parser.add_argument('--data-dir', dest='data_dir', type=str, default='', help='Data directory, <repo>/data if left blank')
	parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Logs directory, <repo>/logs if left blank')

	# Environment parameters (as given to train_pursuit_dqn.py)
	parser.add_argument('--hunters', dest='hunters', type=str, nargs='+', required=True, help='IDs of hunters in the environment')
	parser.add_argument('--preys', dest='preys', type=str, nargs='+', required=True, help='IDs of preys in the environment')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--prey-type', dest='prey_type', type=str, required=True, choices=list(PREY_TYPES), help='Type of prey agent to use')
	parser.add_argument('--n-catch', dest='n_catch', type=int, required=True, help='Number of hunters that have to surround the prey to catch it')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps an episode can to take')

	args = parser.parse_args()
	field = field_size_and_sight(args.field_lengths)
	if field is None:
		return
	field_size, sight = field
	setup_jax(args.fraction, args.use_gpu)
	hunters, n_hunters = args.hunters, len(args.hunters)

	log_dir, data_dir, models_dir = resolve_dirs(args)
	model_path = models_dir / 'pursuit_dqn' / ('%dx%d-field' % field_size) / ('%d-hunters' % n_hunters) / ('%s-prey' % args.prey_type) / args.model_dir
	log_dir.mkdir(parents=True, exist_ok=True)
	log_name = 'test_pursuit_dqn_%dx%d-field_%d-hunters_%d-catch_%s_%s' % (*field_size, n_hunters, args.n_catch, args.model_dir, timestamp())
	logger = make_test_logger('pursuit_dqn_test', log_dir / (log_name + '.log'))

	env = PursuitEnv([(hunter, 0) for hunter in hunters], [(prey, PREY_TYPES[args.prey_type]) for prey in args.preys], field_size, sight, args.n_catch,
	                 args.max_steps, rng_seed=RNG_SEED, render_mode=['human', 'rgb_array'] if args.use_render else None)
	env.seed(RNG_SEED)
	hunter_dqns = [load_dqn(build_dqn(len(Action), args.n_layers, args.layer_sizes, args.gamma, args.dueling_dqn, args.use_ddqn, False), model_path,
	                        '%d-catch_%s' % (args.n_catch, hunter), (0,)) for hunter in hunters]
	logger.info('Testing models in %s' % model_path)

	run_steps = []
	for run in range(args.n_runs):
		obs, *_ = env.reset()
		logger.info('Run %d start:\n%s' % (run + 1, env.get_env_log()))
		history = []
		finished = timeout = False
		while not (finished or timeout):
			hunter_actions = [greedy_action(q_values(hunter_dqns[h_idx], obs[h_idx], (0,))) for h_idx in range(n_hunters)]
			next_obs, rewards, finished, timeout, info = env.step(np.array(hunter_actions + prey_actions(env)))
			history += [history_entry(obs, hunter_actions)]
			obs = next_obs
			if args.use_render:
				env.render()
		run_steps += [len(history)]
		logger.info('Run %d: %s after %d steps' % (run + 1, 'finished' if finished else 'timeout', len(history)))
		if args.history:
			logger.info('Run %d history:\n%s' % (run + 1, '\n'.join(' | '.join(entry) for entry in history)))

	logger.info('Average steps: %.1f' % np.mean(run_steps))
	print('Average steps: %.1f' % np.mean(run_steps))
	env.close()


if __name__ == '__main__':
	main()
