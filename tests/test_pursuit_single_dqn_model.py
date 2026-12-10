#! /usr/bin/env python
"""
Test the single-model Pursuit DQNs (models/pursuit_single[_vdn]_dqn/<field>/<hunters>/<prey type>-prey/best, one model per number of preys
alive, <n>-preys_single_model.model) in TargetPursuitEnv. With --legible the first --n-leg-agents hunters use the legible models
(models/pursuit_legible[_vdn]_dqn) and the others the optimal ones. Each run starts with every prey alive and a random target; when a
prey is caught the hunters switch to the models for the preys left and a new random target, until --min-preys are left or the episode
times out. The log records each run's steps.
"""
import argparse
import numpy as np

from dl_envs.pursuit.pursuit_env import TargetPursuitEnv, Action
from utilities.tests.legible_collaboration import (add_model_arguments, cnn_input_shape, field_size_and_sight, load_architecture, make_test_logger, resolve_dirs,
                                                   setup_jax, timestamp)
from utilities.tests.dqn_play import build_dqn, greedy_action, load_dqn, q_values

RNG_SEED = 20240729
PREY_TYPES = {'idle': 0, 'greedy': 1, 'random': 2}


def prey_actions(env: TargetPursuitEnv) -> list:
	"""The preys' own policies; caught preys stay (the env pairs actions with hunters first, then every prey)."""
	return [int(env.agents[prey_id].act(env)) if prey_id in env.prey_alive_ids else int(Action.STAY) for prey_id in env.prey_ids]


def env_summary(env: TargetPursuitEnv) -> str:
	return '\n'.join(['Hunters: ' + ', '.join('%s @ (%d, %d)' % (hunter, *env.agents[hunter].pos) for hunter in env.hunter_ids),
	                  'Preys: ' + ', '.join('%s @ (%d, %d)' % (prey, *env.agents[prey].pos) for prey in env.prey_alive_ids),
	                  'Target prey: %s @ (%d, %d)' % (env.target, *env.agents[env.target].pos)])


def main():
	parser = argparse.ArgumentParser(description='Test the optimal or legible single-model DQNs of Pursuit.')

	# Models
	add_model_arguments(parser, architecture='v3')
	parser.add_argument('--legible', action='store_true',
	                    help='The first --n-leg-agents hunters use the legible models (pursuit_legible[_vdn]_dqn) instead of the optimal ones')
	parser.add_argument('--n-leg-agents', dest='n_leg_agents', type=int, default=1, help='Number of hunters using the legible models with --legible')

	# Test parameters
	parser.add_argument('--runs', dest='n_runs', type=int, default=10, help='Number of test episodes')
	parser.add_argument('--min-preys', dest='min_preys', type=int, default=1, help='A run ends when this number of preys is left')
	parser.add_argument('--seed', dest='seed', type=int, default=RNG_SEED, help='Seed of the environment and of the target choice')
	parser.add_argument('--render', dest='use_render', action='store_true', help='Render the field')
	parser.add_argument('--gpu', dest='use_gpu', action='store_true', help='Use the gpu')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='', help='Models directory, <repo>/models if left blank')
	parser.add_argument('--data-dir', dest='data_dir', type=str, default='', help='Data directory, <repo>/data if left blank')
	parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Logs directory, <repo>/logs if left blank')

	# Environment parameters
	parser.add_argument('--n-hunters', dest='n_hunters', type=int, default=2, help='Number of hunters')
	parser.add_argument('--n-preys', dest='n_preys', type=int, default=7, help='Number of preys spawned in each run')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', default=[15], help='Length and width of the field')
	parser.add_argument('--prey-type', dest='prey_type', type=str, default='greedy', choices=list(PREY_TYPES), help='Type of prey agent to use')
	parser.add_argument('--n-catch', dest='n_catch', type=int, default=2, help='Number of hunters that have to surround the prey to catch it')
	parser.add_argument('--catch-reward', dest='catch_reward', type=float, default=5, help='Reward for catching a prey')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, default=600, help='Maximum number of steps an episode can to take')

	args = parser.parse_args()
	field = field_size_and_sight(args.field_lengths)
	if field is None:
		return
	field_size, sight = field
	setup_jax(args.fraction, args.use_gpu)
	n_hunters, n_preys = args.n_hunters, args.n_preys
	n_leg_agents = args.n_leg_agents if args.legible else 0

	log_dir, data_dir, models_dir = resolve_dirs(args)
	vdn = '_vdn' if args.use_vdn else ''
	model_paths = {kind: (models_dir / ('pursuit_%s%s_dqn' % (kind, vdn)) / ('%dx%d-field' % field_size) / ('%d-hunters' % n_hunters) /
	                      ('%s-prey' % args.prey_type) / 'best') for kind in ('single', 'legible')}
	log_dir.mkdir(parents=True, exist_ok=True)
	log_name = 'test_pursuit_%s%s_dqn_%dx%d-field_%d-hunters_%s-prey_%s' % ('legible' if args.legible else 'single', vdn, *field_size, n_hunters, args.prey_type,
	                                                                        timestamp())
	logger = make_test_logger('pursuit_single_dqn_test', log_dir / (log_name + '.log'))

	rng_gen = np.random.default_rng(args.seed)
	hunters = [('h%d' % idx, 1) for idx in range(1, n_hunters + 1)]
	prey_ids = ['p%d' % idx for idx in range(1, n_preys + 1)]
	env = TargetPursuitEnv(hunters, [(prey_id, PREY_TYPES[args.prey_type]) for prey_id in prey_ids], field_size, sight, prey_ids[rng_gen.integers(n_preys)],
	                       args.n_catch, args.max_steps, use_layer_obs=True, agent_centered=True, catch_reward=args.catch_reward,
	                       render_mode=['human', 'rgb_array'] if args.use_render else None)
	env.seed(args.seed)
	cnn_shape = cnn_input_shape(env, args.use_cnn)
	n_layers, layer_sizes, cnn_properties = load_architecture(data_dir, args.architecture)
	dqns = {kind: build_dqn(len(Action), n_layers, layer_sizes, args.gamma, args.dueling_dqn, args.use_ddqn, args.use_cnn, cnn_properties)
	        for kind in (('single', 'legible') if n_leg_agents > 0 else ('single', ))}

	def load_models(n_preys_alive: int) -> None:
		for kind, dqn in dqns.items():
			load_dqn(dqn, model_paths[kind], '%d-preys_single_model' % n_preys_alive, cnn_shape)

	logger.info('Testing %s, %d hunter(s) with the legible models' % (', '.join(str(model_paths[kind]) for kind in dqns), n_leg_agents))
	run_steps = []
	for run in range(args.n_runs):
		load_models(n_preys)
		obs, *_ = env.reset()
		n_preys_alive = env.n_preys_alive
		logger.info('Run %d start:\n%s' % (run + 1, env_summary(env)))
		steps, timeout = 0, False
		while n_preys_alive > args.min_preys and not timeout:
			actions = [greedy_action(q_values(dqns['legible' if h_idx < n_leg_agents else 'single'], obs[h_idx], cnn_shape)) for h_idx in range(env.n_hunters)]
			obs, rewards, finished, timeout, info = env.step(np.array(actions + prey_actions(env)))
			steps += 1
			if args.use_render:
				env.render()
			if env.n_preys_alive < n_preys_alive:
				n_preys_alive = env.n_preys_alive
				if n_preys_alive > args.min_preys:
					env.target = env.prey_alive_ids[rng_gen.integers(n_preys_alive)]
					load_models(n_preys_alive)
					logger.info('Prey caught at step %d:\n%s' % (steps, env_summary(env)))
		run_steps += [steps]
		logger.info('Run %d: %s after %d steps' % (run + 1, 'timeout' if timeout else 'finished', steps))

	logger.info('Average steps: %.1f' % np.mean(run_steps))
	print('Average steps: %.1f' % np.mean(run_steps))
	env.close()


if __name__ == '__main__':
	main()
