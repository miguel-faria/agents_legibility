#! /usr/bin/env python
"""
Play TargetPursuitEnv step by step: each hunter is controlled by a person (keyboard) or acts at random, and the preys follow their own
policy (--prey-type), act at random or are also controlled from the keyboard. When an episode ends, a new random target is drawn.

Examples:
  two people hunting random preys:            --hunters human human
  watch random hunters, with the field state: --hunters random random --debug --step
  greedy preys following their policy:        --hunters human random --prey-type greedy --prey-control policy
"""
import argparse
import numpy as np

from dl_envs.pursuit.pursuit_env import TargetPursuitEnv, Action
from utilities.tests.dqn_play import read_key_action

KEY_MAP = {'w': int(Action.UP), 's': int(Action.DOWN), 'a': int(Action.LEFT), 'd': int(Action.RIGHT), 'q': int(Action.STAY)}
PREY_TYPES = {'idle': 0, 'greedy': 1, 'random': 2}
RNG_SEED = 12072023


def main():
	parser = argparse.ArgumentParser(description='Play the target pursuit environment with people and random agents.',
	                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
	parser.add_argument('--hunters', nargs='+', choices=['human', 'random'], default=['human', 'human'],
	                    help='Controller of each hunter (the number of hunters is the number of controllers)')
	parser.add_argument('--n-preys', dest='n_preys', type=int, default=4, help='Number of preys')
	parser.add_argument('--prey-type', dest='prey_type', choices=list(PREY_TYPES), default='random', help='Prey policy (with --prey-control policy)')
	parser.add_argument('--prey-control', dest='prey_control', choices=['policy', 'random', 'human'], default='random',
	                    help='Preys act with their own policy, at random or from the keyboard')
	parser.add_argument('--field-size', dest='field_size', type=int, default=10, help='Length of the (square) field, also the hunters\' sight')
	parser.add_argument('--n-catch', dest='n_catch', type=int, default=None, help='Hunters needed to catch a prey (default: all of them)')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, default=50, help='Maximum number of steps of an episode')
	parser.add_argument('--runs', type=int, default=2, help='Number of episodes')
	parser.add_argument('--seed', type=int, default=RNG_SEED, help='Seed of the environment and of the random actions')
	parser.add_argument('--debug', action='store_true', help='Print the field, positions, target, rewards and observations after each step')
	parser.add_argument('--step', action='store_true', help='Wait for Enter after every step (always the case with a person playing)')
	parser.add_argument('--no-render', dest='render', action='store_false', help='Do not render the field')
	args = parser.parse_args()

	field_size = (args.field_size, args.field_size)
	hunter_ids = ['h%d' % idx for idx in range(1, len(args.hunters) + 1)]
	prey_ids = ['p%d' % idx for idx in range(1, args.n_preys + 1)]
	n_catch = args.n_catch if args.n_catch is not None else len(hunter_ids)
	env = TargetPursuitEnv([(hunter_id, 1) for hunter_id in hunter_ids], [(prey_id, PREY_TYPES[args.prey_type]) for prey_id in prey_ids], field_size,
	                       args.field_size, prey_ids[0], n_catch, args.max_steps, use_layer_obs=True, agent_centered=True,
	                       render_mode=['human', 'rgb_array'] if args.render else None)
	env.seed(args.seed)
	rng_gen = np.random.default_rng(args.seed)
	obs, *_ = env.reset()
	wait = args.step or 'human' in args.hunters or args.prey_control == 'human'
	print('Keys: ' + ', '.join('%s - %s' % (key, Action(action).name) for key, action in KEY_MAP.items()))
	if args.render:
		env.render()

	for run in range(args.runs):
		print('Run %d, target prey %s' % (run + 1, env.target))
		steps, finished, timeout = 0, False, False
		while not (finished or timeout):
			actions = []
			for hunter_id, controller in zip(hunter_ids, args.hunters):
				if controller == 'human':
					actions.append(read_key_action('Action for hunter %s:\t' % hunter_id, KEY_MAP))
				else:
					actions.append(int(rng_gen.integers(len(Action))))
			for prey_id in prey_ids:
				if prey_id not in env.prey_alive_ids:
					actions.append(int(Action.STAY))
				elif args.prey_control == 'human':
					actions.append(read_key_action('Action for prey %s:\t' % prey_id, KEY_MAP))
				elif args.prey_control == 'random':
					actions.append(int(rng_gen.integers(len(Action))))
				else:
					actions.append(int(env.agents[prey_id].act(env)))

			print('Step %d actions: %s' % (steps + 1, ' '.join(Action(action).name for action in actions)))
			obs, rewards, finished, timeout, info = env.step(np.array(actions))
			steps += 1
			if args.debug:
				print(env.field)
				print('Hunters: ' + ', '.join('%s @ (%d, %d)' % (hunter, *env.agents[hunter].pos) for hunter in env.hunter_ids))
				print('Preys alive: ' + ', '.join('%s @ (%d, %d)' % (prey, *env.agents[prey].pos) for prey in env.prey_alive_ids))
				print('Target prey: %s, rewards: %s, finished: %s, timeout: %s' % (env.target, str(rewards), finished, timeout))
				print('Observation shape: %s' % str(obs[0].shape))
			if args.render:
				env.render()
			if wait and 'human' not in args.hunters and args.prey_control != 'human' and not (finished or timeout):
				input('Press Enter for the next step')

		print('Run %d %s after %d steps\n' % (run + 1, 'finished' if finished else 'timed out', steps))
		env.target = str(rng_gen.choice(prey_ids))
		obs, *_ = env.reset()
		if args.render:
			env.render()


if __name__ == '__main__':
	main()
