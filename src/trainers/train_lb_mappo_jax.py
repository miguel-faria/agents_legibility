#! /usr/bin/env python
"""
End-to-end MAPPO baseline for cooperative LB-Foraging, trained on the pure-JAX environment (dl_envs.lb_foraging_jax).

A goal-conditioned leader and a goal-free recurrent follower are trained together with a centralised, goal-aware critic on the shared
task reward only (no legibility reward, no hand-coded goal inference). Episodes have consecutive targets, as the legible-collaboration
evaluation, until --objectives targets are picked (default: foods spawned - 1, the number the evaluation plays). See
lb_jax_mappo_common.py for the observations, the episode rules and the algorithm. --goal-access selects the variant: leader (the
baseline), both (the follower also sees the target: MAPPO's full-information ceiling), none (no actor sees it: lower bound).

--legible trains a legible leader instead: its reward is the probability of the true target given its action, computed from a frozen
reference leader (LegibilityReward in lb_jax_mappo_common.py; --reward, --beta, --legibility-temp), with its own critic. The follower is
trained along with it on the task reward, without seeing the target. The reference is the best leader already trained for the same
configuration by this trainer, of the --reference variant: both (default; the leader of a team that all sees the target, which has no
reason to signal) or leader (the baseline's). As the DQN legible trainers, it stops if that model is missing, and uses the task reward
when a single food is spawned (there is nothing to tell apart).

Training runs --total-steps environment steps (rounded up to whole updates of --n-envs x --rollout-steps steps), --updates-per-chunk
updates per jitted call, logging between chunks. Each seed's models are then tested on N_TESTS episodes (greedy actions unless
--test-sample) and kept as the best models when they beat the recorded success rate.

Models: models/lb_coop[_mixed]_mappo[_informed|_blind|_legible]_jax[_fixed-obs]/<rows>x<cols>-field/<n>-agents/<n>-foods_<lvl>-food-level/
	<seed>/<timestamp>/ and best/, files mappo_{leader,follower,critic}.model (and mappo_leader_critic.model with --legible),
	mappo_config.yaml and mappo.checkpoint.
Performances: data/performances/lb_foraging/train_performances_mappo[_informed|_blind|_legible]_<n>a[_mixed][_fixed-obs]_jax.yaml,
	field -> <n>-food -> best test success rate.
"""

import argparse
import gc
import math
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp
import wandb

from dl_utilities.performance_records import read_performance, update_performance
from trainers.lb_jax_common import (check_positive, parse_field, load_food_locs, load_architecture, setup_logging, obs_storage_dtype, make_envs,
                                    configure_jax)
from trainers.lb_jax_mappo_common import (GOAL_ACCESS, LEGIBLE_REWARDS, MODEL_NAME, SequentialObjectivesEnv, MAPPONetworks, MAPPOConfig, LegibilityReward,
                                          make_optimizer, make_update, make_train_chunk, init_runner, make_evaluate, save_models, load_models,
                                          load_model_config, save_checkpoint, load_checkpoint, summarize_tests)
from pathlib import Path
from datetime import datetime


RNG_SEED = 13042023
TEST_RNG_SEED = 4072023
N_TESTS = 100
MIN_TRAIN_PERFORMANCE = 0.9
LEGIBLE = 'legible'
VARIANT_SUFFIX = {'leader': '', 'both': '_informed', 'none': '_blind', LEGIBLE: '_legible'}		# goal access, or LEGIBLE
REFERENCES = ('both', 'leader')


def args_parser(argv=None):
	parser = argparse.ArgumentParser(description='Train the end-to-end MAPPO baseline (goal-aware leader, goal-free recurrent follower) for LB Foraging '
	                                             'with a vectorised pure-JAX training loop')

	# MAPPO params
	parser.add_argument('--nagents', dest='n_agents', type=int, required=True, help='Number of agents in the environment (agent 0 is the leader)')
	parser.add_argument('--architecture', dest='architecture', type=str, required=True, help='Actor architecture from q_network_architectures.yaml')
	parser.add_argument('--critic-architecture', dest='critic_architecture', type=str, default='', help='Critic architecture (default: --architecture)')
	parser.add_argument('--goal-access', dest='goal_access', type=str, default='leader', choices=GOAL_ACCESS,
						help='Actors that see the target: leader (baseline), both (full-information ceiling), none (lower bound)')
	parser.add_argument('--gru-size', dest='gru_size', type=int, default=128, help='Hidden size of the recurrent actors')
	parser.add_argument('--leader-gru', dest='leader_gru', action='store_true', help='Make the leader recurrent too (feed-forward by default)')
	parser.add_argument('--no-follower-gru', dest='no_follower_gru', action='store_true', help='Make the follower feed-forward (recurrent by default)')
	parser.add_argument('--cnn', dest='use_cnn', action='store_true', help='Grid observations and convolutional torsos')
	parser.add_argument('--gamma', dest='gamma', type=float, default=0.99, help='Discount factor')
	parser.add_argument('--gae-lambda', dest='gae_lambda', type=float, default=0.95, help='GAE lambda')
	parser.add_argument('--alpha', dest='learn_rate', type=float, default=5e-4, help='Adam learning rate')
	parser.add_argument('--anneal-lr', dest='anneal_lr', action='store_true', help='Decay the learning rate linearly to 0 over training')
	parser.add_argument('--clip-eps', dest='clip_eps', type=float, default=0.2, help='PPO clipping range')
	parser.add_argument('--vf-coef', dest='vf_coef', type=float, default=0.5, help='Value loss coefficient')
	parser.add_argument('--ent-coef', dest='ent_coef', type=float, default=0.01, help='Entropy bonus coefficient at the start of training')
	parser.add_argument('--ent-coef-final', dest='ent_coef_final', type=float, default=0.0, help='Entropy coefficient at the end (linear annealing)')
	parser.add_argument('--max-grad-norm', dest='max_grad_norm', type=float, default=0.5, help='Global gradient norm clipping')
	parser.add_argument('--epochs', dest='epochs', type=int, default=5, help='PPO epochs per update')
	parser.add_argument('--minibatches', dest='minibatches', type=int, default=2, help='Minibatches per epoch (each with n-envs / minibatches whole sequences)')
	parser.add_argument('--no-value-norm', dest='no_value_norm', action='store_true', help='Do not normalise the critic targets')
	parser.add_argument('--gpu', dest='use_gpu', action='store_true', help='Flag that signals the use of gpu for the training')
	parser.add_argument('--tensorboard', dest='use_tensorboard', action='store_true', help='Flag the signals the use of the wandb performance tracker')

	# Legible leader params
	parser.add_argument('--legible', dest='legible', action='store_true', help='Train the leader on the legibility reward (needs --goal-access leader)')
	parser.add_argument('--reward', dest='legible_reward', type=str, default='simple', choices=LEGIBLE_REWARDS,
						help='Legible reward: simple (p), reward (p * task reward) or info (p + task reward), p = P(target | leader\'s action)')
	parser.add_argument('--beta', dest='beta', type=float, default=1.0, help='Weight of the reference leader\'s log-probabilities in the legibility softmax')
	parser.add_argument('--legibility-temp', dest='temp', type=float, default=1.0, help='Temperature of the legibility softmax')
	parser.add_argument('--reference', dest='reference', type=str, default='both', choices=REFERENCES,
						help='Variant whose best leader gives the probabilities: both (follower sees the target too) or leader (the baseline)')

	# Train parameters
	parser.add_argument('--total-steps', dest='total_steps', type=int, required=True, help='Environment steps of training (rounded up to whole updates)')
	parser.add_argument('--n-envs', dest='n_envs', type=int, default=64, help='Number of environments stepped in parallel with vmap')
	parser.add_argument('--rollout-steps', dest='rollout_steps', type=int, default=128, help='Steps per environment in each rollout (BPTT length)')
	parser.add_argument('--updates-per-chunk', dest='updates_per_chunk', type=int, default=10, help='Updates run in each jitted call (logging between calls)')
	parser.add_argument('--objectives', dest='n_objectives', type=int, default=0,
						help='Targets to pick in an episode (default: foods spawned - 1, at least 1, as the legible-collaboration evaluation)')
	parser.add_argument('--test-sample', dest='test_sample', action='store_true', help='Sample the test actions instead of taking the greedy ones')
	parser.add_argument('--eval-every', dest='eval_every', type=int, default=0, help='Also test the models every this many chunks (0: only at the end)')
	parser.add_argument('--train-performance', dest='min_train_performance', type=float, default=MIN_TRAIN_PERFORMANCE, help='Minimum performance threshold to skip model train')
	parser.add_argument('--restart', dest='restart_train', action='store_true', help='Continue from a mappo.checkpoint (see --restart-info)')
	parser.add_argument('--restart-info', dest='restart_info', type=str, nargs='+', required=False, default=None,
						help='<checkpoint_dir>: directory with mappo.checkpoint, relative to the configuration\'s model directory or absolute')
	parser.add_argument('--debug', dest='debug', action='store_true', help='Log the state of the first environment after each chunk')
	parser.add_argument('--fraction', dest='fraction', type=str, default='0.5', help='Fraction of JAX memory pre-compilation')
	parser.add_argument('--train-tags', dest='tags', type=str, nargs='+', required=False, default=None, help='Tags for grouping in weights and biases')
	parser.add_argument('--models-dir', dest='models_dir', type=str, default='', help='Directory to store trained models, if left blank stored in default location')
	parser.add_argument('--data-dir', dest='data_dir', type=str, default='',
						help='Directory to retrieve data regarding configs and model performances, if left blank using default location')
	parser.add_argument('--logs-dir', dest='logs_dir', type=str, default='', help='Directory to store logs, if left blank stored in default location')
	parser.add_argument('--tracker-dir', dest='tracker_dir', type=str, default='', help='Path to the directory to store the tracker data')
	parser.add_argument('--seeds', dest='seeds', nargs='+', type=int, required=False, default=None, help='List of seeds to run the training with.')
	parser.add_argument('--obs-layout', dest='obs_layout', type=str, default='legacy', choices=['legacy', 'fixed'],
						help='legacy: observations identical to FoodCOOPLBForaging; fixed: corrected encoding, models and performances stored with a '
						     '"_fixed-obs" suffix')

	# Environment parameters
	parser.add_argument('--player-level', dest='player_level', type=int, required=True, help='Level of the agents collecting food')
	parser.add_argument('--field-size', dest='field_lengths', type=int, nargs='+', required=True, help='Length and width of the field')
	parser.add_argument('--n-food', dest='n_foods', type=int, required=True, help='Number of food items in the field')
	parser.add_argument('--food-level', dest='food_level', type=int, required=True, help='Level of the food items')
	parser.add_argument('--steps-episode', dest='max_steps', type=int, required=True, help='Maximum number of steps an episode can take')
	parser.add_argument('--n-foods-spawn', dest='n_foods_spawn', type=int, required=True, help='Number of foods spawned in each episode')
	parser.add_argument('--no-force-coop', dest='no_force_coop', action='store_true', help='Flag denoting that the agents do not need to pick all items in full cooperation')

	return parser.parse_args(argv)


def model_dir_name(force_coop: bool, goal_access: str, obs_layout: str) -> str:
	"""goal_access: one of GOAL_ACCESS, or LEGIBLE for the teams with a legible leader."""
	return 'lb_coop%s_mappo%s_jax%s' % ('' if force_coop else '_mixed', VARIANT_SUFFIX[goal_access], '' if obs_layout == 'legacy' else '_fixed-obs')


def perf_file_name(n_agents: int, force_coop: bool, goal_access: str, obs_layout: str) -> str:
	return 'train_performances_mappo%s_%da%s%s_jax.yaml' % (VARIANT_SUFFIX[goal_access], n_agents, '' if force_coop else '_mixed',
	                                                        '' if obs_layout == 'legacy' else '_fixed-obs')


def load_reference(reference_dir: Path, expected: dict, sample_obs):
	"""
	Feed-forward actor and parameters of the leader saved in reference_dir. Raises FileNotFoundError if it is missing and ValueError if
	it was trained for another setting (expected: configuration key -> value).
	"""
	if not (reference_dir / (MODEL_NAME + '_leader.model')).is_file():
		raise FileNotFoundError('Reference leader not found in %s: train it first' % reference_dir)
	config = load_model_config(reference_dir)
	wrong = ['%s (reference %s, training %s)' % (key, config.get(key), value) for key, value in expected.items() if config.get(key) != value]
	if wrong:
		raise ValueError('The reference leader in %s was trained for another setting: %s' % (reference_dir, ', '.join(wrong)))
	nets = MAPPONetworks(config['n_actions'], config['n_layers'], config['layer_sizes'], config['critic_n_layers'], config['critic_layer_sizes'],
	                     config['leader_gru'], config['follower_gru'], config['cnn_properties'] if config['cnn'] else None)
	template = nets.init_params(jax.random.PRNGKey(0), sample_obs)
	return nets.leader, load_models(reference_dir, template, roles=('leader',))['leader']


def log_chunk(logger, chunk_idx: int, runner, metrics, n_updates: int, start_time: float, use_tracker: bool, tracker_panel: str) -> None:
	valid = ~np.isnan(metrics['pg_loss'])
	if not np.any(valid):
		return
	# Updates skipped after the last one (see make_train_chunk) report NaN: only the valid ones are used
	total = lambda key: float(np.sum(metrics[key][valid]))
	mean = lambda key: float(np.mean(metrics[key][valid]))
	n_done = int(total('episodes_done'))
	if n_done > 0:
		success = total('successes') / n_done
		mean_return = total('return') / n_done
		mean_len = total('length') / n_done
		mean_objectives = total('objectives') / n_done
	else:
		success = mean_return = mean_len = mean_objectives = float('nan')
	logger.info('Chunk %d: updates %d/%d\tenv steps: %d\tepisodes: %d (+%d)\ttrain success: %.3f\tmean return: %.3f\tmean length: %.1f\t'
	            'mean objectives: %.2f\tpg loss: %.4f\tvalue loss: %.4f\tentropy: %.3f\tkl: %.4f\tclip frac: %.3f\telapsed: %.1fs'
	            % (chunk_idx, int(runner.update_idx), n_updates, int(runner.env_steps), int(runner.episodes), n_done, success, mean_return, mean_len,
	               mean_objectives, mean('pg_loss'), mean('value_loss'), mean('entropy'), mean('approx_kl'), mean('clip_frac'), time.time() - start_time))
	legible = 'posterior' in metrics
	if legible:
		logger.info('Chunk %d: legible leader\ttarget posterior: %.3f\treward per step: %.3f\tvalue loss: %.4f'
		            % (chunk_idx, mean('posterior'), mean('leader_reward'), mean('leader_value_loss')))
	if use_tracker:
		data = {
				tracker_panel + "-charts/control/update":                 int(runner.update_idx),
				tracker_panel + "-charts/control/env_steps":              int(runner.env_steps),
				tracker_panel + "-charts/control/episodes":               int(runner.episodes),
				tracker_panel + "-charts/control/ent_coef":               float(metrics['ent_coef'][valid][-1]),
				tracker_panel + "-charts/losses/pg_loss":                 mean('pg_loss'),
				tracker_panel + "-charts/losses/value_loss":              mean('value_loss'),
				tracker_panel + "-charts/losses/entropy":                 mean('entropy'),
				tracker_panel + "-charts/losses/approx_kl":               mean('approx_kl'),
				tracker_panel + "-charts/losses/clip_frac":               mean('clip_frac'),
				tracker_panel + "-charts/performance/value_mean":         mean('value_mean'),
		}
		if legible:
			data.update({
					tracker_panel + "-charts/legibility/target_posterior":  mean('posterior'),
					tracker_panel + "-charts/legibility/reward_per_step":   mean('leader_reward'),
					tracker_panel + "-charts/legibility/value_mean":        mean('leader_value_mean'),
					tracker_panel + "-charts/losses/leader_value_loss":     mean('leader_value_loss'),
			})
		if n_done > 0:
			data.update({
					tracker_panel + "-charts/performance/train_success_rate":  success,
					tracker_panel + "-charts/performance/mean_episode_return": mean_return,
					tracker_panel + "-charts/performance/episodic_length":     mean_len,
					tracker_panel + "-charts/performance/mean_objectives":     mean_objectives,
			})
		wandb.log(data)


def log_tests(logger, success, length, objectives, returns, first_targets, food_locs, n_objectives: int) -> None:
	for i in range(len(success)):
		logger.info('Test %d (first target %dx%d) %s in %d steps, %d/%d objectives, team return %.2f'
		            % (i + 1, *food_locs[int(first_targets[i])], 'finished in success' if success[i] else 'timed out', length[i], objectives[i], n_objectives,
		               returns[i]))


# noinspection DuplicatedCode
def main(argv=None):
	args = args_parser(argv)
	n_agents = args.n_agents
	n_foods = args.n_foods
	n_foods_spawn = args.n_foods_spawn
	food_level = args.food_level
	force_coop = not args.no_force_coop
	goal_access = args.goal_access
	variant = LEGIBLE if args.legible else goal_access
	use_legibility = args.legible and n_foods_spawn > 1
	obs_layout = args.obs_layout
	use_cnn = args.use_cnn
	use_tracker = args.use_tensorboard
	seeds = args.seeds if args.seeds is not None else [RNG_SEED]
	n_objectives = args.n_objectives if args.n_objectives > 0 else max(n_foods_spawn - 1, 1)

	error = check_positive(n_envs=args.n_envs, rollout_steps=args.rollout_steps, updates_per_chunk=args.updates_per_chunk, epochs=args.epochs,
	                       minibatches=args.minibatches, total_steps=args.total_steps, n_foods_spawn=n_foods_spawn)
	if not error and n_agents < 2:
		error = '--nagents must be at least 2 (a leader and a follower)'
	if not error and args.n_envs % args.minibatches != 0:
		error = '--n-envs (%d) must be a multiple of --minibatches (%d)' % (args.n_envs, args.minibatches)
	if not error and n_foods_spawn > n_foods:
		error = '--n-foods-spawn (%d) cannot exceed --n-food (%d)' % (n_foods_spawn, n_foods)
	if not error and n_objectives > n_foods_spawn:
		error = '--objectives (%d) cannot exceed --n-foods-spawn (%d)' % (n_objectives, n_foods_spawn)
	if not error and (args.gru_size < 1 and (args.leader_gru or not args.no_follower_gru)):
		error = '--gru-size must be positive for recurrent actors'
	if not error and args.legible and goal_access != 'leader':
		error = '--legible needs --goal-access leader (got %s)' % goal_access
	if not error and args.legible and (args.beta <= 0 or args.temp <= 0):
		error = '--beta and --legibility-temp must be positive'
	if not error and args.restart_train and not args.restart_info:
		error = '--restart needs --restart-info <checkpoint_dir>'
	if error:
		print(error)
		return

	configure_jax(args.fraction, args.use_gpu)
	field_size, sight = parse_field(args.field_lengths)

	now = datetime.now()
	home_dir = Path(__file__).parent.parent.parent.absolute()
	log_dir = Path(args.logs_dir) if args.logs_dir != '' else home_dir / 'logs'
	data_dir = Path(args.data_dir) if args.data_dir != '' else home_dir / 'data'
	models_dir = Path(args.models_dir) if args.models_dir != '' else home_dir / 'models'
	for directory in (models_dir, log_dir, data_dir):
		Path.mkdir(directory, parents=True, exist_ok=True)
	tracker_dir = args.tracker_dir if args.tracker_dir != '' else log_dir
	start_time = now.strftime("%Y%m%d-%H%M%S")
	log_filename = ('train_lb_coop_mappo%s_jax_%dx%d-field_%d-agents_%d-foods_%d-food-level' % (VARIANT_SUFFIX[variant], field_size[0], field_size[1],
	                                                                                            n_agents, n_foods_spawn, food_level)) + '_' + start_time
	config_path = Path('%dx%d-field' % field_size) / ('%d-agents' % n_agents) / ('%d-foods_%d-food-level' % (n_foods_spawn, food_level))
	model_path = models_dir / model_dir_name(force_coop, variant, obs_layout) / config_path
	perf_file = data_dir / 'performances' / 'lb_foraging' / perf_file_name(n_agents, force_coop, variant, obs_layout)
	field_idx = '%dx%d' % field_size
	food_idx = str(n_foods_spawn) + '-food'
	train_acc = read_performance(perf_file, [field_idx, food_idx], 0.0)

	food_locs = load_food_locs(data_dir, field_size)
	if len(food_locs) != n_foods:
		print('The JAX environment needs one observation slot per food location: --n-food is %d but the %s layout has %d locations'
		      % (n_foods, field_idx, len(food_locs)))
		return
	architectures = {}
	for role, name in (('actor', args.architecture), ('critic', args.critic_architecture or args.architecture)):
		architectures[role] = load_architecture(data_dir, name)
		if architectures[role] is None:
			print('Architecture %s not found in q_network_architectures.yaml' % name)
			return
	n_layers, layer_sizes, cnn_properties = architectures['actor']
	critic_layers, critic_sizes, critic_cnn = architectures['critic']
	if use_cnn and critic_cnn != cnn_properties:
		print('The actor and critic architectures must have the same convolutional layers with --cnn')
		return

	logger = setup_logging(log_dir / (log_filename + '_log.txt'))
	logger.info('##########################################')
	logger.info('Starting LB Foraging JAX MAPPO Train (%s)' % variant)
	logger.info('##########################################')
	gc.enable()

	env, test_env = make_envs(n_agents, args.player_level, field_size, food_locs, sight, args.max_steps, force_coop, food_level, use_cnn, obs_layout)
	seq_env = SequentialObjectivesEnv(env, n_objectives, goal_access)
	test_seq_env = SequentialObjectivesEnv(test_env, n_objectives, goal_access)
	leader_gru = args.gru_size if args.leader_gru else 0
	follower_gru = 0 if args.no_follower_gru else args.gru_size
	nets = MAPPONetworks(env.n_actions, n_layers, layer_sizes, critic_layers, critic_sizes, leader_gru, follower_gru, cnn_properties if use_cnn else None,
	                     legible=use_legibility)
	legibility, ref_params = None, None
	if use_legibility:
		reference_dir = models_dir / model_dir_name(force_coop, args.reference, obs_layout) / config_path / 'best'
		sample_obs, _ = seq_env.reset(jax.random.PRNGKey(0), n_foods_spawn)
		try:
			reference, ref_params = load_reference(reference_dir, {'field_size': list(field_size), 'n_agents': n_agents, 'food_level': food_level,
			                                                       'player_level': args.player_level, 'force_coop': force_coop, 'obs_layout': obs_layout,
			                                                       'cnn': use_cnn, 'goal_access': args.reference}, sample_obs)
			legibility = LegibilityReward(env, reference, args.legible_reward, args.beta, args.temp, args.gamma)
		except (FileNotFoundError, ValueError) as error:
			logger.error(str(error))
			print(error)
			return
		logger.info('Legible leader: %s reward, beta %.2f, temperature %.2f, reference leader %s' % (args.legible_reward, args.beta, args.temp, reference_dir))
	elif args.legible:
		logger.info('A single food is spawned: the leader is trained on the task reward')
	steps_per_update = args.n_envs * args.rollout_steps
	n_updates = math.ceil(args.total_steps / steps_per_update)
	n_chunks = math.ceil(n_updates / args.updates_per_chunk)
	config = MAPPOConfig(n_envs=args.n_envs, rollout_steps=args.rollout_steps, n_updates=n_updates, epochs=args.epochs, minibatches=args.minibatches,
	                     gamma=args.gamma, gae_lambda=args.gae_lambda, clip_eps=args.clip_eps, vf_coef=args.vf_coef, ent_coef=args.ent_coef,
	                     ent_coef_final=args.ent_coef_final, value_norm=not args.no_value_norm, greedy_tests=not args.test_sample)
	tx = make_optimizer(args.learn_rate, args.max_grad_norm, n_updates * args.epochs * args.minibatches if args.anneal_lr else None)
	obs_dtype = obs_storage_dtype(field_size, food_level, args.player_level)
	train_chunk = make_train_chunk(make_update(seq_env, nets, config, obs_dtype, legibility), args.updates_per_chunk, n_updates)
	evaluate = make_evaluate(test_seq_env, nets, N_TESTS, greedy=not args.test_sample)
	model_config = {
			'field_size': list(field_size), 'n_agents': n_agents, 'n_foods': n_foods, 'n_foods_spawn': n_foods_spawn, 'food_level': food_level,
			'player_level': args.player_level, 'max_steps': args.max_steps, 'force_coop': force_coop, 'obs_layout': obs_layout, 'cnn': use_cnn,
			'goal_access': goal_access, 'n_objectives': n_objectives, 'n_actions': env.n_actions, 'architecture': args.architecture,
			'critic_architecture': args.critic_architecture or args.architecture, 'n_layers': n_layers, 'layer_sizes': list(layer_sizes),
			'critic_n_layers': critic_layers, 'critic_layer_sizes': list(critic_sizes), 'leader_gru': leader_gru, 'follower_gru': follower_gru,
			'cnn_properties': [cnn_properties[0], list(cnn_properties[1]), [list(k) for k in cnn_properties[2]], [list(p) for p in cnn_properties[3]]]
			if use_cnn else None,
			'legible': {'reward': args.legible_reward, 'beta': args.beta, 'temp': args.temp, 'reference': args.reference} if use_legibility else None,
	}
	logger.info('Observation shape per agent: %s, critic state %s, %d objectives per episode' % (str(env.obs_shape), str(seq_env.state_shape), n_objectives))
	logger.info('%d updates of %d environment steps (%d environments x %d steps), %d per chunk' % (n_updates, steps_per_update, args.n_envs,
	                                                                                                args.rollout_steps, args.updates_per_chunk))

	if train_acc >= args.min_train_performance:
		logger.info('Recorded performance %.3f is already above %.3f, nothing to train' % (train_acc, args.min_train_performance))
		return

	try:
		for seed in seeds:
			logger.info('Starting training for seed: %d' % seed)
			wandb_run = wandb.init(
					project='lb-foraging-mappo', entity='miguel-faria',
					config={
							"field": "%dx%d" % field_size,
							"agents": n_agents,
							"foods": n_foods,
							"foods_spawn": n_foods_spawn,
							"objectives": n_objectives,
							"goal_access": goal_access,
							"legible": args.legible,
							"legible_reward": args.legible_reward if use_legibility else None,
							"beta": args.beta if use_legibility else None,
							"legibility_temp": args.temp if use_legibility else None,
							"reference": args.reference if use_legibility else None,
							"learning_rate": args.learn_rate,
							"discount": args.gamma,
							"gae_lambda": args.gae_lambda,
							"clip_eps": args.clip_eps,
							"ent_coef": args.ent_coef,
							"ent_coef_final": args.ent_coef_final,
							"epochs": args.epochs,
							"minibatches": args.minibatches,
							"architecture": args.architecture,
							"critic_architecture": args.critic_architecture or args.architecture,
							"leader_gru": leader_gru,
							"follower_gru": follower_gru,
							"value_norm": not args.no_value_norm,
							"total_steps": n_updates * steps_per_update,
							"n_envs": args.n_envs,
							"rollout_steps": args.rollout_steps,
							"full_cooperation": force_coop,
							"seed": seed,
							"obs_layout": obs_layout,
							"cnn": use_cnn,
							"trainer": "mappo_jax",
					},
					dir=tracker_dir,
					name=('%smappo-%s-l%dx%d-%df-s%d-' % ('mixed-' if not force_coop else '', variant, field_size[0], field_size[1], n_foods_spawn, seed) +
					      start_time),
					tags=args.tags,
					sync_tensorboard=True)
			tracker_panel = 'l%dx%d-%df' % (field_size[0], field_size[1], n_foods_spawn)
			if use_tracker:
				wandb.define_metric(tracker_panel + "-charts/control/env_steps")
				wandb.define_metric(tracker_panel + "-charts/*", step_metric=tracker_panel + "-charts/control/env_steps")

			key = jax.random.PRNGKey(seed)
			key, key_init = jax.random.split(key)
			runner = init_runner(seq_env, nets, tx, args.n_envs, n_foods_spawn, key_init, ref_params=ref_params)
			if args.restart_train:
				checkpoint_dir = Path(args.restart_info[0])
				checkpoint_dir = checkpoint_dir if checkpoint_dir.is_absolute() else model_path.absolute() / checkpoint_dir
				logger.info('Continuing from checkpoint %s' % (checkpoint_dir / (MODEL_NAME + '.checkpoint')))
				runner = load_checkpoint(runner, checkpoint_dir / (MODEL_NAME + '.checkpoint'))

			logger.info('Starting train')
			train_start = time.time()
			for chunk_idx in range(1, n_chunks + 1):
				key, key_chunk = jax.random.split(key)
				runner, metrics = train_chunk(runner, key_chunk)
				log_chunk(logger, chunk_idx, runner, jax.device_get(metrics), n_updates, train_start, use_tracker, tracker_panel)
				if args.debug:
					logger.info('Environment 0 state:\n' + env.render_text(jax.tree_util.tree_map(lambda x: x[0], runner.env_states.env)))
				if args.eval_every > 0 and chunk_idx % args.eval_every == 0 and chunk_idx < n_chunks:
					results = summarize_tests(*jax.device_get(evaluate(runner.train_state.params, jax.random.PRNGKey(TEST_RNG_SEED), jnp.int32(n_foods_spawn)))[:4])
					logger.info('Test at %d env steps: success rate %.3f, mean length %.1f, mean objectives %.2f'
					            % (int(runner.env_steps), results['success_rate'], results['mean_length'], results['mean_objectives']))
					if use_tracker:
						wandb.log({tracker_panel + "-charts/performance/test_success_rate": results['success_rate'],
						           tracker_panel + "-charts/performance/test_length": results['mean_length'],
						           tracker_panel + "-charts/control/env_steps": int(runner.env_steps)})
				sys.stdout.flush()
			logger.info('Training finished: %d updates, %d episodes, %d environment steps in %.1fs' % (int(runner.update_idx), int(runner.episodes),
			                                                                                           int(runner.env_steps), time.time() - train_start))
			params = jax.device_get(runner.train_state.params)
			run_dir = model_path / str(seed) / start_time
			logger.info('Saving final model')
			save_models(params, run_dir, dict(model_config, seed=seed), logger)
			save_checkpoint(runner, run_dir)

			###################
			## Testing Model ##
			###################
			logger.info('Testing trained model')
			success, length, objectives, returns, first_targets = jax.device_get(evaluate(params, jax.random.PRNGKey(TEST_RNG_SEED), jnp.int32(n_foods_spawn)))
			log_tests(logger, success, length, objectives, returns, first_targets, food_locs, n_objectives)
			results = summarize_tests(success, length, objectives, returns)
			tests_passed = int(np.sum(success))
			logger.info('Passed %d tests out of %d' % (tests_passed, N_TESTS))
			logger.info('Average number of steps per test: %.1f, average objectives picked: %.2f' % (results['mean_length'], results['mean_objectives']))
			if use_tracker:
				wandb.log({tracker_panel + "-charts/performance/test_success_rate": results['success_rate'],
				           tracker_panel + "-charts/performance/test_length": results['mean_length'],
				           tracker_panel + "-charts/control/env_steps": int(runner.env_steps)})

			if (tests_passed / N_TESTS) > train_acc:
				logger.info('Updating best model')
				save_models(params, model_path.absolute() / 'best', dict(model_config, seed=seed), logger)
				save_checkpoint(runner, model_path.absolute() / 'best')
				train_acc = tests_passed / N_TESTS

			del runner
			gc.collect()
			logger.info('Updating best training performances record')
			update_performance(perf_file, [field_idx, food_idx], train_acc)
			wandb_run.finish()

	except KeyboardInterrupt:
		logger.info('Caught keyboard interrupt, cleaning up and closing.')
		update_performance(perf_file, [field_idx, food_idx], train_acc)

	finally:
		wandb.finish()


if __name__ == '__main__':
	main()
