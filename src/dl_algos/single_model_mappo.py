#! /usr/bin/env python
import sys
import time
import gymnasium
import jax
import jax.numpy as jnp
import numpy as np
import logging

from pathlib import Path
from dl_algos.dqn import DQNetwork, load_model_parameters
from dl_algos.ppo import PPONetwork, RolloutStorage
from typing import List, Dict, Callable, Tuple, Optional
from wandb.wandb_run import Run


# noinspection DuplicatedCode
class SingleModelMAPPO(object):
	"""
	Multi-agent PPO where all agents share one actor-critic (parameter sharing), the PPO counterpart of SingleModelMADQN.

	Each agent acts on its own observation; the samples of every agent are used to train the shared model. With
	``shared_reward`` every agent is trained on the team's mean reward (cooperative setting, analogous to VDN), otherwise on its own reward.
	"""
	_model_suffix = '_single_model'

	_n_agents: int
	_agent_ppo: PPONetwork
	_rollout: Optional[RolloutStorage]

	def __init__(self, num_agents: int, action_dim: int, num_layers: int, act_function: Callable, layer_sizes: List[int], gamma: float, rollout_length: int = 512,
				 n_epochs: int = 4, gae_lambda: float = 0.95, clip_eps: float = 0.2, vf_coef: float = 0.5, ent_coef: float = 0.01, max_grad_norm: float = 0.5,
				 normalize_advantages: bool = True, use_cnn: bool = False, cnn_properties: List = None, shared_reward: bool = False):

		"""
		Initialize a multi-agent PPO with a single shared actor-critic model

		:param num_agents: 				number of agents in the environment
		:param action_dim: 				number of actions of each agent
		:param num_layers: 				number of dense layers of the actor and of the critic
		:param act_function: 			activation function
		:param layer_sizes: 			number of neurons in each dense layer
		:param gamma: 					reward discount factor
		:param rollout_length: 			number of environment steps collected between model updates
		:param n_epochs: 				number of passes over each rollout
		:param gae_lambda: 				GAE lambda
		:param clip_eps: 				PPO clipping range
		:param vf_coef: 				value loss weight
		:param ent_coef: 				entropy bonus weight
		:param max_grad_norm: 			maximum global gradient norm
		:param normalize_advantages: 	normalize advantages per minibatch
		:param use_cnn: 				use convolutional entry layers
		:param cnn_properties: 			convolutional layers properties (same format as SingleModelMADQN)
		:param shared_reward: 			train every agent on the team's mean reward
		"""

		self._n_agents = num_agents
		self._rollout_length = rollout_length
		self._n_epochs = n_epochs
		self._shared_reward = shared_reward
		self._agent_ppo = PPONetwork(action_dim, num_layers, act_function, layer_sizes, gamma, gae_lambda, clip_eps, vf_coef, ent_coef, max_grad_norm,
									 normalize_advantages, use_cnn, cnn_properties)
		self._rollout = None

	########################
	### Class Properties ###
	########################
	@property
	def num_agents(self) -> int:
		return self._n_agents

	@property
	def agent_ppo(self) -> PPONetwork:
		return self._agent_ppo

	@property
	def rollout(self) -> Optional[RolloutStorage]:
		return self._rollout

	@property
	def rollout_length(self) -> int:
		return self._rollout_length

	@property
	def n_epochs(self) -> int:
		return self._n_epochs

	@property
	def shared_reward(self) -> bool:
		return self._shared_reward

	@property
	def n_train_agents(self) -> int:
		"""Number of agents (the first ones) whose samples train the shared model."""
		return self._n_agents

	#####################
	### Class Methods ###
	#####################
	def format_obs(self, obs: np.ndarray, cnn_shape: Optional[Tuple] = None) -> np.ndarray:
		"""Turn the environment's per-agent observations into a network batch: (n_agents, obs_dim) or (n_agents, *cnn_shape)."""
		obs = np.asarray(obs, dtype=np.float32)
		if self._agent_ppo.cnn_layer:
			if cnn_shape is None:
				raise ValueError("cnn_shape is required for convolutional models")
			return obs.reshape((obs.shape[0], *cnn_shape))
		return obs.reshape((obs.shape[0], -1))

	def initialize_network(self, cnn_shape: Tuple, logger: logging.Logger, obs: np.ndarray, optim_learn_rate: float, rng_seed: int, previous_model_path: str = ''):
		if not self._agent_ppo.ppo_initialized:
			logger.info('Initializing network')
			formatted = self.format_obs(obs, cnn_shape)
			init_obs = formatted[:1] if self._agent_ppo.cnn_layer else formatted[0]
			self._agent_ppo.init_network_states(rng_seed, init_obs, optim_learn_rate, previous_model_path)

	def _ensure_rollout(self, formatted_obs: np.ndarray) -> RolloutStorage:
		if self._rollout is None:
			self._rollout = RolloutStorage(self._rollout_length, self.n_train_agents, formatted_obs.shape[1:])
		return self._rollout

	def reset_rollout(self) -> None:
		if self._rollout is not None:
			self._rollout.reset()

	def select_actions(self, obs: np.ndarray, cnn_shape: Optional[Tuple] = None, greedy: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
		"""Return the actions, log-probabilities and values for all agents."""
		return self._agent_ppo.act(self.format_obs(obs, cnn_shape), greedy)

	def compute_rewards(self, obs: np.ndarray, actions: np.ndarray, rewards: np.ndarray, terminated: bool, cnn_shape: Optional[Tuple] = None) -> np.ndarray:
		"""Return the training reward of each agent from the environment rewards."""
		rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
		if rewards.size == 1:
			rewards = np.full(self._n_agents, rewards[0], dtype=np.float32)
		if self._shared_reward:
			rewards = np.full(self._n_agents, rewards.mean(), dtype=np.float32)
		return rewards

	def store_transition(self, obs: np.ndarray, actions: np.ndarray, log_probs: np.ndarray, values: np.ndarray, rewards: np.ndarray, terminated: bool,
						 timeout: bool, next_obs: np.ndarray, cnn_shape: Optional[Tuple] = None) -> bool:
		"""
		Store one step of the trained agents. ``rewards`` are training rewards (see ``compute_rewards``); a timed-out step is bootstrapped with the
		value of ``next_obs``. Returns True when the rollout is full and ``update_model`` should be called.
		"""
		n_train = self.n_train_agents
		formatted = self.format_obs(obs, cnn_shape)[:n_train]
		rollout = self._ensure_rollout(formatted)
		rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)[:n_train].copy()
		if timeout and not terminated:
			_, next_values = self._agent_ppo.evaluate(self.format_obs(next_obs, cnn_shape)[:n_train])
			rewards += self._agent_ppo.gamma * np.asarray(next_values)
		rollout.add(formatted, np.asarray(actions).reshape(-1)[:n_train], np.asarray(log_probs).reshape(-1)[:n_train], np.asarray(values).reshape(-1)[:n_train],
					rewards, bool(terminated or timeout))
		return rollout.full

	def update_model(self, last_obs: np.ndarray, batch_size: int, cnn_shape: Optional[Tuple] = None, rng_gen: Optional[np.random.Generator] = None) -> Dict[str, float]:
		"""
		Compute GAE advantages for the stored rollout, run the PPO epochs and clear the rollout. ``last_obs`` is the observation following the last stored step
		(it is ignored by GAE when that step ended an episode).
		"""
		if self._rollout is None or self._rollout.size == 0:
			return {}
		_, last_values = self._agent_ppo.evaluate(self.format_obs(last_obs, cnn_shape)[:self.n_train_agents])
		advantages, returns = self._rollout.compute_returns_and_advantages(np.asarray(last_values), self._agent_ppo.gamma, self._agent_ppo.gae_lambda)
		data = self._rollout.get_training_data(advantages, returns)
		metrics = self._agent_ppo.train_epochs(data, self._n_epochs, batch_size, rng_gen)
		self._rollout.reset()
		return metrics

	def train_ppo(self, env: gymnasium.Env, num_iterations: int, batch_size: int, optim_learn_rate: float, rng_seed: int, logger: logging.Logger,
				  cnn_shape: Tuple[int], use_render: bool = False, cycle: int = 0, epoch_logging: bool = False, initial_model_path: str = '',
				  use_tracker: bool = False, performance_tracker: Optional[Run] = None, tracker_panel: str = '') -> List:
		"""
		Train for ``num_iterations`` episodes, updating the model every ``rollout_length`` steps. Mirrors SingleModelMADQN.train_dqn and returns
		the episodes' history (observation/action strings for dense observations).
		"""
		rng_gen = np.random.default_rng(rng_seed)
		obs, *_ = env.reset()
		self.initialize_network(cnn_shape, logger, obs, optim_learn_rate, rng_seed, initial_model_path)
		self.reset_rollout()

		start_time = time.time()
		epoch = 0
		start_record_it = cycle * num_iterations
		history = []
		avg_episode_len = []
		sys.stdout.flush()

		for it in range(num_iterations):
			if use_render:
				env.render()
			done = False
			episode_rewards = 0
			episode_start = epoch
			episode_losses = []
			episode_history = []
			logger.info("Iteration %d out of %d" % (it + 1, num_iterations))
			while not done:
				actions, log_probs, values = self.select_actions(obs, cnn_shape)
				if not self._agent_ppo.cnn_layer:
					episode_history += [self.get_history_entry(obs, actions)]
				next_obs, rewards, terminated, timeout, infos = env.step(actions)
				if use_render:
					env.render()

				train_rewards = self.compute_rewards(obs, actions, rewards, terminated, cnn_shape)
				episode_rewards += float(np.mean(train_rewards[:self.n_train_agents]))
				rollout_full = self.store_transition(obs, actions, log_probs, values, train_rewards, terminated, timeout, next_obs, cnn_shape)
				if use_tracker and epoch_logging:
					performance_tracker.log({tracker_panel + "-charts/performance/reward": float(np.sum(rewards))}, step=epoch)
				obs = next_obs
				epoch += 1

				if terminated or timeout:
					obs, *_ = env.reset()
					done = True

				if rollout_full:
					metrics = self.update_model(obs, batch_size, cnn_shape, rng_gen)
					episode_losses += [metrics]
					if use_tracker and epoch_logging:
						performance_tracker.log({tracker_panel + "-charts/losses/" + key: val for key, val in metrics.items()}, step=epoch)
				sys.stdout.flush()

			episode_len = epoch - episode_start
			avg_episode_len += [episode_len]
			if use_tracker:
				log_data = {
						tracker_panel + "-charts/performance/mean_episode_return": episode_rewards / episode_len,
						tracker_panel + "-charts/performance/episodic_length": episode_len,
						tracker_panel + "-charts/performance/avg_episode_length": np.mean(avg_episode_len),
						tracker_panel + "-charts/control/iteration": it,
						tracker_panel + "-charts/control/cycle": cycle,
				}
				if episode_losses and not epoch_logging:
					log_data.update({tracker_panel + "-charts/losses/" + key: float(np.mean([m[key] for m in episode_losses])) for key in episode_losses[0]})
				performance_tracker.log(log_data, step=(it + start_record_it))
			logger.info("Episode over:\tLength: %d\tReward: %f\tElapsed: %.2fs" % (episode_len, episode_rewards, time.time() - start_time))
			history += [episode_history]

		return history

	def save_model(self, filename: str, model_dir: Path, logger: logging.Logger) -> None:
		self._agent_ppo.save_model(filename + self._model_suffix, model_dir, logger)

	def load_model(self, filename: str, model_dir: Path, logger: logging.Logger, obs_shape: Tuple) -> None:
		self._agent_ppo.load_model(filename, model_dir, logger, obs_shape)

	def save_checkpoint(self, filename: str, model_dir: Path, logger: logging.Logger) -> None:
		checkpoint_dir = model_dir / (filename + self._model_suffix + '.checkpoints')
		self._agent_ppo.save_checkpoint(checkpoint_dir, int(self._agent_ppo.online_state.step))
		logger.info('Saved PPO training checkpoint to %s', checkpoint_dir)

	def load_checkpoint(self, filename: str, model_dir: Path, logger: logging.Logger, obs_shape: Optional[Tuple] = None) -> None:
		name = filename.removesuffix('.model').removesuffix('.checkpoints')
		names = [name] if name.endswith(self._model_suffix) else [name, name + self._model_suffix]
		for candidate in names:
			checkpoint_dir = model_dir / (candidate + '.checkpoints')
			if checkpoint_dir.is_dir():
				self._agent_ppo.load_checkpoint(checkpoint_dir, logger, obs_shape)
				return
		raise FileNotFoundError('No PPO checkpoint found for %s in %s' % (filename, model_dir))

	def get_history_entry(self, obs: np.ndarray, actions: List):
		entry = []
		for idx in range(self._n_agents):
			entry += [' '.join([str(x) for x in np.asarray(obs[idx]).reshape(-1)]), str(actions[idx])]
		return entry


# noinspection DuplicatedCode
class LegibleSingleMAPPO(SingleModelMAPPO):
	"""
	PPO counterpart of LegibleSingleMADQN. The first ``n_legible_agents`` agents use the trained policy and are rewarded for legibility;
	the remaining agents follow the optimal model of the current goal and are not trained.

	The legibility reward of an agent is the posterior of the true goal given its action, P(goal | obs, action), with goal likelihoods from the
	optimal models of every goal:
		- optimal DQN models (``optimal_model_type='dqn'``): exp(beta * (Q_g(obs, a) - max_a' Q_g(obs, a'))), as in LegibleSingleMADQN;
		- optimal PPO models (``optimal_model_type='ppo'``): pi_g(a | obs) ** beta.
	As in LegibleSingleMADQN the reward is divided by (1 - gamma) at termination. ``task_reward_weight`` adds the weighted environment reward.
	"""

	def __init__(self, num_agents: int, action_dim: int, num_layers: int, act_function: Callable, layer_sizes: List[int], gamma: float, beta: float,
				 models_dir: Path, model_names: Dict[str, str], goal: str, agent_obs_shape: Tuple, n_legible_agents: int = 1, optimal_model_type: str = 'dqn',
				 optimal_dueling: bool = True, task_reward_weight: float = 0.0, rollout_length: int = 512, n_epochs: int = 4, gae_lambda: float = 0.95,
				 clip_eps: float = 0.2, vf_coef: float = 0.5, ent_coef: float = 0.01, max_grad_norm: float = 0.5, normalize_advantages: bool = True,
				 use_cnn: bool = False, cnn_properties: List = None):

		"""
		:param beta: 				legibility temperature
		:param models_dir: 			directory with the optimal models
		:param model_names: 		file name of the optimal model of each goal
		:param goal: 				the current goal (key of ``model_names``)
		:param agent_obs_shape: 	shape of one network input used to load the optimal models: (obs_dim,) or (1, height, width, channels)
		:param n_legible_agents: 	number of legible (trained) agents
		:param optimal_model_type: 	'dqn' to use optimal DQN models (same layers; ``optimal_dueling`` selects the dueling head) or 'ppo'
		:param task_reward_weight: 	weight of the environment reward added to the legibility reward
		"""

		super().__init__(num_agents, action_dim, num_layers, act_function, layer_sizes, gamma, rollout_length, n_epochs, gae_lambda, clip_eps, vf_coef,
						 ent_coef, max_grad_norm, normalize_advantages, use_cnn, cnn_properties, shared_reward=False)
		if optimal_model_type not in ('dqn', 'ppo'):
			raise ValueError("optimal_model_type must be 'dqn' or 'ppo'")
		if not 0 < n_legible_agents <= num_agents:
			raise ValueError("n_legible_agents must be between 1 and the number of agents")

		self._n_leg_agents = n_legible_agents
		self._beta = beta
		self._task_reward_weight = task_reward_weight
		self._optimal_model_type = optimal_model_type
		self._goal_ids = list(model_names.keys())
		self.goal = goal
		if optimal_model_type == 'dqn':
			self._optimal_net = DQNetwork(action_dim, num_layers, act_function, layer_sizes, gamma, optimal_dueling, False, use_cnn, cnn_properties)
			network = self._optimal_net.q_network
		else:
			self._optimal_net = PPONetwork(action_dim, num_layers, act_function, layer_sizes, gamma, cnn_layer=use_cnn, cnn_properties=cnn_properties)
			network = self._optimal_net.network
		template = network.init(jax.random.PRNGKey(201), jnp.zeros(agent_obs_shape, dtype=jnp.float32))
		self._optimal_models = {goal_id: load_model_parameters(Path(models_dir) / model_names[goal_id], template) for goal_id in self._goal_ids}
		self._optimal_apply = jax.jit(network.apply)

	########################
	### Class Properties ###
	########################
	@property
	def optimal_models(self) -> Dict:
		return self._optimal_models

	def optimal_model(self, goal: str):
		return self._optimal_models[goal]

	@property
	def goal_ids(self) -> List[str]:
		return self._goal_ids

	@property
	def goal(self) -> str:
		return self._goal

	@goal.setter
	def goal(self, new_goal: str) -> None:
		if new_goal not in self._goal_ids:
			raise ValueError("Unknown goal %s" % new_goal)
		self._goal = new_goal

	@property
	def beta(self) -> float:
		return self._beta

	@property
	def n_leg_agents(self) -> int:
		return self._n_leg_agents

	@property
	def n_train_agents(self) -> int:
		return self._n_leg_agents

	#####################
	### Class Methods ###
	#####################
	@property
	def optimal_model_type(self) -> str:
		return self._optimal_model_type

	def optimal_q_values(self, goal: str, formatted_obs: np.ndarray) -> np.ndarray:
		"""
		Raw action preferences of the optimal model of ``goal``, shape (batch, action_dim): Q-values for optimal DQN models and action
		log-probabilities for optimal PPO models. Used by the training scripts to compute scenario-specific legibility rewards.
		"""
		output = self._optimal_apply(self._optimal_models[goal], formatted_obs)
		if self._optimal_model_type == 'dqn':
			return np.asarray(output)
		return np.asarray(jax.nn.log_softmax(output[0], axis=-1))

	def optimal_scores(self, goal: str, formatted_obs: np.ndarray) -> np.ndarray:
		"""Log goal-likelihood of every action, shape (batch, action_dim): beta * (Q - max Q) for DQN models, beta * log pi for PPO models."""
		output = self._optimal_apply(self._optimal_models[goal], formatted_obs)
		if self._optimal_model_type == 'dqn':
			scores = output - output.max(axis=-1, keepdims=True)
		else:
			scores = jax.nn.log_softmax(output[0], axis=-1)
		return np.asarray(self._beta * scores)

	def select_actions(self, obs: np.ndarray, cnn_shape: Optional[Tuple] = None, greedy: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
		formatted = self.format_obs(obs, cnn_shape)
		actions = np.zeros(self._n_agents, dtype=np.int32)
		log_probs = np.zeros(self._n_agents, dtype=np.float32)
		values = np.zeros(self._n_agents, dtype=np.float32)
		n_leg = self._n_leg_agents
		actions[:n_leg], log_probs[:n_leg], values[:n_leg] = self._agent_ppo.act(formatted[:n_leg], greedy)
		if n_leg < self._n_agents:
			actions[n_leg:] = self.optimal_scores(self._goal, formatted[n_leg:]).argmax(axis=-1)
		return actions, log_probs, values

	def legible_rewards(self, obs: np.ndarray, actions: np.ndarray, cnn_shape: Optional[Tuple] = None) -> np.ndarray:
		"""P(goal | obs, action) for each legible agent."""
		formatted = self.format_obs(obs, cnn_shape)[:self._n_leg_agents]
		leg_actions = np.asarray(actions).reshape(-1)[:self._n_leg_agents].astype(int)
		agent_idx = np.arange(self._n_leg_agents)
		scores = np.stack([self.optimal_scores(goal_id, formatted)[agent_idx, leg_actions] for goal_id in self._goal_ids], axis=0)
		likelihoods = np.exp(scores - scores.max(axis=0, keepdims=True))
		return likelihoods[self._goal_ids.index(self._goal)] / likelihoods.sum(axis=0)

	def compute_rewards(self, obs: np.ndarray, actions: np.ndarray, rewards: np.ndarray, terminated: bool, cnn_shape: Optional[Tuple] = None) -> np.ndarray:
		task_rewards = super().compute_rewards(obs, actions, rewards, terminated, cnn_shape)
		train_rewards = task_rewards.copy()
		legible = self.legible_rewards(obs, actions, cnn_shape)
		if terminated:
			legible = legible / (1 - self._agent_ppo.gamma)
		train_rewards[:self._n_leg_agents] = legible + self._task_reward_weight * task_rewards[:self._n_leg_agents]
		return train_rewards
