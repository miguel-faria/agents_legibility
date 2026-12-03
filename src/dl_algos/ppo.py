#! /usr/bin/env python
import flax
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
import logging

from dl_algos.dqn import load_model_parameters, _check_parameter_shapes, _is_legacy_model
from dl_algos.policy_networks import ActorCriticNetwork, CNNActorCriticNetwork
from flax.training import checkpoints
from flax.training.train_state import TrainState
from typing import Callable, Dict, List, Optional, Tuple, Union
from pathlib import Path

PPO_CHECKPOINT_VERSION = 1


def compute_gae(rewards: np.ndarray, values: np.ndarray, episode_ends: np.ndarray, last_values: np.ndarray, gamma: float,
                gae_lambda: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generalized Advantage Estimation over a rollout with a leading time axis.

    :param rewards:         rewards with shape (T, ...)
    :param values:          value estimates for each stored observation with shape (T, ...)
    :param episode_ends:    1 when the episode ended at that step (termination or timeout), shape (T, ...)
    :param last_values:     value estimate of the observation following the last stored step, shape (...)
    :param gamma:           reward discount factor
    :param gae_lambda:      GAE bias/variance trade-off factor (1.0 gives Monte-Carlo advantages)
    :return:                advantages and returns (advantages + values), both with shape (T, ...)

    Timeouts must be handled by the caller by bootstrapping the reward of the timed-out step with gamma * V(final obs),
    since the trajectory is cut at every episode end.
    """
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    episode_ends = np.asarray(episode_ends, dtype=np.float32)
    advantages = np.zeros_like(rewards)
    last_gae = np.zeros(rewards.shape[1:], dtype=np.float32)
    n_steps = rewards.shape[0]
    for step in reversed(range(n_steps)):
        next_values = np.asarray(last_values, dtype=np.float32) if step == n_steps - 1 else values[step + 1]
        next_non_terminal = 1.0 - episode_ends[step]
        delta = rewards[step] + gamma * next_values * next_non_terminal - values[step]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[step] = last_gae
    return advantages, advantages + values


class RolloutStorage(object):
    """On-policy storage for a fixed number of steps of a team of agents sharing one policy."""

    def __init__(self, rollout_length: int, n_agents: int, obs_shape: Tuple[int, ...]):
        self._rollout_length = rollout_length
        self._n_agents = n_agents
        self._obs_shape = tuple(obs_shape)
        self.reset()

    @property
    def rollout_length(self) -> int:
        return self._rollout_length

    @property
    def size(self) -> int:
        return self._pos

    @property
    def full(self) -> bool:
        return self._pos >= self._rollout_length

    def reset(self) -> None:
        shape = (self._rollout_length, self._n_agents)
        self.observations = np.zeros((*shape, *self._obs_shape), dtype=np.float32)
        self.actions = np.zeros(shape, dtype=np.int32)
        self.log_probs = np.zeros(shape, dtype=np.float32)
        self.values = np.zeros(shape, dtype=np.float32)
        self.rewards = np.zeros(shape, dtype=np.float32)
        self.episode_ends = np.zeros(shape, dtype=np.float32)
        self._pos = 0

    def add(self, obs: np.ndarray, actions: np.ndarray, log_probs: np.ndarray, values: np.ndarray, rewards: np.ndarray, episode_end: Union[bool, np.ndarray]) -> None:
        if self.full:
            raise RuntimeError("Rollout storage is full; update the model before adding new samples")
        self.observations[self._pos] = np.asarray(obs, dtype=np.float32).reshape((self._n_agents, *self._obs_shape))
        self.actions[self._pos] = np.asarray(actions).reshape(self._n_agents)
        self.log_probs[self._pos] = np.asarray(log_probs).reshape(self._n_agents)
        self.values[self._pos] = np.asarray(values).reshape(self._n_agents)
        self.rewards[self._pos] = np.asarray(rewards).reshape(self._n_agents)
        self.episode_ends[self._pos] = np.broadcast_to(np.asarray(episode_end, dtype=np.float32), (self._n_agents,))
        self._pos += 1

    def compute_returns_and_advantages(self, last_values: np.ndarray, gamma: float, gae_lambda: float) -> Tuple[np.ndarray, np.ndarray]:
        n = self._pos
        return compute_gae(self.rewards[:n], self.values[:n], self.episode_ends[:n], last_values, gamma, gae_lambda)

    def get_training_data(self, advantages: np.ndarray, returns: np.ndarray) -> Dict[str, np.ndarray]:
        """Flatten the time and agent axes into a single batch axis."""
        n = self._pos
        n_samples = n * self._n_agents
        return {
            'observations': self.observations[:n].reshape((n_samples, *self._obs_shape)),
            'actions': self.actions[:n].reshape(n_samples),
            'log_probs': self.log_probs[:n].reshape(n_samples),
            'advantages': np.asarray(advantages, dtype=np.float32).reshape(n_samples),
            'returns': np.asarray(returns, dtype=np.float32).reshape(n_samples),
        }


class PPONetwork(object):
    """
    Proximal Policy Optimization (clipped surrogate objective) for discrete actions, written in JAX/Flax.

    Mirrors the DQNetwork interface: the network is initialized with ``init_network_states``, inference parameters are
    saved/loaded as ``.model`` files and training state as Flax checkpoints.
    """

    _network: nn.Module
    _online_state: TrainState

    def __init__(self, action_dim: int, num_layers: int, act_function: Callable, layer_sizes: List[int], gamma: float, gae_lambda: float = 0.95,
                 clip_eps: float = 0.2, vf_coef: float = 0.5, ent_coef: float = 0.01, max_grad_norm: float = 0.5, normalize_advantages: bool = True,
                 cnn_layer: bool = False, cnn_properties: List = None):

        """
        Initializes a PPO actor-critic

        :param action_dim:              number of actions of the agent
        :param num_layers:              number of dense layers of the actor and of the critic
        :param act_function:            activation function
        :param layer_sizes:             number of neurons in each dense layer
        :param gamma:                   reward discount factor
        :param gae_lambda:              GAE lambda
        :param clip_eps:                clipping range of the probability ratio
        :param vf_coef:                 weight of the value loss
        :param ent_coef:                weight of the entropy bonus
        :param max_grad_norm:           maximum global gradient norm
        :param normalize_advantages:    normalize the advantages of each minibatch
        :param cnn_layer:               flag denoting the use of convolutional layers as the entry layers
        :param cnn_properties:          list with the convolutional properties (number of layers, layer sizes, kernel sizes, pooling windows),
                                        same format as DQNetwork
        """

        if cnn_layer:
            if cnn_properties is None:
                n_conv_layers, cnn_size, cnn_kernel, pool_window = 1, [128], [(3, 3)], [(2, 2)]
            else:
                n_conv_layers, cnn_size, cnn_kernel, pool_window = cnn_properties[0], cnn_properties[1], cnn_properties[2], cnn_properties[3]
            self._network = CNNActorCriticNetwork(action_dim=action_dim, num_linear_layers=num_layers, layer_sizes=layer_sizes.copy(),
                                                  activation_function=act_function, num_conv_layers=n_conv_layers, cnn_size=cnn_size,
                                                  cnn_kernel=cnn_kernel, pool_window=pool_window)
        else:
            self._network = ActorCriticNetwork(action_dim=action_dim, num_layers=num_layers, layer_sizes=layer_sizes.copy(), activation_function=act_function)

        self._action_dim = action_dim
        self._num_layers = num_layers
        self._gamma = gamma
        self._gae_lambda = gae_lambda
        self._clip_eps = clip_eps
        self._vf_coef = vf_coef
        self._ent_coef = ent_coef
        self._max_grad_norm = max_grad_norm
        self._normalize_advantages = normalize_advantages
        self._cnn_layer = cnn_layer
        self._online_state = None
        self._ppo_initialized = False
        self._learning_rate = None
        self._observation_shape = None
        self._rng_key = jax.random.PRNGKey(0)

        network = self._network

        def policy_step(params, obs, key):
            logits, value = network.apply(params, obs)
            action = jax.random.categorical(key, logits, axis=-1)
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            return action, jnp.take_along_axis(log_probs, action[..., None], axis=-1)[..., 0], value

        def greedy_step(params, obs):
            logits, value = network.apply(params, obs)
            action = jnp.argmax(logits, axis=-1)
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            return action, jnp.take_along_axis(log_probs, action[..., None], axis=-1)[..., 0], value

        def ppo_loss(params, observations, actions, old_log_probs, advantages, returns, clip_eps, vf_coef, ent_coef, normalize):
            logits, values = network.apply(params, observations)
            all_log_probs = jax.nn.log_softmax(logits, axis=-1)
            log_probs = jnp.take_along_axis(all_log_probs, actions[..., None].astype(jnp.int32), axis=-1)[..., 0]
            normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            advantages = jnp.where(normalize > 0, normalized, advantages)
            log_ratio = log_probs - old_log_probs
            ratio = jnp.exp(log_ratio)
            policy_loss = -jnp.minimum(ratio * advantages, jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages).mean()
            value_loss = 0.5 * ((values - returns) ** 2).mean()
            entropy = -(jnp.exp(all_log_probs) * all_log_probs).sum(axis=-1).mean()
            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_fraction = (jnp.abs(ratio - 1.0) > clip_eps).astype(jnp.float32).mean()
            return loss, (policy_loss, value_loss, entropy, approx_kl, clip_fraction)

        def train_step(state, observations, actions, old_log_probs, advantages, returns, clip_eps, vf_coef, ent_coef, normalize):
            (loss, aux), grads = jax.value_and_grad(ppo_loss, has_aux=True)(state.params, observations, actions, old_log_probs, advantages, returns,
                                                                           clip_eps, vf_coef, ent_coef, normalize)
            return state.apply_gradients(grads=grads), loss, aux

        self._apply = jax.jit(network.apply)
        self._policy_step = jax.jit(policy_step)
        self._greedy_step = jax.jit(greedy_step)
        self._ppo_loss = ppo_loss
        self._train_step = jax.jit(train_step)

    #############################
    ##    GETTERS & SETTERS    ##
    #############################

    @property
    def network(self) -> nn.Module:
        return self._network

    @property
    def online_state(self) -> TrainState:
        return self._online_state

    @online_state.setter
    def online_state(self, new_state: TrainState) -> None:
        self._online_state = new_state

    @property
    def gamma(self) -> float:
        return self._gamma

    @gamma.setter
    def gamma(self, new_gamma: float) -> None:
        self._gamma = new_gamma

    @property
    def gae_lambda(self) -> float:
        return self._gae_lambda

    @property
    def clip_eps(self) -> float:
        return self._clip_eps

    @property
    def vf_coef(self) -> float:
        return self._vf_coef

    @property
    def ent_coef(self) -> float:
        return self._ent_coef

    @ent_coef.setter
    def ent_coef(self, new_coef: float) -> None:
        self._ent_coef = new_coef

    @property
    def cnn_layer(self) -> bool:
        return self._cnn_layer

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def ppo_initialized(self) -> bool:
        return self._ppo_initialized

    @ppo_initialized.setter
    def ppo_initialized(self, new_val: bool) -> None:
        self._ppo_initialized = new_val

    @property
    def learning_rate(self) -> Optional[float]:
        return self._learning_rate

    @property
    def observation_shape(self) -> Optional[Tuple]:
        return self._observation_shape

    #############################
    ##       CLASS UTILS       ##
    #############################
    def _make_optimizer(self, learning_rate: float) -> optax.GradientTransformation:
        return optax.chain(optax.clip_by_global_norm(self._max_grad_norm), optax.adam(learning_rate=learning_rate, eps=1e-5))

    def init_network_states(self, rng_seed: int, obs: np.ndarray, optim_learn_rate: float, file_path: Union[str, Path] = '') -> None:
        """
        Initialize the training state. ``obs`` is one network input: (obs_dim,) for dense networks or (1, height, width, channels) with CNNs.
        If ``file_path`` is given, the parameters are initialized from that inference ``.model`` file (warm start).
        """
        key = jax.random.PRNGKey(rng_seed)
        key, init_key = jax.random.split(key, 2)
        if self._online_state is None or not self._ppo_initialized:
            template_params = self._network.init(init_key, obs)
            params = template_params if self._online_state is None else self._online_state.params
            _check_parameter_shapes(template_params, params)
            if file_path:
                params = load_model_parameters(Path(file_path), template_params)
            self._online_state = TrainState.create(apply_fn=self._network.apply, params=params, tx=self._make_optimizer(optim_learn_rate))
            self._learning_rate = float(optim_learn_rate)
            self._observation_shape = tuple(obs.shape)
        self._rng_key = key
        self._ppo_initialized = True

    def _require_state(self) -> None:
        if self._online_state is None:
            raise RuntimeError("Initialize or load the PPO network before using it")

    def evaluate(self, obs: Union[np.ndarray, jax.Array], params: Optional[flax.core.FrozenDict] = None) -> Tuple[jax.Array, jax.Array]:
        """Return the action logits and state values for the given observations."""
        if params is None:
            self._require_state()
            params = self._online_state.params
        return self._apply(params, obs)

    def action_probabilities(self, obs: Union[np.ndarray, jax.Array], params: Optional[flax.core.FrozenDict] = None) -> jax.Array:
        logits, _ = self.evaluate(obs, params)
        return jax.nn.softmax(logits, axis=-1)

    def act(self, obs: Union[np.ndarray, jax.Array], greedy: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Select actions for a batch of observations, returning the actions, their log-probabilities and the state values."""
        self._require_state()
        if greedy:
            actions, log_probs, values = self._greedy_step(self._online_state.params, obs)
        else:
            self._rng_key, subkey = jax.random.split(self._rng_key)
            actions, log_probs, values = self._policy_step(self._online_state.params, obs, subkey)
        return np.asarray(actions), np.asarray(log_probs), np.asarray(values)

    def get_action(self, obs: Union[np.ndarray, jax.Array], greedy: bool = True):
        actions, *_ = self.act(obs, greedy)
        return actions

    def compute_loss(self, observations, actions, old_log_probs, advantages, returns) -> Tuple[jax.Array, Tuple]:
        self._require_state()
        return self._ppo_loss(self._online_state.params, jnp.asarray(observations), jnp.asarray(actions), jnp.asarray(old_log_probs),
                              jnp.asarray(advantages), jnp.asarray(returns), self._clip_eps, self._vf_coef, self._ent_coef,
                              float(self._normalize_advantages))

    def update_online_model(self, observations: np.ndarray, actions: np.ndarray, old_log_probs: np.ndarray, advantages: np.ndarray,
                            returns: np.ndarray) -> Dict[str, float]:
        """Perform one gradient step on a minibatch and return the loss terms."""
        if not self._ppo_initialized:
            raise RuntimeError("Initialize the PPO network for training before updating it")
        self._online_state, loss, (policy_loss, value_loss, entropy, approx_kl, clip_fraction) = self._train_step(
                self._online_state, jnp.asarray(observations), jnp.asarray(actions), jnp.asarray(old_log_probs), jnp.asarray(advantages),
                jnp.asarray(returns), self._clip_eps, self._vf_coef, self._ent_coef, float(self._normalize_advantages))
        return {'loss': float(loss), 'policy_loss': float(policy_loss), 'value_loss': float(value_loss), 'entropy': float(entropy),
                'approx_kl': float(approx_kl), 'clip_fraction': float(clip_fraction)}

    def train_epochs(self, data: Dict[str, np.ndarray], n_epochs: int, batch_size: int, rng_gen: Optional[np.random.Generator] = None) -> Dict[str, float]:
        """Run ``n_epochs`` passes over a rollout in shuffled minibatches; returns the mean of each loss term."""
        rng_gen = rng_gen if rng_gen is not None else np.random.default_rng()
        n_samples = len(data['actions'])
        batch_size = max(1, min(batch_size, n_samples))
        history = []
        for _ in range(n_epochs):
            indices = rng_gen.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                batch = indices[start:start + batch_size]
                history.append(self.update_online_model(data['observations'][batch], data['actions'][batch], data['log_probs'][batch],
                                                        data['advantages'][batch], data['returns'][batch]))
        return {key: float(np.mean([entry[key] for entry in history])) for key in history[0]} if history else {}

    ##############################
    ##   SAVE & LOAD UTILITIES  ##
    ##############################
    def save_checkpoint(self, model_dir: Path, epoch: int = 0) -> None:
        """Save the training state (parameters, optimizer and step) together with the PPO hyper-parameters."""
        if not self._ppo_initialized or self._learning_rate is None or self._observation_shape is None:
            raise RuntimeError("Initialize the PPO network for training before saving a checkpoint")
        payload = {
                'ppo_version': PPO_CHECKPOINT_VERSION,
                'online_state': np.frombuffer(flax.serialization.to_bytes(self._online_state), dtype=np.uint8),
                'learning_rate': self._learning_rate, 'observation_shape': np.asarray(self._observation_shape),
                'gamma': self._gamma, 'gae_lambda': self._gae_lambda, 'clip_eps': self._clip_eps, 'vf_coef': self._vf_coef,
                'ent_coef': self._ent_coef, 'max_grad_norm': self._max_grad_norm, 'normalize_advantages': int(self._normalize_advantages),
        }
        checkpoints.save_checkpoint(ckpt_dir=str(Path(model_dir).resolve()), target=payload, step=epoch, overwrite=True)

    def load_checkpoint(self, ckpt_dir: Path, logger: Optional[logging.Logger] = None, obs_shape: Optional[tuple] = None, epoch: int = -1) -> None:
        """Restore a PPO training checkpoint into an equivalent network architecture."""
        path = Path(ckpt_dir).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
        if path.is_file():
            raise ValueError(f"{path} is a file; PPO training checkpoints are directories (inference models use load_model)")
        resolved = str(path)
        if epoch < 0 and not path.name.startswith('checkpoint_'):
            resolved = checkpoints.latest_checkpoint(str(path))
        if resolved is None:
            raise FileNotFoundError(f"No checkpoint found in {path}")
        payload = checkpoints.restore_checkpoint(resolved, target=None, step=epoch if epoch >= 0 else None)
        if not isinstance(payload, dict) or int(payload.get('ppo_version', -1)) != PPO_CHECKPOINT_VERSION:
            raise ValueError(f"{path} is not a supported PPO training checkpoint")
        shape = tuple(int(x) for x in payload['observation_shape'])
        if obs_shape is not None and tuple(obs_shape) != shape:
            raise ValueError(f"Checkpoint observation shape {shape} does not match {obs_shape}")
        self._gamma, self._gae_lambda = float(payload['gamma']), float(payload['gae_lambda'])
        self._clip_eps, self._vf_coef, self._ent_coef = float(payload['clip_eps']), float(payload['vf_coef']), float(payload['ent_coef'])
        self._max_grad_norm, self._normalize_advantages = float(payload['max_grad_norm']), bool(int(payload['normalize_advantages']))
        learning_rate = float(payload['learning_rate'])
        params = self._network.init(jax.random.PRNGKey(201), jnp.zeros(shape, dtype=jnp.float32))
        template = TrainState.create(apply_fn=self._network.apply, params=params, tx=self._make_optimizer(learning_rate))
        restored = flax.serialization.from_bytes(template, np.asarray(payload['online_state'], dtype=np.uint8).tobytes())
        _check_parameter_shapes(params, restored.params)
        self._online_state = restored
        self._learning_rate, self._observation_shape = learning_rate, shape
        self._ppo_initialized = True
        if logger is not None:
            logger.info("Loaded PPO training checkpoint from %s", path)

    def create_checkpoint(self, model_dir: Path, epoch: int = 0) -> None:
        self.save_checkpoint(model_dir, epoch)

    def save_model(self, filename: str, model_dir: Path, logger: Optional[logging.Logger], use_logger: bool = True) -> None:
        """Save the inference parameters (actor and critic) to ``<model_dir>/<filename>.model``."""
        if self._online_state is None:
            raise RuntimeError("Initialize or load the PPO network before saving a model")
        if use_logger and logger is None:
            raise ValueError("A logger is required when use_logger is True")
        file_path = Path(model_dir) / (filename + '.model')
        with open(file_path, "wb") as f:
            f.write(flax.serialization.to_bytes(self._online_state.params))
        if use_logger:
            logger.info("Saved model parameters to file: %s", file_path)

    def load_model(self, filename: str, model_dir: Path, logger: Optional[logging.Logger], obs_shape: tuple, use_logger: bool = True) -> None:
        """
        Load inference parameters. ``obs_shape`` may be (0,) for dense networks to infer the input size from the file; with CNNs a
        (height, width, channels) shape is given a batch dimension. The loaded network is not ready for training until
        ``init_network_states`` is called.
        """
        if use_logger and logger is None:
            raise ValueError("A logger is required when use_logger is True")
        file_path = Path(model_dir) / filename
        if tuple(obs_shape) == (0,) and not self._cnn_layer:
            data = flax.serialization.msgpack_restore(file_path.read_bytes())
            variables = data['params'] if _is_legacy_model(data) else data
            first_layer = 'actor_dense_0' if self._num_layers > 0 else 'actor_out'
            obs_shape = (variables['params'][first_layer]['kernel'].shape[0],)
        elif self._cnn_layer and len(obs_shape) == 3:
            obs_shape = (1, *obs_shape)
        template = self._network.init(jax.random.PRNGKey(201), jnp.zeros(obs_shape, dtype=jnp.float32))
        params = load_model_parameters(file_path, template)
        self._online_state = TrainState.create(apply_fn=self._network.apply, params=params, tx=self._make_optimizer(0.0))
        self._ppo_initialized = False
        self._learning_rate, self._observation_shape = None, tuple(obs_shape)
        if use_logger:
            logger.info("Loaded model parameters from file: %s", file_path)

