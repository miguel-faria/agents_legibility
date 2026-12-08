#! /usr/bin/env python
import math
import warnings
import flax
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
import logging

from dl_algos.q_networks import QNetwork, DuelingQNetwork, CNNQNetwork, CNNDuelingQNetwork, MultiObsCNNDuelingQNetwork
from flax.training import checkpoints
from flax.training.train_state import TrainState
from typing import Callable, List, Union, Optional
from pathlib import Path
from termcolor import colored
from functools import partial
from jax import jit
from wandb import run

EPS_TYPE = {'linear': 1, 'exp': 2, 'log': 3, 'epoch': 4}


def _is_legacy_model(data) -> bool:
    return isinstance(data, dict) and {'step', 'params', 'opt_state'} <= data.keys()


def _check_parameter_shapes(template, params):
    expected_leaves = jax.tree_util.tree_leaves(template)
    actual_leaves = jax.tree_util.tree_leaves(params)
    if len(expected_leaves) != len(actual_leaves) or any(
        expected.shape != actual.shape for expected, actual in zip(expected_leaves, actual_leaves)
    ):
        raise ValueError("Model parameters do not match the network architecture or observation shape")


def load_model_parameters(file_path: Path, template):
    """Load inference parameters, accepting legacy TrainState files with a warning."""
    data = flax.serialization.msgpack_restore(file_path.read_bytes())
    if _is_legacy_model(data):
        warnings.warn(f"Loading legacy TrainState model {file_path}; resave it as an inference model.",
                      UserWarning, stacklevel=2)
        data = data['params']
    if not isinstance(data, dict) or 'params' not in data:
        raise ValueError(f"{file_path} is not a DQN inference model or legacy TrainState")
    params = flax.serialization.from_state_dict(template, data)
    _check_parameter_shapes(template, params)
    return params


class DQNetwork(object):

    _q_network: nn.Module
    _online_state: TrainState
    _target_state_params: flax.core.FrozenDict
    _gamma: float
    _use_ddqn: bool
    _cnn_layer: bool
    
    def __init__(self, action_dim: int, num_layers: int, act_function: Callable, layer_sizes: List[int], gamma: float, dueling_dqn: bool = False,
                 use_ddqn: bool = False, cnn_layer: bool = False, cnn_properties: List = None, ma_obs: bool = False, n_obs: int = 1):
        
        """
        Initializes a DQN
        
        :param action_dim:          number of actions of the agent, the DQN is agnostic to the semantic of each action
        :param num_layers:          number of layers for the q_network
        :param act_function:        activation function for the q_network
        :param layer_sizes:         number of neurons in each layer (list must have equal number of entries as the number of layers)
        :param gamma:               reward discount factor
        :param dueling_dqn:         flag denoting the use of a dueling architecture
        :param use_ddqn:            flag denoting the use of a double dqn variant
        :param cnn_layer:           flag denoting the use of a convolutional layer as the entry layer
        :param cnn_properties:      list of the properties for the convolutional layer (layer size, kernel size, pooling window size)
        
        """
        
        if ma_obs:
            if cnn_properties is None:
                n_conv_layers = 1
                cnn_size = 128
                cnn_kernel = (3, 3)
                pool_window = (2, 2)
            else:
                n_conv_layers = cnn_properties[0]
                cnn_size = cnn_properties[1]
                cnn_kernel = cnn_properties[2]
                pool_window = cnn_properties[3]
            self._q_network = MultiObsCNNDuelingQNetwork(action_dim=action_dim, num_obs=n_obs, num_linear_layers=num_layers, activation_function=act_function,
                                                         layer_sizes=layer_sizes.copy(), num_conv_layers=n_conv_layers, cnn_size=cnn_size, cnn_kernel=cnn_kernel,
                                                         pool_window=pool_window)
        else:
            if cnn_layer:
                if cnn_properties is None:
                    n_conv_layers = 1
                    cnn_size = [128]
                    cnn_kernel = [(3, 3)]
                    pool_window = [(2, 2)]
                else:
                    n_conv_layers = cnn_properties[0]
                    cnn_size = cnn_properties[1]
                    cnn_kernel = cnn_properties[2]
                    pool_window = cnn_properties[3]
                if dueling_dqn:
                    self._q_network = CNNDuelingQNetwork(action_dim=action_dim, num_linear_layers=num_layers, activation_function=act_function,
                                                         layer_sizes=layer_sizes.copy(), num_conv_layers=n_conv_layers, cnn_size=cnn_size, cnn_kernel=cnn_kernel,
                                                         pool_window=pool_window)
                else:
                    self._q_network = CNNQNetwork(action_dim=action_dim, num_linear_layers=num_layers, activation_function=act_function,
                                                  layer_sizes=layer_sizes.copy(), num_conv_layers=n_conv_layers, cnn_size=cnn_size, cnn_kernel=cnn_kernel,
                                                  pool_window=pool_window)
            else:
                if dueling_dqn:
                    self._q_network = DuelingQNetwork(action_dim=action_dim, num_layers=num_layers, activation_function=act_function,
                                                      layer_sizes=layer_sizes.copy())
                else:
                    self._q_network = QNetwork(action_dim=action_dim, num_layers=num_layers, activation_function=act_function, layer_sizes=layer_sizes.copy())
            
        self._gamma = gamma
        self._target_state_params = None
        self._online_state = None
        self._use_ddqn = use_ddqn
        self._cnn_layer = cnn_layer
        self._q_network.apply = jax.jit(self._q_network.apply)
        self._dqn_initialized = False
        self._learning_rate = None
        self._observation_shape = None

    #############################
    ##    GETTERS & SETTERS    ##
    #############################

    @property
    def q_network(self) -> nn.Module:
        return self._q_network
    
    @property
    def online_state(self) -> TrainState:
        return self._online_state
    
    @property
    def target_params(self) -> flax.core.FrozenDict:
        return self._target_state_params
    
    @property
    def gamma(self) -> float:
        return self._gamma
    
    @property
    def cnn_layer(self) -> bool:
        return self._cnn_layer
    
    @property
    def dqn_initialized(self) -> bool:
        return self._dqn_initialized
    
    @dqn_initialized.setter
    def dqn_initialized(self, new_val: bool) -> None:
        self._dqn_initialized = new_val
    
    @gamma.setter
    def gamma(self, new_gamma: float) -> None:
        self._gamma = new_gamma
        
    @target_params.setter
    def target_params(self, new_params: flax.core.FrozenDict) -> None:
        self._target_state_params = new_params
        
    @online_state.setter
    def online_state(self, new_state: TrainState) -> None:
        self._online_state = new_state

    #############################
    ##       CLASS UTILS       ##
    #############################
    def init_network_states(self, rng_seed: int, obs: np.ndarray, optim_learn_rate: float, file_path: Union[str, Path] = ''):
        key = jax.random.PRNGKey(rng_seed)
        key, q_key = jax.random.split(key, 2)
        if self._online_state is None or not self._dqn_initialized:
            template_params = self._q_network.init(q_key, obs)
            params = template_params if self._online_state is None else self._online_state.params
            _check_parameter_shapes(template_params, params)
            template = TrainState.create(apply_fn=self._q_network.apply, params=params,
                                         tx=optax.adam(learning_rate=optim_learn_rate))
            if file_path:
                file_path = Path(file_path)
                data = file_path.read_bytes()
                if _is_legacy_model(flax.serialization.msgpack_restore(data)):
                    warnings.warn(f"Loading legacy TrainState {file_path}; its target network is not saved.",
                                  UserWarning, stacklevel=2)
                    template = flax.serialization.from_bytes(template, data)
                else:
                    params = load_model_parameters(file_path, params)
                    template = template.replace(params=params)
                _check_parameter_shapes(template_params, template.params)
            self._online_state = template
            self._learning_rate = float(optim_learn_rate)
            self._observation_shape = tuple(obs.shape)
        if self._target_state_params is None:
            self._target_state_params = flax.core.freeze(self._online_state.params)
        
        self._dqn_initialized = True
    
    def compute_dqn_targets(self, dones: jnp.ndarray, next_observations: jnp.ndarray, rewards: jnp.ndarray,
                            target_state_params: flax.core.FrozenDict) -> Union[np.ndarray, jax.Array]:
        """Bellman targets with shape (batch, 1); rewards and dones may be given as (batch,) or (batch, 1)."""
        q_next_target = self._q_network.apply(target_state_params, next_observations)  # get target network q values
        q_next_target = jnp.max(q_next_target, axis=-1, keepdims=True)  # get best q_val for each obs
        return rewards.reshape(-1, 1) + (1 - dones.reshape(-1, 1)) * self._gamma * q_next_target  # compute Bellman equation

    def compute_ddqn_targets(self, dones: jnp.ndarray, next_observations: jnp.ndarray, rewards: jnp.ndarray,
                             target_state_params: flax.core.FrozenDict, online_state_params: flax.core.FrozenDict) -> Union[np.ndarray, jax.Array]:
        """Double DQN Bellman targets with shape (batch, 1); rewards and dones may be given as (batch,) or (batch, 1)."""
        q_next_target = self._q_network.apply(target_state_params, next_observations)  # get target network q values
        # DDQN the target network is used to evaluate how good the online network's predictions are
        q_next_online = self._q_network.apply(online_state_params, next_observations)  # get online network's prescribed actions
        online_acts = jnp.argmax(q_next_online, axis=-1, keepdims=True)
        q_next_target = jnp.take_along_axis(q_next_target, online_acts, axis=-1)  # get target's q values for prescribed actions
        return rewards.reshape(-1, 1) + (1 - dones.reshape(-1, 1)) * self._gamma * q_next_target  # compute Bellman equation

    def mse_loss(self, params: flax.core.FrozenDict, observations: Union[np.ndarray, jax.Array], actions: Union[np.ndarray, jax.Array],
                 next_q_value: Union[np.ndarray, jax.Array]):
        q = self._q_network.apply(params, observations)  # get online model's q_values
        q = jnp.take_along_axis(q, actions.reshape(-1, 1).astype(jnp.int32), axis=-1)
        assert q.shape == next_q_value.shape, 'Q-values %s and targets %s must have the same shape' % (q.shape, next_q_value.shape)
        return ((q - next_q_value) ** 2).mean(), q  # compute loss
    
    @partial(jit, static_argnums=(0,))
    def compute_dqn_loss(self, q_state: TrainState, target_state_params: flax.core.FrozenDict, observations: Union[np.ndarray, jax.Array],
                         actions: Union[np.ndarray, jax.Array], next_observations: Union[np.ndarray, jax.Array], rewards: Union[np.ndarray, jax.Array],
                         dones: Union[np.ndarray, jax.Array]):
        next_q_value = self.compute_dqn_targets(dones, next_observations, rewards, target_state_params)
        
        (loss_value, q_pred), grads = jax.value_and_grad(self.mse_loss, has_aux=True)(q_state.params, observations, actions, next_q_value)
        q_state = q_state.apply_gradients(grads=grads)
        return loss_value, q_pred, q_state
    
    @partial(jit, static_argnums=(0,))
    def compute_ddqn_loss(self, q_state: TrainState, target_state_params: flax.core.FrozenDict, observations: Union[np.ndarray, jax.Array],
                          actions: Union[np.ndarray, jax.Array], next_observations: Union[np.ndarray, jax.Array], rewards: Union[np.ndarray, jax.Array],
                          dones: Union[np.ndarray, jax.Array]):
        next_q_value = self.compute_ddqn_targets(dones, next_observations, rewards, target_state_params, q_state.params)
        
        (loss_value, q_pred), grads = jax.value_and_grad(self.mse_loss, has_aux=True)(q_state.params, observations, actions, next_q_value)
        q_state = q_state.apply_gradients(grads=grads)
        return loss_value, q_pred, q_state
    
    @staticmethod
    def eps_update(update_type: int, init_eps: float, end_eps: float, decay_rate: float, step: int, max_steps: int):
        if update_type == 1:
            return max(((end_eps - init_eps) / max_steps) * step / decay_rate + init_eps, end_eps)
        elif update_type == 2:
            return max(decay_rate ** step * init_eps, end_eps)
        elif update_type == 3:
            return max((1 / (1 + decay_rate * step)) * init_eps, end_eps)
        elif update_type == 4:
            return max((decay_rate * math.sqrt(step)) * init_eps, end_eps)
        else:
            print(colored('Unrecognized exploration decay type, defaulting to logarithmic decay', 'red'))
            return max((1 / (1 + decay_rate * step)) * init_eps, end_eps)

    def update_online_model(self, observations: jnp.ndarray, actions: jnp.ndarray, next_observations: jnp.ndarray, rewards: jnp.ndarray,
                            finished: jnp.ndarray) -> float:
        
        # perform a gradient-descent step
        if self._use_ddqn:
            td_loss, q_val, self._online_state = self.compute_ddqn_loss(self._online_state, self._target_state_params, observations, actions,
                                                                        next_observations, rewards, finished)
        else:
            td_loss, q_val, self._online_state = self.compute_dqn_loss(self._online_state, self._target_state_params, observations, actions,
                                                                       next_observations, rewards, finished)
        
        return float(td_loss)
    
    def update_target_model(self, tau: float):
        update_target_state_params = optax.incremental_update(self._online_state.params, self._target_state_params.unfreeze(), tau)
        self._target_state_params = flax.core.freeze(update_target_state_params)
    
    def get_action(self, obs):
        q_values = self._q_network.apply(self._q_network.variables, obs)
        actions = q_values.argmax()
        return jax.device_get(actions)
    
    def save_checkpoint(self, model_dir: Path, epoch: int = 0) -> None:
        """Save the online training state, target parameters and optimizer configuration."""
        if not self._dqn_initialized or self._learning_rate is None or self._observation_shape is None:
            raise RuntimeError("Initialize the DQN for training before saving a checkpoint")
        payload = {
            'version': 1, 'online_state': np.frombuffer(flax.serialization.to_bytes(self._online_state), dtype=np.uint8),
            'target_params': self._target_state_params,
            'learning_rate': self._learning_rate, 'observation_shape': np.asarray(self._observation_shape),
            'gamma': self._gamma, 'use_ddqn': self._use_ddqn,
        }
        checkpoints.save_checkpoint(ckpt_dir=str(Path(model_dir).resolve()), target=payload, step=epoch, overwrite=True)

    def create_checkpoint(self, model_dir: Path, epoch: int = 0) -> None:
        self.save_checkpoint(model_dir, epoch)

    def load_checkpoint(self, ckpt_file: Path, logger: Optional[logging.Logger] = None,
                        obs_shape: Optional[tuple] = None, epoch: int = -1,
                        learning_rate: Optional[float] = None) -> None:
        """Restore a DQN training checkpoint into an equivalent network architecture."""
        path = Path(ckpt_file).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
        if path.is_file() and path.suffix == '.model':
            if obs_shape is None or learning_rate is None:
                raise ValueError("Legacy training models require an observation shape and learning rate")
            data = path.read_bytes()
            if not _is_legacy_model(flax.serialization.msgpack_restore(data)):
                raise ValueError(f"{path} contains inference parameters, not a training checkpoint")
            params = self._q_network.init(jax.random.PRNGKey(201), jnp.zeros(obs_shape, dtype=jnp.float32))
            template = TrainState.create(apply_fn=self._q_network.apply, params=params,
                                         tx=optax.adam(learning_rate=learning_rate))
            restored = flax.serialization.from_bytes(template, data)
            _check_parameter_shapes(params, restored.params)
            warnings.warn(f"Loading legacy TrainState {path}; its target network is not saved.",
                          UserWarning, stacklevel=2)
            self._online_state = restored
            self._target_state_params = flax.core.freeze(restored.params)
            self._dqn_initialized = True
            self._learning_rate, self._observation_shape = float(learning_rate), tuple(obs_shape)
            if logger is not None:
                logger.warning("Legacy model %s has no saved target network; initialized it from the online model", path)
            return
        if epoch >= 0 and not path.is_dir():
            raise ValueError("A checkpoint directory is required when specifying an epoch")
        resolved = str(path)
        if path.is_dir() and epoch < 0 and not path.name.startswith('checkpoint_'):
            resolved = checkpoints.latest_checkpoint(str(path))
        if resolved is None:
            raise FileNotFoundError(f"No checkpoint found in {path}")
        payload = checkpoints.restore_checkpoint(resolved, target=None, step=epoch if epoch >= 0 else None)
        if not isinstance(payload, dict) or payload.get('version') != 1:
            raise ValueError(f"{path} is not a supported DQN training checkpoint")
        shape = tuple(int(x) for x in payload['observation_shape'])
        if obs_shape is not None and tuple(obs_shape) != shape:
            raise ValueError(f"Checkpoint observation shape {shape} does not match {obs_shape}")
        learning_rate = float(payload['learning_rate'])
        params = self._q_network.init(jax.random.PRNGKey(201), jnp.zeros(shape, dtype=jnp.float32))
        template = TrainState.create(apply_fn=self._q_network.apply, params=params,
                                     tx=optax.adam(learning_rate=learning_rate))
        restored = flax.serialization.from_bytes(template, np.asarray(payload['online_state'], dtype=np.uint8).tobytes())
        target = flax.serialization.from_state_dict(flax.core.freeze(params), payload['target_params'])
        _check_parameter_shapes(params, restored.params)
        _check_parameter_shapes(params, target)
        self._online_state = restored
        self._target_state_params = target
        self._learning_rate, self._observation_shape = learning_rate, shape
        self._gamma, self._use_ddqn = float(payload['gamma']), bool(payload['use_ddqn'])
        self._dqn_initialized = True
        if logger is not None:
            logger.info("Loaded DQN training checkpoint from %s", path)

    def save_model(self, filename: str, model_dir: Path, logger: Optional[logging.Logger], use_logger: bool = True) -> None:
        if self._online_state is None:
            raise RuntimeError("Initialize or load the DQN before saving a model")
        if use_logger and logger is None:
            raise ValueError("A logger is required when use_logger is True")
        file_path = model_dir / (filename + '.model')
        with open(file_path, "wb") as f:
            f.write(flax.serialization.to_bytes(self._online_state.params))
        if use_logger:
            logger.info("Saved model parameters to file: %s", file_path)
    
    def load_model(self, filename: str, model_dir: Path, logger: Optional[logging.Logger], obs_shape: tuple, use_logger: bool = True) -> None:
        if use_logger and logger is None:
            raise ValueError("A logger is required when use_logger is True")
        file_path = model_dir / filename
        if obs_shape == (0,) and not self._cnn_layer:
            data = flax.serialization.msgpack_restore(file_path.read_bytes())
            variables = data['params'] if _is_legacy_model(data) else data
            obs_shape = (variables['params']['Dense_0']['kernel'].shape[0],)
        elif self._cnn_layer and len(obs_shape) == 3:
            obs_shape = (1, *obs_shape)
        template = self._q_network.init(jax.random.PRNGKey(201), jnp.empty(obs_shape, dtype=jnp.float32))
        params = load_model_parameters(file_path, template)
        _check_parameter_shapes(template, params)
        self._online_state = TrainState.create(apply_fn=self._q_network.apply, params=params, tx=optax.adam(0.0))
        self._target_state_params = None
        self._dqn_initialized = False
        self._learning_rate, self._observation_shape = None, tuple(obs_shape)
        if use_logger:
            logger.info("Loaded model parameters from file: %s", file_path)

    def load_model_legacy(self, filename: str, model_dir: Path, logger: Optional[logging.Logger], obs_shape: tuple, use_logger: bool = True) -> None:
        file_path = model_dir / filename
        if use_logger:
            if logger is None:
                raise ValueError("A logger is required when use_logger is True")
            logger.info("Loading model state from file: %s", file_path)
        template = TrainState.create(apply_fn=self._q_network.apply,
                                     params=self._q_network.init(jax.random.PRNGKey(201), jnp.empty(obs_shape, dtype=jnp.float32)),
                                     tx=optax.adam(learning_rate=0.0))
        with open(file_path, "rb") as f:
            self._online_state = flax.serialization.from_bytes(template, f.read())
        if use_logger:
            logger.info("Loaded model state from file: %s", file_path)
