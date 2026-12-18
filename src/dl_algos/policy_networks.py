#! /usr/bin/env python

import functools
import flax.linen as nn
import jax.numpy as jnp
import numpy as np

from typing import Callable, List, Optional, Sequence, Tuple


def _hidden_init():
	return nn.initializers.orthogonal(np.sqrt(2))


class ActorCriticNetwork(nn.Module):
	"""
	Actor-critic network for discrete actions with separate MLP actor and critic.

	Accepts unbatched (obs_dim,) or batched (..., obs_dim) inputs and returns the action logits (..., action_dim)
	and the state value (...).
	"""
	action_dim: int
	num_layers: int
	layer_sizes: List[int]
	activation_function: Callable

	@nn.compact
	def __call__(self, x_orig: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
		x = jnp.asarray(x_orig, dtype=jnp.float32)
		actor = x
		critic = x
		for i in range(self.num_layers):
			actor = self.activation_function(nn.Dense(self.layer_sizes[i], kernel_init=_hidden_init(), name='actor_dense_%d' % i)(actor))
			critic = self.activation_function(nn.Dense(self.layer_sizes[i], kernel_init=_hidden_init(), name='critic_dense_%d' % i)(critic))
		logits = nn.Dense(self.action_dim, kernel_init=nn.initializers.orthogonal(0.01), name='actor_out')(actor)
		value = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0), name='critic_out')(critic)
		return logits, value.squeeze(-1)


class CNNActorCriticNetwork(nn.Module):
	"""
	Actor-critic network with a shared convolutional torso, following the layout of CNNQNetwork.

	Inputs must be batched (batch, height, width, channels); returns logits (batch, action_dim) and values (batch,).
	"""
	action_dim: int
	num_linear_layers: int
	layer_sizes: List[int]
	activation_function: Callable
	num_conv_layers: int
	cnn_size: List[int]
	cnn_kernel: List[Tuple[int]]
	pool_window: List[Tuple[int]]

	@nn.compact
	def __call__(self, x_orig: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
		x = jnp.asarray(x_orig, dtype=jnp.float32)
		for i in range(self.num_conv_layers):
			x = self.activation_function(nn.Conv(self.cnn_size[i], kernel_size=self.cnn_kernel[i], padding='SAME', kernel_init=_hidden_init(),
			                                     name='conv_%d' % i)(x))
			x = nn.max_pool(x, window_shape=self.pool_window[i], padding='VALID')
		x = x.reshape((x.shape[0], -1))
		actor = x
		critic = x
		for i in range(self.num_linear_layers):
			actor = self.activation_function(nn.Dense(self.layer_sizes[i], kernel_init=_hidden_init(), name='actor_dense_%d' % i)(actor))
			critic = self.activation_function(nn.Dense(self.layer_sizes[i], kernel_init=_hidden_init(), name='critic_dense_%d' % i)(critic))
		logits = nn.Dense(self.action_dim, kernel_init=nn.initializers.orthogonal(0.01), name='actor_out')(actor)
		value = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0), name='critic_out')(critic)
		return logits, value.squeeze(-1)


#########################
### MAPPO NETWORKS ###
#########################
class FeatureTorso(nn.Module):
	"""
	Shared feature extractor of the MAPPO actor and critic: convolutions over channels-first grids (batch, channels, rows, cols)
	when cnn_properties = (n_conv_layers, cnn_size, cnn_kernel, pool_window) is given, else a flattened vector, followed by
	num_layers dense layers. Optional extras (batch, n_extras) are concatenated before the dense layers.
	"""
	num_layers: int
	layer_sizes: Sequence[int]
	activation_function: Callable
	cnn_properties: Optional[Tuple] = None

	@nn.compact
	def __call__(self, x_orig: jnp.ndarray, extras: Optional[jnp.ndarray] = None) -> jnp.ndarray:
		x = jnp.asarray(x_orig, dtype=jnp.float32)
		if self.cnn_properties is not None:
			n_conv, cnn_size, cnn_kernel, pool_window = self.cnn_properties
			x = jnp.moveaxis(x, 1, -1)
			for i in range(n_conv):
				x = self.activation_function(nn.Conv(cnn_size[i], kernel_size=tuple(cnn_kernel[i]), padding='SAME', kernel_init=_hidden_init(),
				                                     name='conv_%d' % i)(x))
				x = nn.max_pool(x, window_shape=tuple(pool_window[i]), padding='VALID')
		x = x.reshape((x.shape[0], -1))
		if extras is not None:
			x = jnp.concatenate([x, jnp.asarray(extras, dtype=jnp.float32)], axis=-1)
		for i in range(self.num_layers):
			x = self.activation_function(nn.Dense(self.layer_sizes[i], kernel_init=_hidden_init(), name='dense_%d' % i)(x))
		return x


class ScannedGRU(nn.Module):
	"""GRU scanned over the leading (time) axis; the hidden state is zeroed before the inputs whose reset flag is set."""
	hidden_size: int

	@functools.partial(nn.scan, variable_broadcast='params', in_axes=0, out_axes=0, split_rngs={'params': False})
	@nn.compact
	def __call__(self, carry: jnp.ndarray, inputs: Tuple[jnp.ndarray, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
		x, resets = inputs
		carry = jnp.where(resets[:, None], jnp.zeros_like(carry), carry)
		carry, y = nn.GRUCell(features=self.hidden_size, name='gru_cell')(carry, x)
		return carry, y


class RecurrentActorNetwork(nn.Module):
	"""
	MAPPO actor for discrete actions: FeatureTorso, then a GRU when gru_size > 0 (feed-forward otherwise), then the action logits.

	Call with hidden (batch, max(gru_size, 1)), observations (time, batch, *obs_shape) and reset flags (time, batch); returns the
	final hidden state (unchanged without GRU) and the logits (time, batch, action_dim).
	"""
	action_dim: int
	num_layers: int
	layer_sizes: Sequence[int]
	activation_function: Callable
	gru_size: int = 0
	cnn_properties: Optional[Tuple] = None

	@property
	def hidden_size(self) -> int:
		return max(self.gru_size, 1)

	@nn.compact
	def __call__(self, hidden: jnp.ndarray, obs: jnp.ndarray, resets: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
		n_time, n_batch = obs.shape[:2]
		x = FeatureTorso(self.num_layers, self.layer_sizes, self.activation_function, self.cnn_properties, name='torso')(
				obs.reshape((n_time * n_batch, *obs.shape[2:])))
		x = x.reshape((n_time, n_batch, -1))
		if self.gru_size > 0:
			hidden, x = ScannedGRU(self.gru_size, name='gru')(hidden, (x, resets))
		logits = nn.Dense(self.action_dim, kernel_init=nn.initializers.orthogonal(0.01), name='actor_out')(x)
		return hidden, logits


class CentralCriticNetwork(nn.Module):
	"""MAPPO centralised critic: state (batch, *state_shape) and extras (batch, n_extras) -> value (batch,)."""
	num_layers: int
	layer_sizes: Sequence[int]
	activation_function: Callable
	cnn_properties: Optional[Tuple] = None

	@nn.compact
	def __call__(self, state: jnp.ndarray, extras: jnp.ndarray) -> jnp.ndarray:
		x = FeatureTorso(self.num_layers, self.layer_sizes, self.activation_function, self.cnn_properties, name='torso')(state, extras)
		return nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0), name='critic_out')(x).squeeze(-1)
