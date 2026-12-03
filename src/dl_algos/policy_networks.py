#! /usr/bin/env python

import flax.linen as nn
import jax.numpy as jnp
import numpy as np

from typing import Callable, List, Tuple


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
