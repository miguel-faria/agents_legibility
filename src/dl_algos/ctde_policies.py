from __future__ import annotations

from typing import Optional, Sequence, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

from .dqn import DQNetwork
from .maal import MAALTransition


class LocalActorNetwork(nn.Module):
    action_dim: int
    hidden_sizes: tuple[int, ...]

    @nn.compact
    def __call__(self, observation):
        x = jnp.asarray(observation, dtype=jnp.float32)
        for index, width in enumerate(self.hidden_sizes):
            x = nn.tanh(nn.Dense(width, name=f"hidden_{index}")(x))
        return nn.Dense(self.action_dim, name="logits")(x)


class _CentralCritic(nn.Module):
    hidden_sizes: tuple[int, ...]

    @nn.compact
    def __call__(self, joint_observation):
        x = jnp.asarray(joint_observation, dtype=jnp.float32)
        for width in self.hidden_sizes:
            x = nn.tanh(nn.Dense(width)(x))
        return nn.Dense(1)(x).squeeze(-1)


class LocalDiscretePolicy:
    """Inference-only wrapper for a saved Flax discrete-action network."""

    def __init__(
        self, network, params, action_dim: int, input_size: int, policy: str,
    ):
        self.network = network
        self.params = params
        self.action_dim = action_dim
        self.input_size = input_size
        self.policy = policy

    def act(
        self,
        observation,
        deterministic: bool = True,
        seed: Optional[int] = None,
        epsilon: float = 0.0,
    ) -> int:
        observation = np.asarray(observation, dtype=np.float32).reshape(-1)
        if observation.size != self.input_size:
            raise ValueError(
                f"Expected observation size {self.input_size}, got {observation.size}"
            )
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")
        rng = np.random.default_rng(seed)
        if self.policy == "dqn" and epsilon and rng.random() < epsilon:
            return int(rng.integers(self.action_dim))
        outputs = cast(
            jax.Array,
            self.network.apply(self.params, jnp.asarray(observation)),
        )
        if deterministic:
            return int(jnp.argmax(outputs))
        if seed is None:
            raise ValueError("A seed is required for stochastic actor inference")
        return int(jax.random.categorical(jax.random.PRNGKey(seed), outputs))


class DQNPolicy:
    """Per-agent DQN actors trained from centralized joint-episode transitions."""

    def __init__(
        self,
        n_agents: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (64, 64),
        gamma: float = 0.99,
        learning_rate: float = 1e-3,
        batch_size: int = 32,
        updates_per_episode: int = 1,
        epsilon: float = 0.1,
        tau: float = 1.0,
        seed: int = 0,
        **_kwargs,
    ):
        if n_agents < 1 or action_dim < 1:
            raise ValueError("n_agents and action_dim must be positive")
        if batch_size < 1 or updates_per_episode < 1:
            raise ValueError("batch_size and updates_per_episode must be positive")
        if not 0 <= epsilon <= 1 or not 0 <= tau <= 1:
            raise ValueError("epsilon and tau must be in [0, 1]")
        self.n_agents = n_agents
        self.action_dim = action_dim
        self.hidden_sizes = tuple(hidden_sizes)
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.updates_per_episode = updates_per_episode
        self.epsilon = epsilon
        self.tau = tau
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self.networks: list[DQNetwork] = []
        self.input_size: Optional[int] = None
        self.update_count = 0

    def ensure_input_size(self, input_size: int) -> None:
        if self.input_size is not None:
            if self.input_size != input_size:
                raise ValueError("Policy input size cannot change after initialization")
            return
        self.input_size = input_size
        self.networks = []
        for agent_id in range(self.n_agents):
            network = DQNetwork(
                action_dim=self.action_dim,
                num_layers=len(self.hidden_sizes),
                act_function=jnp.tanh,
                layer_sizes=list(self.hidden_sizes),
                gamma=self.gamma,
            )
            network.init_network_states(
                self._seed + agent_id,
                np.zeros((input_size,), dtype=np.float32),
                self.learning_rate,
            )
            self.networks.append(network)

    def _values(self, agent_id: int, observation: np.ndarray) -> np.ndarray:
        self.ensure_input_size(np.asarray(observation).size)
        values = self.networks[agent_id].q_network.apply(
            self.networks[agent_id].online_state.params,
            jnp.asarray(observation, dtype=jnp.float32).reshape(-1),
        )
        return np.asarray(values)

    def act_agent(
        self,
        agent_id: int,
        observation: np.ndarray,
        deterministic: bool = True,
        seed: Optional[int] = None,
    ) -> int:
        if not deterministic:
            rng = self._rng if seed is None else np.random.default_rng(seed)
            if rng.random() < self.epsilon:
                return int(rng.integers(self.action_dim))
        return int(np.argmax(self._values(agent_id, observation)))

    def act_joint(self, observations, deterministic: bool = False):
        actions = np.asarray([
            self.act_agent(i, observation, deterministic=deterministic)
            for i, observation in enumerate(observations)
        ], dtype=np.int32)
        return actions, None

    def learn_episode(self, transitions: Sequence[MAALTransition]) -> None:
        if not transitions or not self.networks:
            return
        batch_count = min(self.batch_size, len(transitions))
        for _ in range(self.updates_per_episode):
            selected = self._rng.choice(
                len(transitions), size=batch_count, replace=False
            )
            samples = [transitions[int(index)] for index in selected]
            observations = jnp.asarray(np.stack([sample.observations for sample in samples]))
            actions = jnp.asarray(np.stack([sample.actions for sample in samples]), dtype=jnp.int32)
            rewards = jnp.asarray(np.stack([sample.rewards for sample in samples]), dtype=jnp.float32)
            next_observations = jnp.asarray(
                np.stack([sample.next_observations for sample in samples])
            )
            dones = jnp.asarray([sample.terminated for sample in samples], dtype=jnp.float32)
            networks = self.networks
            online_params = tuple(network.online_state.params for network in networks)
            target_params = tuple(network.target_params for network in networks)

            def joint_loss(params):
                chosen_values = []
                next_values = []
                for agent_id, network in enumerate(networks):
                    q_values = cast(
                        jax.Array,
                        network.q_network.apply(
                            params[agent_id], observations[:, agent_id, :]
                        ),
                    )
                    chosen_values.append(jnp.take_along_axis(
                        q_values, actions[:, agent_id, None], axis=-1
                    )[:, 0])
                    target_q = cast(
                        jax.Array,
                        network.q_network.apply(
                            target_params[agent_id], next_observations[:, agent_id, :]
                        ),
                    )
                    next_values.append(jnp.max(target_q, axis=-1))
                joint_q = jnp.stack(chosen_values, axis=0).sum(axis=0)
                joint_next_q = jnp.stack(next_values, axis=0).sum(axis=0)
                targets = rewards.sum(axis=-1) + (1.0 - dones) * networks[0].gamma * joint_next_q
                return jnp.mean((joint_q - targets) ** 2)

            gradients = jax.grad(joint_loss)(online_params)
            for network, gradient in zip(networks, gradients):
                network.online_state = network.online_state.apply_gradients(grads=gradient)
                network.update_target_model(self.tau)
            self.update_count += 1

    def export_actor(self, agent_id: int):
        if not 0 <= agent_id < self.n_agents:
            raise IndexError("agent_id is out of range")
        if self.input_size is None:
            raise RuntimeError("Initialize the policy before exporting an actor")
        network = self.networks[agent_id]
        return LocalDiscretePolicy(
            network.q_network,
            network.online_state.params,
            self.action_dim,
            self.input_size,
            "dqn",
        )


class PPOPolicy:
    """Parameter-independent actors with a shared centralized PPO critic."""

    def __init__(
        self,
        n_agents: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (64, 64),
        gamma: float = 0.99,
        learning_rate: float = 3e-4,
        ppo_epochs: int = 4,
        batch_size: int = 64,
        clip_eps: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        normalize_advantages: bool = False,
        seed: int = 0,
        **_kwargs,
    ):
        if n_agents < 1 or action_dim < 1:
            raise ValueError("n_agents and action_dim must be positive")
        if ppo_epochs < 1 or batch_size < 1:
            raise ValueError("ppo_epochs and batch_size must be positive")
        self.n_agents = n_agents
        self.action_dim = action_dim
        self.hidden_sizes = tuple(hidden_sizes)
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.clip_eps = clip_eps
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.normalize_advantages = normalize_advantages
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._key = jax.random.PRNGKey(seed)
        self.input_size: Optional[int] = None
        self.actors = [LocalActorNetwork(action_dim, self.hidden_sizes) for _ in range(n_agents)]
        self.critic = _CentralCritic(self.hidden_sizes)
        self.state: Optional[TrainState] = None
        self.update_count = 0
        self.last_log_probs: Optional[np.ndarray] = None
        self.last_values: Optional[np.ndarray] = None

    def ensure_input_size(self, input_size: int) -> None:
        if self.input_size is not None:
            if self.input_size != input_size:
                raise ValueError("Policy input size cannot change after initialization")
            return
        self.input_size = input_size
        self._key, *keys = jax.random.split(self._key, self.n_agents + 2)
        actor_params = tuple(
            actor.init(key, jnp.zeros((input_size,), dtype=jnp.float32))
            for actor, key in zip(self.actors, keys[:self.n_agents])
        )
        critic_params = self.critic.init(
            keys[-1], jnp.zeros((self.n_agents * input_size,), dtype=jnp.float32)
        )
        self.state = TrainState.create(
            apply_fn=None,
            params={"actors": actor_params, "critic": critic_params},
            tx=optax.adam(self.learning_rate),
        )

    def _require_initialized(self) -> TrainState:
        if self.state is None:
            raise RuntimeError("Initialize the policy with ensure_input_size before use")
        return self.state

    def _joint_value(self, params, observations) -> jax.Array:
        flat = jnp.asarray(observations, dtype=jnp.float32).reshape(-1)
        return cast(jax.Array, self.critic.apply(params["critic"], flat))

    def act_agent(self, agent_id: int, observation, deterministic: bool = True) -> int:
        self.ensure_input_size(np.asarray(observation).size)
        state = self._require_initialized()
        logits = cast(
            jax.Array,
            self.actors[agent_id].apply(
                state.params["actors"][agent_id],
                jnp.asarray(observation, dtype=jnp.float32).reshape(-1),
            ),
        )
        if deterministic:
            return int(jnp.argmax(logits))
        self._key, action_key = jax.random.split(self._key)
        return int(jax.random.categorical(action_key, logits))

    def act_joint(self, observations, deterministic: bool = False):
        observations = np.asarray(observations, dtype=np.float32)
        self.ensure_input_size(observations.shape[-1])
        state = self._require_initialized()
        logits = jnp.stack([
            cast(jax.Array, actor.apply(params, jnp.asarray(observation)))
            for actor, params, observation in zip(
                self.actors, state.params["actors"], observations
            )
        ])
        self._key, action_key = jax.random.split(self._key)
        actions = (
            jnp.argmax(logits, axis=-1)
            if deterministic else jax.random.categorical(action_key, logits, axis=-1)
        )
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        chosen_log_probs = jnp.take_along_axis(
            log_probs, jnp.expand_dims(actions, axis=-1), axis=-1
        )[:, 0]
        value = self._joint_value(state.params, observations)
        self.last_log_probs = np.asarray(chosen_log_probs)
        self.last_values = np.full(self.n_agents, float(value), dtype=np.float32)
        return np.asarray(actions), np.asarray(jax.nn.softmax(logits, axis=-1))

    def _loss(self, params, observations, actions, old_log_probs, advantages, returns):
        logits = jnp.stack([
            cast(
                jax.Array,
                actor.apply(params["actors"][agent_id], observations[:, agent_id, :]),
            )
            for agent_id, actor in enumerate(self.actors)
        ], axis=1)
        values = jax.vmap(lambda obs: self._joint_value(params, obs))(observations)
        all_log_probs = jax.nn.log_softmax(logits, axis=-1)
        chosen = jnp.take_along_axis(
            all_log_probs, jnp.expand_dims(actions, axis=-1), axis=-1
        )[..., 0]
        ratio = jnp.exp(chosen - old_log_probs)
        advantages = jnp.asarray(advantages)
        if self.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        policy_loss = -jnp.minimum(
            ratio * advantages,
            jnp.clip(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages,
        ).mean()
        value_loss = ((values[:, None] - returns) ** 2).mean()
        entropy = -(jnp.exp(all_log_probs) * all_log_probs).sum(axis=-1).mean()
        return policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

    def learn_episode(self, transitions: Sequence[MAALTransition]) -> None:
        if not transitions:
            return
        state = self._require_initialized()
        observations = np.stack([t.observations for t in transitions]).astype(np.float32)
        actions = np.stack([t.actions for t in transitions]).astype(np.int32)
        old_log_probs = []
        returns = np.zeros((len(transitions), self.n_agents), dtype=np.float32)
        bootstrap = 0.0
        for index in reversed(range(len(transitions))):
            transition = transitions[index]
            if transition.terminated:
                next_return = 0.0
            elif index == len(transitions) - 1:
                next_return = float(self._joint_value(
                    state.params, transition.next_observations
                ))
            else:
                next_return = bootstrap
            team_reward = float(np.mean(transition.rewards))
            bootstrap = team_reward + self.gamma * next_return
            returns[index] = bootstrap
        for transition, obs in zip(transitions, observations):
            if transition.log_probs is not None:
                old_log_probs.append(transition.log_probs)
            else:
                logits = jnp.stack([
                    cast(jax.Array, actor.apply(params, jnp.asarray(agent_obs)))
                    for actor, params, agent_obs in zip(
                        self.actors, state.params["actors"], obs
                    )
                ])
                old_log_probs.append(np.asarray(jnp.take_along_axis(
                    jax.nn.log_softmax(logits, axis=-1),
                    jnp.expand_dims(jnp.asarray(transition.actions), axis=-1),
                    axis=-1,
                )[:, 0]))
        old_log_probs = np.asarray(old_log_probs, dtype=np.float32)
        values = np.asarray([
            float(self._joint_value(state.params, obs)) for obs in observations
        ], dtype=np.float32)
        advantages = returns - values[:, None]

        for _ in range(self.ppo_epochs):
            indices = self._rng.permutation(len(transitions))
            for start in range(0, len(transitions), self.batch_size):
                batch = indices[start:start + self.batch_size]

                def loss_fn(params):
                    return self._loss(
                        params,
                        jnp.asarray(observations[batch]),
                        jnp.asarray(actions[batch]),
                        jnp.asarray(old_log_probs[batch]),
                        jnp.asarray(advantages[batch]),
                        jnp.asarray(returns[batch]),
                    )

                state = state.apply_gradients(grads=jax.grad(loss_fn)(state.params))
        self.state = state
        self.update_count += 1

    def export_actor(self, agent_id: int):
        if not 0 <= agent_id < self.n_agents:
            raise IndexError("agent_id is out of range")
        state = self._require_initialized()
        if self.input_size is None:
            raise RuntimeError("Initialize the policy before exporting an actor")
        return LocalDiscretePolicy(
            self.actors[agent_id],
            state.params["actors"][agent_id],
            self.action_dim,
            self.input_size,
            "ppo",
        )
