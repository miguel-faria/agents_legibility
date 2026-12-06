from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState


class BeliefInference(Protocol):
    def update(
        self, prior: np.ndarray, observation: object, action: object,
        observer_id: int, subject_id: int,
    ) -> np.ndarray: ...

    def reset(self) -> None: ...


class DecisionPolicy(Protocol):
    def ensure_input_size(self, input_size: int) -> None: ...

    def act_agent(self, agent_id: int, observation: np.ndarray, deterministic: bool = True) -> int: ...

    def act_joint(
        self, observations: np.ndarray, deterministic: bool = False,
    ) -> tuple[np.ndarray, object]: ...

    def learn_episode(self, transitions: Sequence[MAALTransition]) -> None: ...

    def export_actor(self, agent_id: int): ...


class BayesianInference:
    """Bayesian goal inference from a configurable behavior-likelihood function."""

    def __init__(self, likelihood_fn: Callable[[object, object, int, int], Sequence[float]]):
        self.likelihood_fn = likelihood_fn

    def update(
        self, prior: np.ndarray, observation: object, action: object,
        observer_id: int, subject_id: int,
    ) -> np.ndarray:
        prior = np.asarray(prior, dtype=np.float64)
        likelihood = np.asarray(
            self.likelihood_fn(observation, action, observer_id, subject_id),
            dtype=np.float64,
        )
        if prior.ndim != 1 or likelihood.shape != prior.shape:
            raise ValueError("Prior and likelihood must be equal-length goal distributions")
        if (not np.all(np.isfinite(prior)) or not np.all(np.isfinite(likelihood))
                or np.any(prior < 0) or np.any(likelihood < 0)):
            raise ValueError("Prior and likelihood must contain finite non-negative values")
        prior_total = prior.sum()
        posterior = prior * likelihood
        evidence = posterior.sum()
        if prior_total <= 0 or evidence <= 0:
            raise ValueError("Bayesian update has zero prior mass or impossible evidence")
        return posterior / evidence

    def reset(self) -> None:
        return None


class GoalLSTM(nn.Module):
    input_size: int
    hidden_size: int
    n_goals: int

    @nn.compact
    def __call__(self, sequence: jax.Array) -> jax.Array:
        sequence = jnp.asarray(sequence, dtype=jnp.float32)
        if sequence.ndim == 2:
            sequence = sequence[None, ...]
        encoded = nn.RNN(
            nn.LSTMCell(features=self.hidden_size), return_carry=False
        )(sequence)
        return nn.Dense(self.n_goals)(jnp.asarray(encoded)[:, -1, :])


class RNNInference:
    """Recurrent, supervised goal inference over each observer-subject history."""

    def __init__(
        self,
        model: GoalLSTM,
        feature_fn: Callable[[object, object, int, int], Sequence[float]],
        seed: int = 0,
        learning_rate: float = 1e-3,
        optimizer: Optional[optax.GradientTransformation] = None,
    ):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        self.model = model
        self.feature_fn = feature_fn
        self.learning_rate = learning_rate
        self.optimizer = optimizer or optax.adam(learning_rate)
        self._key = jax.random.PRNGKey(seed)
        self._state: Optional[TrainState] = None
        self.histories: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)

    def _require_state(self) -> TrainState:
        if self._state is None:
            raise RuntimeError("Initialize the inference model before use")
        return self._state

    def _ensure_state(self, input_size: int) -> None:
        if self._state is not None:
            return
        if input_size != self.model.input_size:
            raise ValueError(
                f"Inference feature size {input_size} does not match model input_size "
                f"{self.model.input_size}"
            )
        self._key, init_key = jax.random.split(self._key)
        variables = self.model.init(init_key, jnp.zeros((1, 1, input_size), dtype=jnp.float32))
        self._state = TrainState.create(
            apply_fn=self.model.apply,
            params=variables,
            tx=self.optimizer,
        )

    def update(
        self, prior: np.ndarray, observation: object, action: object,
        observer_id: int, subject_id: int,
    ) -> np.ndarray:
        features = np.asarray(
            self.feature_fn(observation, action, observer_id, subject_id),
            dtype=np.float32,
        ).reshape(-1)
        self._ensure_state(features.size)
        prior = np.asarray(prior, dtype=np.float64)
        if (prior.shape != (self.model.n_goals,) or not np.all(np.isfinite(prior))
                or np.any(prior < 0) or prior.sum() <= 0):
            raise ValueError("prior must be a valid goal distribution")
        history = self.histories[(observer_id, subject_id)]
        history.append(features)
        sequence = jnp.asarray(np.stack(history)[None, ...])
        logits = jnp.asarray(self.model.apply(self._require_state().params, sequence))[0]
        return np.asarray(jax.nn.softmax(logits), dtype=np.float32)

    def train_batch(
        self, sequences: Sequence[np.ndarray], labels: Sequence[int],
    ) -> float:
        if len(sequences) != len(labels) or len(sequences) == 0:
            raise ValueError("sequences and labels must be non-empty and have equal length")
        arrays = [np.asarray(sequence, dtype=np.float32) for sequence in sequences]
        if any(sequence.ndim != 2 for sequence in arrays):
            raise ValueError("Each sequence must have shape (time, features)")
        input_size = arrays[0].shape[-1]
        if any(len(sequence) == 0 for sequence in arrays):
            raise ValueError("Sequences must contain at least one time step")
        if any(sequence.shape[-1] != input_size for sequence in arrays):
            raise ValueError("All sequences must use the same feature size")
        if any(label < 0 or label >= self.model.n_goals for label in labels):
            raise ValueError("labels must be valid goal indices")
        self._ensure_state(input_size)
        state = self._require_state()
        max_length = max(len(sequence) for sequence in arrays)
        batch = np.zeros((len(arrays), max_length, input_size), dtype=np.float32)
        for index, sequence in enumerate(arrays):
            batch[index, :len(sequence)] = sequence
        goals = jnp.asarray(labels, dtype=jnp.int32)

        def loss_fn(params):
            logits = jnp.asarray(self.model.apply(params, jnp.asarray(batch)))
            return optax.softmax_cross_entropy_with_integer_labels(logits, goals).mean()

        loss = loss_fn(state.params)
        self._state = state.apply_gradients(grads=jax.grad(loss_fn)(state.params))
        return float(loss)

    @property
    def state(self) -> Optional[TrainState]:
        return self._state

    def reset(self) -> None:
        self.histories.clear()


@dataclass
class MAALTransition:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    terminated: bool
    truncated: bool = False
    log_probs: Optional[np.ndarray] = None
    values: Optional[np.ndarray] = None


class MAAL:
    """Multiagent Active Legibility with pairwise goal beliefs and KL-gain shaping."""

    def __init__(
        self,
        n_agents: int,
        n_goals: int,
        inference: BeliefInference,
        beta: float = 0.01,
        policy: str | DecisionPolicy = "dqn",
        action_dim: Optional[int] = None,
        policy_kwargs: Optional[dict] = None,
        weights: Optional[np.ndarray] = None,
    ):
        if n_agents < 2 or n_goals < 1:
            raise ValueError("MAAL requires at least two agents and one goal")
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("beta must be finite and non-negative")
        self.n_agents = n_agents
        self.n_goals = n_goals
        self.inference = inference
        self.beta = beta
        self.goals = np.zeros(n_agents, dtype=np.int32)
        self.beliefs = np.full(
            (n_agents, n_agents, n_goals), 1.0 / n_goals, dtype=np.float64
        )
        if weights is None:
            weights = np.ones((n_agents, n_agents), dtype=np.float32)
            np.fill_diagonal(weights, 0)
        self.weights = np.asarray(weights, dtype=np.float32)
        if (self.weights.shape != (n_agents, n_agents)
                or not np.all(np.isfinite(self.weights)) or np.any(self.weights < 0)):
            raise ValueError("weights must be a finite non-negative (n_agents, n_agents) matrix")
        self.decision_policy: Optional[DecisionPolicy] = None
        if isinstance(policy, str):
            if action_dim is None:
                pass
            else:
                from .ctde_policies import DQNPolicy, PPOPolicy

                kwargs = dict(policy_kwargs or {})
                if policy.lower() == "dqn":
                    self.decision_policy = DQNPolicy(n_agents, action_dim, **kwargs)
                elif policy.lower() == "ppo":
                    self.decision_policy = PPOPolicy(n_agents, action_dim, **kwargs)
                else:
                    raise ValueError(f"Unknown decision policy: {policy}")
        else:
            self.decision_policy = policy

    def reset(self, goals: Optional[Sequence[int]] = None) -> None:
        if goals is not None:
            values = np.asarray(goals, dtype=np.int32)
            if values.shape != (self.n_agents,) or np.any(values < 0) or np.any(values >= self.n_goals):
                raise ValueError("goals must contain one valid goal index per agent")
            self.goals = values.copy()
        self.beliefs.fill(1.0 / self.n_goals)
        self.inference.reset()

    def perceived_belief(self, subject_id: int) -> np.ndarray:
        if not 0 <= subject_id < self.n_agents:
            raise IndexError("subject_id is out of range")
        observer_weights = self.weights[subject_id].copy()
        observer_weights[subject_id] = 0
        scores = np.sum(
            self.beliefs[:, subject_id, :] * observer_weights[:, None], axis=0
        )
        nonzero_observers = np.flatnonzero(observer_weights)
        if nonzero_observers.size == 0:
            return np.full(self.n_goals, 1.0 / self.n_goals, dtype=np.float32)
        if nonzero_observers.size == 1:
            return self.beliefs[nonzero_observers[0], subject_id].astype(np.float32)
        scores -= scores.max()
        exp_scores = np.exp(scores)
        return (exp_scores / exp_scores.sum()).astype(np.float32)

    def policy_inputs(self, observations: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        policy = self._require_policy()
        observations = np.asarray(observations, dtype=np.float32)
        if observations.shape[0] != self.n_agents:
            raise ValueError("observations must contain one observation per agent")
        inputs = []
        for agent_id in range(self.n_agents):
            one_hot_goal = np.eye(self.n_goals, dtype=np.float32)[self.goals[agent_id]]
            inputs.append(np.concatenate((
                observations[agent_id].reshape(-1),
                one_hot_goal,
                self.perceived_belief(agent_id),
            )))
        result = np.asarray(inputs, dtype=np.float32)
        policy.ensure_input_size(result.shape[-1])
        return result

    def _require_policy(self) -> DecisionPolicy:
        if self.decision_policy is None:
            raise RuntimeError("An action_dim is required before using the decision policy")
        return self.decision_policy

    def act_agent(
        self,
        agent_id: int,
        observation: np.ndarray,
        goal_id: int,
        beliefs: Optional[np.ndarray] = None,
        deterministic: bool = True,
    ) -> int:
        policy = self._require_policy()
        if not 0 <= agent_id < self.n_agents or not 0 <= goal_id < self.n_goals:
            raise IndexError("agent_id or goal_id is out of range")
        self.goals[agent_id] = goal_id
        if beliefs is not None:
            beliefs = np.asarray(beliefs, dtype=np.float32)
            other_agents = [index for index in range(self.n_agents) if index != agent_id]
            if beliefs.shape == (self.n_goals,):
                for subject_id in other_agents:
                    self.beliefs[agent_id, subject_id] = beliefs
            elif beliefs.shape == (len(other_agents), self.n_goals):
                for row, subject_id in enumerate(other_agents):
                    self.beliefs[agent_id, subject_id] = beliefs[row]
            elif beliefs.shape == (self.n_agents, self.n_goals):
                for subject_id in other_agents:
                    self.beliefs[agent_id, subject_id] = beliefs[subject_id]
            else:
                raise ValueError(
                    "beliefs must contain a distribution for each other agent"
                )
        input_obs = np.concatenate((
            np.asarray(observation, dtype=np.float32).reshape(-1),
            np.eye(self.n_goals, dtype=np.float32)[goal_id],
            self.perceived_belief(agent_id),
        ))
        policy.ensure_input_size(input_obs.size)
        return int(policy.act_agent(agent_id, input_obs, deterministic))

    def export_agent_policy(self, agent_id: int):
        return self._require_policy().export_actor(agent_id)

    @staticmethod
    def _kl_to_goal(belief: np.ndarray, goal: int) -> float:
        return float(-np.log(max(float(belief[goal]), 1e-12)))

    def run_episode(
        self,
        env,
        goals: Sequence[int],
        max_steps: Optional[int] = None,
        deterministic: bool = False,
        training: bool = True,
    ) -> np.ndarray:
        policy = self._require_policy()
        self.reset(goals)
        observations, _ = env.reset()
        observations = np.asarray(observations, dtype=np.float32)
        episode_returns = np.zeros(self.n_agents, dtype=np.float64)
        transitions = []
        for step in range(max_steps if max_steps is not None else 10**9):
            policy_obs = self.policy_inputs(observations)
            actions, policy_data = policy.act_joint(
                policy_obs, deterministic=deterministic
            )
            actions = np.asarray(actions, dtype=np.int32).reshape(self.n_agents)
            next_observations, rewards, terminated, truncated, _ = env.step(actions)
            next_observations = np.asarray(next_observations, dtype=np.float32)
            rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
            if rewards.size == 1:
                rewards = np.full(self.n_agents, rewards.item(), dtype=np.float32)
            if rewards.size != self.n_agents:
                raise ValueError("environment must return one reward per MAAL agent")

            previous_beliefs = self.beliefs.copy()
            for observer in range(self.n_agents):
                for subject in range(self.n_agents):
                    if observer == subject:
                        continue
                    self.beliefs[observer, subject] = self.inference.update(
                        previous_beliefs[observer, subject],
                        observations[subject],
                        int(actions[subject]),
                        observer,
                        subject,
                    )

            shaped_rewards = rewards.astype(np.float64)
            for subject in range(self.n_agents):
                gains = []
                for observer in range(self.n_agents):
                    if observer == subject:
                        continue
                    before = self._kl_to_goal(previous_beliefs[observer, subject], self.goals[subject])
                    after = self._kl_to_goal(self.beliefs[observer, subject], self.goals[subject])
                    gains.append(before - after)
                shaped_rewards[subject] += self.beta * float(np.mean(gains))
            episode_returns += shaped_rewards

            log_probs = policy_data.get("log_probs") if isinstance(policy_data, dict) else None
            values = policy_data.get("values") if isinstance(policy_data, dict) else None
            if not isinstance(policy_data, dict):
                log_probs = getattr(policy, "last_log_probs", None)
                values = getattr(policy, "last_values", None)
            transitions.append(MAALTransition(
                observations=policy_obs.copy(),
                actions=actions.copy(),
                rewards=shaped_rewards.copy(),
                next_observations=self.policy_inputs(next_observations).copy(),
                terminated=bool(terminated),
                truncated=bool(truncated),
                log_probs=None if log_probs is None else np.asarray(log_probs).copy(),
                values=None if values is None else np.asarray(values).copy(),
            ))
            observations = next_observations
            if terminated or truncated:
                break
            if max_steps is not None and step + 1 >= max_steps:
                transitions[-1].truncated = True
                break
        if training:
            train_batch = getattr(self.inference, "train_batch", None)
            histories = getattr(self.inference, "histories", None)
            if train_batch is not None and histories:
                sequences = []
                labels = []
                for (_, subject), history in histories.items():
                    if history:
                        sequences.append(np.stack(history))
                        labels.append(int(self.goals[subject]))
                if sequences:
                    train_batch(sequences, labels)
            policy.learn_episode(transitions)
        return episode_returns
