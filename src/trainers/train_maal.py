from __future__ import annotations

import json
from typing import Optional, Sequence

from flax import serialization
import numpy as np

from dl_envs.lb_foraging.lb_foraging import Action as ForagingAction
from dl_envs.lb_foraging.lb_foraging_coop import FoodCOOPLBForaging
from dl_envs.pursuit.pursuit_env import Action as PursuitAction
from dl_envs.pursuit.team_pursuit_env import TeamPursuitEnv


def _goal_positions(size: int, n_goals: int) -> list[tuple[int, int]]:
    if size < 3 or n_goals < 1 or n_goals > size * size:
        raise ValueError("size and n_goals do not define a valid board")
    candidates = [
        (row, column)
        for row in range(1, size - 1)
        for column in range(1, size - 1)
    ]
    if n_goals > len(candidates):
        candidates = [
            (row, column) for row in range(size) for column in range(size)
        ]
    indices = np.linspace(0, len(candidates) - 1, n_goals, dtype=int)
    return [candidates[int(index)] for index in indices]


class ForagingAdapter:
    """Expose the foraging team as a fixed-shape, per-agent MAAL environment."""

    def __init__(
        self, agents: int, goals: int, size: int, max_steps: int, seed: int,
    ):
        self.n_agents = agents
        self.n_goals = goals
        self.positions = _goal_positions(size, goals)
        self.action_dim = len(ForagingAction)
        self.previous: Optional[np.ndarray] = None
        self.last_actions: Optional[np.ndarray] = None
        self.env = FoodCOOPLBForaging(
            players=agents,
            max_player_level=1,
            field_size=(size, size),
            max_food=goals,
            sight=size,
            max_episode_steps=max_steps,
            force_coop=True,
            food_level=2,
            rng_seed=seed,
            foods_pos=self.positions,
            objective=self.positions[0],
        )
        self.env._n_food_spawn = goals

    def set_goal(self, goal_id: int) -> None:
        if not 0 <= goal_id < self.n_goals:
            raise IndexError("goal_id is out of range")
        self.env.set_objective(self.positions[goal_id])

    def _global_observation(self) -> np.ndarray:
        foods = np.asarray(self.positions, dtype=np.float32).reshape(-1)
        players = np.asarray(
            [player.position for player in self.env.players], dtype=np.float32
        ).reshape(-1)
        return np.concatenate((foods, players)).astype(np.float32)

    def reset(self):
        self.env.reset()
        observation = self._global_observation()
        self.previous = observation.copy()
        self.last_actions = None
        return np.repeat(observation[None, :], self.n_agents, axis=0), {}

    def step(self, actions):
        self.last_actions = np.asarray(actions, dtype=np.int32).reshape(self.n_agents)
        _, rewards, terminated, truncated, info = self.env.step(self.last_actions.tolist())
        observation = self._global_observation()
        self.previous = observation.copy()
        return (
            np.repeat(observation[None, :], self.n_agents, axis=0),
            np.asarray(rewards, dtype=np.float32),
            bool(terminated),
            bool(truncated),
            info,
        )

    def close(self) -> None:
        self.env.close()


class PursuitAdapter:
    """Expose one hunter team with target-prey goals to MAAL."""

    def __init__(
        self, agents: int, goals: int, size: int, max_steps: int, seed: int,
    ):
        self.n_agents = agents
        self.n_goals = goals
        self.hunters = [f"hunter{index}" for index in range(agents)]
        self.preys = [f"prey{index}" for index in range(goals)]
        self.action_dim = len(PursuitAction)
        self.previous: Optional[np.ndarray] = None
        self.last_actions: Optional[np.ndarray] = None
        self._goal_id = 0
        self.env = TeamPursuitEnv(
            hunters=[(hunter, 0) for hunter in self.hunters],
            preys=[(prey, 0) for prey in self.preys],
            field_size=(size, size),
            hunter_sight=size,
            teams={"team": self.hunters},
            n_catch=min(agents, 4),
            max_steps=max_steps,
            use_layer_obs=True,
        )
        self.env.seed(seed)

    def set_goal(self, goal_id: int) -> None:
        if not 0 <= goal_id < self.n_goals:
            raise IndexError("goal_id is out of range")
        self._goal_id = goal_id
        self.env.setup_objectives({"team": self.preys[goal_id]})

    def _global_observation(self) -> np.ndarray:
        positions = [
            self.env.agents[agent_id].pos if self.env.agents[agent_id].alive else (-1, -1)
            for agent_id in self.hunters + self.preys
        ]
        return np.asarray(positions, dtype=np.float32).reshape(-1)

    def reset(self):
        _, info = self.env.reset()
        observation = self._global_observation()
        self.previous = observation.copy()
        self.last_actions = None
        return np.repeat(observation[None, :], self.n_agents, axis=0), info

    def step(self, actions):
        self.last_actions = np.asarray(actions, dtype=np.int32).reshape(self.n_agents)
        prey_actions = [
            int(self.env.agents[prey].act(self.env))
            if self.env.agents[prey].alive else int(PursuitAction.STAY)
            for prey in self.preys
        ]
        joint_actions = self.last_actions.tolist() + prey_actions
        _, all_rewards, terminated, truncated, info = self.env.step(joint_actions)
        observation = self._global_observation()
        self.previous = observation.copy()
        target_alive = self.preys[self._goal_id] in self.env._prey_alive_ids
        return (
            np.repeat(observation[None, :], self.n_agents, axis=0),
            np.asarray(all_rewards[:self.n_agents], dtype=np.float32),
            bool(terminated or not target_alive),
            bool(truncated),
            info,
        )

    def close(self) -> None:
        self.env.close()


def action_likelihoods(
    env,
    observer_id: int,
    subject_id: int,
    action: Optional[int] = None,
    observation: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Estimate goal-conditioned action likelihoods from movement toward targets."""
    state = np.asarray(
        env.previous if observation is None else observation, dtype=np.float32
    ).reshape(-1)
    if isinstance(env, ForagingAdapter):
        goals = np.asarray(env.positions, dtype=np.float32)
        agents_start = 2 * env.n_goals
        position = state[agents_start + 2 * subject_id:agents_start + 2 * subject_id + 2]
        action_id = -1 if action is None else int(action)
        movement = {
            int(ForagingAction.NORTH): (-1, 0),
            int(ForagingAction.SOUTH): (1, 0),
            int(ForagingAction.WEST): (0, -1),
            int(ForagingAction.EAST): (0, 1),
        }.get(action_id, (0, 0))
    elif isinstance(env, PursuitAdapter):
        goals = np.asarray(
            [env.env.agents[prey].pos for prey in env.preys], dtype=np.float32
        )
        position = state[2 * subject_id:2 * subject_id + 2]
        action_id = -1 if action is None else int(action)
        movement = {
            int(PursuitAction.UP): (-1, 0),
            int(PursuitAction.DOWN): (1, 0),
            int(PursuitAction.LEFT): (0, -1),
            int(PursuitAction.RIGHT): (0, 1),
        }.get(action_id, (0, 0))
    else:
        raise TypeError("action_likelihoods requires a MAAL environment adapter")
    if position.shape != (2,) or not np.all(np.isfinite(position)):
        raise ValueError("Observation does not contain a valid subject position")
    next_position = position + np.asarray(movement, dtype=np.float32)
    scores = -np.linalg.norm(goals - next_position[None, :], axis=1)
    scores -= scores.max()
    likelihoods = np.exp(scores)
    return (likelihoods / likelihoods.sum()).astype(np.float32)


def rnn_features(n_agents: int, action_dim: int):
    def encode(observation, action, observer_id, subject_id):
        action_id = int(action)
        if not 0 <= action_id < action_dim:
            raise ValueError(f"action {action_id} is outside the configured action space")
        if not 0 <= subject_id < n_agents:
            raise ValueError("subject_id is out of range")
        return np.concatenate((
            np.asarray(observation, dtype=np.float32).reshape(-1),
            np.eye(action_dim, dtype=np.float32)[action_id],
            np.eye(n_agents, dtype=np.float32)[subject_id],
        ))
    return encode


def train(args, env, maal) -> list[np.ndarray]:
    """Train over goals in round-robin order for the requested episode count."""
    history = []
    for episode in range(args.episodes):
        goal = episode % args.goals
        env.set_goal(goal)
        history.append(
            maal.run_episode(
                env,
                [goal] * args.agents,
                max_steps=args.max_steps,
            )
        )
        print(
            f"Episode {episode + 1}/{args.episodes} goal={goal} "
            f"shaped_return={history[-1].tolist()}"
        )
    if args.episodes:
        _save_inference_artifacts(args.output, maal)
    return history


def _save_inference_artifacts(output_dir, maal) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    policy = maal.decision_policy
    metadata = {
        "policy": "dqn" if policy.__class__.__name__ == "DQNPolicy" else "ppo",
        "n_agents": maal.n_agents,
        "n_goals": maal.n_goals,
        "action_dim": policy.action_dim,
        "input_size": policy.input_size,
        "actor_hidden_sizes": list(policy.hidden_sizes),
        "beta": maal.beta,
        "feature_order": ["observation", "one_hot_goal", "perceived_belief"],
    }
    for agent_id in range(maal.n_agents):
        actor = maal.export_agent_policy(agent_id)
        payload = serialization.msgpack_serialize(
            serialization.to_state_dict(actor.params)
        )
        (output_dir / f"actor_{agent_id}.msgpack").write_bytes(payload)
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    inference_state = getattr(maal.inference, "state", None)
    if inference_state is not None:
        (output_dir / "inference.msgpack").write_bytes(
            serialization.msgpack_serialize(
                serialization.to_state_dict(inference_state.params)
            )
        )
