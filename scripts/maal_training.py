"""
Train MAAL agents in LB-Foraging or Pursuit.

Usage: python scripts/maal_training.py {lb_foraging|pursuit} [options]
(--players/--foods in LB-Foraging, --hunters/--preys in Pursuit; see --help after the environment).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dl_algos.maal import BayesianInference, GoalLSTM, MAAL, RNNInference
from trainers.train_maal import ForagingAdapter, PursuitAdapter, action_likelihoods, rnn_features, train

ENVIRONMENTS = ("lb_foraging", "pursuit")
ADAPTERS = {"lb_foraging": ForagingAdapter, "pursuit": PursuitAdapter}
DEFAULTS = {
    environment: {
        "policy": "dqn",
        "inference": "bayesian",
        "beta": 0.01,
        "episodes": 1000,
        "max_steps": 100,
        "seed": 0,
        "output": Path("models") / f"maal_{environment}",
        "agents": 2,
        "goals": 2,
        "size": 8,
    }
    for environment in ENVIRONMENTS
}


def parser(environment: str, defaults: dict) -> argparse.ArgumentParser:
    if environment not in ENVIRONMENTS:
        raise ValueError(f"Unknown MAAL environment: {environment}")
    agent_option = "--players" if environment == "lb_foraging" else "--hunters"
    goal_option = "--foods" if environment == "lb_foraging" else "--preys"
    result = argparse.ArgumentParser(
        prog=f"maal_training.py {environment}",
        description=f"Train MAAL agents in {environment.replace('_', ' ')}"
    )
    result.add_argument("--policy", choices=("dqn", "ppo"), default=defaults["policy"])
    result.add_argument(
        "--inference", choices=("bayesian", "rnn"), default=defaults["inference"]
    )
    result.add_argument(
        "--beta", type=float, default=defaults["beta"],
        help="Weight of the KL-divergence-gain legibility reward",
    )
    result.add_argument(
        "--episodes", "--iterations", dest="episodes", type=int,
        default=defaults["episodes"],
    )
    result.add_argument(
        "--max-steps", "--episode-steps", dest="max_steps", type=int,
        default=defaults["max_steps"],
    )
    result.add_argument(
        agent_option, dest="agents", type=int, default=defaults["agents"]
    )
    result.add_argument(
        goal_option, dest="goals", type=int, default=defaults["goals"]
    )
    result.add_argument(
        "--size", "--field-len", dest="size", type=int, default=defaults["size"]
    )
    result.add_argument("--seed", type=int, default=defaults["seed"])
    result.add_argument(
        "--output", "--models-dir", dest="output", type=Path,
        default=defaults["output"],
    )
    return result


def main(environment: str | None = None, args=None):
    """Train in environment with the parsed args; with no arguments, both are read from the command line."""
    if args is None:
        if len(sys.argv) < 2 or sys.argv[1] not in ENVIRONMENTS:
            sys.exit(f"Usage: {sys.argv[0]} {{{'|'.join(ENVIRONMENTS)}}} [options]")
        environment = sys.argv[1]
        args = parser(environment, DEFAULTS[environment]).parse_args(sys.argv[2:])
    env = ADAPTERS[environment](args.agents, args.goals, args.size, args.max_steps, args.seed)
    inference = _make_inference(args, env)
    maal = MAAL(
        args.agents,
        args.goals,
        inference,
        beta=args.beta,
        policy=args.policy,
        action_dim=env.action_dim,
        policy_kwargs={"seed": args.seed},
    )
    try:
        observations, _ = env.reset()
        maal.policy_inputs(observations)
        return train(args, env, maal)
    finally:
        env.close()


def _make_inference(args, env):
    if args.inference == "bayesian":
        return BayesianInference(
            lambda observation, action, observer, subject: action_likelihoods(
                env, observer, subject, action, observation
            )
        )
    return RNNInference(
        GoalLSTM(
            input_size=2 * (args.agents + args.goals) + env.action_dim + args.agents,
            hidden_size=32,
            n_goals=args.goals,
        ),
        rnn_features(args.agents, env.action_dim),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
