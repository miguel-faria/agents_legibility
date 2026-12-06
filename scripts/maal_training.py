from __future__ import annotations

import argparse
from pathlib import Path


def parser(environment: str, defaults: dict) -> argparse.ArgumentParser:
    if environment not in {"lb_foraging", "pursuit"}:
        raise ValueError(f"Unknown MAAL environment: {environment}")
    agent_option = "--players" if environment == "lb_foraging" else "--hunters"
    goal_option = "--foods" if environment == "lb_foraging" else "--preys"
    result = argparse.ArgumentParser(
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
