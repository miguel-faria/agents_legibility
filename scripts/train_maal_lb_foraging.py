from pathlib import Path

from dl_algos.maal import BayesianInference, GoalLSTM, MAAL, RNNInference
if __package__:
    from scripts.maal_training import parser
else:
    from maal_training import parser
from trainers.train_maal import ForagingAdapter, action_likelihoods, rnn_features, train


DEFAULTS = {
    "policy": "dqn",
    "inference": "bayesian",
    "beta": 0.01,
    "episodes": 1000,
    "max_steps": 100,
    "seed": 0,
    "output": Path("models/maal_lb_foraging"),
    "agents": 2,
    "goals": 2,
    "size": 8,
}


def main(args=None):
    args = parser("lb_foraging", DEFAULTS).parse_args() if args is None else args
    env = ForagingAdapter(args.agents, args.goals, args.size, args.max_steps, args.seed)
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
