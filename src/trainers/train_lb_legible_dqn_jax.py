#! /usr/bin/env python
"""
JAX-native version of train_lb_legible_dqn_v2.py: trains one legible (VDN or independent) DQN model per target food location in the
cooperative LB-Foraging environment, using the optimal per-location models of train_lb_single_dqn_v2_jax.py
to compute the legible reward and to control the non-legible agents, then tests it and keeps the best model per location.

The training loop is the vectorised one of train_lb_single_dqn_v2_jax.py, the legible parts are in lb_jax_legible_common.py.

CLI and model/checkpoint names (food_<r>x<c>_single_model, food_<r>x<c>_final_single_model.checkpoints) are the same as
train_lb_legible_dqn_v2.py, but the models go to models/lb_coop[_mixed]_legible[_vdn]_dqn[_fixed-obs][_foods-<layout>]_jax/ and the optimal models
are read from models/lb_coop[_mixed]_single[_vdn]_dqn[_fixed-obs][_foods-<layout>]_jax/, apart from the NumPy ones. The best
success rates are recorded in a JAX-only performance file, train_legible[_vdn]_performances_<n>a[_mixed][_fixed-obs][_foods-<layout>]_jax.yaml,
separate from v2's.

Differences to v2:
	- the differences of train_lb_single_dqn_v2_jax.py to v2 (step counters with --n-envs > 1, exact stop at --iterations episodes, --eps-steps, logging per
	  chunk, random replacement with --buffer-smart-add);
	- with VDN and DDQN the non-legible agents' targets are r + gamma * (1 - done) * max_a Q_opt(o', a), as with DQN (v2's DDQN branch
	  leaves out the reward and the discount), and the VDN model can be trained (LegibleSingleMADQN fails with VDN in v2);
	- all optimal per-location models must exist (any location can be spawned);
	- --render is not available, and --n-players must be equal to --n-agents.
"""

from trainers.lb_jax_legible_common import legible_args_parser, run_legible_training


def main():
	args = legible_args_parser('Train legible DQNs for LB Foraging, one per food location, with a vectorised pure-JAX training loop')
	run_legible_training(args, all_foods=False)


if __name__ == '__main__':
	main()
