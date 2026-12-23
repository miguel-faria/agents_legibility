#! /usr/bin/env python
"""
Legible counterpart of train_lb_single_dqn_v3.py (there is no NumPy version): trains one location-agnostic legible (VDN or
independent) DQN model for all food locations of the cooperative LB-Foraging environment, drawing the target food uniformly at every
reset, then tests it on N_TESTS episodes with random targets and keeps it as the best model when it beats the recorded success rate.

It uses the location-agnostic optimal model all_foods_single_model.model of train_lb_single_dqn_v3_jax.py for the same
configuration, found in the JAX optimal models directory (models/lb_coop[_mixed]_single[_vdn]_dqn[_fixed-obs][_foods-<layout>]_jax/). The optimal Q-values for a candidate target g are
those of that model for the observation the agent would get if g were the target; the non-legible agents follow it with the actual
target. The training loop is the vectorised one of train_lb_single_dqn_v2_jax.py, the legible parts are in lb_jax_legible_common.py.

Same CLI as train_lb_legible_dqn_jax.py. Models are saved as all_foods_single_model.model (checkpoints
all_foods_final_single_model.checkpoints) in the JAX legible models directory (models/lb_coop[_mixed]_legible[_vdn]_dqn[_fixed-obs][_foods-<layout>]_jax/), and the best success rate per configuration is recorded in
train_legible[_vdn]_performances_<n>a[_mixed][_fixed-obs][_foods-<layout>]_all_foods_jax.yaml.
"""

from trainers.lb_jax_legible_common import legible_args_parser, run_legible_training


def main():
	args = legible_args_parser('Train a location-agnostic legible DQN for LB Foraging, with a vectorised pure-JAX training loop')
	run_legible_training(args, all_foods=True)


if __name__ == '__main__':
	main()
