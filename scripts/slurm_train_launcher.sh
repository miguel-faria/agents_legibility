#!/bin/bash

# Submit a training job for a specific environment and agent type with GPU, time, QoS and partition settings for the
# current supported host.
#
# Usage: bash scripts/slurm_train_launcher.sh {lb_foraging|pursuit} {optimal|legible} [jax] [wrapper arguments]
# With jax as the third argument the vectorised JAX trainers are used (run_train_lb_vdn_{single,legible}_dqn_jax.py,
# run_train_pursuit_{single,legible}_vdn_dqn_jax.py); without it, the NumPy ones. LB-Foraging and JAX Pursuit jobs run
# run_train_dqn_slurm_conda.sh, NumPy Pursuit jobs run_train_pursuit_{single,legible}_vdn_slurm_conda.sh.
# Extra arguments are passed to the wrapper (for LB-Foraging and JAX pursuit: the TOML configuration; required for
# LB-Foraging optimal, with and without jax).
#
# Examples (from the repository root):
#   bash scripts/slurm_train_launcher.sh lb_foraging optimal scripts/env_configs/lb_vdn_single_dqn_slurm_s8.toml
#   bash scripts/slurm_train_launcher.sh lb_foraging legible
#   bash scripts/slurm_train_launcher.sh lb_foraging optimal jax scripts/env_configs/lb_vdn_single_dqn_jax_slurm_s8.toml
#   bash scripts/slurm_train_launcher.sh lb_foraging legible jax
#   bash scripts/slurm_train_launcher.sh pursuit optimal
#   bash scripts/slurm_train_launcher.sh pursuit legible
#   bash scripts/slurm_train_launcher.sh pursuit optimal jax
#   bash scripts/slurm_train_launcher.sh pursuit legible jax scripts/env_configs/pursuit_vdn_legible_dqn_jax_slurm.toml

set -euo pipefail

usage="Usage: $0 {lb_foraging|pursuit} {optimal|legible} [jax] [wrapper arguments]"

if [ "$#" -lt 2 ]; then
  echo "$usage" >&2
  exit 1
fi

env_name="$1"
agent_type="$2"
shift 2
variant=numpy
if [ "${1:-}" = "jax" ]; then
  variant=jax
  shift
fi

# LB-Foraging and JAX Pursuit go through run_train_dqn_slurm_conda.sh, which is told which launcher to run; the NumPy
# Pursuit trainers have their own wrappers.
case "$env_name:$agent_type:$variant" in
  lb_foraging:optimal:*|lb_foraging:legible:*|pursuit:optimal:jax|pursuit:legible:jax)
    job_script=run_train_dqn_slurm_conda.sh
    job_name="train_${env_name}_vdn_${agent_type}"
    wrapper_args=("$env_name" "$agent_type")
    if [ "$variant" = "jax" ]; then
      job_name="${job_name}_jax"
      wrapper_args+=(jax)
    fi
    job_options=("--job-name=$job_name")
    ;;
  pursuit:optimal:numpy) job_script=run_train_pursuit_single_vdn_slurm_conda.sh; job_options=(); wrapper_args=() ;;
  pursuit:legible:numpy) job_script=run_train_pursuit_legible_vdn_slurm_conda.sh; job_options=(); wrapper_args=() ;;
  *)
    echo "Invalid environment or agent type: $env_name $agent_type" >&2
    echo "$usage" >&2
    exit 1
    ;;
esac

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
host="$(hostname -s)"

case "$host" in
  artemis|poseidon|dionysus|maia|artemis-*|poseidon-*|dionysus-*|maia-*)
    sbatch --gres=gpu:1 --time=5-00:00:00 --qos=gpu-long --partition=a6000 ${job_options[@]+"${job_options[@]}"} "$script_dir/$job_script" ${wrapper_args[@]+"${wrapper_args[@]}"} "$@"
    ;;
  a0[1-7]|slurm|a0[1-7]-*|slurm-*)
    sbatch --gres=gpu:1 --time=3-00:00:00 --qos=bear --partition=gaips_phd ${job_options[@]+"${job_options[@]}"} "$script_dir/$job_script" ${wrapper_args[@]+"${wrapper_args[@]}"} "$@"
    ;;
  *)
    echo "Unknown host: $host. Submit the wrapper with sbatch manually." >&2
    exit 1
    ;;
esac
