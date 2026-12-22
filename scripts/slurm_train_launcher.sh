#!/bin/bash

# Submit a training job for a specific environment, agent kind and algorithm with GPU, time, QoS and partition settings for
# the current supported host.
#
# Usage: bash scripts/slurm_train_launcher.sh --env {lb_foraging|pursuit|overcooked} [--agent {optimal|legible}] [--algo {dqn|mappo}]
#                                             [--jax] [--toml <toml>] [--recipes {default|custom}]
# The options are those of run_train_dqn_slurm_conda.sh (see there; --option=value also works): --algo defaults to dqn,
# --agent is required with dqn and optional with mappo (default optimal). With --jax the vectorised JAX trainers are used
# (run_train_lb_vdn_{single,legible}_dqn_jax.py, run_train_{pursuit,overcooked}_{single,legible}_vdn_dqn_jax.py, run_train_{lb,pursuit,overcooked}_mappo[_legible]_jax.py);
# without it, the NumPy ones. LB-Foraging, JAX Pursuit and Overcooked jobs run run_train_dqn_slurm_conda.sh (to which the
# options are passed), NumPy Pursuit jobs run_train_pursuit_{single,legible}_vdn_slurm_conda.sh (which take no TOML). --toml is required
# for LB-Foraging optimal DQN, with and without --jax.
#
# Examples (from the repository root):
#   bash scripts/slurm_train_launcher.sh --env lb_foraging --agent optimal --toml scripts/env_configs/lb_vdn_single_dqn_slurm_s8.toml
#   bash scripts/slurm_train_launcher.sh --env lb_foraging --agent legible
#   bash scripts/slurm_train_launcher.sh --env lb_foraging --agent optimal --jax --toml scripts/env_configs/lb_vdn_single_dqn_jax_slurm_s8.toml
#   bash scripts/slurm_train_launcher.sh --env lb_foraging --agent legible --jax
#   bash scripts/slurm_train_launcher.sh --env lb_foraging --algo mappo --jax --toml scripts/env_configs/lb_mappo_jax_slurm.toml
#   bash scripts/slurm_train_launcher.sh --env lb_foraging --agent legible --algo mappo --jax
#   bash scripts/slurm_train_launcher.sh --env pursuit --algo mappo --jax
#   bash scripts/slurm_train_launcher.sh --env overcooked --agent legible --algo mappo --jax
#   bash scripts/slurm_train_launcher.sh --env overcooked --agent optimal --jax
#   bash scripts/slurm_train_launcher.sh --env overcooked --agent legible --jax
#   bash scripts/slurm_train_launcher.sh --env pursuit --agent optimal
#   bash scripts/slurm_train_launcher.sh --env pursuit --agent legible
#   bash scripts/slurm_train_launcher.sh --env pursuit --agent optimal --jax
#   bash scripts/slurm_train_launcher.sh --env pursuit --agent legible --jax --toml scripts/env_configs/pursuit_vdn_legible_dqn_jax_slurm.toml

set -euo pipefail

usage="Usage: $0 --env {lb_foraging|pursuit|overcooked} [--agent {optimal|legible}] [--algo {dqn|mappo}] [--jax] [--toml <toml>] [--recipes {default|custom}]"
recipes=""
env_name=""
agent_type=""
algo=dqn
variant=numpy
config=""
while [ $# -gt 0 ]; do
  case "$1" in
    --env|--agent|--algo|--toml|--recipes)
      if [ $# -lt 2 ] || [ -z "$2" ] || [ "${2#--}" != "$2" ]; then
        echo "$1 needs a value" >&2
        echo "$usage" >&2
        exit 1
      fi
      option="$1"
      value="$2"
      shift 2
      ;;
    --env=*|--agent=*|--algo=*|--toml=*|--recipes=*)
      option="${1%%=*}"
      value="${1#*=}"
      shift
      if [ -z "$value" ]; then
        echo "$option needs a value" >&2
        echo "$usage" >&2
        exit 1
      fi
      ;;
    --jax)
      variant=jax
      shift
      continue
      ;;
    *)
      echo "Unknown argument: $1" >&2
      echo "$usage" >&2
      exit 1
      ;;
  esac
  case "$option" in
    --env) env_name="$value" ;;
    --agent) agent_type="$value" ;;
    --algo) algo="$value" ;;
    --toml) config="$value" ;;
    --recipes) recipes="$value" ;;
  esac
done

if [ -z "$env_name" ]; then
  echo "The --env option is required" >&2
  echo "$usage" >&2
  exit 1
fi
if [ "$algo" = mappo ] && [ -z "$agent_type" ]; then
  agent_type=optimal
fi
if [ -z "$agent_type" ]; then
  echo "The --agent option is required with --algo $algo" >&2
  echo "$usage" >&2
  exit 1
fi
if [ -n "$recipes" ] && [ "$recipes" != default ] && [ "$recipes" != custom ]; then
  echo "--recipes must be default or custom (got '$recipes')" >&2
  echo "$usage" >&2
  exit 1
fi
if [ "$recipes" = custom ] && [ "$env_name" != overcooked ]; then
  echo "--recipes custom is only for --env overcooked" >&2
  echo "$usage" >&2
  exit 1
fi
if [ "$env_name" != overcooked ]; then
  recipes=""    # only the Overcooked launchers take --recipes
fi

# LB-Foraging, JAX Pursuit and Overcooked go through run_train_dqn_slurm_conda.sh, which is told which launcher to run; the NumPy
# Pursuit trainers have their own wrappers.
case "$env_name:$agent_type:$algo:$variant" in
  lb_foraging:optimal:dqn:*|lb_foraging:legible:dqn:*|pursuit:optimal:dqn:jax|pursuit:legible:dqn:jax|overcooked:optimal:dqn:jax|overcooked:legible:dqn:jax)
    job_script=run_train_dqn_slurm_conda.sh
    job_name="train_${env_name}_vdn_${agent_type}"
    wrapper_args=(--env "$env_name" --agent "$agent_type" --algo dqn)
    if [ "$variant" = "jax" ]; then
      job_name="${job_name}_jax"
      wrapper_args+=(--jax)
    fi
    job_options=("--job-name=$job_name")
    ;;
  lb_foraging:optimal:mappo:jax|pursuit:optimal:mappo:jax|overcooked:optimal:mappo:jax)
    job_script=run_train_dqn_slurm_conda.sh
    job_options=("--job-name=train_${env_name}_mappo_jax")
    wrapper_args=(--env "$env_name" --agent optimal --algo mappo --jax)
    ;;
  lb_foraging:legible:mappo:jax|pursuit:legible:mappo:jax|overcooked:legible:mappo:jax)
    job_script=run_train_dqn_slurm_conda.sh
    job_options=("--job-name=train_${env_name}_mappo_legible_jax")
    wrapper_args=(--env "$env_name" --agent legible --algo mappo --jax)
    ;;
  pursuit:optimal:dqn:numpy) job_script=run_train_pursuit_single_vdn_slurm_conda.sh; job_options=(); wrapper_args=() ;;
  pursuit:legible:dqn:numpy) job_script=run_train_pursuit_legible_vdn_slurm_conda.sh; job_options=(); wrapper_args=() ;;
  *)
    echo "Invalid combination: --env $env_name --agent $agent_type --algo $algo$([ "$variant" = jax ] && echo ' --jax')" >&2
    echo "$usage" >&2
    exit 1
    ;;
esac
if [ -n "$config" ]; then
  if [ "$job_script" != run_train_dqn_slurm_conda.sh ]; then
    echo "$job_script takes no TOML configuration: drop --toml" >&2
    exit 1
  fi
  if [ ! -f "$config" ]; then
    echo "Configuration file $config not found" >&2
    exit 1
  fi
  wrapper_args+=(--toml "$config")
fi
if [ -n "$recipes" ]; then
  # the job name tells the custom recipe runs apart
  wrapper_args+=(--recipes "$recipes")
  if [ "$recipes" = custom ]; then
    job_options=("${job_options[0]}_custom-recipes")
  fi
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
host="$(hostname -s)"

case "$host" in
  artemis|poseidon|dionysus|maia|artemis-*|poseidon-*|dionysus-*|maia-*)
    sbatch --gres=gpu:1 --time=5-00:00:00 --qos=gpu-long --partition=a6000 ${job_options[@]+"${job_options[@]}"} "$script_dir/$job_script" ${wrapper_args[@]+"${wrapper_args[@]}"}
    ;;
  a0[1-7]|slurm|slurm[0-9]|a0[1-7]-*|slurm-*|slurm[0-9]-*)
    sbatch --gres=gpu:1 --time=3-00:00:00 --qos=bear --partition=gaips_phd ${job_options[@]+"${job_options[@]}"} "$script_dir/$job_script" ${wrapper_args[@]+"${wrapper_args[@]}"}
    ;;
  *)
    echo "Unknown host: $host. Submit the wrapper with sbatch manually." >&2
    exit 1
    ;;
esac
