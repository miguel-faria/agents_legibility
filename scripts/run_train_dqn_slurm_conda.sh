#!/bin/bash

#SBATCH --mail-type=BEGIN,END,FAIL         # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=miguel.faria@tecnico.ulisboa.pt
#SBATCH --job-name=train_vdn_dqn
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=8G
#SBATCH --output="job-%x-%j.out"

# Run one of the TOML-configured DQN training launchers (as a Slurm job or directly).
#
# Usage: bash scripts/run_train_dqn_slurm_conda.sh {lb_foraging|pursuit} {optimal|legible} [jax] [<toml>]
#   lb_foraging [jax] -> run_train_lb_vdn_{single,legible}_dqn[_jax].py
#   pursuit jax       -> run_train_pursuit_{single,legible}_vdn_dqn_jax.py (the NumPy Pursuit trainers have their own
#                        wrappers: run_train_pursuit_{single,legible}_vdn_slurm_conda.sh)
# Without <toml>, the default configuration of this host below is used; LB-Foraging optimal has no default on the
# cluster hosts: pass one of env_configs/lb_vdn_single_dqn[_jax]_slurm_s{8,10,15,20}.toml.

date;hostname;pwd

usage="Usage: $0 {lb_foraging|pursuit} {optimal|legible} [jax] [<toml>]"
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
config="${1:-}"

# launcher, default configuration on the cluster hosts, default configuration elsewhere
case "$env_name:$agent_type:$variant" in
  lb_foraging:optimal:numpy) launcher=run_train_lb_vdn_single_dqn.py; cluster_config=; local_config=lb_vdn_single_dqn.toml ;;
  lb_foraging:legible:numpy) launcher=run_train_lb_vdn_legible_dqn.py; cluster_config=lb_vdn_legible_dqn_slurm.toml; local_config=lb_vdn_legible_dqn_local.toml ;;
  lb_foraging:optimal:jax) launcher=run_train_lb_vdn_single_dqn_jax.py; cluster_config=; local_config=lb_vdn_single_dqn_jax.toml ;;
  lb_foraging:legible:jax) launcher=run_train_lb_vdn_legible_dqn_jax.py; cluster_config=lb_vdn_legible_dqn_jax_slurm.toml; local_config=lb_vdn_legible_dqn_jax_local.toml ;;
  pursuit:optimal:jax) launcher=run_train_pursuit_single_vdn_dqn_jax.py; cluster_config=pursuit_vdn_single_dqn_jax_slurm.toml; local_config=pursuit_vdn_single_dqn_jax_local.toml ;;
  pursuit:legible:jax) launcher=run_train_pursuit_legible_vdn_dqn_jax.py; cluster_config=pursuit_vdn_legible_dqn_jax_slurm.toml; local_config=pursuit_vdn_legible_dqn_jax_local.toml ;;
  *)
    echo "Invalid environment, agent type or variant: $env_name $agent_type $variant" >&2
    echo "$usage" >&2
    exit 1
    ;;
esac

if [ -n "${SLURM_JOB_ID:-}" ] ; then
  job_command="$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2}' | head -n 1)"
  script_path=$(dirname "${job_command%% *}")   # Command= may also list the script arguments
else
  script_path="$( cd -- "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 ; pwd -P )"
fi

host="$(hostname -s)"
case "$host" in
  artemis|poseidon|dionysus|maia|artemis-*|poseidon-*|dionysus-*|maia-*|a0[1-7]|slurm|a0[1-7]-*|slurm-*)
    on_cluster=1
    ;;
  *)
    on_cluster=0
    ;;
esac

if [ -z "$config" ]; then
  if [ "$on_cluster" = 1 ]; then
    default_config="$cluster_config"
  else
    default_config="$local_config"
  fi
  if [ -z "$default_config" ]; then
    echo "$env_name $agent_type ($variant) has no default TOML configuration on $host: pass one" >&2
    echo "$usage" >&2
    exit 1
  fi
  config="$script_path/env_configs/$default_config"
fi

#export LD_LIBRARY_PATH="/opt/cuda/lib64:$LD_LIBRARY_PATH"
#export PATH="/opt/cuda/bin:$PATH"

#module load python cuda
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.3
if [ "$on_cluster" = 1 ]; then
  if [ -z "$CONDA_PREFIX_1" ] ; then
    conda_dir="$CONDA_PREFIX"
  else
    conda_dir="$CONDA_PREFIX_1"
  fi
else
  conda_dir="$CONDA_HOME"
fi

case "$host" in
  a0[1-7]|slurm|a0[1-7]-*|slurm-*)
    source "$conda_dir"/bin/activate agents_env
    ;;
  *)
    source "$conda_dir"/bin/activate drl_env
    ;;
esac

python "$script_path/$launcher" --config "$config"

conda deactivate
date
