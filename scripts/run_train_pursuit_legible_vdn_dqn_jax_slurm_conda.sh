#!/bin/bash

#SBATCH --mail-type=BEGIN,END,FAIL         # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=miguel.faria@tecnico.ulisboa.pt
#SBATCH --job-name=train_pursuit_vdn_legible_jax
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=8G
#SBATCH --output="job-%x-%j.out"

date;hostname;pwd

if [ -n "${SLURM_JOB_ID:-}" ] ; then
  job_command="$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2}' | head -n 1)"
  script_path=$(dirname "${job_command%% *}")   # Command= may also list the script arguments
else
  script_path="$( cd -- "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 ; pwd -P )"
fi

#export LD_LIBRARY_PATH="/opt/cuda/lib64:$LD_LIBRARY_PATH"
#export PATH="/opt/cuda/bin:$PATH"

#module load python cuda
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.3
host="$(hostname -s)"
case "$host" in
  artemis|poseidon|dionysus|maia|artemis-*|poseidon-*|dionysus-*|maia-*|a0[1-7]|slurm|a0[1-7]-*|slurm-*)
    if [ -z "$CONDA_PREFIX_1" ] ; then
      conda_dir="$CONDA_PREFIX"
    else
      conda_dir="$CONDA_PREFIX_1"
    fi
    ;;
  *)
    conda_dir="$CONDA_HOME"
    ;;
esac

case "$host" in
  artemis|poseidon|dionysus|maia|artemis-*|poseidon-*|dionysus-*|maia-*)
    source "$conda_dir"/bin/activate drl_env
    ;;
  a0[1-7]|slurm|a0[1-7]-*|slurm-*)
    source "$conda_dir"/bin/activate agents_env
    ;;
  *)
    source "$conda_dir"/bin/activate drl_env
    ;;
esac

# Optional first argument: the TOML configuration (default: the one for this host below)
config="${1:-}"
case "$host" in
  artemis|poseidon|dionysus|maia|artemis-*|poseidon-*|dionysus-*|maia-*|a0[1-7]|slurm|a0[1-7]-*|slurm-*)
    config="${config:-"$script_path"/env_configs/pursuit_vdn_legible_dqn_jax_slurm.toml}"
    ;;
  *)
    config="${config:-"$script_path"/env_configs/pursuit_vdn_legible_dqn_jax_local.toml}"
    ;;
esac
python "$script_path"/run_train_pursuit_legible_vdn_dqn_jax.py --config "$config"

conda deactivate
date
