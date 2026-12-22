#!/bin/bash

#SBATCH --mail-type=BEGIN,END,FAIL         # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=miguel.faria@tecnico.ulisboa.pt
#SBATCH --job-name=train_vdn_dqn
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=8G
#SBATCH --output="job-%x-%j.out"

# Run one of the TOML-configured DQN (or MAPPO) training launchers (as a Slurm job or directly).
#
# Usage: bash scripts/run_train_dqn_slurm_conda.sh --env {lb_foraging|pursuit|overcooked} [--agent {optimal|legible}] [--algo {dqn|mappo}]
#                                                  [--jax] [--toml <toml>] [--recipes {default|custom}]
#   --env    environment (required); overcooked only with --jax
#   --agent  kind of agent: optimal (task reward) or legible (legibility reward); required with --algo dqn, optional with
#            --algo mappo (default optimal: the end-to-end baseline; legible: team with a legible leader)
#   --algo   training algorithm: dqn (default) or mappo
#   --jax    use the vectorised JAX versions of the environments and trainers (required by mappo, pursuit and overcooked)
#   --recipes  Overcooked only: default (the layouts' own recipes) or custom (data/configs/overcooked/custom_recipes.yaml),
#            passed to the launcher's --recipes
#   --toml   launcher configuration; without it, the default configuration of this host below is used (LB-Foraging optimal
#            has no default on the cluster hosts: pass one of env_configs/lb_vdn_single_dqn[_jax]_slurm_s{8,10,15,20}.toml)
# Options also take the --option=value form.
#   --env lb_foraging --algo dqn [--jax] -> run_train_lb_vdn_{single,legible}_dqn[_jax].py
#   --env lb_foraging --algo mappo --jax -> run_train_lb_mappo_jax.py (end-to-end MAPPO baseline), with --agent legible
#                                           run_train_lb_mappo_legible_jax.py (needs its reference leader trained first)
#   --env {pursuit|overcooked} --algo mappo --jax -> run_train_{pursuit|overcooked}_mappo[_legible]_jax.py (as above)
#   --env pursuit --algo dqn --jax       -> run_train_pursuit_{single,legible}_vdn_dqn_jax.py (the NumPy Pursuit trainers have
#                                           their own wrappers: run_train_pursuit_{single,legible}_vdn_slurm_conda.sh)
#   --env overcooked --algo dqn --jax    -> run_train_overcooked_{single,legible}_vdn_dqn_jax.py (train the optimal models first)

date;hostname;pwd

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
if [ -n "$config" ] && [ ! -f "$config" ]; then
  echo "Configuration file $config not found" >&2
  echo "$usage" >&2
  exit 1
fi

# launcher, default configuration on the cluster hosts, default configuration elsewhere
case "$env_name:$agent_type:$algo:$variant" in
  lb_foraging:optimal:dqn:numpy) launcher=run_train_lb_vdn_single_dqn.py; cluster_config=; local_config=lb_vdn_single_dqn.toml ;;
  lb_foraging:legible:dqn:numpy) launcher=run_train_lb_vdn_legible_dqn.py; cluster_config=lb_vdn_legible_dqn_slurm.toml; local_config=lb_vdn_legible_dqn_local.toml ;;
  lb_foraging:optimal:dqn:jax) launcher=run_train_lb_vdn_single_dqn_jax.py; cluster_config=; local_config=lb_vdn_single_dqn_jax.toml ;;
  lb_foraging:legible:dqn:jax) launcher=run_train_lb_vdn_legible_dqn_jax.py; cluster_config=lb_vdn_legible_dqn_jax_slurm.toml; local_config=lb_vdn_legible_dqn_jax_local.toml ;;
  lb_foraging:optimal:mappo:jax) launcher=run_train_lb_mappo_jax.py; cluster_config=lb_mappo_jax_slurm.toml; local_config=lb_mappo_jax_local.toml ;;
  lb_foraging:legible:mappo:jax) launcher=run_train_lb_mappo_legible_jax.py; cluster_config=lb_mappo_legible_jax_slurm.toml; local_config=lb_mappo_legible_jax_local.toml ;;
  pursuit:optimal:dqn:jax) launcher=run_train_pursuit_single_vdn_dqn_jax.py; cluster_config=pursuit_vdn_single_dqn_jax_slurm.toml; local_config=pursuit_vdn_single_dqn_jax_local.toml ;;
  pursuit:legible:dqn:jax) launcher=run_train_pursuit_legible_vdn_dqn_jax.py; cluster_config=pursuit_vdn_legible_dqn_jax_slurm.toml; local_config=pursuit_vdn_legible_dqn_jax_local.toml ;;
  pursuit:optimal:mappo:jax) launcher=run_train_pursuit_mappo_jax.py; cluster_config=pursuit_mappo_jax_slurm.toml; local_config=pursuit_mappo_jax_local.toml ;;
  pursuit:legible:mappo:jax) launcher=run_train_pursuit_mappo_legible_jax.py; cluster_config=pursuit_mappo_legible_jax_slurm.toml; local_config=pursuit_mappo_legible_jax_local.toml ;;
  overcooked:optimal:dqn:jax) launcher=run_train_overcooked_single_vdn_dqn_jax.py; cluster_config=overcooked_vdn_single_dqn_jax_slurm.toml; local_config=overcooked_vdn_single_dqn_jax_local.toml ;;
  overcooked:legible:dqn:jax) launcher=run_train_overcooked_legible_vdn_dqn_jax.py; cluster_config=overcooked_vdn_legible_dqn_jax_slurm.toml; local_config=overcooked_vdn_legible_dqn_jax_local.toml ;;
  overcooked:optimal:mappo:jax) launcher=run_train_overcooked_mappo_jax.py; cluster_config=overcooked_mappo_jax_slurm.toml; local_config=overcooked_mappo_jax_local.toml ;;
  overcooked:legible:mappo:jax) launcher=run_train_overcooked_mappo_legible_jax.py; cluster_config=overcooked_mappo_legible_jax_slurm.toml; local_config=overcooked_mappo_legible_jax_local.toml ;;
  *:*:mappo:numpy)
    echo "MAPPO is only implemented for the JAX environments: add --jax" >&2
    echo "$usage" >&2
    exit 1
    ;;
  overcooked:*:dqn:numpy)
    echo "Overcooked is only implemented in JAX: add --jax" >&2
    echo "$usage" >&2
    exit 1
    ;;
  pursuit:*:dqn:numpy)
    echo "The NumPy Pursuit trainers have their own wrappers: run_train_pursuit_{single,legible}_vdn_slurm_conda.sh (or add --jax)" >&2
    echo "$usage" >&2
    exit 1
    ;;
  *)
    echo "Invalid combination: --env $env_name --agent $agent_type --algo $algo$([ "$variant" = jax ] && echo ' --jax')" >&2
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
  artemis|poseidon|dionysus|maia|artemis-*|poseidon-*|dionysus-*|maia-*|a0[1-7]|slurm|slurm[0-9]|a0[1-7]-*|slurm-*|slurm[0-9]-*)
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
    echo "--env $env_name --agent $agent_type --algo $algo ($variant) has no default TOML configuration on $host: pass one with --toml" >&2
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
  a0[1-7]|slurm|slurm[0-9]|a0[1-7]-*|slurm-*|slurm[0-9]-*)
    source "$conda_dir"/bin/activate agents_env
    ;;
  *)
    source "$conda_dir"/bin/activate drl_env
    ;;
esac

launcher_args=(--config "$config")
if [ -n "$recipes" ]; then
  launcher_args+=(--recipes "$recipes")
fi
python "$script_path/$launcher" "${launcher_args[@]}"

conda deactivate
date
