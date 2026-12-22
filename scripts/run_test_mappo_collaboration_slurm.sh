#!/bin/bash

# Usage: bash scripts/run_test_mappo_collaboration_slurm.sh --env {lb_foraging|pursuit|overcooked} --toml <toml> [--recipes {default|custom}]
#   --env          environment of the MAPPO pairs (required)
#   --toml <toml>  test parameters (required), e.g. scripts/test_configs/{lb,pursuit,overcooked}_mappo_collaboration_default.toml
#   --recipes      Overcooked only: default (the layout's own recipes) or custom (models trained with the custom recipe list of
#                  data/configs/overcooked/custom_recipes.yaml)
# On the cluster hosts it submits one chained sbatch job per chunk of TESTS_PER_JOB tests, elsewhere it runs all the tests locally.
# LB-Foraging runs run_test_lb_legible_collaboration_slurm.sh --mappo, the others run_test_mappo_collaboration.py.

usage="Usage: $0 --env {lb_foraging|pursuit|overcooked} --toml <toml> [--recipes {default|custom}]"
recipes=""
env_name=""
config=""
while [ $# -gt 0 ]; do
  case "$1" in
    --env|--toml|--recipes)
      if [ $# -lt 2 ] || [ -z "$2" ]; then
        echo "$1 needs a value" >&2
        echo "$usage" >&2
        exit 1
      fi
      option="$1"
      value="$2"
      shift 2
      ;;
    --env=*|--toml=*|--recipes=*)
      option="${1%%=*}"
      value="${1#*=}"
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      echo "$usage" >&2
      exit 1
      ;;
  esac
  case "$option" in
    --env) env_name="$value" ;;
    --toml) config="$value" ;;
    --recipes) recipes="$value" ;;
  esac
done
case "$env_name" in
  lb_foraging|pursuit|overcooked) ;;
  *)
    echo "The --env option is required and must be lb_foraging, pursuit or overcooked" >&2
    echo "$usage" >&2
    exit 1
    ;;
esac
if [ -z "$config" ] || [ ! -f "$config" ]; then
  echo "The --toml option is required and must be an existing file (got '$config')" >&2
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
if [ "$env_name" = lb_foraging ]; then
  exec bash "$(dirname "${BASH_SOURCE[0]}")/run_test_lb_legible_collaboration_slurm.sh" --toml "$config" --mappo
fi

date;hostname;pwd
host="$(hostname -s)"

case "$host" in
  a0[1-7]|slurm|slurm[0-9]|a0[1-7]-*|slurm-*|slurm[0-9]-*)
    logs_dir="/cfs/home/u001669/research/agent_legibility/logs/${env_name}"
    data_dir="/cfs/home/u001669/research/agent_legibility/data"
    models_dir="/cfs/home/u001669/research/agent_legibility/models"
    qos=cheetah
    partition=gaips_phd
    ;;
  artemis|poseidon|dionysus|maia|artemis-*|poseidon-*|dionysus-*|maia-*)
    logs_dir="/mnt/scratch-artemis/miguelfaria/logs/${env_name}"
    data_dir="/mnt/data-artemis/miguelfaria/deep_rl/data"
    models_dir="/mnt/data-artemis/miguelfaria/deep_rl/models"
    qos=gpu-short
    partition=a6000
    ;;
  *)
    logs_dir="./logs"
    data_dir="./data"
    models_dir="./models"
    ;;
esac

case "$host" in
  artemis|poseidon|dionysus|maia|artemis-*|poseidon-*|dionysus-*|maia-*|a0[1-7]|slurm|slurm[0-9]|a0[1-7]-*|slurm-*|slurm[0-9]-*)
    on_cluster=1
    ;;
  *)
    on_cluster=0
    ;;
esac

if [ -n "${SLURM_JOB_ID:-}" ] ; then
  IFS=' '
  read -ra newarr <<< "$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2}')"
  script_path=$(dirname "${newarr[0]}")
else
  script_path="$( cd -- "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 ; pwd -P )"
fi

#module load python cuda
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.25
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

test_cmd=(python "${script_path}/run_test_mappo_collaboration.py" --env "$env_name" --config "$(realpath "$config")")
if [ -n "$recipes" ]; then
  test_cmd+=(--recipes "$recipes")
fi
# One line per job: tag, first run, last run + 1 (also checks the TOML file)
jobs="$("${test_cmd[@]}" --list-jobs)" || exit 1

if [ "$on_cluster" = 1 ]; then
  job_id=""
  while read -r tag start_test end_test; do
    echo "Launching job $tag, starting at $start_test and ending at $end_test"
    sbatch_script="${script_path}/sbatch_job_${tag}_${start_test}-${end_test}.sh"
    dependency=""
    if [ -n "$job_id" ]; then
      dependency="#SBATCH --dependency=afterok:${job_id}"
    fi
    cat > "$sbatch_script" <<EOF
#!/bin/bash
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=miguel.faria@tecnico.ulisboa.pt
#SBATCH --job-name=test_${tag}_${start_test}_${end_test}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=8G
#SBATCH --qos=${qos}
#SBATCH --output=job-%x-%j.out
#SBATCH --partition=${partition}
${dependency}
$(printf '%q ' "${test_cmd[@]}")--tests ${end_test} --start-run ${start_test} --logs-dir ${logs_dir} --models-dir ${models_dir} --data-dir ${data_dir}
EOF
    job_id=$(sbatch "$sbatch_script" | awk '{print $4}')
    echo "Job ID: $job_id"
  done <<< "$jobs"
else
  "${test_cmd[@]}"
fi

conda deactivate
date
