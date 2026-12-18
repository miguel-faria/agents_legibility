#!/bin/bash

#SBATCH --mail-type=BEGIN,END,FAIL         # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=miguel.faria@tecnico.ulisboa.pt
#SBATCH --job-name=test_lb_single_dqn
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=shard:10
#SBATCH --time=144:00:00
#SBATCH --mem-per-cpu=1000
#SBATCH --output="job-%x-%j.out"

# Test the optimal LB-Foraging single DQN models.
# Usage: sbatch scripts/run_test_lb_single_dqn_slurm.sh [run_test_lb_single_dqn.py arguments, e.g. --test-mode single_food --limits 1 8]

date;hostname;pwd

if [ -n "${SLURM_JOB_ID:-}" ] ; then
  job_command="$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2}' | head -n 1)"
  script_path=$(dirname "${job_command%% *}")   # Command= may also list the script arguments
else
  script_path="$( cd -- "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 ; pwd -P )"
fi

if [ -z "$CONDA_PREFIX_1" ] ; then
  conda_dir="${CONDA_PREFIX:-$CONDA_HOME}"
else
  conda_dir="$CONDA_PREFIX_1"
fi
case "$(hostname -s)" in
  a0[1-7]|slurm|slurm[0-9]|a0[1-7]-*|slurm-*|slurm[0-9]-*)
    source "$conda_dir"/bin/activate agents_env
    ;;
  *)
    source "$conda_dir"/bin/activate drl_env
    ;;
esac

python "$script_path"/run_test_lb_single_dqn.py "$@"

conda deactivate
date
