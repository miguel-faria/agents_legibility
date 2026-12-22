#!/bin/bash

# Usage: bash scripts/run_test_pursuit_legible_collaboration_slurm.sh [-n tests] [-m mode] [-s start run] [-j tests per job]
#        [--preys N] [--hunters N] [--prey-type idle|random|greedy] [--field N] [--jax] [--follower-model best|<seed>] [--toml <toml>]
#   --toml <toml>            test parameters, e.g. scripts/test_configs/pursuit_legible_collaboration_default.toml; the other flags override its values
#   --follower-model <seed>  cross-play: followers with the latest models of a training seed instead of the best ones
# On the cluster hosts (a0[1-7], slurm, slurm[0-9]; artemis, poseidon, dionysus, maia) it submits one chained sbatch job per chunk of -j tests, elsewhere it runs all the tests locally.

date;hostname;pwd
options=$(getopt -o n:,m:,s:,j: -l preys:,hunters:,prey-type:,field:,jax,follower-model:,toml: -- "$@") || exit 1
host="$(hostname -s)"
# Only the flags and the TOML file set the options, not the environment
unset config max_tests test_mode start_run tests_job max_preys n_hunters prey_type field_len jax_flag follower_model n_catch max_steps
case "$host" in
  a0[1-7]|slurm|slurm[0-9]|a0[1-7]-*|slurm-*|slurm[0-9]-*)
    on_cluster=1
    conda_env=agents_env
    logs_dir="/cfs/home/u001669/research/agent_legibility/logs/pursuit"
    data_dir="/cfs/home/u001669/research/agent_legibility/data"
    models_dir="/cfs/home/u001669/research/agent_legibility/models"
    qos=cheetah
    partition=gaips_phd
    ;;
  artemis|poseidon|dionysus|maia|artemis-*|poseidon-*|dionysus-*|maia-*)
    on_cluster=1
    conda_env=drl_env
    logs_dir="/mnt/scratch-artemis/miguelfaria/logs/pursuit"
    data_dir="/mnt/data-artemis/miguelfaria/deep_rl/data"
    models_dir="/mnt/data-artemis/miguelfaria/deep_rl/models"
    qos=gpu-short
    partition=a6000
    ;;
  *)
    on_cluster=0
    conda_env=drl_env
    logs_dir="./logs"
    data_dir="./data"
    models_dir="./models"
    ;;
esac

eval set -- "$options"

while [ $# -gt 0 ]
do
  case $1 in
    -n) max_tests=${2}; shift ;;
    -m) test_mode=${2}; shift ;;
    -s) start_run=${2}; shift ;;
    -j) tests_job=${2}; shift ;;
    --preys) max_preys=${2}; shift ;;
    --hunters) n_hunters=${2}; shift ;;
    --prey-type) prey_type=${2}; shift ;;
    --field) field_len=${2}; shift ;;
    --jax) jax_flag=" --jax" ;;
    --follower-model)
      case "$2" in
        best) ;;
        ''|*[!0-9]*) echo "$0: --follower-model must be best or a training seed" >&2; exit 1 ;;
      esac
      follower_model="$2"
      shift ;;
    --toml)
      config="$2"
      if [ ! -f "$config" ]; then
        echo "Configuration file $config not found" >&2
        exit 1
      fi
      shift ;;
    (--) shift; break ;;
    (-*) echo "$0: error - unrecognized option $1" 1>&2; exit 1 ;;
    (*) break ;;
    esac
    shift
done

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
  conda_dir="${CONDA_PREFIX_1:-${CONDA_PREFIX:-$CONDA_HOME}}"
else
  conda_dir="$CONDA_HOME"
fi

source "$conda_dir"/bin/activate "$conda_env"

# Prints the values of the TOML file as shell defaults (": ${var:=value}", so that the command line flags win), after checking them.
# [TEST] N_TESTS, MODE, START_RUN, TESTS_PER_JOB, optional JAX (boolean) and FOLLOWER_MODEL ("best" or a training seed);
# [ENV] FIELD_LEN, N_HUNTERS, N_PREYS, PREY_TYPE, optional N_CATCH and EPISODE_STEPS.
read_config() {
  python - "$1" <<'EOF'
import re
import sys
import tomllib

path = sys.argv[1]
# key -> (shell variable, type, check, message, optional)
positive = (lambda v: v > 0, 'must be positive')
KEYS = {
	'TEST': {'N_TESTS': ('max_tests', int, *positive, False), 'MODE': ('test_mode', int, lambda v: v in (0, 1, 2, 3), 'must be 0, 1, 2 or 3', False),
	         'START_RUN': ('start_run', int, lambda v: v >= 0, 'must be at least 0', False), 'TESTS_PER_JOB': ('tests_job', int, *positive, False),
	         'JAX': ('jax_flag', bool, lambda v: True, '', True),
	         'FOLLOWER_MODEL': ('follower_model', str, lambda v: re.fullmatch(r'best|[0-9]+', v), 'must be "best" or a training seed', True)},
	'ENV': {'FIELD_LEN': ('field_len', int, *positive, False), 'N_HUNTERS': ('n_hunters', int, lambda v: v > 1, 'must be at least 2', False),
	        'N_PREYS': ('max_preys', int, *positive, False),
	        'PREY_TYPE': ('prey_type', str, lambda v: v in ('idle', 'greedy', 'random'), 'must be "idle", "greedy" or "random"', False),
	        'N_CATCH': ('n_catch', int, lambda v: 1 <= v <= 4, 'must be between 1 and 4', True), 'EPISODE_STEPS': ('max_steps', int, *positive, True)}}
TYPES = {int: 'an integer', bool: 'true or false', str: 'a string'}
try:
	with open(path, 'rb') as config_file:
		config = tomllib.load(config_file)
except (OSError, tomllib.TOMLDecodeError, UnicodeError) as exc:
	sys.exit('Cannot read the configuration file %s: %s' % (path, exc))

errors = ['unknown table [%s]' % section for section in config if section not in KEYS]
lines = []
for section, keys in KEYS.items():
	table = config.get(section)
	if not isinstance(table, dict):
		errors.append('missing table [%s]' % section)
		continue
	errors += ['unknown key %s in [%s]' % (key, section) for key in table if key not in keys]
	for key, (var, kind, check, message, optional) in keys.items():
		if key not in table:
			if not optional:
				errors.append('missing key %s in [%s]' % (key, section))
		elif type(table[key]) is not kind:
			errors.append('%s in [%s] must be %s' % (key, section, TYPES[kind]))
		elif not check(table[key]):
			errors.append('%s %s' % (key, message))
		elif kind is not bool:
			lines.append(': "${%s:=%s}"' % (var, table[key]))
		elif table[key]:
			lines.append('%s=" --jax"' % var)
if errors:
	sys.exit('Invalid configuration file %s:\n  %s' % (path, '\n  '.join(errors)))
print('\n'.join(lines))
EOF
}

if [ -n "$config" ]; then
  assignments="$(read_config "$config")" || exit 1
  eval "$assignments"
fi

if [ -z "$max_tests" ]; then
  max_tests=250
fi

if [ -z "$test_mode" ]; then
  test_mode=2
fi

if [ -z "$start_run" ]; then
  start_run=0
fi

if [ -z "$tests_job" ]; then
  tests_job=10
fi

if [ -z "$max_preys" ]; then
  max_preys=7
fi

if [ -z "$n_hunters" ]; then
  n_hunters=2
fi

if [ -z "$prey_type" ]; then
  prey_type="idle"
fi

if [ -z "$field_len" ]; then
  field_len=10
fi

if [ "$start_run" -ge "$max_tests" ]; then
  echo "The start run ($start_run) must be smaller than the number of tests ($max_tests)" >&2
  exit 1
fi
follower_seed="${follower_model#best}"
env_args="${n_catch:+ --required-hunters ${n_catch}}${max_steps:+ --steps ${max_steps}}"

n_tests=$(( max_tests - start_run))
n_jobs=$(( (n_tests + tests_job - 1) / tests_job ))

if [ "$on_cluster" = 1 ]; then
  for (( job=1; job<=n_jobs; job++ )); do
    start_test=$(( start_run + (job - 1) * tests_job ))
    end_test=$(( start_test + tests_job ))
    # Adjust the end test for the last job if it exceeds the total tests
    if [ $end_test -gt $max_tests ]; then
      end_test=$max_tests
    fi

    echo "Launching job "$job" out of "$n_jobs", starting at "$start_test" and ending at "$end_test""

    # Generate the sbatch script for this job
    sbatch_script=""$script_path"/sbatch_job_"$prey_type"_"$field_len"_"$test_mode""${follower_seed:+_F${follower_seed}}"_"$job"_"$start_test"-"$end_test".sh"
    if [ $job -gt 1 ] ; then
      cat > "$sbatch_script" <<EOF
#!/bin/bash
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=miguel.faria@tecnico.ulisboa.pt
#SBATCH --job-name=test_pursuit_legible_collaboration_${prey_type}_${field_len}_${test_mode}${follower_seed:+_F${follower_seed}}_${job}_${start_test}_${end_test}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:1
# #SBATCH --gres=gpu:quadro6000:1
#SBATCH --time=04:00:00
#SBATCH --mem=8G
#SBATCH --qos=${qos}
#SBATCH --output=job-%x-%j.out
#SBATCH --partition=${partition}
#SBATCH --dependency=afterok:${job_id}
source $conda_dir/bin/activate ${conda_env}
python ${script_path}/run_test_pursuit_legible_collaboration.py --tests ${end_test} --start-run ${start_test} --mode ${test_mode} --field-len ${field_len} --preys ${max_preys} --hunters ${n_hunters} --prey-type ${prey_type}${env_args}${jax_flag}${follower_seed:+ --follower-model ${follower_seed}} --logs-dir ${logs_dir} --models-dir ${models_dir} --data-dir ${data_dir}
conda deactivate
EOF

    else
      cat > "$sbatch_script" <<EOF
#!/bin/bash
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=miguel.faria@tecnico.ulisboa.pt
#SBATCH --job-name=test_pursuit_legible_collaboration_${prey_type}_${field_len}_${test_mode}${follower_seed:+_F${follower_seed}}_${job}_${start_test}_${end_test}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:1
# #SBATCH --gres=gpu:quadro6000:1
#SBATCH --time=04:00:00
#SBATCH --mem=8G
#SBATCH --qos=${qos}
#SBATCH --output=job-%x-%j.out
#SBATCH --partition=${partition}
source $conda_dir/bin/activate ${conda_env}
python ${script_path}/run_test_pursuit_legible_collaboration.py --tests ${end_test} --start-run ${start_test} --mode ${test_mode} --field-len ${field_len} --preys ${max_preys} --hunters ${n_hunters} --prey-type ${prey_type}${env_args}${jax_flag}${follower_seed:+ --follower-model ${follower_seed}} --logs-dir ${logs_dir} --models-dir ${models_dir} --data-dir ${data_dir}
conda deactivate
EOF

    fi
    job_id=$(sbatch "$sbatch_script" | awk '{print $4}')
    echo "Job ID: "$job_id""
  done
else
  python "$script_path"/run_test_pursuit_legible_collaboration.py --tests "$max_tests" --start-run "$start_run" --mode "$test_mode" --field-len "$field_len" --preys "$max_preys" --hunters "$n_hunters" --prey-type "$prey_type"$env_args$jax_flag${follower_seed:+ --follower-model $follower_seed}
fi

conda deactivate
date
