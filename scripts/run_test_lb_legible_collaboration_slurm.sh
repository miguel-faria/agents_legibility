#!/bin/bash

# Usage: bash scripts/run_test_lb_legible_collaboration_slurm.sh [<toml>]
# The test parameters come from the TOML file (default: test_configs/lb_legible_collaboration_default.toml next to this script).
# On artemis/poseidon it submits one chained sbatch job per chunk of TESTS_PER_JOB tests, elsewhere it runs all the tests locally.

date;hostname;pwd
host="$(hostname -s)"
usage="Usage: $0 [<toml>]"
if [ $# -gt 1 ]; then
  echo "$usage" >&2
  exit 1
fi

case "$host" in
  a0[1-7]|slurm|a0[1-7]-*|slurm-*)
    logs_dir="/cfs/home/u001669/research/agent_legibility/logs/lb-foraging"
    data_dir="/cfs/home/u001669/research/agent_legibility/data"
    models_dir="/cfs/home/u001669/research/agent_legibility/models"
    ;;
  artemis|poseidon|dionysus|maia|artemis-*|poseidon-*|dionysus-*|maia-*)
    logs_dir="/mnt/scratch-artemis/miguelfaria/logs/lb-foraging"
    data_dir="/mnt/data-artemis/miguelfaria/deep_rl/data"
    models_dir="/mnt/data-artemis/miguelfaria/deep_rl/models"
    ;;
  *)
    logs_dir="./logs"
    data_dir="./data"
    models_dir="./models"
    ;;
esac

case "$host" in
  artemis|poseidon|dionysus|maia|artemis-*|poseidon-*|dionysus-*|maia-*|a0[1-7]|slurm|a0[1-7]-*|slurm-*)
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

config="${1:-$script_path/test_configs/lb_legible_collaboration_default.toml}"
if [ ! -f "$config" ]; then
  echo "Configuration file $config not found" >&2
  echo "$usage" >&2
  exit 1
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
  a0[1-7]|slurm|a0[1-7]-*|slurm-*)
    source "$conda_dir"/bin/activate agents_env
    ;;
  *)
    source "$conda_dir"/bin/activate drl_env
    ;;
esac

# Prints the [TEST] and [ENV] values of the TOML file as shell assignments, after checking every key is present, known and valid
# (JAX and ORACLE, booleans, are the only optional keys: true evaluates the JAX-trained models, see run_test_lb_legible_collaboration.py --jax,
# and true uses the oracle follower, told the leader's true target, see --oracle)
read_config() {
  python - "$1" <<'EOF'
import sys
import tomllib

KEYS = {'TEST': {'N_TESTS': 'max_tests', 'MODE': 'test_mode', 'START_RUN': 'start_run', 'TESTS_PER_JOB': 'tests_job'},
        'ENV': {'FIELD_LEN': 'field_len', 'MAX_FOODS': 'max_foods', 'SPAWN_FOODS': 'max_spawn_foods'}}
OPTIONAL = {'TEST': {'JAX': False, 'ORACLE': False}}
path = sys.argv[1]
try:
	with open(path, 'rb') as config_file:
		config = tomllib.load(config_file)
except (OSError, tomllib.TOMLDecodeError, UnicodeError) as exc:
	sys.exit('Cannot read the configuration file %s: %s' % (path, exc))

errors = ['unknown table [%s]' % section for section in config if section not in KEYS]
values = {}
for section, keys in KEYS.items():
	table = config.get(section)
	if not isinstance(table, dict):
		errors.append('missing table [%s]' % section)
		continue
	optional = OPTIONAL.get(section, {})
	errors += ['unknown key %s in [%s]' % (key, section) for key in table if key not in keys and key not in optional]
	for key, default in optional.items():
		if type(table.get(key, default)) is not bool:
			errors.append('%s in [%s] must be true or false' % (key, section))
	for key in keys:
		if key not in table:
			errors.append('missing key %s in [%s]' % (key, section))
		elif type(table[key]) is not int:
			errors.append('%s in [%s] must be an integer' % (key, section))
		else:
			values[key] = table[key]

checks = [('N_TESTS', lambda v: v > 0, 'must be positive'), ('TESTS_PER_JOB', lambda v: v > 0, 'must be positive'),
          ('MODE', lambda v: v in (0, 1, 2, 3), 'must be 0, 1, 2 or 3'), ('FIELD_LEN', lambda v: v > 0, 'must be positive'),
          ('MAX_FOODS', lambda v: v > 0, 'must be positive'), ('SPAWN_FOODS', lambda v: v > 0, 'must be positive')]
errors += ['%s %s' % (key, msg) for key, check, msg in checks if key in values and not check(values[key])]
if {'START_RUN', 'N_TESTS'} <= values.keys() and not 0 <= values['START_RUN'] < values['N_TESTS']:
	errors.append('START_RUN must be at least 0 and smaller than N_TESTS')
if {'SPAWN_FOODS', 'MAX_FOODS'} <= values.keys() and values['SPAWN_FOODS'] > values['MAX_FOODS']:
	errors.append('SPAWN_FOODS must not exceed MAX_FOODS')
if errors:
	sys.exit('Invalid configuration file %s:\n  %s' % (path, '\n  '.join(errors)))

for keys in KEYS.values():
	for key, var in keys.items():
		print('%s=%d' % (var, values[key]))
print('jax_flag=%s' % ("' --jax'" if config['TEST'].get('JAX', False) else "''"))
print('oracle_flag=%s' % ("' --oracle'" if config['TEST'].get('ORACLE', False) else "''"))
EOF
}

assignments="$(read_config "$config")" || exit 1
eval "$assignments"
echo "Configuration $config: $max_tests tests from run $start_run, mode $test_mode, $tests_job tests per job, field $field_len, $max_foods foods, $max_spawn_foods spawned${jax_flag:+, JAX-trained models}${oracle_flag:+, oracle follower}"

n_tests=$(( max_tests - start_run))
n_jobs=$(( (n_tests + tests_job - 1) / tests_job ))

case "$host" in
  a0[1-7]|slurm|a0[1-7]-*|slurm-*)
  for (( job=1; job<=n_jobs; job++ )); do
    start_test=$(( start_run + (job - 1) * tests_job ))
    end_test=$(( start_test + tests_job ))
    # Adjust the end test for the last job if it exceeds the total tests
    if [ $end_test -gt $max_tests ]; then
      end_test=$max_tests
    fi

    echo "Launching job "$job" out of "$n_jobs", starting at "$start_test" and ending at "$end_test""

    # Generate the sbatch script for this job
    sbatch_script=""$script_path"/sbatch_job_"$test_mode"${jax_flag:+_jax}${oracle_flag:+_oracle}_"$job"_"$start_test"-"$end_test".sh"
    if [ $job -gt 1 ] ; then
      cat > "$sbatch_script" <<EOF
#!/bin/bash
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=miguel.faria@tecnico.ulisboa.pt
#SBATCH --job-name=test_lb_legible_collaboration_${test_mode}${jax_flag:+_jax}${oracle_flag:+_oracle}_${job}_${start_test}_${end_test}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=8G
#SBATCH --qos=cheetah
#SBATCH --output=job-%x-%j.out
#SBATCH --partition=gaips_phd
#SBATCH --dependency=afterok:${job_id}
python ${script_path}/run_test_lb_legible_collaboration.py --tests ${end_test} --start-run ${start_test} --mode ${test_mode} --field-len ${field_len} --max-foods ${max_foods} --spawn-foods ${max_spawn_foods}${jax_flag}${oracle_flag} --logs-dir ${logs_dir} --models-dir ${models_dir} --data-dir ${data_dir}
EOF

    else
      cat > "$sbatch_script" <<EOF
#!/bin/bash
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=miguel.faria@tecnico.ulisboa.pt
#SBATCH --job-name=test_lb_legible_collaboration_${test_mode}${jax_flag:+_jax}${oracle_flag:+_oracle}_${job}_${start_test}_${end_test}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=8G
#SBATCH --qos=cheetah
#SBATCH --output=job-%x-%j.out
#SBATCH --partition=gaips_phd
python ${script_path}/run_test_lb_legible_collaboration.py --tests ${end_test} --start-run ${start_test} --mode ${test_mode} --field-len ${field_len} --max-foods ${max_foods} --spawn-foods ${max_spawn_foods}${jax_flag}${oracle_flag} --logs-dir ${logs_dir} --models-dir ${models_dir} --data-dir ${data_dir}
EOF

    fi
    job_id=$(sbatch "$sbatch_script" | awk '{print $4}')
    echo "Job ID: "$job_id""
  done
  ;;
  artemis|poseidon|dionysus|maia|artemis-*|poseidon-*|dionysus-*|maia-*)
  for (( job=1; job<=n_jobs; job++ )); do
    start_test=$(( start_run + (job - 1) * tests_job ))
    end_test=$(( start_test + tests_job ))
    # Adjust the end test for the last job if it exceeds the total tests
    if [ $end_test -gt $max_tests ]; then
      end_test=$max_tests
    fi

    echo "Launching job "$job" out of "$n_jobs", starting at "$start_test" and ending at "$end_test""

    # Generate the sbatch script for this job
    sbatch_script=""$script_path"/sbatch_job_"$test_mode"${jax_flag:+_jax}${oracle_flag:+_oracle}_"$job"_"$start_test"-"$end_test".sh"
    if [ $job -gt 1 ] ; then
      cat > "$sbatch_script" <<EOF
#!/bin/bash
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=miguel.faria@tecnico.ulisboa.pt
#SBATCH --job-name=test_lb_legible_collaboration_${test_mode}${jax_flag:+_jax}${oracle_flag:+_oracle}_${job}_${start_test}_${end_test}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=8G
#SBATCH --qos=gpu-short
#SBATCH --output=job-%x-%j.out
#SBATCH --partition=a6000
#SBATCH --dependency=afterok:${job_id}
python ${script_path}/run_test_lb_legible_collaboration.py --tests ${end_test} --start-run ${start_test} --mode ${test_mode} --field-len ${field_len} --max-foods ${max_foods} --spawn-foods ${max_spawn_foods}${jax_flag}${oracle_flag} --logs-dir ${logs_dir} --models-dir ${models_dir} --data-dir ${data_dir}
EOF

    else
      cat > "$sbatch_script" <<EOF
#!/bin/bash
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=miguel.faria@tecnico.ulisboa.pt
#SBATCH --job-name=test_lb_legible_collaboration_${test_mode}${jax_flag:+_jax}${oracle_flag:+_oracle}_${job}_${start_test}_${end_test}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=8G
#SBATCH --qos=gpu-short
#SBATCH --output=job-%x-%j.out
#SBATCH --partition=a6000
python ${script_path}/run_test_lb_legible_collaboration.py --tests ${end_test} --start-run ${start_test} --mode ${test_mode} --field-len ${field_len} --max-foods ${max_foods} --spawn-foods ${max_spawn_foods}${jax_flag}${oracle_flag} --logs-dir ${logs_dir} --models-dir ${models_dir} --data-dir ${data_dir}
EOF

    fi
    job_id=$(sbatch "$sbatch_script" | awk '{print $4}')
    echo "Job ID: "$job_id""
  done
  ;;
  *)
    python "$script_path"/run_test_lb_legible_collaboration.py --tests "$max_tests" --start-run "$start_run" --mode "$test_mode" --field-len "$field_len" --max-foods "$max_foods" --spawn-foods "$max_spawn_foods"$jax_flag$oracle_flag
  ;;
esac

conda deactivate
date
