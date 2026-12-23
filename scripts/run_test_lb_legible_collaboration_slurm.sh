#!/bin/bash

# Usage: bash scripts/run_test_lb_legible_collaboration_slurm.sh --toml <toml> [--mappo]
#   --toml <toml>  test parameters (required), e.g. scripts/test_configs/lb_legible_collaboration_default.toml (DQN teams) or
#                  scripts/test_configs/lb_mappo_collaboration_default.toml (MAPPO pairs)
#   --mappo        evaluate the end-to-end MAPPO pairs (run_test_lb_mappo_collaboration.py) instead of the DQN teams with the ToM
#                  follower (run_test_lb_legible_collaboration.py, the default); the TOML must then follow the MAPPO schema
# On the cluster hosts it submits one chained sbatch job per chunk of TESTS_PER_JOB tests, elsewhere it runs all the tests locally.

date;hostname;pwd
host="$(hostname -s)"
usage="Usage: $0 --toml <toml> [--mappo]"
config=""
mappo=0
while [ $# -gt 0 ]; do
  case "$1" in
    --toml)
      if [ $# -lt 2 ] || [ -z "$2" ]; then
        echo "--toml needs a file" >&2
        echo "$usage" >&2
        exit 1
      fi
      config="$2"
      shift 2
      ;;
    --toml=*)
      config="${1#--toml=}"
      shift
      ;;
    --mappo)
      mappo=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      echo "$usage" >&2
      exit 1
      ;;
  esac
done
if [ -z "$config" ]; then
  echo "The --toml option is required" >&2
  echo "$usage" >&2
  exit 1
fi
if [ ! -f "$config" ]; then
  echo "Configuration file $config not found" >&2
  echo "$usage" >&2
  exit 1
fi

case "$host" in
  a0[1-7]|slurm|slurm[0-9]|a0[1-7]-*|slurm-*|slurm[0-9]-*)
    logs_dir="/cfs/home/u001669/research/agent_legibility/logs/lb-foraging"
    data_dir="/cfs/home/u001669/research/agent_legibility/data"
    models_dir="/cfs/home/u001669/research/agent_legibility/models"
    qos=cheetah
    partition=gaips_phd
    ;;
  artemis|poseidon|dionysus|maia|artemis-*|poseidon-*|dionysus-*|maia-*)
    logs_dir="/mnt/scratch-artemis/miguelfaria/logs/lb-foraging"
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

# Prints the [TEST] and [ENV] values of the TOML file as shell assignments, after checking every key is present, known and valid.
# DQN schema (default): [TEST] N_TESTS, MODE, START_RUN, TESTS_PER_JOB, optional JAX and ORACLE (booleans: JAX-trained models, see
# run_test_lb_legible_collaboration.py --jax, and the oracle follower, see --oracle) and FOLLOWER_MODEL ("best" or a training seed, default
# "best": another seed gives cross-play, see --follower-model).
# MAPPO schema (--mappo): [TEST] N_TESTS, START_RUN, TESTS_PER_JOB, optional GOAL_ACCESS ("leader", "both" or "none", default "leader"),
# LEADER_MODEL ("best" or a training seed, default "best"), FOLLOWER_MODEL (same, default the leader's: another seed gives cross-play) and
# SAMPLE_ACTIONS (boolean, default false: greedy actions), LEGIBLE (boolean, default false: teams with a legible leader, needs
# GOAL_ACCESS "leader") and FOLLOWER_VARIANT ("baseline", "informed", "blind" or "legible": mixed pairs, the follower comes from a team of
# that variant; default "": the leader's team).
# Both: [ENV] FIELD_LEN, MAX_FOODS, SPAWN_FOODS and optional FOOD_LAYOUT (a layout of data/configs/layouts/lb_foraging/food_layouts.yaml,
# default "default": the locations of field_configs.yaml; MAX_FOODS must be its number of locations).
read_config() {
  python - "$1" "$2" <<'EOF'
import re
import sys
import tomllib

path, mappo = sys.argv[1], sys.argv[2] == '1'
if mappo:
	KEYS = {'TEST': {'N_TESTS': 'max_tests', 'START_RUN': 'start_run', 'TESTS_PER_JOB': 'tests_job'},
	        'ENV': {'FIELD_LEN': 'field_len', 'MAX_FOODS': 'max_foods', 'SPAWN_FOODS': 'max_spawn_foods'}}
	OPTIONAL = {'TEST': {'GOAL_ACCESS': 'leader', 'LEADER_MODEL': 'best', 'FOLLOWER_MODEL': '', 'SAMPLE_ACTIONS': False, 'LEGIBLE': False,
	                     'FOLLOWER_VARIANT': ''}}
else:
	KEYS = {'TEST': {'N_TESTS': 'max_tests', 'MODE': 'test_mode', 'START_RUN': 'start_run', 'TESTS_PER_JOB': 'tests_job'},
	        'ENV': {'FIELD_LEN': 'field_len', 'MAX_FOODS': 'max_foods', 'SPAWN_FOODS': 'max_spawn_foods'}}
	OPTIONAL = {'TEST': {'JAX': False, 'ORACLE': False, 'FOLLOWER_MODEL': 'best'}}
OPTIONAL['ENV'] = {'FOOD_LAYOUT': 'default'}
try:
	with open(path, 'rb') as config_file:
		config = tomllib.load(config_file)
except (OSError, tomllib.TOMLDecodeError, UnicodeError) as exc:
	sys.exit('Cannot read the configuration file %s: %s' % (path, exc))

errors = ['unknown table [%s]' % section for section in config if section not in KEYS]
values = {}
options = {}
for section, keys in KEYS.items():
	table = config.get(section)
	if not isinstance(table, dict):
		errors.append('missing table [%s]' % section)
		continue
	optional = OPTIONAL.get(section, {})
	errors += ['unknown key %s in [%s]%s' % (key, section, ' (MAPPO tests take another schema: is --mappo missing or not needed?)' if key in
	           ('MODE', 'JAX', 'ORACLE', 'GOAL_ACCESS', 'LEADER_MODEL', 'FOLLOWER_MODEL', 'SAMPLE_ACTIONS', 'LEGIBLE', 'FOLLOWER_VARIANT') else '')
	           for key in table if key not in keys and key not in optional]
	for key, default in optional.items():
		value = table.get(key, default)
		if type(value) is not type(default):
			errors.append('%s in [%s] must be %s' % (key, section, 'true or false' if type(default) is bool else 'a string'))
		else:
			options[key] = value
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
if mappo:
	if options.get('GOAL_ACCESS', 'leader') not in ('leader', 'both', 'none'):
		errors.append('GOAL_ACCESS must be "leader", "both" or "none"')
	if options.get('LEGIBLE') and options.get('GOAL_ACCESS') != 'leader':
		errors.append('LEGIBLE needs GOAL_ACCESS "leader"')
	if options.get('FOLLOWER_VARIANT', '') not in ('', 'baseline', 'informed', 'blind', 'legible'):
		errors.append('FOLLOWER_VARIANT must be "", "baseline", "informed", "blind" or "legible"')
	if options.get('FOLLOWER_VARIANT') == 'informed' and options.get('GOAL_ACCESS') == 'none':
		errors.append('FOLLOWER_VARIANT "informed" cannot be paired with GOAL_ACCESS "none"')
	if options.get('LEADER_MODEL') == '':
		errors.append('LEADER_MODEL must be "best" or a training seed')
for key in ('LEADER_MODEL', 'FOLLOWER_MODEL'):
	if key in options and options[key] not in ('', 'best') and not re.fullmatch(r'[0-9]+', options[key]):
		errors.append('%s must be "best" or a training seed' % key)
if not re.fullmatch(r'[A-Za-z0-9_-]+', options.get('FOOD_LAYOUT', 'default')):
	errors.append('FOOD_LAYOUT must be the name of a food layout')
if errors:
	sys.exit('Invalid configuration file %s:\n  %s' % (path, '\n  '.join(errors)))

for keys in KEYS.values():
	for key, var in keys.items():
		print('%s=%d' % (var, values[key]))
print('food_layout=%s' % (options['FOOD_LAYOUT'] if options['FOOD_LAYOUT'] != 'default' else ''))
if mappo:
	follower = options['FOLLOWER_MODEL'] or options['LEADER_MODEL']
	print('goal_access=%s' % options['GOAL_ACCESS'])
	print('leader_model=%s' % options['LEADER_MODEL'])
	print('follower_model=%s' % follower)
	print('follower_variant=%s' % options['FOLLOWER_VARIANT'])
	print('legible_flag=%s' % ("' --legible'" if options['LEGIBLE'] else "''"))
	print('sample_flag=%s' % ("' --sample-actions'" if options['SAMPLE_ACTIONS'] else "''"))
else:
	print('jax_flag=%s' % ("' --jax'" if options['JAX'] else "''"))
	print('oracle_flag=%s' % ("' --oracle'" if options['ORACLE'] else "''"))
	print('follower_seed=%s' % (options['FOLLOWER_MODEL'] if options['FOLLOWER_MODEL'] != 'best' else ''))
EOF
}

assignments="$(read_config "$config" "$mappo")" || exit 1
eval "$assignments"

# Test command (without the run range and directories) and the tag naming its sbatch scripts and jobs
if [ "$mappo" = 1 ]; then
  test_cmd="python ${script_path}/run_test_lb_mappo_collaboration.py --goal-access ${goal_access} --leader-model ${leader_model} --follower-model ${follower_model} --field-len ${field_len} --max-foods ${max_foods} --spawn-foods ${max_spawn_foods}${legible_flag}${follower_variant:+ --follower-variant ${follower_variant}}${sample_flag}"
  tag="mappo_${goal_access}${legible_flag:+_legible}_L${leader_model}_F${follower_variant:+${follower_variant}-}${follower_model}${sample_flag:+_sampled}"
  echo "Configuration $config: MAPPO pairs ($goal_access${legible_flag:+, legible leader}), leader $leader_model, follower ${follower_variant:+$follower_variant }$follower_model, $max_tests tests from run $start_run, $tests_job tests per job, field $field_len, $max_foods foods, $max_spawn_foods spawned${sample_flag:+, sampled actions}"
else
  test_cmd="python ${script_path}/run_test_lb_legible_collaboration.py --mode ${test_mode} --field-len ${field_len} --max-foods ${max_foods} --spawn-foods ${max_spawn_foods}${jax_flag}${oracle_flag}${follower_seed:+ --follower-model ${follower_seed}}"
  tag="${test_mode}${jax_flag:+_jax}${oracle_flag:+_oracle}${follower_seed:+_F${follower_seed}}"
  echo "Configuration $config: $max_tests tests from run $start_run, mode $test_mode, $tests_job tests per job, field $field_len, $max_foods foods, $max_spawn_foods spawned${jax_flag:+, JAX-trained models}${oracle_flag:+, oracle follower}${follower_seed:+, follower of seed ${follower_seed}}"
fi

if [ -n "$food_layout" ]; then
  test_cmd="${test_cmd} --food-layout ${food_layout}"
  tag="${tag}_foods-${food_layout}"
  echo "Food layout $food_layout"
fi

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

    # Generate the sbatch script for this job, chained after the previous one
    sbatch_script="${script_path}/sbatch_job_${tag}_${job}_${start_test}-${end_test}.sh"
    if [ $job -gt 1 ] ; then
      dependency="#SBATCH --dependency=afterok:${job_id}"
    else
      dependency=""
    fi
    cat > "$sbatch_script" <<EOF
#!/bin/bash
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=miguel.faria@tecnico.ulisboa.pt
#SBATCH --job-name=test_lb_legible_collaboration_${tag}_${job}_${start_test}_${end_test}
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
${test_cmd} --tests ${end_test} --start-run ${start_test} --logs-dir ${logs_dir} --models-dir ${models_dir} --data-dir ${data_dir}
EOF
    job_id=$(sbatch "$sbatch_script" | awk '{print $4}')
    echo "Job ID: "$job_id""
  done
else
  $test_cmd --tests "$max_tests" --start-run "$start_run"
fi

conda deactivate
date
