# Legible Agents using Deep RL

This repository focuses on developing legibility for agents using deep RL tools.

Legibility is an important ability for agents that have to be part of a team or have to collaborate with others in an 
environment.

Our work here focus on developing approaches that allow artificial agents to display legible behaviours both in pure 
collaborative scenarios -- scenarios where all members of a team have to cooperate to fulfill each objective/task -- or
mixed collaboration scenarios -- scenarios where some objectives/tasks require all agents to fulfill while others can be
fulfilled by a subset of team members.

## Repository structure

| Path | Contents |
|------|----------|
| `src/dl_envs/` | Environments: `lb_foraging` (cooperative Level-Based Foraging), `lb_foraging_jax` (pure-JAX copy of the cooperative LB-Foraging env, usable with `vmap`/`lax.scan`), `pursuit` (predator–prey / pursuit-evasion), `pursuit_jax` (pure-JAX target pursuit env based on `TargetPursuitEnv` with its bugs fixed, usable with `vmap`/`lax.scan`; not compatible with NumPy pursuit models), `overcooked_v2_jax` (wrapper of JaxMARL's OvercookedV2 with recipes as goals, in the interface of the JAX envs), plus `toxic_waste` and `robot_warehouse` |
| `src/dl_algos/` | JAX/Flax deep RL algorithms: `dqn.py` (DQN, double/dueling DQN), `single_model_madqn.py` (shared-model multi-agent DQN with optional VDN), `multi_model_madqn.py`, `q_networks.py`, `ppo.py`, `single_model_mappo.py`, `policy_networks.py` (also the recurrent actor and centralised critic of the JAX MAPPO baseline) |
| `src/dl_utilities/` | Replay buffers and helper utilities |
| `src/utilities/tests/` | Code shared by the evaluation scripts in `tests/` (`legible_collaboration.py`: CLI options, setup, team composition, result files and parallel runs of the legible-collaboration tests; `dqn_play.py`: loading and querying DQN models, keyboard actions and LB food locations for the model tests and the interactive scripts; `mappo_collaboration.py`: options, model checks, play loop and result files of the MAPPO pair evaluations) |
| `src/agents/` | Agent wrappers, including theory-of-mind agents used when testing legible collaboration |
| `src/trainers/train_*.py` | Training entry points (one per scenario/algorithm) |
| `scripts/run_train_*.py` | Launchers holding the default hyper-parameters; they call the `src/trainers/train_*.py` scripts once per number of objectives |
| `scripts/run_test_*.py` | Evaluation launchers for trained models |
| `scripts/*_slurm*.sh` | Slurm job wrappers around the launchers |
| `data/configs/` | Network architectures (`q_network_architectures.yaml`) and field layouts (`layouts/lb_foraging/field_configs.yaml`) |
| `data/performances/` | YAML files tracking the best training performance per configuration (used to skip/resume training) |
| `models/`, `logs/` | Default output locations for trained models and training logs |
| `tests/` | Unit tests and interactive/evaluation scripts. Model tests without launchers: `test_lb_dqn_model.py` (per-agent models of `train_lb_dqn.py`, or `--centralized` ones of `train_lb_centralized_madqn.py`), `test_pursuit_dqn_model.py` (per-hunter models of `train_pursuit_dqn.py`), `test_pursuit_single_dqn_model.py` (optimal Pursuit models, or legible ones with `--legible`). Interactive: `test_lb_models_human.py` and `test_pursuit_env_human.py` (`--help` lists the controllers and examples) |

## Installation

The code targets Linux with an NVIDIA GPU and CUDA (the install scripts call `nvidia-smi` to choose a matching JAX
build). Training can run on CPU by removing the `--gpu` flag (see below), but it is much slower.

We provide three installation scripts:

- **`install_miniconda.sh`** – installs Miniconda (and mamba) if you don't have it, and adds `CONDA_HOME` to `~/.bashrc`:

  ```bash
  source install_miniconda.sh [<path-install-miniconda>]   # default: ~/miniconda3
  ```

- **`install_python_jax_env.sh`** – creates the JAX environment used by all training scripts (either conda or venv+pip):

  ```bash
  source install_python_jax_env.sh -n <env-name> -t <conda|pip> [-p <python-version>] [-c <path-conda-home>] [--llm 1|0]
  ```

  Defaults: `-n deep_rl_env`, `-t pip`, `-p 3.11`, `-c $CONDA_HOME`, `--llm 0`. It installs JAX (CUDA build), Flax,
  Optax, Gymnasium/Gym, pygame, wandb, tensorboard, PyYAML and the scientific Python stack.

- **`install_python_pytorch_env.sh`** – same interface, but installs a PyTorch environment (not needed for the
  legible/optimal DQN training below).

Besides the packages, the JAX script adds `<repo>/src` to `PYTHONPATH` when the environment is activated and creates two
aliases in `~/.bash_aliases`: `activateLA` (activate the environment) and `legible_agents` (activate it and `cd` into
the repository).

A typical setup:

```bash
git clone <repo-url> legibility && cd legibility
source install_miniconda.sh                       # only if conda is not installed
source install_python_jax_env.sh -n drl_env -t conda
conda activate drl_env                            # or: legible_agents
wandb login                                       # only if you keep experiment tracking on (see below)
```

> The Slurm wrappers in `scripts/` activate an environment named `drl_env`; use that name, or edit the
> `source "$conda_dir"/bin/activate drl_env` line in the `.sh` files.

If you set up the environment manually, make sure `src` is on the path: `export PYTHONPATH=$PWD/src:$PYTHONPATH`.

## Training overview

Legible agents are trained **on top of optimal agents**, so training always happens in two stages:

1. **Optimal agents** (`*_single_*` scripts) – a shared-model multi-agent DQN (dueling + double DQN, CNN
   observations, VDN value decomposition) is trained to accomplish each objective as efficiently as possible: one
   model per food location in LB-Foraging and one model per number of preys in Pursuit. The best model of each
   configuration is stored in a `best/` folder.
2. **Legible agents** (`*_legible_*` scripts) – a new model is trained whose reward mixes task reward and a
   legibility reward computed from the optimal models' Q-values for all candidate objectives (`--legible-reward`:
   `simple`, `q_vals`, `info` or `reward`; `--beta` controls adherence to the optimal policy and
   `--legibility-temp` the softmax temperature). The legible trainer loads the optimal models from `best/`, so
   **stage 1 must be completed for the same configuration** (field size, number of agents, number of objectives,
   food level / prey type, cooperation mode) before starting stage 2.

Every run is launched from the repository root through the launchers in `scripts/`. Each launcher loops over a range
of objective counts (`--limits MIN MAX`) and calls the corresponding `src/trainers/train_*.py` script once per value.
Hyper-parameters not exposed as command-line options (number of agents, architecture, gamma, dueling/DDQN/VDN/CNN,
`USE_GPU`, experiment tracking, etc.) are constants at the top of most launchers. The optimal and legible
LB-Foraging DQN launchers instead read these settings from TOML files, as described below.
Run any launcher with `--help` for its options.

### Performance records of the JAX trainers

Every JAX trainer (LB-Foraging, Pursuit and Overcooked; DQN optimal and legible, and MAPPO) records the test success rate of
each seed in its `data/performances/<scenario>/*_jax.yaml` file. Each trained configuration (an LB food location or all-foods
model, a number of preys, an Overcooked recipe, a MAPPO variant) holds one record:

```yaml
8x8:
  1-food:
    0, 2:
      best: 0.97                # success rate of the model in best/
      best_seed: 1234
      best_run: 20261221-101500 # its model directory is <seed>/<best_run>/
      best_steps: 23.4          # average steps per test of that run, timed out tests included
      seeds:                    # best success rate of any run of each seed
        20240729: 0.95
        1234: 0.97
```

A configuration is trained only for the seeds of `--seeds` that have no record yet or whose recorded rate is below
`--train-performance`; the others are skipped. A run's model is copied into `best/` when its
success rate is higher than `best`, or equal with fewer average steps than `best_steps` (never with a rate of 0). Each result is
written with a locked update of its own record (`dl_utilities/performance_records.py`), so jobs training other seeds or
configurations of the same file keep theirs. The NumPy trainers follow the same rule for `best/`, with
a single `{best, best_steps}` entry per configuration; entries that are plain success rates (older files) are still read.

### What to launch

Run everything from the repository root with `src` on `PYTHONPATH`. Unless a directory option is given, the trainers write
to `models/`, `logs/` and `data/performances/` in the repository root.

| Environment | Agents | Algorithm (version) | Launch with | Trainer in `src/trainers/` |
|---|---|---|---|---|
| LB-Foraging | optimal | DQN (`v1`, **`v2`**, `v3`, `jax`) | `python scripts/run_train_lb_vdn_single_dqn.py --config <toml>`, version from `VERSION` | `train_lb_single_dqn.py`, `_v2`, `_v3`, `_jax` |
| LB-Foraging | legible | DQN (`v1`, **`v2`**) | `python scripts/run_train_lb_vdn_legible_dqn.py --config <toml>`, version from `VERSION` | `train_lb_legible_dqn.py`, `_v2` |
| LB-Foraging | optimal | DQN, vectorised JAX (`v2`, `v3`) | `python scripts/run_train_lb_vdn_single_dqn_jax.py --config <toml>`, version from `VERSION` | `train_lb_single_dqn_v2_jax.py`, `train_lb_single_dqn_v3_jax.py` |
| LB-Foraging | legible | DQN, vectorised JAX (`v2`, `v3`) | `python scripts/run_train_lb_vdn_legible_dqn_jax.py --config <toml>`, version from `VERSION` | `train_lb_legible_dqn_jax.py`, `train_lb_legible_dqn_v3_jax.py` |
| LB-Foraging | leader and follower trained together (baseline) | MAPPO, vectorised JAX | `python scripts/run_train_lb_mappo_jax.py --config <toml>` | `train_lb_mappo_jax.py` |
| LB-Foraging | legible leader, with a follower trained along | MAPPO, vectorised JAX | `python scripts/run_train_lb_mappo_legible_jax.py --config <toml>` | `train_lb_mappo_jax.py --legible` |
| LB-Foraging | optimal | PPO | `python scripts/run_train_lb_single_ppo.py` | `train_lb_single_ppo.py` |
| LB-Foraging | legible | PPO | `python scripts/run_train_lb_legible_ppo.py` | `train_lb_legible_ppo.py` |
| LB-Foraging | optimal, centralized | DQN | `python scripts/run_train_lb_centralized_madqn.py` | `train_lb_centralized_madqn.py` |
| LB-Foraging | optimal, several envs per update | DQN | `python scripts/run_train_lb_single_multi_env_vdn_dqn.py` | `train_lb_single_multi_env_dqn.py` |
| LB-Foraging | optimal, one network per agent | DQN | the trainer directly (no launcher) | `train_lb_dqn.py`, `train_lb_non_hierarchy_dqn.py` |
| Pursuit | optimal | DQN | `python scripts/run_train_pursuit_single_vdn_dqn.py` | `train_pursuit_single_dqn.py` |
| Pursuit | legible | DQN | `python scripts/run_train_pursuit_legible_vdn_dqn.py` | `train_pursuit_legible_dqn.py` |
| Pursuit | optimal | DQN, vectorised JAX (`PursuitJax`) | `python scripts/run_train_pursuit_single_vdn_dqn_jax.py --config <toml>` | `train_pursuit_single_dqn_jax.py` |
| Pursuit | legible | DQN, vectorised JAX (`PursuitJax`) | `python scripts/run_train_pursuit_legible_vdn_dqn_jax.py --config <toml>` | `train_pursuit_legible_dqn_jax.py` |
| Pursuit | leader and follower trained together (baseline) | MAPPO, vectorised JAX | `python scripts/run_train_pursuit_mappo_jax.py --config <toml>` | `train_pursuit_mappo_jax.py` |
| Pursuit | legible leader, with a follower trained along | MAPPO, vectorised JAX | `python scripts/run_train_pursuit_mappo_legible_jax.py --config <toml>` | `train_pursuit_mappo_jax.py --legible` |
| Pursuit | optimal | PPO | `python scripts/run_train_pursuit_single_ppo.py` | `train_pursuit_single_ppo.py` |
| Pursuit | legible | PPO | `python scripts/run_train_pursuit_legible_ppo.py` | `train_pursuit_legible_ppo.py` |
| Pursuit | optimal, one network per agent | DQN | the trainer directly (no launcher) | `train_pursuit_dqn.py` |
| Overcooked | optimal | DQN, vectorised JAX (`OvercookedV2Jax`) | `python scripts/run_train_overcooked_single_vdn_dqn_jax.py --config <toml>` | `train_overcooked_single_dqn_jax.py` |
| Overcooked | legible | DQN, vectorised JAX (`OvercookedV2Jax`) | `python scripts/run_train_overcooked_legible_vdn_dqn_jax.py --config <toml>` | `train_overcooked_legible_dqn_jax.py` |
| Overcooked | leader and follower trained together (baseline) | MAPPO, vectorised JAX | `python scripts/run_train_overcooked_mappo_jax.py --config <toml>` | `train_overcooked_mappo_jax.py` |
| Overcooked | legible leader, with a follower trained along | MAPPO, vectorised JAX | `python scripts/run_train_overcooked_mappo_legible_jax.py --config <toml>` | `train_overcooked_mappo_jax.py --legible` |
| Toxic waste | centralized | DQN | `python scripts/run_train_toxic_waste_central_dqn.py` | `train_waste_centralized_dqn.py` |
| SMAX (experimental) | optimal | DQN | the trainer directly (no launcher) | `train_smax_single_dqn.py` |
| LB-Foraging, Pursuit | MAAL | DQN or PPO policy | `python scripts/maal_training.py {lb_foraging\|pursuit}` | `train_maal.py` |

The LB-Foraging DQN versions in bold are the current ones. `v1` (optimal and legible) does not support the mixed
scenario (`NO_FORCE_COOP`). `OBS_LAYOUT = "fixed"` is supported by `v2` and `jax` (NumPy optimal launcher), `v2` (NumPy
legible launcher) and every vectorised JAX trainer. Legible models need the optimal models of the same configuration,
trained with a matching optimal script:

| Legible trainer | Optimal models from |
|---|---|
| DQN `v1` | `v1` |
| DQN `v2`, JAX `v2` | `v2`, `jax` or JAX `v2` (one model per food location) |
| JAX `v3` (no NumPy version) | `v3` or JAX `v3` (`all_foods_single_model.model`) |
| PPO | DQN (default) or PPO (`--optimal-type`) |

There is no Robot Warehouse trainer.

To run a trainer directly (one without a launcher, or to use options a launcher does not expose):

```bash
export PYTHONPATH=$PWD/src:$PYTHONPATH
python src/trainers/train_pursuit_dqn.py --help
```

Known issues:
- Legible NumPy DQN training with VDN (`USE_VDN = true` / `--vdn`) fails when it builds `LegibleSingleMADQN`: it reads
  `.shape` from the environment's `gymnasium.spaces.Tuple` observation space, which is `None`. The JAX legible trainers do
  not use `LegibleSingleMADQN` and train VDN models.
- The toxic waste launcher (`--levels`, `--problem-type`, `--env-version`, `--dry-run`, ...) builds a command line the
  trainer accepts, launching it once per level with the field size read from the level's layout. The trainer itself
  does not run yet: `dl_envs/toxic_waste/toxic_waste_env_v1.py` imports `env.toxic_waste_env_base`, which does not exist,
  and the trainer reads layouts from `data/configs/layouts/<level>.yaml` instead of `layouts/toxic_waste/`.

Common launcher options:

The following options apply to the other launchers; use the corresponding TOML settings for LB-Foraging DQN.

| Option | Meaning |
|--------|---------|
| `--field-len` | Side of the square field (LB-Foraging layouts exist for 5, 6, 7, 8, 10, 15 and 20) |
| `--iterations` | Training iterations (episodes) per configuration |
| `--episode-steps` | Maximum steps per episode |
| `--limits MIN MAX` | Range of foods (LB) or preys (Pursuit) to train for |
| `--eps-type`, `--eps-decay`, `--start-eps`, `--final-eps` | Exploration schedule |
| `--use-lower-curriculum` / `--use-higher-curriculum` | Warm-start from the model trained with one less / one more objective |
| `--improve-trained-model` | Continue improving the existing best model of the same configuration |
| `--train-thresh` | Skip configurations whose recorded performance is already above this value |
| `--models-dir`, `--data-dir`, `--logs-dir`, `--tracker-dir` | Override the default `models/`, `data/`, `logs/` locations |

**Experiment tracking.** By default the launchers pass `--tensorboard` (optimal) or `--tracker` (legible), which logs to
Weights & Biases (`wandb.init(..., entity='miguel-faria')`). Either run `wandb login` and change the `entity` in the
`src/trainers/train_*.py` scripts to your own account, or disable tracking by setting `USE_TENSORBOARD = False` /
`USE_TRACKER = False` in the launcher.

**GPU memory.** JAX pre-allocates GPU memory; the fraction is set with `PRECOMP_FRAC` in the launchers (and
`XLA_PYTHON_CLIENT_MEM_FRACTION` in the Slurm wrappers). Set `USE_GPU = False` to train on CPU.

## Training in LB-Foraging

Two players (level 1) must cooperatively collect food items (level 2) placed at the fixed locations defined in
`data/configs/layouts/lb_foraging/field_configs.yaml`. Each objective is a food location; `LIMITS` controls how many
food items are spawned simultaneously for optimal DQN training. By default all foods require both players (full
cooperation); set `NO_FORCE_COOP=true` for the *mixed* collaboration scenario (requires `VERSION=v2`, `v3` or `jax` with the NumPy launchers; every JAX trainer supports it).

#### Observation layout (`OBS_LAYOUT`, `--obs-layout legacy|fixed`)

With `use_encoding=True` (all DQN trainers), the original `FoodCOOPLBForaging` observations have three encoding quirks:
`reset` returns the plain `[row, col, level]` layout while `step` returns the one-hot one; one-hot blocks are written with
a stride of 3 although each block is `3 + max level` long, so consecutive foods/agents overwrite each other's level bits;
and the target food is meant to be in slot 0 but never is (a `Food` object is compared with a position). The legacy
layout also has a different size on reset and step unless `food_level == player_level * n_agents`.

`obs_layout='fixed'` (an argument of `LBForagingEnv`, `LimitedCOOPLBForaging`, `FoodCOOPLBForaging` and `LBForagingJax`)
returns the same one-hot layout on reset and step, gives each block its own offset, puts the target food in slot 0 and
sizes `observation_space` to match. The observation length is unchanged, so models of either layout load with the other,
but they would read the observations wrongly: never mix them. `legacy` is the default everywhere, so existing models and
configurations keep working.

- Trainers: `train_lb_single_dqn_v2.py`, `train_lb_legible_dqn_v2.py` and the JAX trainers (`train_lb_*_dqn*_jax.py`) take
  `--obs-layout fixed`. Models go to `models/lb_coop[_mixed]_{single,legible}[_vdn]_dqn_fixed-obs/...` and performances to
  `train_[legible_]performances..._fixed-obs.yaml`. The legible trainer loads its optimal models from the `_fixed-obs`
  directory, so train the optimal models with the same layout first.
- Launchers: `OBS_LAYOUT = "fixed"` in the `[ENV]` table (optional, default `"legacy"`). It requires `VERSION = "v2"` or
  `"jax"` for optimal agents and `VERSION = "v2"` for legible agents. The JAX launchers require `OBS_LAYOUT` and accept
  both layouts with both versions.
- Evaluation: `scripts/run_test_lb_legible_collaboration.py --obs-layout fixed` reads the `_fixed-obs` models and writes
  results with a `_fixed-obs` suffix. The other LB evaluation scripts only support the legacy layout.
- The layout has no effect on grid (CNN) observations; with `--cnn` it only changes the model and performance paths.

#### Food layouts (`FOOD_LAYOUT`, `--food-layout`)

`data/configs/layouts/lb_foraging/food_layouts.yaml` stores named sets of food locations by field size, as an alternative to the
ones of `field_configs.yaml` (the layout `default`). Its header has the goal ambiguity of each layout.

| Layout | Foods | Fields | Purpose |
|---|---|---|---|
| `default` | 8 | 5, 6, 7, 8, 10, 15, 20 | the locations of `field_configs.yaml` (every cell for any other field size) |
| `shared_paths` | 8 | 8, 10, 15, 20 | foods that share paths: high ambiguity that a legible agent can still reduce |
| `max_ambiguity` | 8 | 8, 10, 15, 20, 25, 50 | highest ambiguity found, most of it unavoidable |
| `pool12`, `pool16` | 12, 16 | 8, 10, 15, 20, 25, 50 | pools larger than the number of foods spawned |

- Supported by the JAX trainers (DQN v2 and v3, optimal and legible, and MAPPO): `FOOD_LAYOUT` in the `[ENV]` table of their launchers'
  TOML files, or `--food-layout`. The NumPy trainers only use `default`.
- 25x25 and 50x50 fields have no `default` locations: always set `FOOD_LAYOUT` for them.
- `N_FOODS` (`--n-food`) must be the number of foods of the layout, not the number spawned: `N_FOODS = 12` and `LIMITS = [8, 8]` to
  spawn 8 foods of `pool12`.
- Models and performances get a `_foods-<name>` suffix (after `_fixed-obs`), so layouts never mix; the paths of `default` do not
  change. Legible models are trained on the optimal (or reference) models of the same layout.
- Evaluation: `--food-layout` in `run_test_lb_legible_collaboration.py` (with `--jax`) and `run_test_lb_mappo_collaboration.py`, or
  `FOOD_LAYOUT` in the `[ENV]` table of the test TOML files, with `MAX_FOODS` the number of foods of the layout.
- With a pool, the JAX trainers draw a new subset at every reset of every environment: the target plus a uniformly random choice of the
  other foods. The v2 trainers keep the target of the model being trained (so one model per location of the pool); v3 and MAPPO also
  draw a new target, uniformly over the pool. The legibility reward only compares the foods spawned in the current episode.

#### Fields with walls (`LBForagingWalls`)

`LBForagingWalls` (`src/dl_envs/lb_foraging/lb_foraging_walls.py`) is `FoodCOOPLBForaging` with walls, and `LBForagingWallsJax`
(`src/dl_envs/lb_foraging_jax/`) its pure-JAX version, with the interface of `LBForagingJax`. A wall takes a full cell: an agent that
moves into it stays in place, and nothing spawns on it. Loading, rewards and termination are unchanged. Only grid (CNN)
observations are supported; walls are zeros in the occupancy layer, so the observation shape is the same as without walls.

Both take `walls`, a list of `(row, col)` cells. Layouts are rejected if the walls isolate free cells (with all the foods in place) or
leave a food with too few free sides to load it. `data/configs/layouts/lb_foraging/wall_layouts.yaml` stores ASCII layouts by field size
and name (`#` wall, `F` food location, `.` free):

```python
walls, food_locs = load_wall_layout('data/configs/layouts/lb_foraging/wall_layouts.yaml', (10, 10), 'high_ambiguity')
env = LBForagingWalls(2, 1, (10, 10), len(food_locs), 10, 400, True, 2, seed, food_locs, walls, use_encoding=True, agent_center=True)
jax_env = LBForagingWallsJax(2, 1, (10, 10), food_locs, walls, 10, 400, True, 2)
```

The file has a pair of layouts per food configuration and field size (all but 8x8): `low_ambiguity` and `high_ambiguity` for the foods of
`field_configs.yaml`, and `<food layout>_low_ambiguity` and `<food layout>_high_ambiguity` (e.g. `pool12_high_ambiguity`) for those of
`food_layouts.yaml`. The two layouts of a pair have the same number of walls and nearly the same path length, and differ in how much of
a shortest path to the target also leads to another food (figures at the top of the file). Use them only with their own foods, the ones
`load_wall_layout` returns. The contrast is weak at 5x5 and 6x6, where the foods leave little room for walls.

The trainers, launchers and evaluation scripts do not use walls yet.

### 1. Optimal agents

```bash
python scripts/run_train_lb_vdn_single_dqn.py --config scripts/env_configs/lb_vdn_single_dqn.toml
```

Each supplied file must define every setting in the `[DQN]`, `[TRAIN]` and `[ENV]` tables. Use
`scripts/env_configs/lb_vdn_single_dqn.toml` as an example to copy and edit; no configuration is loaded implicitly.
Use TOML strings, numbers, `true`/`false` booleans and arrays (e.g. `LIMITS = [1, 8]`). `WARMUP` is independent
of `EPISODE_STEPS`; update both if needed. `SEEDS` is passed to the trainer.
Set `TRAIN_THRESH` to a number to override the trainer's default, or `""` to use that default. The launcher
requires Python 3.11 or newer for `tomllib`. TOML strings do not expand environment variables.

`VERSION` selects the training script: `v1` → `src/trainers/train_lb_single_dqn.py` (food configuration changes in cycles),
`v2` → `src/trainers/train_lb_single_dqn_v2.py` (one model per food location, configuration changes every iteration),
`v3` → `src/trainers/train_lb_single_dqn_v3.py` (one model for all food locations),
`jax` → `src/trainers/train_lb_single_dqn_v2_jax.py` (v2 with the training loop on the accelerator, see below; the JAX
launcher below also runs it).

#### Vectorised JAX trainers

| Trainer in `src/trainers/` | Counterpart of | Trains |
|---|---|---|
| `train_lb_single_dqn_v2_jax.py` | `train_lb_single_dqn_v2.py` | one optimal model per food location |
| `train_lb_single_dqn_v3_jax.py` | `train_lb_single_dqn_v3.py` | one location-agnostic optimal model (`all_foods`) |
| `train_lb_legible_dqn_jax.py` | `train_lb_legible_dqn_v2.py` | one legible model per food location |
| `train_lb_legible_dqn_v3_jax.py` | none (legible version of v3) | one location-agnostic legible model (`all_foods`) |

Launch them with a TOML file; `VERSION = "v2"` or `"v3"` picks the trainer:

```bash
python scripts/run_train_lb_vdn_single_dqn_jax.py --config scripts/env_configs/lb_vdn_single_dqn_jax.toml
python scripts/run_train_lb_vdn_legible_dqn_jax.py --config scripts/env_configs/lb_vdn_legible_dqn_jax_local.toml
```

The JAX TOML files have the same tables as the NumPy ones, plus `[JAX]` (`N_ENVS`, `CHUNK_STEPS`, `GRAD_STEPS`, `EPS_STEPS`) and a
required `OBS_LAYOUT` in `[ENV]`. They drop the settings the JAX trainers do not use (`MAX_CYCLES`, `CYCLE_EPS`,
`CYCLE_TYPE`, `USE_RENDER`). Cluster examples: `lb_vdn_single_dqn_jax_slurm_s8.toml`, `lb_vdn_legible_dqn_jax_slurm.toml`.
Per field size there are `lb_vdn_single_dqn_jax_s{8,10,15,20,25,50}.toml` and the matching `lb_vdn_legible_dqn_jax_s{8,10,15,20,25,50}.toml`.
Those of 25 and 50 (also as cluster pairs, `..._jax_slurm_s{25,50}.toml`) use the `pool12` food layout (`N_FOODS = 12`).
Each legible one copies the field, episode length, budget (`ITERATIONS`, `EPS_STEPS`, buffer, batch, warmup, seeds), epsilon schedule, `[JAX]`
and network settings (`ARCHITECTURE`, `USE_CNN`, `USE_DUELING`, which must match the optimal models it loads) of its optimal
counterpart and keeps the legible settings of `lb_vdn_legible_dqn_jax_local.toml`; `tests/test_lb_jax_launchers.py` checks
that the pairs stay in sync.

Each trainer uses the same CLI (plus the options below) and `.model`/checkpoint formats as its NumPy counterpart, but
keeps its models apart, in the NumPy directory name with a `_jax` suffix (after the `_fixed-obs` one):
`models/lb_coop[_mixed]_{single,legible}[_vdn]_dqn[_fixed-obs]_jax/`. The legible JAX trainers read their optimal models
from the JAX optimal directory, and `--jax` in the evaluation selects these models (see [Evaluation](#evaluation)). The
best success rates go to separate JAX performance files: the NumPy file name with a `_jax` suffix (e.g.
`train_performances_vdn_2a_jax.yaml`). The v3 trainers draw the target food uniformly at every reset, write
`all_foods_single_model.model` and keep a single per-seed record per configuration in
`train_[legible_]performances..._all_foods_jax.yaml`. The shared code is in `lb_jax_common.py` and `lb_jax_legible_common.py`.

The trainers use `src/dl_envs/lb_foraging_jax` (`LBForagingJax`), a pure-JAX copy of `FoodCOOPLBForaging` whose `reset`/`step`/
`step_autoreset` are pure functions of `(key, state, actions)`. `--n-envs` environments (default 16) are stepped together
with `jax.vmap` and reset themselves when an episode ends. The replay buffer lives in JAX arrays. `jax.lax.scan` runs
`--chunk-steps` vectorised steps (acting, storing and the gradient and target updates) in one jitted call, and the 100
tests run in parallel. Extra options: `--n-envs`, `--chunk-steps`, `--grad-steps` (updates per training step),
`--eps-steps` and `--obs-layout legacy|fixed`.

- With `--n-envs > 1`, `--train-freq` and `--target-freq` count vectorised steps and `--warmup-steps` counts transitions.
- Training stops after exactly `--iterations` episodes: the rest of the last chunk is skipped, and when several environments
  end an episode in the step that reaches the total, only the first ones (in environment order) count.
- With `--eps-steps N` (`EPS_STEPS` in the TOML files) epsilon follows the number of environment steps, so
  exploration does not collapse when episodes get shorter. `N` sets the horizon for every type: epsilon reaches
  `--final-eps` after `eps-decay × N` steps (`--eps-decay` is the fraction of `N` over which it decays, for `log` and
  `exp` too) and stays there. Over that horizon `linear` is a straight line (v2's linear schedule with `N` steps in place
  of `--iterations` episodes), `log` keeps v2's `1/(1 + k·t)` shape and `exp` v2's geometric shape, with `k` and the rate
  set so they reach `--final-eps` at the horizon. Training still stops on episodes, and a warning is logged if epsilon is
  still above `--final-eps` then (lower `EPS_STEPS`). Without `--eps-steps` epsilon follows completed episodes as in v2,
  with v2's meaning of `--eps-decay` (`epoch` always uses v2's formula on env steps). The JAX configs use `linear`.
- `EPS_STEPS = 0` in the TOML makes the launchers leave `--eps-steps` out: epsilon then reaches `FINAL_EPS` after
  `EPS_DECAY × ITERATIONS` completed episodes for every number of foods, however long the episodes are. It needs
  `EPS_TYPE = "linear"` (per episode, `log` and `exp` would end exploration after a few episodes), and the legible launcher
  then uses that schedule with one food spawned too, instead of its usual `log` one with 0.175 decay.
- Logging happens once per chunk (`train_lb_single_dqn_v2_jax.py` accepts `--render` and `--epoch-logging`
  for compatibility with v2 and ignores them). In wandb, `control/iteration` (the x-axis of all charts, test success
  rate included) is the total of completed episodes so far and `control/episodes_in_chunk` the episodes finished in the
  last chunk.
- `legacy` observations are identical to `FoodCOOPLBForaging`, including the quirks of its encoding. `fixed` matches
  `FoodCOOPLBForaging(obs_layout='fixed')`, so its models work like those of `train_lb_single_dqn_v2.py --obs-layout fixed`
  (stored under `_fixed-obs_jax` instead of `_fixed-obs`).
- `--buffer-smart-add` replaces random samples once the buffer is full (`--buffer-method weighted` is not implemented).
- `train_lb_single_dqn_v3_jax.py` does not accept v3's unused cycle options. With `--improve-trained-model` it continues
  from the best `all_foods` model (v3 stops with a `NameError`: it builds a per-location file name from an undefined
  variable).
- Legible trainers: the reward is the one of `train_lb_legible_dqn_v2.py` (posterior of the true target among the foods
  spawned in the episode, `--reward simple|reward|q_vals|info`, divided by `1 - gamma` when the target is picked). The
  non-legible agents follow the optimal model of the true target. With VDN their optimal Q-values are added to the joint
  Q-value and their targets bootstrap from the optimal model (`r + gamma * (1 - done) * max Q_opt`) for both DQN and DDQN
  (v2's DDQN branch leaves out the reward and the discount). The v3 legible trainer computes the optimal Q-values of each
  candidate target with the `all_foods` model on the observation the agent would get if that food were the target. All
  optimal models must exist, and `--n-players` must equal `--n-agents`.

Models are saved to

```
models/lb_coop[_mixed]_single_vdn_dqn/<F>x<F>-field/2-agents/<N>-foods_2-food-level/
    <timestamp>/        # model of every run
    best/               # best model per food location, e.g. food_3x0_single_model.model + .checkpoints
```

and the best performances are recorded in `data/performances/lb_foraging/train_performances_vdn_2a[_mixed].yaml`.

### 2. Legible agents

Once `best/` contains the optimal models for the same field size, number of foods and cooperation mode:

```bash
python scripts/run_train_lb_vdn_legible_dqn.py --config scripts/env_configs/lb_vdn_legible_dqn_local.toml
```

The legible launcher requires a complete TOML file with `[DQN]`, `[TRAIN]` and `[ENV]` tables, just like the optimal
launcher. The provided local and Slurm files preserve the former wrapper's respective settings. Set `SEEDS = []` to use
the trainer's default seed, or provide a list of integers. `TRAIN_THRESH = ""` uses the trainer's default threshold.
For one food, the launcher retains the original `log` epsilon schedule with decay `0.175`, regardless of the configured
`EPS_TYPE` and `EPS_DECAY`.

`VERSION = "v1"` uses `src/trainers/train_lb_legible_dqn.py` (only for optimal models trained with `v1`), `"v2"` uses
`src/trainers/train_lb_legible_dqn_v2.py`. One of the two agents is legible (`N_LEG_AGENTS` in `[DQN]`). Models are saved
to `models/lb_coop[_mixed]_legible_vdn_dqn/<F>x<F>-field/2-agents/<N>-foods_2-food-level/{<timestamp>,best}/` and
performances to `data/performances/lb_foraging/train_legible_vdn_performances_2a[_mixed].yaml`.

The vectorised JAX legible trainers (`scripts/run_train_lb_vdn_legible_dqn_jax.py`, see above) save to
`models/lb_coop[_mixed]_legible_vdn_dqn_jax/...`, load the optimal models from `models/lb_coop[_mixed]_single_vdn_dqn_jax/...`
(train them with the JAX optimal launcher first) and use their own performance files:
`train_legible_vdn_performances_2a[_mixed][_all_foods]_jax.yaml` (`_all_foods` for `VERSION = "v3"`).

### 3. End-to-end MAPPO baseline (JAX)

`src/trainers/train_lb_mappo_jax.py` trains a leader and a follower together with MAPPO, on the shared task reward only: no
legibility reward and no hand-coded goal inference. It is the baseline that asks whether the agents learn to signal and read
the target by themselves. It runs on the pure-JAX environment (`n_envs` environments with `vmap`, `lax.scan` rollouts).

| Component | Sees the target | Network |
|---|---|---|
| Leader actor (agent 0) | yes: the environment's observation (target layer of the grid, target position of the vector) | feed-forward by default (`--leader-gru` for a GRU) |
| Follower actors (agents 1..n-1, shared parameters) | no: the same observation with the target layer zeroed / target position masked and the foods in index order | GRU (`--gru-size`, default 128; `--no-follower-gru` for feed-forward) |
| Centralised critic (training only) | yes: all agents' goal-aware observations, one-hot target, elapsed fraction of the episode, fraction of objectives done | feed-forward |

No parameters are shared between leader, follower and critic. `--goal-access` selects the variant (`GOAL_ACCESS` in the TOML):

- `leader`: the baseline.
- `both`: the follower also sees the target. This is MAPPO's full-information ceiling (comparable to the oracle follower) and
  the sanity check that MAPPO can solve the task at all.
- `none`: no actor sees the target (lower bound).

Episodes follow the legible-collaboration evaluation:

- `--n-foods-spawn` foods are spawned and the target is drawn among them.
- When the target is picked, a new one is drawn among the foods left (the follower has to notice the change).
- The episode succeeds after `--objectives` targets (default: foods spawned - 1, as in the evaluation). It fails when it times
  out: `--steps-episode` covers the whole episode.

Training details:

- **Rollouts and updates.** Each update is a rollout of `--rollout-steps` steps per environment, followed by `--epochs` epochs
  of `--minibatches` minibatches. Each minibatch holds whole environment sequences, so the follower's GRU trains with BPTT
  over the rollout.
- **Values.** GAE with `--gamma` and `--gae-lambda`. Timeouts are terminal, since the critic sees the elapsed time. Critic
  targets are normalised with running statistics (`--no-value-norm` turns this off).
- **Optimiser.** Clipped PPO (`--clip-eps`) with the entropy bonus annealed linearly from `--ent-coef` to `--ent-coef-final`.
  Adam with global gradient clipping (`--max-grad-norm`), optionally `--anneal-lr`.
- **Budget.** Training runs `--total-steps` environment steps, rounded up to whole updates. Logs go out every
  `--updates-per-chunk` updates, and `--eval-every` chunks adds a test.
- **Tests.** Each seed is tested on 100 episodes with greedy actions (`--test-sample` samples them instead).

`--architecture` (and `--critic-architecture`) take the layers from `q_network_architectures.yaml`. With `--cnn`, the
networks use its convolutions on the grid observations. The launcher runs the trainer once per number of foods in `LIMITS`:

```bash
python scripts/run_train_lb_mappo_jax.py --config scripts/env_configs/lb_mappo_jax_local.toml   # full run on a local GPU: as the cluster config, 1 seed, 1-8 foods (~2 h each on an RTX 4060)
python scripts/run_train_lb_mappo_jax.py --config scripts/env_configs/lb_mappo_jax_slurm.toml   # 8x8, 6 foods, CNN, 10 seeds
```

Models go to `models/lb_coop[_mixed]_mappo[_informed|_blind]_jax[_fixed-obs]/<F>x<F>-field/<N>-agents/<n>-foods_<L>-food-level/`
(`_informed` for `both`, `_blind` for `none`): every seed's run in `<seed>/<timestamp>/`, the best one in `best/`. Each
directory holds:

- `mappo_{leader,follower,critic}.model`: inference parameters (flax msgpack);
- `mappo_config.yaml`: everything needed to rebuild the networks, including the seed;
- `mappo.checkpoint`: parameters, optimiser state and value normalisation. `TRAIN.RESTART` with `CHECKPOINT_DIR` (`--restart
  --restart-info <dir>`) continues from it; the environments, RNG and update counter start afresh.

**Curriculum learning** (all the MAPPO trainers: LB-Foraging, Pursuit and Overcooked, optimal and legible). `TRAIN.CURRICULUM` (`--curriculum`)
starts the team from the models of another one instead of random parameters:

| `CURRICULUM` | Initial models |
|---|---|
| `none` (default) | random |
| `optimal` | the best team trained on the task reward (`GOAL_ACCESS = "leader"`) for the same configuration |
| `best` | the best team of the variant being trained, to improve it |
| `path` | the `mappo_*.model` files in `CURRICULUM_PATH` (`--curriculum-path`; relative to the models directory, or absolute), e.g. of another layout, number of foods or variant |

Leader, follower and critic are copied. A legible leader's critic starts from the source's one, or from its team critic if it has none. With `path`,
layers whose shape differs (e.g. the first dense layer after the CNN when the grid size changes) start from random values, with a warning in the log;
the other options need the same networks. In the first `CRITIC_WARMUP` updates (`--critic-warmup`, default 10) only the critics are trained, so that
they adapt to the new rewards before the actors change. The optimiser, value normalisation and schedules (learning rate, entropy, shaped rewards)
start afresh, and the log gives the success rate of the initial models. `mappo_config.yaml` records the source under `curriculum`; the output
directories and the recorded performances are the same as without curriculum. It cannot be combined with `RESTART`. The three keys may be left out of a TOML.

Best test success rates are recorded in
`data/performances/lb_foraging/train_performances_mappo[_informed|_blind]_<N>a[_mixed][_fixed-obs]_jax.yaml`.
The Slurm TOML sets `TRAIN_THRESH = 1.1`, so every seed trains even when its success rate is already recorded. All seeds' models
are kept for self-play and cross-play.

The convolutional updates are slow on CPU (XLA runs the convolutions inside the jitted epoch and minibatch loops on one
thread). Train CNN models on a GPU; vector observations (`USE_CNN = false`, with `OBS_LAYOUT = "fixed"`) are fast on CPU.
The models are evaluated with `run_test_lb_legible_collaboration_slurm.sh --mappo` (see [Evaluation](#evaluation)).

### 4. MAPPO with a legible leader (JAX)

`train_lb_mappo_jax.py --legible` (launcher `scripts/run_train_lb_mappo_legible_jax.py`) trains the same team, but the leader's
reward is a legibility reward. It is the one of the legible DQN trainers, with the action log-probabilities of a frozen
*reference leader* `pi` in place of the Q-values, and the foods still on the field as candidate targets:

`p = P(target | a) = softmax over foods g of (beta * log pi(a | g) / temp)`, at the true target

| `LEG_REWARD` | Leader's reward at each step (`r`: team reward) |
|---|---|
| `simple` (default) | `p` |
| `reward` | `p * max(r, 1e-3)` |
| `info` | `p + r` |

The reward is divided by `1 - gamma` at the step in which the target is picked. The follower still learns from the team reward and
does not see the target. As the roles maximise different returns, the leader has its own centralised critic (same inputs and
architecture), advantages and value normalisation. With a single food spawned there is nothing to tell apart, and the leader gets
the task reward.

The reference is the best feed-forward leader already trained for the same configuration (the trainer stops if it is missing).
`REFERENCE` selects its variant:

- `both` (default): the leader of the team in which everyone sees the target, which has no reason to signal. Train it first with
  `GOAL_ACCESS = "both"` in the baseline's TOML.
- `leader`: the baseline's leader, which may already signal.

```bash
python scripts/run_train_lb_mappo_legible_jax.py --config scripts/env_configs/lb_mappo_legible_jax_local.toml
python scripts/run_train_lb_mappo_legible_jax.py --config scripts/env_configs/lb_mappo_legible_jax_slurm.toml
```

The TOMLs are the baseline's plus a `[LEGIBILITY]` table (`LEG_REWARD`, `BETA`, `TEMP`, `REFERENCE`). Models and performances use the
`_legible` suffix (`models/lb_coop[_mixed]_mappo_legible_jax[_fixed-obs]/...`, `train_performances_mappo_legible_<N>a..._jax.yaml`), with an
extra `mappo_leader_critic.model`; `mappo_config.yaml` records the legibility settings under `legible`. The logs and the tracker add the
mean target posterior `p` (`legibility/target_posterior`).

## Training in Pursuit

Hunters (`--hunters`, default 2) must jointly catch preys on a `--field-len` grid (default 10). Each objective is a
prey; `--limits` sets the number of preys spawned (default 1–4) and `--prey-type` their behaviour (`idle`, `random`
or `greedy`). `--catch-reward` sets the reward for a capture.

### 1. Optimal agents

```bash
python scripts/run_train_pursuit_single_vdn_dqn.py --field-len 10 --hunters 2 --prey-type idle \
       --iterations 1000 --episode-steps 400 --limits 1 4 --use-lower-curriculum
```

This runs `src/trainers/train_pursuit_single_dqn.py` and saves models to
`models/pursuit_single_vdn_dqn/<F>x<F>-field/<H>-hunters/<prey-type>-prey/{<timestamp>,best}/`
(e.g. `best/2-preys_single_model.model`), with performances in
`data/performances/pursuit/train_performances_<prey-type>_vdn.yaml`. `--use-general-model --curriculum-path <model>`
warm-starts every configuration from a given model.

### 2. Legible agents

With the optimal models for the same field size, number of hunters, prey type and number of preys in `best/`:

```bash
python scripts/run_train_pursuit_legible_vdn_dqn.py --field-len 10 --hunters 2 --prey-type idle \
       --iterations 1000 --episode-steps 400 --limits 1 4 --legible-reward q_vals --beta 0.9 --legibility-temp 0.1
```

This runs `src/trainers/train_pursuit_legible_dqn.py` (it exits with an error if the matching optimal model is missing) and saves
models to `models/pursuit_legible_vdn_dqn/<F>x<F>-field/<H>-hunters/<prey-type>-prey/{<timestamp>,best}/`, with
performances in `data/performances/pursuit/train_legible_performances_<prey-type>_vdn.yaml`.

### Vectorised JAX trainers

`src/trainers/train_pursuit_single_dqn_jax.py` and `src/trainers/train_pursuit_legible_dqn_jax.py` train on the pure-JAX
`PursuitJax` env (`src/dl_envs/pursuit_jax/`), with the vectorised loop of the LB-Foraging JAX trainers (shared code in
`src/trainers/pursuit_jax_common.py`). Their launchers read a TOML configuration (`[DQN]`, `[TRAIN]`, `[JAX]` and `[ENV]`
tables, the `[JAX]` table as in the LB-Foraging JAX configs) and run the trainer once per number of preys in `ENV.LIMITS`
(from the largest with `USE_HIGHER_CURRICULUM`), with the launcher's own interpreter:

```bash
python scripts/run_train_pursuit_single_vdn_dqn_jax.py --config scripts/env_configs/pursuit_vdn_single_dqn_jax_local.toml
python scripts/run_train_pursuit_legible_vdn_dqn_jax.py --config scripts/env_configs/pursuit_vdn_legible_dqn_jax_local.toml
```

`ENV` holds `FIELD_LEN`, `EPISODE_STEPS`, `N_CATCH` (hunters needed for a catch), `CATCH_REWARD`, `PREY_TYPE` and `LIMITS`;
hunter and prey ids are generated from `DQN.N_AGENTS` and the number of preys. `TRAIN.CURRICULUM_PATH` (empty for none) warm-starts
every run from a given model. Keep each legible config's field, environment, network and directory settings equal to its optimal
counterpart (`OPT_VDN` = the optimal `USE_VDN`; checked by `tests/test_pursuit_jax_launchers.py`). The `_slurm` configs use
the cluster directories.

They take the NumPy trainers' flags (minus the unused ones) plus `--n-envs`, `--chunk-steps`, `--grad-steps`,
`--eps-steps`, `--seeds` and `--max-preys` (upper bound for `--use-higher-model`). Each reset draws a uniformly random
target; training stops after exactly `--iterations` episodes. Differences to the NumPy trainers:

- `PursuitJax` fixes the bugs of the NumPy env, so the models are **not** compatible with the NumPy pursuit models;
- without `--cnn` the hunters see `PursuitJax`'s vector observations;
- `--use-higher-model` works;
- the legible trainer uses `--prey-type` for the preys (the NumPy one always uses random preys), and the legibility
  posterior is computed over the preys alive at that step.

Models go to `models/pursuit_{single,legible}[_vdn]_dqn_jax/<F>x<F>-field/<H>-hunters/<prey-type>-prey/{<seed>/<timestamp>,best}/<n>-preys_single_model.model`
and performances to `data/performances/pursuit/train[_legible]_performances_<prey-type>[_vdn]_jax.yaml`. The legible
trainer loads the optimal model from `pursuit_single[_vdn]_dqn_jax/.../best/` (`--use-opt-vdn` picks the VDN one) and
exits if it is missing.

### End-to-end MAPPO (JAX)

`src/trainers/train_pursuit_mappo_jax.py` is the Pursuit counterpart of the LB-Foraging MAPPO trainers
([baseline](#3-end-to-end-mappo-baseline-jax), [legible leader](#4-mappo-with-a-legible-leader-jax)): same algorithm, networks, variants
(`GOAL_ACCESS`), legibility rewards and files. The algorithm is in `src/trainers/mappo_jax_common.py`, the training loop and the shared
arguments in `mappo_jax_training.py`; what is specific to Pursuit (`pursuit_jax_mappo_common.py`) is:

- hunter 0 is the leader and sees the target prey; the other hunters see the same observation without the target layer (or with the
  target position of the vector observation masked);
- an episode has consecutive targets: each time the target is caught a new one is drawn among the preys alive, until `OBJECTIVES` targets
  are caught (default: preys - 1, as the legible-collaboration evaluation) or `EPISODE_STEPS` run out. Other preys can be caught by
  accident, which keeps the target and does not count;
- the legible leader's candidate targets are the preys still alive.

```bash
python scripts/run_train_pursuit_mappo_jax.py --config scripts/env_configs/pursuit_mappo_jax_local.toml              # or _slurm
python scripts/run_train_pursuit_mappo_legible_jax.py --config scripts/env_configs/pursuit_mappo_legible_jax_local.toml
```

One configuration is trained per number of preys in `LIMITS`. As in LB-Foraging, the legible training needs the best `REFERENCE` leader of
the same configuration (train the baseline's TOML with `GOAL_ACCESS = "both"` first). Use `MINIBATCHES = 8` or more on an 8 GB GPU with the
default rollouts: 4 run out of memory. Models go to `models/pursuit_mappo[_informed|_blind|_legible]_jax/<F>x<F>-field/<N>-hunters/<type>-prey/<n>-preys/{<seed>/<timestamp>,best}/`
and performances to `data/performances/pursuit/train_performances_mappo[_informed|_blind|_legible]_<type>_jax.yaml`.

## Training in Overcooked

### Optimal models (DQN, JAX)

`src/trainers/train_overcooked_single_dqn_jax.py` trains optimal models in JaxMARL's OvercookedV2 (`pip install --no-deps
jaxmarl==0.2.0`, its other dependencies are already in `drl_env`) through `OvercookedV2Jax` (`src/dl_envs/overcooked_v2_jax/`),
with the vectorised loop of the LB-Foraging JAX trainers (shared code in `src/trainers/overcooked_jax_common.py`). Its launcher,
`scripts/run_train_overcooked_single_vdn_dqn_jax.py --config <toml>`, runs it once per layout in `LAYOUTS`
(`scripts/env_configs/overcooked_vdn_single_dqn_jax_{local,slurm}.toml`). The goal of an episode is the recipe (an index into the recipe list,
by default the layout's own); an episode succeeds at the first correct delivery and times out after `--steps-episode` steps.

- `--goals I [J ...]` (TOML `GOALS`; default: every recipe) trains one model per recipe, `--all-recipes` one model with a
  uniformly random recipe at each reset;
- `--recipes R [R ...]` replaces the layout's recipes with a custom list, each recipe given as its 3 ingredient indices separated by
  commas (e.g. `--recipes 0,0,1 0,1,2 1,1,2`; goal i is the i-th recipe). See [Custom recipes](#custom-recipes);
- `--layout` is any OvercookedV2 layout (the grounded-coordination ones, e.g. `grounded_coord_simple`, have two recipes and
  recipe indicators); `--agent-view-size K` limits the observations to a window, `--informed-agents` zeroes the recipe layers
  of the other agents (optimal models should be trained with every agent informed, as the legibility reward shows the recipe to
  all of them);
- the agents' reward is the delivery reward plus a weight times OvercookedV2's shaped rewards (pot placements, plate and dish
  pickups). The weight starts at `--shaped-reward` (default 1; 0 for the sparse delivery reward only) and goes linearly to
  `--shaped-reward-final` over `--shaped-reward-steps` environment steps, then stays there (default: constant). The replay buffer
  keeps the delivery and shaped rewards apart and applies the current weight to every sampled transition. Fading the weight to 0
  removes the incentive to farm shaped rewards instead of delivering (a delivery ends the episode). The logs' "mean env return"
  is the delivery reward alone, and the tests weigh the shaped rewards with the final weight;
- `--negative-rewards`,
  `--start-cooking-interaction` and `--random-agent-positions` (in training and tests) are OvercookedV2's options;
- the tests start from random agent positions and directions (inside each agent's room): OvercookedV2 and the greedy test
  policy are deterministic, so from the layout's fixed start all tests would be the same episode. `--fixed-test-positions`
  tests from the layout's start instead (ignored with `--random-agent-positions`);
- the tests follow the greedy policy, or with `--test-eps E` an epsilon-greedy one (one exploration draw per test episode and
  step, for both agents). A greedy policy can get stuck in loops or with the agents blocking each other, which a little noise
  breaks; with `--test-eps` the epsilon-greedy success rate picks the best model and is recorded in the performance file, and
  the greedy success rate is logged too;
- `--cnn` uses a CNN over the channels-last grid (choose an architecture whose pooling layers fit the grid, the trainer
  refuses one that does not), otherwise an MLP over the flattened grid. The other flags are those of the Pursuit JAX trainers.

```bash
python scripts/run_train_overcooked_single_vdn_dqn_jax.py --config scripts/env_configs/overcooked_vdn_single_dqn_jax_local.toml   # or _slurm

# or the trainer itself
PYTHONPATH=$PWD/src python src/trainers/train_overcooked_single_dqn_jax.py --layout grounded_coord_simple --architecture v3 --cnn --vdn --ddqn \
    --dueling --gamma 0.99 --buffer 100000 --batch 128 --train-freq 1 --target-freq 10 --tau 0.1 --alpha 0.0005 --iterations 5000 \
    --shaped-reward 1 --shaped-reward-final 0 --shaped-reward-steps 500000 --random-agent-positions --test-eps 0.05 --warmup-steps 5000 --n-envs 32 --chunk-steps 500 --eps-type linear --eps-steps 1000000 --eps-decay 0.75 --gpu
```

Models go to `models/overcooked_single[_vdn]_dqn_jax/<layout>[_r<recipes>][_view<K>]/<N>-agents/{<seed>/<timestamp>,best}/<recipe-<i>|all-recipes>_single_model.model`
and performances to `data/performances/overcooked/train_performances[_vdn]_jax.yaml` (`<layout>[_r<recipes>][_view<K>]` -> `<N>-agents` ->
`<recipe-<i>|all-recipes>`).

### Custom recipes

OvercookedV2 layouts come with a fixed recipe list (e.g. `[[0, 0, 0], [1, 1, 1]]` in the grounded-coordination layouts, whose first
ingredient picked already gives the recipe away). Every Overcooked trainer and the MAPPO pair evaluation take `--recipes` to replace it:

- `OvercookedV2Jax(layout, recipes=...)` checks the list (3 integer ingredients per recipe, each with a pile in the layout, no repeated dish;
  e.g. `demo_cook_wide` has no ingredient 2) and also gives it to the wrapped OvercookedV2, so its random resets only place dishes of these
  recipes;
- the list is part of the configuration: models and performances go under `<layout>_r<recipes>`, the recipes with their ingredients sorted,
  in the order of the list (`--recipes 0,0,1 0,1,2 1,1,2` -> `grounded_coord_ring_r001-012-112`), so they never mix with those of the default
  recipes. The legible DQN trainer loads the optimal models of the same list, the legible MAPPO trainer a reference leader of the same list,
  and the evaluation checks the recipes stored in `mappo_config.yaml`.

The launchers take `--recipes {default,custom}` (default `default`): `custom` passes the layout's list in
`data/configs/overcooked/custom_recipes.yaml` (layout -> list of recipes, recipes that share ingredients) and stops if a layout of the TOML has
none. The training and Slurm wrappers pass it on (Overcooked only), and `slurm_train_launcher.sh` adds `_custom-recipes` to the job name:

```bash
python scripts/run_train_overcooked_single_vdn_dqn_jax.py --config scripts/env_configs/overcooked_vdn_single_dqn_jax_local.toml --recipes custom
python scripts/run_train_overcooked_mappo_jax.py --config scripts/env_configs/overcooked_mappo_jax_local.toml --recipes custom
python scripts/run_test_mappo_collaboration.py --env overcooked --config scripts/test_configs/overcooked_mappo_collaboration_default.toml --recipes custom
bash scripts/slurm_train_launcher.sh --env overcooked --agent optimal --jax --recipes custom
bash scripts/run_test_mappo_collaboration_slurm.sh --env overcooked --toml scripts/test_configs/overcooked_mappo_collaboration_default.toml --recipes custom
```

### Legible models (DQN, JAX)

`src/trainers/train_overcooked_legible_dqn_jax.py` trains the legible agents (the first `--n-leg-agents`, default 1) while the others follow
the frozen optimal model of the recipe. It takes the options of the optimal trainer (`--tracker` instead of `--tensorboard`) plus the
legibility ones. Train the optimal models first:

```bash
python scripts/run_train_overcooked_single_vdn_dqn_jax.py --config scripts/env_configs/overcooked_vdn_single_dqn_jax_local.toml     # or _slurm
python scripts/run_train_overcooked_legible_vdn_dqn_jax.py --config scripts/env_configs/overcooked_vdn_legible_dqn_jax_local.toml
```

| TOML (`[DQN]`) | Trainer flag | Meaning |
|---|---|---|
| `N_LEG_AGENTS` | `--n-leg-agents` | Number of legible agents |
| `LEG_REWARD` | `--reward` | `simple` (p), `reward` (p x r), `q_vals` (p x optimal Q-value of the action) or `info` (p + r) |
| `BETA`, `TEMP` | `--beta`, `--legibility-temp` | p = softmax over the recipes of `BETA` x (Q(action) - max Q) / `TEMP`, at the true recipe |
| `OPT_VDN` | `--use-opt-vdn` | Use the optimal models trained with VDN |

- Q comes from the best optimal models of the same layout, recipes, view size and architecture, each queried with its recipe shown to every agent: the
  `recipe-<i>` models of **every** recipe (also when `--goals` trains only some), or the `all-recipes` one with
  `--all-recipes`. The trainer exits if one is missing. It also refuses layouts with a single recipe and agents that do not see the recipe;
- r is the delivery reward plus the weighted shaped reward, with the schedule of the optimal trainer. As in the other legible trainers, the
  legible agents' reward is divided by (1 - gamma) at the delivery. With `GAMMA = 0.99` that makes a delivery worth about 2000 in `reward` and
  `info`, against p <= 1 per step, so there the legibility term weighs little; the TOMLs use `simple`;
- the tests are played by the legible agents with the frozen optimal ones, and the success rate picks the best model: it does not measure
  how legible the behaviour is. There is no collaboration evaluation for the Overcooked DQN models yet (only for the MAPPO teams);
- choose a layout where the legible agent can handle the ingredients, such as `grounded_coord_ring` (used by the TOMLs): in
  `grounded_coord_simple` agent 0 cannot, so its optimal actions say little about the recipe.

Models go to `models/overcooked_legible[_vdn]_dqn_jax/...` (same layout as the optimal ones) and performances to
`data/performances/overcooked/train_legible_performances[_vdn]_jax.yaml`.

### End-to-end MAPPO (JAX)

`src/trainers/train_overcooked_mappo_jax.py` is the Overcooked counterpart of the LB-Foraging MAPPO trainers
([baseline](#3-end-to-end-mappo-baseline-jax), [legible leader](#4-mappo-with-a-legible-leader-jax)), with the same algorithm, variants and
files. What is specific to Overcooked (`overcooked_jax_mappo_common.py`) is:

- the goal is the recipe, random at each reset. Agent 0 is the leader and sees it; the recipe layers of the other agents' observations are
  zeroed, also while a button indicator shows the recipe. Agent 0 starts on
  the side of the recipe indicator in `grounded_coord_{simple,ring}`, `test_time_simple` and `demo_cook_simple`, but not in the `*_wide` ones;
- an episode succeeds at the `OBJECTIVES`-th correct delivery (default 1). With more, a new recipe is drawn after each one and the kitchen
  stays as it is;
- the team reward is the delivery reward plus a weight times OvercookedV2's shaped rewards (summed over the agents), the weight going
  linearly from `SHAPED_REWARD` to `SHAPED_REWARD_FINAL` over `SHAPED_REWARD_STEPS` environment steps. `TRAIN.RESTART` starts the schedule again;
- the tests start from random agent positions, so the TOMLs train from them too (`RANDOM_AGENT_POSITIONS = true`). Trained from the layout's
  start only, an informed `grounded_coord_ring` team succeeded in every training episode but in 69 of 100 tests;
- the legible leader's candidates are all the recipes of the layout (or of the custom list, `--recipes`).

```bash
python scripts/run_train_overcooked_mappo_jax.py --config scripts/env_configs/overcooked_mappo_jax_local.toml              # or _slurm
python scripts/run_train_overcooked_mappo_legible_jax.py --config scripts/env_configs/overcooked_mappo_legible_jax_local.toml
```

One configuration is trained per layout in `LAYOUTS`. Choose the layout according to the question:

- `grounded_coord_simple`: the leader sees the recipe but cannot reach its ingredients, so only the follower can act on it and the leader has
  to communicate it. For the same reason an informed reference leader has little need to act differently for each recipe, and the legibility
  reward computed from it says little;
- `grounded_coord_ring`: both agents can reach the ingredients of every recipe (only the follower reaches the pot), so the leader's actions can
  depend on the recipe (the layout of the legible Slurm TOML, the local TOMLs also train `fun_coordination` and `demo_cook_simple`);
- layouts with a single recipe (e.g. `cramped_room`) have no goal to communicate.

In `fun_coordination` each recipe needs ingredients that only the leader can reach, and a legible team trained from random parameters does not
learn to deliver: standing still in a readable place earns more legibility reward. Start it from the optimal team, with `CURRICULUM = "optimal"`,
`LEG_REWARD = "info"` and `SHAPED_REWARD = 0.0` (the optimal team no longer needs the shaped rewards, and with them it delays deliveries to collect
more of them). With one seed that team kept 100 of 100 successes in 38.7 steps, and its mean target posterior in the training rollouts went from
0.74 to 0.90. With `"simple"` the team unlearned to deliver.

A wrong dish only costs time (unless `NEGATIVE_REWARDS = true`), so a team can also succeed by trying the recipes in turn: compare the
success rate and the episode length with those of the `none` variant. Models go to
`models/overcooked_mappo[_informed|_blind|_legible]_jax/<layout>[_r<recipes>][_view<K>]/<N>-agents/{<seed>/<timestamp>,best}/` and performances to
`data/performances/overcooked/train_performances_mappo[_informed|_blind|_legible]_jax.yaml`.

## Running on a Slurm cluster

The TOML-configured DQN and MAPPO launchers share one Slurm wrapper, `scripts/run_train_dqn_slurm_conda.sh`, whose inputs are
all named options (also accepted as `--option=value`):

```bash
bash scripts/run_train_dqn_slurm_conda.sh --env {lb_foraging|pursuit|overcooked} [--agent {optimal|legible}] [--algo {dqn|mappo}] [--jax] [--toml <toml>] [--recipes {default|custom}]
```

| Option | Meaning |
|--------|---------|
| `--env` | Environment (required); `overcooked` only with `--jax` |
| `--agent` | Kind of agent: `optimal` (task reward) or `legible` (legibility reward); required with `--algo dqn`, optional with `--algo mappo` (default `optimal`) |
| `--algo` | Training algorithm: `dqn` (default) or `mappo` (with `--jax` only) |
| `--jax` | Use the vectorised JAX environments and trainers |
| `--toml` | Launcher configuration; without it, the host's default below |
| `--recipes` | Overcooked only: `default` (the layouts' recipes) or `custom` (`data/configs/overcooked/custom_recipes.yaml`, see [Custom recipes](#custom-recipes)); ignored for the other environments |

| Options | Launcher | Default TOML on cluster hosts | Default TOML elsewhere |
|-----------|----------|-------------------------------|------------------------|
| `--env lb_foraging --agent optimal` | `run_train_lb_vdn_single_dqn.py` | none: pass `lb_vdn_single_dqn_slurm_s{8,10,15,20}.toml` | `lb_vdn_single_dqn.toml` |
| `--env lb_foraging --agent legible` | `run_train_lb_vdn_legible_dqn.py` | `lb_vdn_legible_dqn_slurm.toml` | `lb_vdn_legible_dqn_local.toml` |
| `--env lb_foraging --agent optimal --jax` | `run_train_lb_vdn_single_dqn_jax.py` | none: pass `lb_vdn_single_dqn_jax_slurm_s{8,25,50}.toml` | `lb_vdn_single_dqn_jax.toml` |
| `--env lb_foraging --agent legible --jax` | `run_train_lb_vdn_legible_dqn_jax.py` | `lb_vdn_legible_dqn_jax_slurm.toml` | `lb_vdn_legible_dqn_jax_local.toml` |
| `--env lb_foraging --algo mappo --jax` | `run_train_lb_mappo_jax.py` | `lb_mappo_jax_slurm.toml` | `lb_mappo_jax_local.toml` |
| `--env lb_foraging --agent legible --algo mappo --jax` | `run_train_lb_mappo_legible_jax.py` | `lb_mappo_legible_jax_slurm.toml` | `lb_mappo_legible_jax_local.toml` |
| `--env pursuit --agent optimal --jax` | `run_train_pursuit_single_vdn_dqn_jax.py` | `pursuit_vdn_single_dqn_jax_slurm.toml` | `pursuit_vdn_single_dqn_jax_local.toml` |
| `--env pursuit --agent legible --jax` | `run_train_pursuit_legible_vdn_dqn_jax.py` | `pursuit_vdn_legible_dqn_jax_slurm.toml` | `pursuit_vdn_legible_dqn_jax_local.toml` |
| `--env pursuit --algo mappo --jax` | `run_train_pursuit_mappo_jax.py` | `pursuit_mappo_jax_slurm.toml` | `pursuit_mappo_jax_local.toml` |
| `--env pursuit --agent legible --algo mappo --jax` | `run_train_pursuit_mappo_legible_jax.py` | `pursuit_mappo_legible_jax_slurm.toml` | `pursuit_mappo_legible_jax_local.toml` |
| `--env overcooked --agent optimal --jax` | `run_train_overcooked_single_vdn_dqn_jax.py` | `overcooked_vdn_single_dqn_jax_slurm.toml` | `overcooked_vdn_single_dqn_jax_local.toml` |
| `--env overcooked --agent legible --jax` | `run_train_overcooked_legible_vdn_dqn_jax.py` | `overcooked_vdn_legible_dqn_jax_slurm.toml` | `overcooked_vdn_legible_dqn_jax_local.toml` |
| `--env overcooked --algo mappo --jax` | `run_train_overcooked_mappo_jax.py` | `overcooked_mappo_jax_slurm.toml` | `overcooked_mappo_jax_local.toml` |
| `--env overcooked --agent legible --algo mappo --jax` | `run_train_overcooked_mappo_legible_jax.py` | `overcooked_mappo_legible_jax_slurm.toml` | `overcooked_mappo_legible_jax_local.toml` |

The default files are in `scripts/env_configs/`. The NumPy Pursuit trainers have their own wrappers,
`scripts/run_train_pursuit_{single,legible}_vdn_slurm_conda.sh`, which hold their launcher options inline, one command
per host.

Adapt the `#SBATCH` header (partition, QoS, GPU type, time, mail address), the environment name and the host-specific
paths (`--models-dir`, `--data-dir`, `--logs-dir` in the NumPy Pursuit wrappers, `MODELS_DIR`, `DATA_DIR`, `LOGS_DIR` in
the TOML files), then submit with `sbatch scripts/run_train_dqn_slurm_conda.sh <options>` or
`sbatch scripts/run_train_pursuit_{single,legible}_vdn_slurm_conda.sh`.

On supported hosts, `bash scripts/slurm_train_launcher.sh` takes the same options, selects the wrapper, applies the
host-specific GPU, time, QoS and partition settings (and the job name, for `run_train_dqn_slurm_conda.sh`) and submits it,
passing the options on. Without `--jax` it uses the NumPy trainers: NumPy Pursuit jobs run
`run_train_pursuit_{single,legible}_vdn_slurm_conda.sh`, which take no `--toml`. A missing TOML file is reported before submitting:

```bash
bash scripts/slurm_train_launcher.sh --env lb_foraging --agent optimal --toml scripts/env_configs/lb_vdn_single_dqn_slurm_s8.toml
bash scripts/slurm_train_launcher.sh --env lb_foraging --agent legible
bash scripts/slurm_train_launcher.sh --env lb_foraging --agent optimal --jax --toml scripts/env_configs/lb_vdn_single_dqn_jax_slurm_s8.toml
bash scripts/slurm_train_launcher.sh --env lb_foraging --agent legible --jax
bash scripts/slurm_train_launcher.sh --env lb_foraging --algo mappo --jax --toml scripts/env_configs/lb_mappo_jax_slurm.toml
bash scripts/slurm_train_launcher.sh --env lb_foraging --agent legible --algo mappo --jax
bash scripts/slurm_train_launcher.sh --env pursuit --agent optimal
bash scripts/slurm_train_launcher.sh --env pursuit --agent optimal --jax
bash scripts/slurm_train_launcher.sh --env pursuit --agent legible --jax
bash scripts/slurm_train_launcher.sh --env pursuit --algo mappo --jax
bash scripts/slurm_train_launcher.sh --env overcooked --agent legible --algo mappo --jax
bash scripts/slurm_train_launcher.sh --env overcooked --agent optimal --jax
bash scripts/slurm_train_launcher.sh --env overcooked --agent legible --jax
```

## Evaluation

After training, `scripts/run_test_lb_legible_collaboration.py` and `scripts/run_test_pursuit_legible_collaboration.py`
evaluate teams that mix optimal and legible agents with theory-of-mind teammates (`tests/test_{lb,pursuit}_legible_collaboration.py`,
whose shared code is in `src/utilities/tests/legible_collaboration.py`). Their wrappers
`scripts/run_test_{lb,pursuit}_legible_collaboration_slurm.sh` split the runs into chained Slurm jobs on the
cluster hosts and run them all locally elsewhere. The LB one requires `--toml <file>`, a TOML file
(e.g. `scripts/test_configs/lb_legible_collaboration_default.toml`) with a `[TEST]` table (`N_TESTS`, `MODE`, `START_RUN`,
`TESTS_PER_JOB`, and the optional `JAX = true|false` for the JAX-trained models and `ORACLE = true|false` for the oracle follower, `FOLLOWER_MODEL = "best"|"<seed>"` for cross-play) and an `[ENV]` table (`FIELD_LEN`, `MAX_FOODS`, `SPAWN_FOODS`); copy it per team mode or field, e.g.
`bash scripts/run_test_lb_legible_collaboration_slurm.sh --toml scripts/test_configs/my_mode0.toml`. With `--mappo` it evaluates
the MAPPO pairs instead (see below), with a TOML of the MAPPO schema (`scripts/test_configs/lb_mappo_collaboration_default.toml`).
The Pursuit one takes
`-j` tests per job and other getopt flags, and/or `--toml <file>` (e.g. `scripts/test_configs/pursuit_legible_collaboration_default.toml`:
`[TEST]` as above without `ORACLE`, `[ENV]` with `FIELD_LEN`, `N_HUNTERS`, `N_PREYS`, `PREY_TYPE` and the optional `N_CATCH` and
`EPISODE_STEPS`); flags override the TOML's values, e.g. `--toml <file> -m 0`. `scripts/run_test_lb_single_dqn.py --test-mode {full|single_food}`
(Slurm wrapper `scripts/run_test_lb_single_dqn_slurm.sh`) evaluates the optimal LB-Foraging models, or the legible ones with
`--legible` (results named `test_lb_foraging_legible_*`). Use `--help` for the
available test modes and options.

**MAPPO pairs.** `tests/test_lb_mappo_collaboration.py` (launcher `scripts/run_test_lb_mappo_collaboration.py`, Slurm
`run_test_lb_legible_collaboration_slurm.sh --toml <toml> --mappo`) evaluates the leader/follower pairs of `train_lb_mappo_jax.py`
on the configurations of the DQN tests: run `n` resets the NumPy environment with the same seed and draws the same foods, starting
target and target sequence, so results pair with the DQN ones by `test_nr`. The state is mirrored into `LBForagingJax` and all
runs are played at once with greedy actions (`--sample-actions` samples them), without deadlock handling; a run succeeds after
`spawned - 1` targets. The TOML's `[TEST]` table has `N_TESTS`, `START_RUN`, `TESTS_PER_JOB` and the optional `GOAL_ACCESS`
(`leader|both|none`), `LEADER_MODEL` and `FOLLOWER_MODEL` (`best`, or a training seed whose latest run is used; a different
follower seed gives cross-play), `SAMPLE_ACTIONS`, `LEGIBLE` (`true`: the teams trained with a legible leader) and
`FOLLOWER_VARIANT` (mixed pairs, below); the model settings must match the test's (field, agents, food level,
observation layout, checked from `mappo_config.yaml`; models are loaded for `SPAWN_FOODS` foods). Results go to
`data/performances/lb_foraging/mappo[_informed|_blind|_legible]_field_<F>-<F>_foods-<n>_agents-<N>[_fixed-obs]_L<leader>_F[<variant>-]<follower>[_sampled].csv`
with columns `num_steps`, `success`, `num_caught_foods`, `num_wrong_foods` (non-target foods picked), `food_steps`, and the
follower's mean distance to the current target (`follower_target_dist`) and to the leader (`follower_leader_dist`, shadowing).

Mixed pairs: `FOLLOWER_VARIANT` (`--follower-variant`) takes the follower from a team of another variant (`baseline`, `informed`, `blind`
or `legible`) trained for the same configuration, while `GOAL_ACCESS` and `LEGIBLE` select the leader's. Each agent sees the target only
if it did in its own training (an informed follower with a blind leader is refused), and the results file names the follower's variant:

| `LEGIBLE` | `FOLLOWER_VARIANT` | Pair | Results |
|---|---|---|---|
| `true` | `"baseline"` | legible leader, baseline follower | `mappo_legible_..._Lbest_Fbaseline-best.csv` |
| `false` | `"legible"` | baseline leader, follower of a legible leader | `mappo_..._Lbest_Flegible-best.csv` |

MAPPO pairs of Pursuit and Overcooked: `scripts/run_test_mappo_collaboration_slurm.sh --env {pursuit|overcooked} --toml <toml>` (e.g.
`scripts/test_configs/{pursuit,overcooked}_mappo_collaboration_default.toml`; `--env lb_foraging` calls the LB wrapper with `--mappo`) runs
`tests/test_{pursuit,overcooked}_mappo_collaboration.py` through `scripts/run_test_mappo_collaboration.py`, in chained Slurm jobs on the
cluster hosts and locally elsewhere. The `[TEST]` table is the one above (plus the optional `USE_GPU`), with the same self-play, cross-play,
legible and mixed pairs.

- Pursuit: run `n` has the start, the target order and the step keys of run `n` of the DQN tests with `--jax`, so results pair by `test_nr`. A
  run succeeds after `N_PREYS - 1` targets; the DQN test stops as soon as one prey is left, however it was caught, so compare its
  `num_steps` with `num_steps_one_left`. Results: `data/performances/pursuit/mappo[...]_field_<F>-<F>_hunters-<N>_<n>-<type>-preys_L<leader>_F<follower>.csv`.
- Overcooked: run `n` fixes the recipes and the agents' random start (`FIXED_POSITIONS = true` for the layout's start); a run succeeds after
  `OBJECTIVES` correct deliveries. `num_wrong_deliveries` counts the dishes of another recipe. Results:
  `data/performances/overcooked/mappo[...]_<layout>[_view<K>]_agents-<N>_L<leader>_F<follower>.csv`.

Results go to `data/performances/<scenario>/test_mode-<m>_...csv`, one row per test run. For each objective, `pred_steps` is
the number of steps until the followers predict it without another mistake, and `pred_errors` is the number of steps in which a
follower predicted the wrong objective; `average_pred_steps` and `average_pred_errors` are their means over the run's
objectives. The other columns are `num_steps`, `num_caught_foods` (preys for Pursuit), `food_steps` (steps per objective) and
`num_deadlocks`. The log file has, for each run, a record with its starting state and the joint action sent at every step. With `--paralell`, the runs execute in a pool of
spawned processes, on CPU, each loading its own models and appending to the same log file. Models from the JAX trainers:

- LB-Foraging: `--jax` (`USE_JAX` in the launcher, `JAX = true` in the Slurm wrapper's TOML) evaluates the models in
  `models/lb_coop_{single,legible}[_vdn]_dqn[_fixed-obs]_jax/` instead of the NumPy ones, still in the NumPy env (the
  models are compatible). Results and logs get a `_jax` suffix, so the JAX and NumPy teams of the same mode can be compared.
  `--version v3` evaluates the location-agnostic `all_foods` models of the v3 trainers (`VERSION` in the launcher). The
  ToM follower then acts on, and infers the target from, observations built for each candidate food: its own
  observation would reveal the leader's target to a location-agnostic model. Results get a `_v3` suffix (`_v3_jax` with `--jax`).
- LB-Foraging oracle (upper bound): `--oracle` (`ORACLE` in the launcher, `ORACLE = true` in the Slurm wrapper's TOML) tells the
  follower the leader's true target instead of letting it infer it. The follower still acts with the goal models of `--mode`
  (optimal in modes 0 and 2), so `--mode 0 --oracle` is the team without uncertainty about the goal, the reference for how much
  of the optimal team's gap a legible leader closes, and `--mode 2 --oracle` shows the cost of the legible leader's detours when
  no inference is needed. `pred_steps` and `pred_errors` are always 0. It combines with `--jax`, `--version v3` and
  `--obs-layout`; results and logs get an `_oracle` suffix (after the others, e.g. `_jax_oracle`).
- Cross-play (LB-Foraging and Pursuit): `--follower-model <seed>` (`FOLLOWER_MODEL` in the launchers and in the TOMLs, `--follower-model`
  in the Pursuit Slurm wrapper) makes the followers act and infer the goal with the models of a training seed, while the leader keeps
  the `best/` ones. By default both use `best/`, so in modes 0 and 3 the follower is a copy of the leader; with the same follower seed
  in modes 0 and 2, only the leader differs between the two. The models are read from `<seed>/<run>/` (next to `best/`), each from the
  seed's latest run that has it; the test exits if any number of foods or preys has none. `best/` is itself a copy of some seed's
  models (LB: possibly a different seed per location): the log has a "No cross-play" warning for each follower model equal to the
  best one, so choose a seed without them. Results and logs get a `_F<seed>` suffix. The NumPy Pursuit trainers have no `<seed>/`
  directories, so for Pursuit it needs `--jax` models.
- Pursuit: `--jax` (`USE_JAX` in the launcher) evaluates the models in `models/pursuit_{single,legible}[_vdn]_dqn_jax/` in
  the `PursuitJax` environment, with the ToM samples taken from `goal_obs`. Results get a `_jax` suffix. It needs CNN
  models (`--cnn`), since vector observations change size with the number of preys, and has no renderer (the env state
  is logged as text). Unlike the NumPy env, `PursuitJax` can catch preys other than the target; a new target is drawn only
  when the current one is caught.

## PPO (alternative to DQN)

`src/dl_algos` also provides a JAX/Flax PPO (clipped surrogate objective, GAE, entropy bonus, gradient-norm clipping)
that mirrors the DQN classes, so the same environments, observation handling and model layout can be used:

| DQN | PPO | Notes |
|-----|-----|-------|
| `dqn.DQNetwork` | `ppo.PPONetwork` | Same constructor style (`action_dim, num_layers, act_function, layer_sizes, gamma`, `cnn_layer`, `cnn_properties`) plus `gae_lambda`, `clip_eps`, `vf_coef`, `ent_coef`, `max_grad_norm`, `normalize_advantages` |
| `q_networks.*` | `policy_networks.ActorCriticNetwork`, `CNNActorCriticNetwork` | Separate actor/critic heads; the CNN variant shares the convolutional torso |
| `single_model_madqn.SingleModelMADQN` | `single_model_mappo.SingleModelMAPPO` | One model shared by all agents; `shared_reward=True` trains on the team's mean reward (the cooperative analogue of VDN) |
| `single_model_madqn.LegibleSingleMADQN` | `single_model_mappo.LegibleSingleMAPPO` | The first `n_legible_agents` are trained for legibility; teammates follow the optimal model of the current goal |

`SingleModelMAPPO.train_ppo(env, num_iterations, batch_size, optim_learn_rate, rng_seed, logger, cnn_shape, ...)` trains
for `num_iterations` episodes and updates the model every `rollout_length` steps (`n_epochs` passes in minibatches of
`batch_size`). For custom training loops like the ones in `src/trainers/train_*.py`, use the step-level methods instead:

```python
actions, log_probs, values = mappo.select_actions(obs, cnn_shape)
next_obs, rewards, terminated, timeout, infos = env.step(actions)
train_rewards = mappo.compute_rewards(obs, actions, rewards, terminated, cnn_shape)   # legibility reward for LegibleSingleMAPPO
if mappo.store_transition(obs, actions, log_probs, values, train_rewards, terminated, timeout, next_obs, cnn_shape):
    # pass the next observation the agents will act on (the reset observation if the episode just ended)
    metrics = mappo.update_model(next_obs, batch_size, cnn_shape)   # policy/value losses, entropy, KL
```

Timed-out steps are bootstrapped with the critic's value of the final observation. Observations are formatted as in the
DQN scripts (`obs[a_idx].reshape(cnn_shape)` for CNNs).

`LegibleSingleMAPPO` computes the legibility reward as the posterior of the true goal given each legible agent's action,
using the optimal models of every goal. With `optimal_model_type='dqn'` (default) it uses the **existing optimal DQN
models** in `best/` (same layers; `optimal_dueling` selects the dueling head) and the same likelihood as
`LegibleSingleMADQN`, `exp(beta * (Q_g(s, a) - max Q_g(s)))`. With `optimal_model_type='ppo'` it uses optimal PPO models
and `pi_g(a | s) ** beta`. As in the DQN version the reward is divided by `1 - gamma` at termination;
`task_reward_weight` adds the weighted environment reward. `agent_obs_shape` is the shape of one network input,
`(obs_dim,)` or `(1, height, width, channels)`.

Persistence follows the DQN conventions: `save_model` writes `<name>_single_model.model` with the inference parameters
(actor and critic) and `save_checkpoint` writes `<name>_single_model.checkpoints` with the parameters, optimizer state
and PPO hyper-parameters (the rollout and RNG state are not saved). A `.model` file can warm-start training through
`initialize_network(..., previous_model_path)`. The tests in `tests/test_ppo.py` cover GAE, updates, persistence, a toy
cooperative task and the legibility reward.

### PPO training scripts

Four scripts in `src/trainers/` train PPO agents with the same environment setup, curriculum flags (`--use-lower-model`,
`--use-higher-model`, `--improve-trained-model`, `--use-general-model`), restart options, logging and directory options
as their DQN counterparts:

| Script | Trains | Models saved to | Performance file (`data/performances/...`) |
|---|---|---|---|
| `train_lb_single_ppo.py` | Optimal LB-Foraging agents, one model per food location | `models/lb_coop[_mixed]_single_ppo/<F>x<F>-field/<N>-agents/<n>-foods_<L>-food-level/` | `lb_foraging/train_performances_ppo_<N>a[_mixed].yaml` |
| `train_lb_legible_ppo.py` | Legible LB-Foraging agents, one model per food location | `models/lb_coop[_mixed]_legible_ppo/...` | `lb_foraging/train_legible_ppo_performances_<N>a[_mixed].yaml` |
| `train_pursuit_single_ppo.py` | Optimal Pursuit hunters | `models/pursuit_single_ppo/<F>x<F>-field/<H>-hunters/<prey>-prey/` | `pursuit/train_performances_<prey>_ppo.yaml` |
| `train_pursuit_legible_ppo.py` | Legible Pursuit hunters | `models/pursuit_legible_ppo/...` | `pursuit/train_legible_ppo_performances_<prey>.yaml` |

Each run saves into a timestamped directory. It is copied into `best/` when its test success rate beats the recorded one.
Configurations already above `--train-performance` (default 0.9) are skipped. The DQN options are replaced by PPO ones:

- `--alpha`: learning rate (default 2.5e-4)
- `--batch`: minibatch size
- `--rollout-length`: environment steps per update (default 512)
- `--n-epochs`: passes over each rollout (default 4)
- `--gae-lambda`, `--clip-eps`, `--vf-coef`, `--ent-coef`, `--max-grad-norm`
- `--no-adv-norm`: turns off advantage normalization
- `--shared-reward`: optimal scripts only; trains on the team-mean reward
- `--stochastic-test`: samples actions during testing instead of acting greedily

wandb is only used with `--tracker`.

The legible scripts read optimal models from `best/` and compute the legibility reward the same way as the DQN legible
scripts: LB uses `mean Q`, Pursuit uses `max Q` and `make_target_grid_obs`. The related options are:

- `--reward simple|reward|q_vals|info`, `--beta`, `--legibility-temp`, `--n-leg-agents`
- `--optimal-type dqn|ppo` selects where the optimal models come from:
  - `dqn` (default) reads `lb_coop[_mixed]_single[_vdn]_dqn` or `pursuit_single[_vdn]_dqn`, adjusted with `--use-opt-vdn` and `--no-opt-dueling`;
  - `ppo` reads the directories of the PPO optimal scripts, using the policy log-probabilities in place of Q-values. `q_vals` cannot be combined with `ppo`.
- With optimal Pursuit DQN models, `--cnn` is required.

```bash
export PYTHONPATH=$PWD/src:$PYTHONPATH
# LB-Foraging: optimal, then legible (using the PPO optimal models)
python src/trainers/train_lb_single_ppo.py --n-agents 2 --architecture v3 --iterations 2000 --batch 64 \
    --player-level 1 --field-size 8 --n-food 4 --food-level 2 --steps-episode 400 --n-foods-spawn 4
python src/trainers/train_lb_legible_ppo.py --n-agents 2 --architecture v3 --iterations 2000 --batch 64 --reward reward --optimal-type ppo \
    --player-level 1 --field-size 8 --n-food 4 --food-level 2 --steps-episode 400 --n-foods-spawn 4

# Pursuit: optimal, then legible
python src/trainers/train_pursuit_single_ppo.py --architecture v3 --cnn --iterations 2000 --batch 64 --hunter-classes 1 \
    --hunter-ids h1 h2 --prey-ids p1 p2 --prey-type idle --field-size 10 --n-hunters-catch 2 --steps-episode 500
python src/trainers/train_pursuit_legible_ppo.py --architecture v3 --cnn --iterations 2000 --batch 64 --reward info --optimal-type ppo \
    --hunter-classes 1 --hunter-ids h1 h2 --prey-ids p1 p2 --prey-type idle --field-size 10 --n-hunters-catch 2 --steps-episode 500
```

#### Launchers

The launchers in `scripts/` run the PPO training scripts once per number of foods (LB-Foraging) or preys (Pursuit),
like the DQN launchers:

| Launcher | Runs | Loops over (`--limits min max`) |
|---|---|---|
| `run_train_lb_single_ppo.py` | `train_lb_single_ppo.py` | foods spawned (default 1–8) |
| `run_train_lb_legible_ppo.py` | `train_lb_legible_ppo.py` | foods spawned (default 1–8) |
| `run_train_pursuit_single_ppo.py` | `train_pursuit_single_ppo.py` | preys (default 1–4) |
| `run_train_pursuit_legible_ppo.py` | `train_pursuit_legible_ppo.py` | preys (default 1–4) |

As with the DQN launchers, fixed settings live in the constants at the top of each file: architecture, `gamma`, CNN,
GPU, tracker, PPO clipping and loss coefficients, the optimal-model type for the legible launchers, and the
environment layout. The common run options are command-line flags:

- `--iterations`, `--batch-size`, `--online-lr`, `--rollout-length`, `--n-epochs`, `--ent-coef`, `--episode-steps`, `--field-len`
- curriculum: `--use-lower-curriculum` / `--use-higher-curriculum` (the higher one loops in reverse), `--improve-trained-model`
- `--models-dir`, `--data-dir`, `--logs-dir`, `--tracker-dir`, `--train-thresh`
- legible launchers: `--legible-reward`, `--beta`, `--temp`, `--optimal-type`
- Pursuit launchers: `--hunters`, `--prey-type`, `--catch-reward`

`--dry-run` prints the commands without running them. The launchers start the training script with the same Python
interpreter that runs the launcher.

```bash
python scripts/run_train_pursuit_single_ppo.py --prey-type idle --limits 1 4
python scripts/run_train_pursuit_legible_ppo.py --prey-type idle --limits 1 4 --optimal-type ppo --legible-reward info
```

## DQN model persistence

`DQNetwork.save_model(name, directory, logger)` writes inference parameters to `name.model`.
Use `load_model("name.model", directory, logger, observation_shape)` for inference with the same network
architecture. Older `.model` files containing a Flax `TrainState` are detected automatically and loaded with a
warning; `load_model_legacy` retains the old full-state loader and its zero-learning-rate optimizer.

For further training, use `save_checkpoint(directory, epoch)` and `load_checkpoint(directory)`.
The checkpoint restores the online parameters, Adam optimizer and step, target parameters, learning rate,
discount factor and double-DQN setting. It does **not** restore the replay buffer, environment, training-loop
counters, exploration schedule or RNG state, so it is not an exact continuation of the whole run.
Loading requires the same architecture and saved observation shape. Checkpoints use Flax/Orbax and are saved
as `checkpoint_<epoch>` inside the specified directory; `create_checkpoint` remains an alias for `save_checkpoint`.

The shared-model LB and pursuit training scripts save a matching `<name>_single_model.checkpoints` directory
alongside each model (the multi-environment variant uses `_single_model_multi_envs.checkpoints`).
Their LB restart paths prefer this checkpoint and accept an old full-state `.model`
with a warning: the old format has no target network, so the target is initialized from the online parameters.
An inference-only `.model` cannot be resumed as a checkpoint. Supplying a model as a curriculum/warm-start
initializes a new optimizer for parameter-only files; legacy full-state files retain their saved optimizer and step.
MAAL's separate actor files remain inference-only and are not MAAL training checkpoints.

Models trained before the December 2026 fixes to the DQN losses still load, but some were trained with bugs:
- Runs **without `--ddqn`** had broadcast TD targets: each sample bootstrapped from the batch's average next-state
  value, and with VDN it also used the other samples' rewards. Retrain these models.
- **Dueling** networks centred the advantages over the whole training batch instead of per state. Single-observation
  inference gives the same output as before, but the Q-value scales seen in training differ, so retraining is
  recommended where Q-values feed the legibility reward.
- `MultiAgentDQN` (`multi_model_madqn.py`, one network per agent) could not train before these fixes: its VDN losses
  took gradients with respect to the Q-values, and its independent learners indexed the batch axis instead of the
  agent axis. Its trainers (`train_lb_dqn.py`, `train_lb_non_hierarchy_dqn.py`, `train_pursuit_dqn.py`) now run with the
  current env and `MultiAgentDQN` APIs; they accept `--vdn`, `--models-dir` and `--logs-dir` (the LB ones also
  `--data-dir`, and `train_lb_non_hierarchy_dqn.py` also `--ddqn`/`--dueling`). `train_lb_non_hierarchy_dqn.py` now takes
  `--iterations` (episodes per cycle) instead of `--steps`, and `train_pursuit_dqn.py` takes `--prey-type idle|greedy|random`.
- With `--no-force-coop`, `train_lb_single_dqn_v2.py`, `train_lb_single_dqn_v3.py`, `train_lb_legible_dqn_v2.py` and the JAX trainer tested on the
  fully cooperative task. They now test in the mixed scenario they train on. Success rates already recorded in the
  `*_mixed.yaml` performance files were measured on the cooperative task, so they are not comparable with new runs.

The performance YAML files are updated through `dl_utilities.performance_records`. It does a locked (fcntl)
read-modify-write and an atomic replace, so jobs sharing a file don't drop each other's entries and a shorter
rewrite can't leave stray bytes. Missing field, food or location entries count as 0.0 instead of raising `KeyError`.

## Multiagent Active Legibility (MAAL)

`src/dl_algos/maal.py` provides MAAL with centralized training and decentralized actors. Each actor chooses actions from its own flattened observation, one-hot goal, and a weighted aggregation of incoming
beliefs about its goal. The training runner collects joint transitions and computes the centralized legibility reward.
Beliefs start uniformly each episode; beliefs from multiple observers are combined using the paper's weighted softmax.
The shaped reward adds
`beta * (log(p_after) - log(p_before))` for the true goal.

```python
from dl_algos.maal import BayesianInference, MAAL

# Supply P(action | observation, goal), with one likelihood per goal.
inference = BayesianInference(
    lambda observation, action, observer, subject: action_likelihoods
)
maal = MAAL(
    n_agents=2, n_goals=2, inference=inference, beta=0.01,
    policy="dqn", action_dim=5,
)
episode_returns = maal.run_episode(env, goals=[0, 1], max_steps=200, training=True)
```

Choose `policy="dqn"` for VDN-style DQN (the repository's JAX/Flax `DQNetwork` models trained with a joint
value-decomposition loss), or `policy="ppo"` for MAPPO-style PPO (local Flax actors trained with a centralized
value critic). Pass algorithm-specific
settings in `policy_kwargs`. DQN actors are trained with a VDN joint-value loss; PPO actors share a centralized value critic. For
decentralized deployment, export each local actor with
`maal.export_agent_policy(agent_id)` and call its `act(local_policy_input)` method. The input concatenates the flattened
local observation, the one-hot goal, and the aggregated belief distribution about that agent. The observer maintains
pairwise beliefs from observations and teammate actions.
For action selection through the MAAL instance, use `maal.act_agent(agent_id, observation, goal, beliefs_about_others)`.
Exported actors default to deterministic actions; pass `deterministic=False` and a `seed` for stochastic actions (and
`epsilon` for DQN exploration). The `run_episode` method is the centralized training/evaluation harness and expects a
Gymnasium-style joint-action environment with a two-value `reset()` result, a five-value `step()` result, and scalar
termination flags. Rewards can be scalar or one value per agent.

Alternatively, `RNNInference` uses a trainable Flax LSTM. Provide a `GoalLSTM`, an encoder mapping the observer's
current observation and observed subject action into a feature vector, and optionally `seed`, `learning_rate`, or an Optax
`optimizer` when constructing `RNNInference`. Call `train_batch(sequences, goals)` on labeled sequences before using
it for inference. Its pair-specific sequence histories are reset at each episode. Bayesian inference requires an
application-provided likelihood model; impossible evidence raises `ValueError`. Previously saved PyTorch policy and
LSTM weights are not compatible with the new JAX models.

### Environment training scripts

From the repository root, with the JAX environment activated:

```bash
python scripts/maal_training.py lb_foraging --policy dqn --inference bayesian --iterations 1000
python scripts/maal_training.py pursuit --policy ppo --inference rnn --iterations 1000
```

The first argument selects the environment. `scripts/maal_training.py` holds the default configuration of each
environment and initializes it, its belief inference and the DQN or PPO policy before calling the shared training loop
in `src/trainers/train_maal.py`. It accepts `--iterations`, `--episode-steps`, `--field-len`,
`--beta`, `--seed`, and `--models-dir`, plus `--players` and `--foods` for foraging or `--hunters` and `--preys` for
pursuit. The original options `--episodes`, `--max-steps`, `--size`, `--agents`, `--goals`, and `--output` remain
available as aliases; use `maal_training.py <environment> --help` for defaults. Training samples one shared team goal each episode before resetting the
environment. Foraging uses `FoodCOOPLBForaging` with all food present and requires all players to load a food.
Pursuit uses `TeamPursuitEnv`, stationary prey, and ends an episode when the assigned prey is caught; at most
four hunters can participate in a capture. These examples use full-field visibility: foraging observations list
candidate-food positions before player positions, while pursuit observations list hunter positions before prey
positions. Absent prey are encoded as `(-1, -1)`.
The shared observation excludes the objective; each actor receives its own goal separately. Candidate goals
correspond to the saved `food_positions` for foraging and to prey indices for pursuit.

The Bayesian option uses a Boltzmann goal-directed movement heuristic based on observable positions and actions,
not the true goal or the learned policy's exact likelihood. The RNN starts untrained and learns from labeled
observer/subject histories after each training episode; its early beliefs are therefore not pretrained. Its features
are the flattened current observation, one-hot observed action, and one-hot subject index. Both modes observe teammate
actions. Training prints shaped returns and saves local actor parameters plus `metadata.json` under `--models-dir` (default
`models/maal_lb_foraging` or `models/maal_pursuit`). RNN inference parameters are also saved as
`inference.msgpack`. These are deployment weights, not resumable training checkpoints: optimizer state, replay buffer,
critic, and RNG state are not saved. Running again with the same output path overwrites the corresponding files.

To restore a local actor, using its metadata and the same observation/goal/belief ordering as above:

```python
import json
from pathlib import Path
import numpy as np
from flax import serialization
import jax.numpy as jnp
from dl_algos.ctde_policies import LocalActorNetwork, LocalDiscretePolicy
from dl_algos.q_networks import QNetwork

path = Path("models/maal_lb_foraging")
metadata = json.loads((path / "metadata.json").read_text())
sizes = metadata["actor_hidden_sizes"]
network = (
    QNetwork(metadata["action_dim"], len(sizes), sizes, jnp.tanh)
    if metadata["policy"] == "dqn"
    else LocalActorNetwork(metadata["action_dim"], tuple(sizes))
)
params = serialization.msgpack_restore((path / "actor_0.msgpack").read_bytes())
actor = LocalDiscretePolicy(network, params, metadata["action_dim"], metadata["input_size"], metadata["policy"])
# actor.act(np.concatenate([observation, one_hot_goal, other_agent_beliefs]))
```

For RNN deployment, construct `GoalLSTM` and `RNNInference` using the feature encoding described above,
with input size `2 * (agents + goals) + action_dim + agents`, hidden size 32 and `n_goals=goals`. Restore
`inference.state.params` with `flax.serialization.from_bytes` and `inference.state.replace(params=...)`.
