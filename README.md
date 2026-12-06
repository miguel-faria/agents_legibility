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
| `src/dl_envs/` | Environments: `lb_foraging` (cooperative Level-Based Foraging), `pursuit` (predator–prey / pursuit-evasion), plus `toxic_waste` and `robot_warehouse` |
| `src/dl_algos/` | JAX/Flax deep RL algorithms: `dqn.py` (DQN, double/dueling DQN), `single_model_madqn.py` (shared-model multi-agent DQN with optional VDN), `multi_model_madqn.py`, `q_networks.py` |
| `src/dl_utilities/` | Replay buffers and helper utilities |
| `src/agents/` | Agent wrappers, including theory-of-mind agents used when testing legible collaboration |
| `src/train_*.py` | Training entry points (one per scenario/algorithm) |
| `scripts/run_train_*.py` | Launchers holding the default hyper-parameters; they call the `src/train_*.py` scripts once per number of objectives |
| `scripts/run_test_*.py` | Evaluation launchers for trained models |
| `scripts/*_slurm*.sh` | Slurm job wrappers around the launchers |
| `data/configs/` | Network architectures (`q_network_architectures.yaml`) and field layouts (`layouts/lb_foraging/field_configs.yaml`) |
| `data/performances/` | YAML files tracking the best training performance per configuration (used to skip/resume training) |
| `models/`, `logs/` | Default output locations for trained models and training logs |
| `tests/` | Unit tests and interactive/evaluation scripts |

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
of objective counts (`--limits MIN MAX`) and calls the corresponding `src/train_*.py` script once per value.
Hyper-parameters not exposed as command-line options (number of agents, architecture, gamma, dueling/DDQN/VDN/CNN,
`USE_GPU`, experiment tracking, etc.) are constants at the top of most launchers. The optimal and legible
LB-Foraging DQN launchers instead read these settings from TOML files, as described below.
Run any launcher with `--help` for its options.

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
`src/train_*.py` scripts to your own account, or disable tracking by setting `USE_TENSORBOARD = False` /
`USE_TRACKER = False` in the launcher.

**GPU memory.** JAX pre-allocates GPU memory; the fraction is set with `PRECOMP_FRAC` in the launchers (and
`XLA_PYTHON_CLIENT_MEM_FRACTION` in the Slurm wrappers). Set `USE_GPU = False` to train on CPU.

## Training in LB-Foraging

Two players (level 1) must cooperatively collect food items (level 2) placed at the fixed locations defined in
`data/configs/layouts/lb_foraging/field_configs.yaml`. Each objective is a food location; `LIMITS` controls how many
food items are spawned simultaneously for optimal DQN training. By default all foods require both players (full
cooperation); set `NO_FORCE_COOP=true` for the *mixed* collaboration scenario (requires `VERSION=v2` or `v3`).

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
`v3` → `src/trainers/train_lb_single_dqn_v3.py` (one model for all food locations).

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

## Training in Pursuit

Hunters (`--hunters`, default 2) must jointly catch preys on a `--field-len` grid (default 10). Each objective is a
prey; `--limits` sets the number of preys spawned (default 1–4) and `--prey-type` their behaviour (`idle`, `random`
or `greedy`). `--catch-reward` sets the reward for a capture.

### 1. Optimal agents

```bash
python scripts/run_train_pursuit_single_vdn_dqn.py --field-len 10 --hunters 2 --prey-type idle \
       --iterations 1000 --episode-steps 400 --limits 1 4 --use-lower-curriculum
```

This runs `src/train_pursuit_single_dqn.py` and saves models to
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

This runs `src/train_pursuit_legible_dqn.py` (it exits with an error if the matching optimal model is missing) and saves
models to `models/pursuit_legible_vdn_dqn/<F>x<F>-field/<H>-hunters/<prey-type>-prey/{<timestamp>,best}/`, with
performances in `data/performances/pursuit/train_legible_performances_<prey-type>_vdn.yaml`.

## Running on a Slurm cluster

Each launcher has a Slurm wrapper:

| Scenario | Optimal | Legible |
|----------|---------|---------|
| LB-Foraging | `scripts/run_train_lb_single_vdn_dqn_slurm_conda.sh` | `scripts/run_train_lb_legible_vdn_dqn_slurm_conda.sh` |
| Pursuit | `scripts/run_train_pursuit_single_vdn_slurm_conda.sh` | `scripts/run_train_pursuit_legible_vdn_slurm_conda.sh` |

Adapt the `#SBATCH` header (partition, QoS, GPU type, time, mail address), the environment name and the
host-specific paths passed to `--models-dir`, `--data-dir` and `--logs-dir` (or, for LB DQN, in
`scripts/env_configs/lb_vdn_single_dqn_slurm.toml` and `scripts/env_configs/lb_vdn_legible_dqn_slurm.toml`), then submit with
`sbatch scripts/<wrapper>.sh`.

On supported hosts, `bash scripts/slurm_train_launcher.sh {lb_foraging|pursuit} {optimal|legible}`
selects the wrapper and applies the host-specific GPU, time, QoS and partition settings.
For example, `bash scripts/slurm_train_launcher.sh lb_foraging legible` submits LB-Foraging legible training.

## Evaluation

After training, `scripts/run_test_lb_legible_collaboration.py` and `scripts/run_test_pursuit_legible_collaboration.py`
(and their `.sh` / Slurm wrappers) evaluate teams that mix optimal and legible agents with theory-of-mind teammates;
`scripts/run_test_lb_dqn.py`, `scripts/run_test_pursuit_dqn.py` and `scripts/run_test_lb_single_dqn_*.py` evaluate
individual models. Use `--help` for the available test modes and options.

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
`batch_size`). For custom training loops like the ones in `src/train_*.py`, use the step-level methods instead:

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

Four scripts in `src/` train PPO agents with the same environment setup, curriculum flags (`--use-lower-model`,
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
cd src
# LB-Foraging: optimal, then legible (using the PPO optimal models)
python train_lb_single_ppo.py --n-agents 2 --architecture v3 --iterations 2000 --batch 64 \
    --player-level 1 --field-size 8 --n-food 4 --food-level 2 --steps-episode 400 --n-foods-spawn 4
python train_lb_legible_ppo.py --n-agents 2 --architecture v3 --iterations 2000 --batch 64 --reward reward --optimal-type ppo \
    --player-level 1 --field-size 8 --n-food 4 --food-level 2 --steps-episode 400 --n-foods-spawn 4

# Pursuit: optimal, then legible
python train_pursuit_single_ppo.py --architecture v3 --cnn --iterations 2000 --batch 64 --hunter-classes 1 \
    --hunter-ids h1 h2 --prey-ids p1 p2 --prey-type idle --field-size 10 --n-hunters-catch 2 --steps-episode 500
python train_pursuit_legible_ppo.py --architecture v3 --cnn --iterations 2000 --batch 64 --reward info --optimal-type ppo \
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
python scripts/train_maal_lb_foraging.py --policy dqn --inference bayesian --iterations 1000
python scripts/train_maal_pursuit.py --policy ppo --inference rnn --iterations 1000
```

Each script holds its default configuration and initializes its environment, belief inference and DQN or PPO policy
before calling the shared training loop in `src/train_maal.py`. They accept `--iterations`, `--episode-steps`, `--field-len`,
`--beta`, `--seed`, and `--models-dir`, plus `--players` and `--foods` for foraging or `--hunters` and `--preys` for
pursuit. The original options `--episodes`, `--max-steps`, `--size`, `--agents`, `--goals`, and `--output` remain
available as aliases; use `--help` for defaults. They sample one shared team goal each episode before resetting the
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
