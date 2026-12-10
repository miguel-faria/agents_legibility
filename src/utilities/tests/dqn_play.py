"""
Code shared by the model tests and the interactive scripts in tests/: building, loading and querying DQN models, choosing actions,
reading actions from the keyboard and the LB-Foraging food locations.
"""
import yaml
import numpy as np
import flax.linen as nn

from itertools import product
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Dict
from dl_algos.dqn import DQNetwork


def build_dqn(n_actions: int, n_layers: int, layer_sizes: List[int], gamma: float, dueling: bool, ddqn: bool, use_cnn: bool, cnn_properties: List = None,
              **kwargs) -> DQNetwork:
	"""A DQN with ReLU activations; kwargs go to DQNetwork (ma_obs, n_obs)."""
	return DQNetwork(n_actions, n_layers, nn.relu, layer_sizes, gamma, dueling, ddqn, use_cnn, cnn_properties, **kwargs)


def load_dqn(dqn: DQNetwork, model_dir: Path, filename: str, obs_shape: Tuple) -> DQNetwork:
	"""Load <model_dir>/<filename>.model into dqn; obs_shape is the CNN input shape, or (0,) for vector models (input size read from the file)."""
	dqn.load_model(filename + '.model', model_dir, None, obs_shape, False)
	return dqn


def q_values(dqn: DQNetwork, obs: np.ndarray, cnn_shape: Tuple) -> np.ndarray:
	"""Q-values of one agent's observation."""
	if dqn.cnn_layer:
		return np.asarray(dqn.q_network.apply(dqn.online_state.params, obs.reshape((1, *cnn_shape)))[0])
	return np.asarray(dqn.q_network.apply(dqn.online_state.params, obs))


def greedy_action(q_vals: np.ndarray, rng: Optional[np.random.Generator] = None) -> int:
	"""The best action; with rng, a uniformly random one among the actions tied with the best."""
	if rng is None:
		return int(np.argmax(q_vals))
	return int(rng.choice(np.flatnonzero(np.isclose(q_vals, q_vals.max(), rtol=1e-10, atol=1e-10))))


def history_entry(obs: Sequence[np.ndarray], actions: Sequence[int]) -> List[str]:
	"""One step of a run history: each agent's observation (as a string of integers) followed by its action."""
	entry = []
	for a_idx, action in enumerate(actions):
		entry += [' '.join(str(int(x)) for x in np.ravel(obs[a_idx])), str(int(action))]
	return entry


def read_key_action(prompt: str, key_map: Dict[str, int]) -> int:
	"""An action typed on the keyboard; asks again until one of key_map's keys is given."""
	while True:
		key = input(prompt)
		if key in key_map:
			return int(key_map[key])
		print('Invalid key %r, use one of: %s' % (key, ', '.join(key_map)))


def lb_food_locs(data_dir: Path, field_size: Tuple[int, int]) -> List[Tuple[int, int]]:
	"""Food locations of a field in data/configs/layouts/lb_foraging/field_configs.yaml, every cell if the field is not listed."""
	with open(data_dir / 'configs' / 'layouts' / 'lb_foraging' / 'field_configs.yaml') as config_file:
		food_locs = yaml.safe_load(config_file)['food_locs']
	key = '%dx%d' % field_size
	if key in food_locs:
		return [tuple(loc) for loc in food_locs[key]]
	return [tuple(loc) for loc in product(range(field_size[0]), range(field_size[1]))]
