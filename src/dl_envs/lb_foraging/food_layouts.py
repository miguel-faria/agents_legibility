#! /usr/bin/env python
"""
Named food layouts of LB-Foraging (data/configs/layouts/lb_foraging/food_layouts.yaml): command line option, loading and path suffix,
shared by the JAX trainers and the evaluation scripts.

The layout called DEFAULT_FOOD_LAYOUT is the one of field_configs.yaml (every cell for the fields that are not listed there) and keeps
the model and performance paths unchanged; those of any other layout get the suffix of food_layout_suffix.
"""

import argparse
import yaml

from itertools import product
from pathlib import Path
from typing import List, Tuple

Cell = Tuple[int, int]

DEFAULT_FOOD_LAYOUT = 'default'
LAYOUTS_DIR = Path('configs') / 'layouts' / 'lb_foraging'


def add_food_layout_argument(parser: argparse.ArgumentParser) -> None:
	parser.add_argument('--food-layout', dest='food_layout', type=str, default=DEFAULT_FOOD_LAYOUT,
						help='Food locations: default (field_configs.yaml) or the name of a layout of food_layouts.yaml, whose models and performances are '
						     'stored with a "_foods-<name>" suffix. --n-food must be the number of locations of the layout')


def food_layout_suffix(name: str) -> str:
	"""Suffix of the model directories, performance files and results of a layout."""
	return '' if name == DEFAULT_FOOD_LAYOUT else '_foods-' + name


def load_food_locs(data_dir: Path, field_size: Cell, name: str = DEFAULT_FOOD_LAYOUT) -> List[Cell]:
	"""Food locations of a layout for a field size. Raises a ValueError if the layout does not exist or is not valid for the field."""
	field_idx = '%dx%d' % tuple(field_size)
	if name == DEFAULT_FOOD_LAYOUT:
		with open(data_dir / LAYOUTS_DIR / 'field_configs.yaml') as file:
			food_locs = yaml.safe_load(file)['food_locs']
		if field_idx in food_locs:
			return [tuple(loc) for loc in food_locs[field_idx]]
		return list(product(range(field_size[0]), range(field_size[1])))

	layouts_file = data_dir / LAYOUTS_DIR / 'food_layouts.yaml'
	with open(layouts_file) as file:
		layouts = yaml.safe_load(file)
	if name not in layouts:
		raise ValueError('No food layout %s in %s, available: %s' % (name, layouts_file, ', '.join([DEFAULT_FOOD_LAYOUT, *layouts])))
	if field_idx not in layouts[name]:
		raise ValueError('Food layout %s has no %s field, only: %s' % (name, field_idx, ', '.join(layouts[name])))
	locs = [tuple(loc) for loc in layouts[name][field_idx]]
	if len(set(locs)) != len(locs):
		raise ValueError('Food layout %s of field %s has repeated locations' % (name, field_idx))
	outside = [loc for loc in locs if not (0 <= loc[0] < field_size[0] and 0 <= loc[1] < field_size[1])]
	if outside:
		raise ValueError('Food layout %s of field %s has locations outside the field: %s' % (name, field_idx, outside))
	return locs
