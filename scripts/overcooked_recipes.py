#! /usr/bin/env python
"""
The --recipes {default,custom} option of the Overcooked launchers (run_train_overcooked_{single,legible}_vdn_dqn_jax.py,
run_train_overcooked_mappo[_legible]_jax.py, run_test_mappo_collaboration.py --env overcooked).

default: the layout's own recipes (no flag is passed to the trainer). custom: the layout's list in data/configs/overcooked/custom_recipes.yaml,
passed to the trainer as --recipes <i,j,k> ... (the trainer checks the ingredients against the layout and stores models and performances
under <layout>_r<recipes>).
"""
import argparse
import yaml

from pathlib import Path
from typing import Dict, Iterable, List, Optional


CUSTOM_RECIPES_FILE = Path(__file__).resolve().parent.parent / 'data' / 'configs' / 'overcooked' / 'custom_recipes.yaml'
RECIPE_SETS = ('default', 'custom')


def add_recipes_option(parser: argparse.ArgumentParser) -> None:
	parser.add_argument('--recipes', type=str, default='default', choices=RECIPE_SETS,
	                    help='default: the layouts\' own recipes; custom: their lists in data/configs/overcooked/custom_recipes.yaml')


def load_custom_recipes(layouts: Iterable[str], path: Optional[Path] = None) -> Dict[str, List[List[int]]]:
	"""
	{layout: recipes} of the given layouts from the custom recipes file (default CUSTOM_RECIPES_FILE); ValueError if one is missing or not a
	list of 3-index recipes.
	"""
	path = Path(path) if path is not None else CUSTOM_RECIPES_FILE
	if not path.is_file():
		raise ValueError('Custom recipes file %s not found' % path)
	with open(path) as f:
		recipes = yaml.safe_load(f) or {}
	if not isinstance(recipes, dict):
		raise ValueError('%s must map layout names to lists of recipes' % path)
	layouts = list(layouts)
	missing = [layout for layout in layouts if layout not in recipes]
	if missing:
		raise ValueError('Layouts %s have no custom recipes in %s' % (missing, path))
	for layout in layouts:
		value = recipes[layout]
		if (not isinstance(value, list) or not value or
				any(not isinstance(recipe, list) or len(recipe) != 3 or any(type(i) is not int or i < 0 for i in recipe) for recipe in value)):
			raise ValueError('Custom recipes of %s in %s must be a non-empty list of recipes of 3 ingredient indices, got %s' % (layout, path, value))
	return {layout: recipes[layout] for layout in layouts}


def set_recipes(config, recipe_set: str, layouts: Iterable[str], path: Optional[Path] = None):
	"""config with RECIPE_LISTS = {layout: recipes} for custom recipes, None for the layouts' own."""
	config.RECIPE_LISTS = load_custom_recipes(layouts, path) if recipe_set == 'custom' else None
	return config


def recipes_flag(config, layout: str) -> str:
	"""Trainer flag of the layout's recipes in config (set_recipes): '' for the default ones."""
	lists: Optional[Dict[str, List[List[int]]]] = getattr(config, 'RECIPE_LISTS', None)
	if not lists:
		return ''
	return ' --recipes ' + ' '.join(','.join(str(i) for i in recipe) for recipe in lists[layout])


def main(description, load, build, items, label, argv=None):
	"""main of run_train_lb_vdn_single_dqn.py with --recipes: the layouts are items(config)."""
	# imported here so that the test launcher (run_test_mappo_collaboration.py) only needs this file
	if __package__:
		from .run_train_lb_vdn_single_dqn import run
	else:
		from run_train_lb_vdn_single_dqn import run
	parser = argparse.ArgumentParser(description=description)
	parser.add_argument('--config', type=Path, required=True, help='Path to a .toml configuration file')
	add_recipes_option(parser)
	cli = parser.parse_args(argv)
	try:
		config = load(cli.config)
		set_recipes(config, cli.recipes, items(config))
	except ValueError as exc:
		parser.error(str(exc))
	run(config, build, items, label)
