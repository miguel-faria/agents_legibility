#! /usr/bin/env python
"""
Wall layouts of the LB-Foraging variants with walls (LBForagingWalls and LBForagingWallsJax): ASCII parsing, loading and validation.

A layout is a list of equally long strings, one per row of the field: '#' is a wall, 'F' a possible food location and '.' a free cell.
Food locations are returned in row-major order, the order used in field_configs.yaml.
"""

import numpy as np
import yaml

from collections import deque
from pathlib import Path
from typing import List, Sequence, Set, Tuple, Union

Cell = Tuple[int, int]

WALL_CHAR = '#'
FOOD_CHAR = 'F'
FREE_CHAR = '.'
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))


def parse_layout(rows: Sequence[str]) -> Tuple[Cell, List[Cell], List[Cell]]:
	"""(field_size, walls, food_locs) of an ASCII layout."""
	if len(rows) == 0 or len({len(row) for row in rows}) != 1:
		raise ValueError('A layout needs at least one row and all its rows must have the same length')
	unknown = set(''.join(rows)) - {WALL_CHAR, FOOD_CHAR, FREE_CHAR}
	if unknown:
		raise ValueError('Unknown characters in the layout: %s' % sorted(unknown))
	cells = {char: [(r, c) for r, row in enumerate(rows) for c, cell in enumerate(row) if cell == char] for char in (WALL_CHAR, FOOD_CHAR)}
	return (len(rows), len(rows[0])), cells[WALL_CHAR], cells[FOOD_CHAR]


def load_wall_layout(layouts_file: Union[str, Path], field_size: Cell, name: str) -> Tuple[List[Cell], List[Cell]]:
	"""(walls, food_locs) of the layout called name for a field size, from a YAML file such as wall_layouts.yaml."""
	with open(layouts_file) as file:
		layouts = yaml.safe_load(file)
	field_idx = '%dx%d' % tuple(field_size)
	if name not in layouts.get(field_idx, {}):
		raise ValueError('No wall layout %s for field %s in %s' % (name, field_idx, layouts_file))
	size, walls, food_locs = parse_layout(layouts[field_idx][name])
	if size != tuple(field_size):
		raise ValueError('Wall layout %s of field %s has size %dx%d' % (name, field_idx, *size))
	return walls, food_locs


def _neighbours(cell: Cell, field_size: Cell) -> List[Cell]:
	return [(cell[0] + dr, cell[1] + dc) for dr, dc in MOVES if 0 <= cell[0] + dr < field_size[0] and 0 <= cell[1] + dc < field_size[1]]


def validate_walls(field_size: Cell, walls: Sequence[Cell], food_locs: Sequence[Cell], n_agents: int, food_level: int) -> Set[Cell]:
	"""
	Check that every target can be picked from every starting position, and return the walls as a set of (row, col) int tuples.

	Raises a ValueError if a wall is outside the field, repeated or on a food location; if there are not enough free cells for the
	agents; if some free cells cannot reach the others with all the foods in place; or if the walls leave a food with fewer free
	adjacent cells than the agents that may be needed to load it (min(n_agents, food_level), all agents having level 1).
	"""
	field_size = (int(field_size[0]), int(field_size[1]))
	wall_list = [(int(r), int(c)) for r, c in walls]
	wall_set = set(wall_list)
	foods = {(int(r), int(c)) for r, c in food_locs}
	if len(wall_set) != len(wall_list):
		raise ValueError('Walls must be unique')
	outside = [cell for cell in wall_list if not (0 <= cell[0] < field_size[0] and 0 <= cell[1] < field_size[1])]
	if outside:
		raise ValueError('Walls outside the field: %s' % outside)
	if wall_set & foods:
		raise ValueError('Walls on food locations: %s' % sorted(wall_set & foods))

	free = {(r, c) for r in range(field_size[0]) for c in range(field_size[1])} - wall_set - foods
	if len(free) < n_agents:
		raise ValueError('Not enough free cells to spawn the agents')
	start = min(free)
	reached, queue = {start}, deque([start])
	while queue:
		for cell in _neighbours(queue.popleft(), field_size):
			if cell in free and cell not in reached:
				reached.add(cell)
				queue.append(cell)
	if reached != free:
		raise ValueError('The walls and foods isolate these cells from (%d, %d): %s' % (*start, sorted(free - reached)))

	n_loaders = min(n_agents, food_level)
	for food in sorted(foods):
		adjacent = _neighbours(food, field_size)
		n_open = sum(cell not in wall_set and cell not in foods for cell in adjacent)
		if n_open < n_loaders and any(cell in wall_set for cell in adjacent):
			raise ValueError('The walls leave %d free cells next to food (%d, %d), but loading it may need %d agents' % (n_open, *food, n_loaders))
	return wall_set


def wall_mask(field_size: Cell, walls: Set[Cell], padding: int = 0) -> np.ndarray:
	"""Boolean array of the field, with padding cells on each side, that is True on walls."""
	mask = np.zeros((field_size[0] + 2 * padding, field_size[1] + 2 * padding), dtype=bool)
	for row, col in walls:
		mask[row + padding, col + padding] = True
	return mask
