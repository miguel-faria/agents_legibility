#! /usr/bin/env python
"""
Safe access to the best-performance YAML files in data/performances/ (e.g. field -> n-foods -> location -> success rate).

Writes are a locked read-modify-write of the whole file followed by an atomic replace, so:
    - a shorter new content never leaves bytes of the old file behind;
    - a crash during the write never leaves a half-written file;
    - jobs sharing the same file (e.g. one Slurm job per number of foods) do not drop each other's updates.
The lock uses fcntl (Linux/macOS); on platforms without it the write is still atomic but not locked.
"""

import copy
import os
import tempfile
import yaml

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Sequence, Union

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None


def _load(perf_file: Path) -> dict:
    if not perf_file.exists():
        return {}
    with open(perf_file, mode='r', encoding='utf-8') as file:
        data = yaml.safe_load(file)
    return data if isinstance(data, dict) else {}


@contextmanager
def _file_lock(perf_file: Path):
    if fcntl is None:
        yield
        return
    perf_file.parent.mkdir(parents=True, exist_ok=True)
    with open(perf_file.with_name(perf_file.name + '.lock'), mode='w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def read_performance(perf_file: Union[str, Path], keys: Sequence[str], default: Any = None) -> Any:
    """
    Value stored under the nested keys (e.g. ['8x8', '3-food']), or a copy of default if the file or any key is missing.

    :param perf_file:   path to the performance YAML file
    :param keys:        nested keys, outermost first
    :param default:     value returned when the entry does not exist
    """
    node = _load(Path(perf_file))
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return copy.deepcopy(default)
        node = node[key]
    return copy.deepcopy(node)


def _modify_performance(perf_file: Union[str, Path], keys: Sequence[str], modify: Callable[[Any], Any]) -> Any:
    """
    Replace the value under the nested keys by modify(current value, or None if missing) in one locked read-modify-write, creating
    missing levels and keeping every other entry of the file as it is on disk. Returns the new value.
    """
    if len(keys) < 1:
        raise ValueError('At least one key is required')
    perf_file = Path(perf_file)
    perf_file.parent.mkdir(parents=True, exist_ok=True)
    with _file_lock(perf_file):
        data = _load(perf_file)
        node = data
        for key in keys[:-1]:
            if not isinstance(node.get(key), dict):
                node[key] = {}
            node = node[key]
        value = copy.deepcopy(modify(copy.deepcopy(node.get(keys[-1]))))
        node[keys[-1]] = value

        fd, tmp_path = tempfile.mkstemp(dir=perf_file.parent, prefix='.' + perf_file.name + '.', suffix='.tmp')
        try:
            with os.fdopen(fd, mode='w', encoding='utf-8') as tmp_file:
                yaml.safe_dump(data, tmp_file)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            if perf_file.exists():
                os.chmod(tmp_path, os.stat(perf_file).st_mode & 0o777)
            else:
                os.chmod(tmp_path, 0o644)
            os.replace(tmp_path, perf_file)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
    return copy.deepcopy(value)


def update_performance(perf_file: Union[str, Path], keys: Sequence[str], value: Any) -> None:
    """
    Set the value under the nested keys, creating missing levels, keeping every other entry of the file as it is on disk.

    :param perf_file:   path to the performance YAML file (created with its parent directories if missing)
    :param keys:        nested keys, outermost first (at least one)
    :param value:       new value for the innermost key
    """
    _modify_performance(perf_file, keys, lambda _: value)


#####################
## Best model rule ##
#####################
# Entries of the NumPy trainers: {best: <success rate of the model in best/>, best_steps: <its average number of steps per test>}.
# Plain numbers (success rate only, written before best_steps existed) and per-seed records are also read.
UNKNOWN_STEPS = 5000.0      # best_steps of entries without it, above the step limits in use so that an equal success rate replaces them


def recorded_rate(entry: Any) -> float:
    """Success rate of an entry: a plain number, a record with 'best', or None (nothing recorded, 0.0)."""
    if isinstance(entry, dict):
        entry = entry.get('best')
    return float(entry or 0.0)


def recorded_steps(entry: Any) -> float:
    """Average number of steps of an entry, UNKNOWN_STEPS if it has none."""
    steps = entry.get('best_steps') if isinstance(entry, dict) else None
    return UNKNOWN_STEPS if steps is None else float(steps)


def is_new_best(entry: Any, rate: float, steps: float) -> bool:
    """
    Whether a model with this test success rate and average number of steps (timed out tests included) replaces the recorded best: a higher
    success rate, or the same one in fewer steps. A model without successes never does.
    """
    best_rate = recorded_rate(entry)
    return rate > 0 and (rate > best_rate or (rate == best_rate and steps < recorded_steps(entry)))


def best_entry(rate: float, steps: float) -> dict:
    """Entry of a new best model."""
    return {'best': float(rate), 'best_steps': float(steps)}


#######################
## Per-seed records  ##
#######################
# Each trained configuration (an LB food location, an LB all-foods model, a number of preys, an Overcooked recipe, a MAPPO
# variant) stores one record:
#     best: <success rate of the model in best/>
#     best_seed: <seed that trained it>
#     best_run: <timestamp of its run, the <seed>/<best_run>/ model directory>
#     seeds: {<seed>: <best success rate of any run of that seed>, ...}
#     best_steps: <average number of steps of the best run>

def empty_seed_record() -> dict:
    return {'best': 0.0, 'best_seed': None, 'best_run': None, 'best_steps': UNKNOWN_STEPS, 'seeds': {}}


def _as_seed_record(value: Any) -> dict:
    """A record as stored, or an empty one when the entry is missing or not a record."""
    record = empty_seed_record()
    if isinstance(value, dict) and 'seeds' in value:
        record.update(value)
        record['seeds'] = {int(seed): float(rate) for seed, rate in (value.get('seeds') or {}).items()}
        record['best'] = float(record['best'])
        record['best_steps'] = recorded_steps(value)
    return record


def read_seed_record(perf_file: Union[str, Path], keys: Sequence[str]) -> dict:
    """Per-seed record stored under the nested keys (e.g. ['8x8', '3-food', '0, 2']); an empty record if there is none."""
    return _as_seed_record(read_performance(perf_file, keys, None))


def read_seed_records(perf_file: Union[str, Path], keys: Sequence[str]) -> dict:
    """The per-seed records of every entry under the nested keys (e.g. every location of ['8x8', '3-food'])."""
    entries = read_performance(perf_file, keys, {})
    return {name: _as_seed_record(value) for name, value in entries.items()} if isinstance(entries, dict) else {}


def seed_performance(record: dict, seed: int) -> float:
    """Best success rate recorded for the seed, 0.0 if it was never trained."""
    return record['seeds'].get(int(seed), 0.0)


def seed_trained(record: dict, seed: int, threshold: float) -> bool:
    """Whether the seed was already trained up to the threshold, so a new run of it can be skipped."""
    return int(seed) in record['seeds'] and seed_performance(record, seed) >= threshold


def seeds_to_train(record: dict, seeds: Sequence[int], threshold: float) -> list:
    """Seeds of the list not yet trained up to the threshold."""
    return [seed for seed in seeds if not seed_trained(record, seed, threshold)]



def record_seed_result(perf_file: Union[str, Path], keys: Sequence[str], seed: int, run: str, rate: float, steps: float) -> bool:
    """
    Record the test success rate of one run in the per-seed record under the nested keys, in a single locked update so that jobs
    training other seeds or configurations of the same file keep their results: the seed keeps its best rate, and the record's
    best/best_seed/best_run/best_steps move to this run when it beats the recorded best: a higher success rate, or the same one in fewer
    steps on average. A run without successes is never the best.

    :param perf_file:   path to the performance YAML file
    :param keys:        nested keys of the record, outermost first
    :param seed:        seed of the run
    :param run:         timestamp of the run (its model directory is <seed>/<run>/)
    :param rate:        test success rate of the run
    :param steps:       average number of steps of the tests of the run, timed out ones included
    :return:            True if the run is the new best, so its model goes to best/
    """
    new_best = [False]

    def update(value: Any) -> dict:
        record = _as_seed_record(value)
        record['seeds'][int(seed)] = max(float(rate), seed_performance(record, seed))
        if is_new_best(record, rate, steps):
            record.update(best=float(rate), best_seed=int(seed), best_run=str(run), best_steps=float(steps))
            new_best[0] = True
        return record

    _modify_performance(perf_file, keys, update)
    return new_best[0]
