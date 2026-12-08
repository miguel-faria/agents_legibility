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
from typing import Any, Sequence, Union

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


def update_performance(perf_file: Union[str, Path], keys: Sequence[str], value: Any) -> None:
    """
    Set the value under the nested keys, creating missing levels, keeping every other entry of the file as it is on disk.

    :param perf_file:   path to the performance YAML file (created with its parent directories if missing)
    :param keys:        nested keys, outermost first (at least one)
    :param value:       new value for the innermost key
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
        node[keys[-1]] = copy.deepcopy(value)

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
