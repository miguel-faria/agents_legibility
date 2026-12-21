#! /usr/bin/env python
"""Unit tests for the per-seed performance records of the JAX trainers (src/dl_utilities/performance_records.py)."""

import tempfile
import unittest
import yaml

from pathlib import Path
from dl_utilities.performance_records import (empty_seed_record, read_seed_record, read_seed_records, record_seed_result, seed_performance, seed_trained,
                                              seeds_to_train, update_performance)

KEYS = ['8x8', '2-food', '0, 2']


class TestSeedRecords(unittest.TestCase):

	def setUp(self):
		self.tmp_dir = tempfile.TemporaryDirectory()
		self.perf_file = Path(self.tmp_dir.name) / 'performances' / 'train_performances_jax.yaml'

	def tearDown(self):
		self.tmp_dir.cleanup()

	def test_missing_record_is_empty(self):
		self.assertEqual(read_seed_record(self.perf_file, KEYS), empty_seed_record())
		self.assertEqual(read_seed_records(self.perf_file, KEYS[:2]), {})

	def test_best_seed_and_run(self):
		self.assertTrue(record_seed_result(self.perf_file, KEYS, 1, '20261221-100000', 0.8))
		self.assertTrue(record_seed_result(self.perf_file, KEYS, 2, '20261221-110000', 0.9))
		self.assertFalse(record_seed_result(self.perf_file, KEYS, 3, '20261221-120000', 0.85))
		record = read_seed_record(self.perf_file, KEYS)
		self.assertEqual((record['best'], record['best_seed'], record['best_run']), (0.9, 2, '20261221-110000'))
		self.assertEqual(record['seeds'], {1: 0.8, 2: 0.9, 3: 0.85})
		# the stored YAML has the documented layout
		stored = yaml.safe_load(self.perf_file.read_text())['8x8']['2-food']['0, 2']
		self.assertEqual(stored, {'best': 0.9, 'best_seed': 2, 'best_run': '20261221-110000', 'seeds': {1: 0.8, 2: 0.9, 3: 0.85}})

	def test_seed_keeps_its_best_run(self):
		record_seed_result(self.perf_file, KEYS, 1, 'run-a', 0.9)
		self.assertFalse(record_seed_result(self.perf_file, KEYS, 1, 'run-b', 0.7))
		record = read_seed_record(self.perf_file, KEYS)
		self.assertEqual((seed_performance(record, 1), record['best_run']), (0.9, 'run-a'))
		# a better run of the same seed moves best_run
		self.assertTrue(record_seed_result(self.perf_file, KEYS, 1, 'run-c', 0.95))
		self.assertEqual(read_seed_record(self.perf_file, KEYS)['best_run'], 'run-c')

	def test_zero_rate_is_not_best(self):
		self.assertFalse(record_seed_result(self.perf_file, KEYS, 1, 'run-a', 0.0))
		record = read_seed_record(self.perf_file, KEYS)
		self.assertEqual((record['best_seed'], record['seeds']), (None, {1: 0.0}))

	def test_seeds_to_train(self):
		record_seed_result(self.perf_file, KEYS, 1, 'run-a', 0.95)
		record_seed_result(self.perf_file, KEYS, 2, 'run-b', 0.5)
		record = read_seed_record(self.perf_file, KEYS)
		self.assertTrue(seed_trained(record, 1, 0.9))
		self.assertTrue(seed_trained(record, 1, 0.95))      # reaching the threshold is enough
		self.assertFalse(seed_trained(record, 2, 0.9))      # trained, below the threshold
		self.assertFalse(seed_trained(record, 3, 0.9))      # never trained
		self.assertEqual(seeds_to_train(record, [1, 2, 3], 0.9), [2, 3])

	def test_other_entries_kept(self):
		update_performance(self.perf_file, ['10x10', '1-food'], {'untouched': 1})
		record_seed_result(self.perf_file, KEYS, 1, 'run-a', 0.6)
		record_seed_result(self.perf_file, ['8x8', '2-food', '1, 7'], 4, 'run-b', 0.7)
		data = yaml.safe_load(self.perf_file.read_text())
		self.assertEqual(data['10x10'], {'1-food': {'untouched': 1}})
		records = read_seed_records(self.perf_file, KEYS[:2])
		self.assertEqual({name: record['best_seed'] for name, record in records.items()}, {'0, 2': 1, '1, 7': 4})


if __name__ == '__main__':
	unittest.main()
