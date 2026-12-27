#! /usr/bin/env python
"""Unit tests for the per-seed performance records of the JAX trainers (src/dl_utilities/performance_records.py)."""

import tempfile
import unittest
import yaml

from pathlib import Path
from dl_utilities.performance_records import (best_entry, empty_seed_record, is_new_best, read_seed_record, read_seed_records, record_seed_result, recorded_rate, seed_performance, seed_trained,
                                              seeds_to_train, update_performance)

KEYS = ['8x8', '2-food', '0, 2']


class TestBestModelRule(unittest.TestCase):
	"""Rule shared by the NumPy trainers (one entry per configuration) and the per-seed records."""

	def test_rate_first_then_steps(self):
		entry = best_entry(0.9, 50)
		self.assertTrue(is_new_best(entry, 0.95, 80))		# a higher rate wins even if slower
		self.assertTrue(is_new_best(entry, 0.9, 40))
		self.assertFalse(is_new_best(entry, 0.9, 50))
		self.assertFalse(is_new_best(entry, 0.85, 10))

	def test_entry_formats(self):
		for entry in (0.9, {'best': 0.9}, {'best': 0.9, 'best_seed': 1, 'best_run': 'run-a', 'seeds': {1: 0.9}}):		# written before best_steps
			self.assertEqual(recorded_rate(entry), 0.9)
			self.assertTrue(is_new_best(entry, 0.9, 300))
			self.assertFalse(is_new_best(entry, 0.8, 10))
		for entry in (None, 0.0, empty_seed_record()):
			self.assertEqual(recorded_rate(entry), 0.0)
			self.assertFalse(is_new_best(entry, 0.0, 10))
			self.assertTrue(is_new_best(entry, 0.01, 400))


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
		self.assertTrue(record_seed_result(self.perf_file, KEYS, 1, '20261221-100000', 0.8, 40))
		self.assertTrue(record_seed_result(self.perf_file, KEYS, 2, '20261221-110000', 0.9, 50))
		self.assertFalse(record_seed_result(self.perf_file, KEYS, 3, '20261221-120000', 0.85, 30))
		record = read_seed_record(self.perf_file, KEYS)
		self.assertEqual((record['best'], record['best_seed'], record['best_run'], record['best_steps']), (0.9, 2, '20261221-110000', 50.0))
		self.assertEqual(record['seeds'], {1: 0.8, 2: 0.9, 3: 0.85})
		# the stored YAML has the documented layout
		stored = yaml.safe_load(self.perf_file.read_text())['8x8']['2-food']['0, 2']
		self.assertEqual(stored, {'best': 0.9, 'best_seed': 2, 'best_run': '20261221-110000', 'best_steps': 50.0, 'seeds': {1: 0.8, 2: 0.9, 3: 0.85}})

	def test_seed_keeps_its_best_run(self):
		record_seed_result(self.perf_file, KEYS, 1, 'run-a', 0.9, 50)
		self.assertFalse(record_seed_result(self.perf_file, KEYS, 1, 'run-b', 0.7, 40))
		record = read_seed_record(self.perf_file, KEYS)
		self.assertEqual((seed_performance(record, 1), record['best_run']), (0.9, 'run-a'))
		# a better run of the same seed moves best_run
		self.assertTrue(record_seed_result(self.perf_file, KEYS, 1, 'run-c', 0.95, 60))
		self.assertEqual(read_seed_record(self.perf_file, KEYS)['best_run'], 'run-c')

	def test_zero_rate_is_not_best(self):
		self.assertFalse(record_seed_result(self.perf_file, KEYS, 1, 'run-a', 0.0, 400))
		record = read_seed_record(self.perf_file, KEYS)
		self.assertEqual((record['best_seed'], record['seeds']), (None, {1: 0.0}))

	def test_steps_break_ties(self):
		self.assertTrue(record_seed_result(self.perf_file, KEYS, 1, 'run-a', 1.0, 50))
		self.assertFalse(record_seed_result(self.perf_file, KEYS, 2, 'run-b', 1.0, 60))
		self.assertFalse(record_seed_result(self.perf_file, KEYS, 2, 'run-c', 1.0, 50))
		self.assertTrue(record_seed_result(self.perf_file, KEYS, 2, 'run-d', 1.0, 40))
		record = read_seed_record(self.perf_file, KEYS)
		self.assertEqual((record['best_seed'], record['best_run'], record['best_steps']), (2, 'run-d', 40.0))

	def test_record_without_steps(self):
		# records written before best_steps existed: a worse run does not replace them, an equally successful one does
		update_performance(self.perf_file, KEYS, {'best': 0.9, 'best_seed': 1, 'best_run': 'run-a', 'seeds': {1: 0.9}})
		self.assertFalse(record_seed_result(self.perf_file, KEYS, 2, 'run-b', 0.8, 10))
		self.assertTrue(record_seed_result(self.perf_file, KEYS, 2, 'run-c', 0.9, 300))
		self.assertEqual(read_seed_record(self.perf_file, KEYS)['best_steps'], 300.0)

	def test_seeds_to_train(self):
		record_seed_result(self.perf_file, KEYS, 1, 'run-a', 0.95, 50)
		record_seed_result(self.perf_file, KEYS, 2, 'run-b', 0.5, 50)
		record = read_seed_record(self.perf_file, KEYS)
		self.assertTrue(seed_trained(record, 1, 0.9))
		self.assertTrue(seed_trained(record, 1, 0.95))      # reaching the threshold is enough
		self.assertFalse(seed_trained(record, 2, 0.9))      # trained, below the threshold
		self.assertFalse(seed_trained(record, 3, 0.9))      # never trained
		self.assertEqual(seeds_to_train(record, [1, 2, 3], 0.9), [2, 3])

	def test_other_entries_kept(self):
		update_performance(self.perf_file, ['10x10', '1-food'], {'untouched': 1})
		record_seed_result(self.perf_file, KEYS, 1, 'run-a', 0.6, 50)
		record_seed_result(self.perf_file, ['8x8', '2-food', '1, 7'], 4, 'run-b', 0.7, 50)
		data = yaml.safe_load(self.perf_file.read_text())
		self.assertEqual(data['10x10'], {'1-food': {'untouched': 1}})
		records = read_seed_records(self.perf_file, KEYS[:2])
		self.assertEqual({name: record['best_seed'] for name, record in records.items()}, {'0, 2': 1, '1, 7': 4})


if __name__ == '__main__':
	unittest.main()
