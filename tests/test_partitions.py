"""Exercise label partitions, official split isolation, and download gating offline."""

import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from base_station_fl.data.dataset import DatasetUnavailable, load_cifar10, make_synthetic
from base_station_fl.data.partition import (
    PartitionAudit,
    audit_partition,
    class_counts,
    partition_clients,
    summarize_partition,
    validate_partition,
)
from base_station_fl.experiment import _save_partition


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.tile(np.arange(10), 200)

    def test_iid_partitions_are_complete_balanced_and_reproducible(self):
        first = partition_clients(self.labels, 7, kind="iid", seed=42)
        second = partition_clients(self.labels, 7, kind="iid", seed=42)
        validate_partition(first, self.labels.size)
        self.assertLessEqual(max(map(len, first)) - min(map(len, first)), 1)
        counts = summarize_partition(self.labels, first, 10).counts
        self.assertTrue(np.all(np.ptp(counts, axis=0) <= 1))
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)

    def test_all_required_dirichlet_alphas_reproduce_nonempty_complete_splits(self):
        for alpha in (0.1, 0.5, 1, 10):
            with self.subTest(alpha=alpha):
                options = {"kind": "dirichlet", "seed": 42, "alpha": alpha}
                first = partition_clients(self.labels, 10, **options)
                second = partition_clients(self.labels, 10, **options)
                validate_partition(first, self.labels.size)
                self.assertTrue(all(len(indices) > 0 for indices in first))
                self.assertGreater(len(set(map(len, first))), 1)
                totals = np.sum([class_counts(self.labels[ids], 10) for ids in first], axis=0)
                np.testing.assert_array_equal(totals, np.full(10, 200))
                for left, right in zip(first, second):
                    np.testing.assert_array_equal(left, right)

    def test_label_skew_keeps_exact_equal_sizes_and_changes_label_profiles(self):
        iid = partition_clients(self.labels, 10, kind="iid", seed=42)
        iid_entropy = summarize_partition(self.labels, iid, 10).label_entropy_bits.mean()
        for alpha in (0.1, 0.5, 1, 10):
            with self.subTest(alpha=alpha):
                options = dict(kind="label_skew", alpha=alpha, seed=42)
                partitions = partition_clients(self.labels, 10, **options)
                repeat = partition_clients(self.labels, 10, **options)
                summary = summarize_partition(self.labels, partitions, 10)
                np.testing.assert_array_equal(summary.counts.sum(axis=1), np.full(10, 200))
                self.assertEqual(summary.sample_count_cv, 0.0)
                self.assertGreater(np.unique(summary.counts, axis=0).shape[0], 1)
                self.assertLess(summary.label_entropy_bits.mean(), iid_entropy)
                for left, right in zip(partitions, repeat):
                    np.testing.assert_array_equal(left, right)

    def test_label_skew_rejects_indivisible_sample_count(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            partition_clients(self.labels[:-1], 10, kind="label_skew", seed=42, alpha=0.5)

    def test_quantity_skew_uses_unequal_sizes_with_near_global_proportions(self):
        weights = list(range(1, 11))
        options = dict(kind="quantity_skew", client_weights=weights, seed=42)
        first = partition_clients(self.labels, 10, **options)
        second = partition_clients(self.labels, 10, **options)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)
        summary = summarize_partition(self.labels, first, 10)
        sizes = summary.counts.sum(axis=1)
        self.assertTrue(np.all(np.diff(sizes) > 0))
        self.assertGreater(summary.sample_count_cv, 0)
        local_proportions = summary.counts / sizes[:, None]
        total_variation = np.abs(local_proportions - 0.1).sum(axis=1) / 2
        self.assertLess(float(total_variation.max()), 0.07)

    def test_quantity_skew_rejects_invalid_or_effectively_equal_sizes(self):
        for weights in ([1, 2], [1] * 10, [1] * 9 + [0]):
            with self.subTest(weights=weights), self.assertRaisesRegex(ValueError, "weight"):
                partition_clients(self.labels, 10, kind="quantity_skew", seed=42, client_weights=weights)
        with self.assertRaisesRegex(ValueError, "equal client sizes"):
            partition_clients(np.arange(10), 10, kind="quantity_skew", seed=42)

    def test_joint_skew_is_identical_to_the_historical_dirichlet_mode(self):
        previous = partition_clients(self.labels, 10, kind="dirichlet", seed=42, alpha=0.5)
        joint = partition_clients(self.labels, 10, kind="joint_skew", seed=42, alpha=0.5)
        for left, right in zip(previous, joint):
            np.testing.assert_array_equal(left, right)
        summary = summarize_partition(self.labels, joint, 10)
        self.assertGreater(summary.sample_count_cv, 0)
        proportions = summary.counts / summary.counts.sum(axis=1, keepdims=True)
        self.assertFalse(np.allclose(proportions, proportions[0]))

    def test_legacy_random_iid_keeps_the_previous_permutation(self):
        expected = np.array_split(np.random.default_rng(42).permutation(self.labels.size), 7)
        actual = partition_clients(self.labels, 7, kind="iid_random", seed=42)
        for left, right in zip(expected, actual):
            np.testing.assert_array_equal(left, right)

    def test_audit_counts_extra_occurrences_omissions_invalid_indices_and_empty_clients(self):
        parts = [np.array([0, 0, 3, 4]), np.array([], dtype=int)]
        self.assertEqual(audit_partition(parts, 4), PartitionAudit(1, 2, 1, 1))
        self.assertEqual(audit_partition([np.array([0]), np.array([1, 2])], 3), PartitionAudit(0, 0, 0, 0))

    def test_partition_statistics_match_known_values(self):
        summary = summarize_partition([0, 1, 1, 1], [np.array([0, 1, 2]), np.array([3])], 3)
        np.testing.assert_array_equal(summary.counts, [[1, 2, 0], [0, 1, 0]])
        np.testing.assert_allclose(summary.label_entropy_bits, [np.log2(3) - 2 / 3, 0.0])
        self.assertEqual(summary.sample_count_cv, 0.5)

    def test_partition_files_export_statistics_without_overwrite(self):
        data = make_synthetic(42, train_size=4, validation_size=2)
        parts = [np.array([0, 1, 2]), np.array([3])]
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            split_hash = _save_partition(run_dir, data, parts, mode="quantity_skew")
            self.assertEqual(len(split_hash), 64)
            with (run_dir / "partition.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row["num_samples"]) for row in rows], [3, 1])
            self.assertEqual([int(row["num_classes_present"]) for row in rows], [3, 1])
            self.assertEqual([int(row["class_3"]) for row in rows], [0, 1])
            self.assertAlmostEqual(float(rows[0]["label_entropy_bits"]), np.log2(3))
            summary_file = run_dir / "partition_summary.json"
            original_summary = summary_file.read_bytes()
            statistics = json.loads(original_summary)
            self.assertEqual(statistics["mode"], "quantity_skew")
            self.assertEqual(statistics["sample_count_cv"], 0.5)
            self.assertEqual(statistics["audit"]["missing_indices"], 0)
            self.assertEqual(statistics["audit"]["duplicate_indices"], 0)
            original_indices = (run_dir / "split_indices.npz").read_bytes()
            with self.assertRaises(FileExistsError):
                _save_partition(run_dir, data, parts[::-1], mode="quantity_skew")
            self.assertEqual(summary_file.read_bytes(), original_summary)
            self.assertEqual((run_dir / "split_indices.npz").read_bytes(), original_indices)

    def test_invalid_partitions_and_too_many_clients_raise(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            validate_partition([np.array([0, 1]), np.array([], dtype=int)], 2)
        with self.assertRaisesRegex(ValueError, "duplicates"):
            validate_partition([np.array([0]), np.array([0])], 2)
        with self.assertRaisesRegex(ValueError, "Number of clients"):
            partition_clients([0], 2, kind="iid", seed=0)


class MockCifar:
    def __init__(self, size):
        self.targets = list(np.arange(size) % 10)

    def __len__(self):
        return len(self.targets)


class DatasetTests(unittest.TestCase):
    @patch("base_station_fl.data.dataset.CIFAR10")
    def test_official_splits_are_disjoint_and_cached_files_are_reused(self, cifar):
        official_train, official_test = MockCifar(50_000), MockCifar(10_000)
        cifar.side_effect = lambda **args: official_train if args["train"] else official_test
        root = Path("data/raw/cifar10")
        full = load_cifar10(root, seed=42, download=True)
        small = load_cifar10(root, seed=42, train_subset=1000, validation_subset=100)
        self.assertEqual((len(full.train), len(full.validation), len(full.test)), (45000, 5000, 10000))
        np.testing.assert_array_equal(
            np.sort(np.concatenate((full.train_ids, full.validation_ids))), np.arange(50_000)
        )
        self.assertIs(full.test, official_test)
        self.assertEqual((len(small.train), len(small.validation)), (1000, 100))
        self.assertTrue(set(small.train_ids).issubset(full.train_ids))
        self.assertTrue(set(small.validation_ids).issubset(full.validation_ids))
        self.assertEqual(Counter(small.train_labels), dict.fromkeys(range(10), 100))
        self.assertTrue(all(not call.kwargs["download"] for call in cifar.call_args_list))

    @patch("base_station_fl.data.dataset.CIFAR10")
    def test_download_failure_is_reported_once_after_integrity_check(self, cifar):
        cifar.side_effect = [
            RuntimeError("Dataset not found or corrupted."), OSError("network unavailable")
        ]
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(DatasetUnavailable, "download.*network unavailable"):
                load_cifar10(Path(root), seed=42, download=True)
        self.assertEqual([call.kwargs["download"] for call in cifar.call_args_list], [False, True])
