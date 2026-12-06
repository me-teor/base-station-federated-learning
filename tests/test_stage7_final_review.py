"""Regressions for read-only overlaps and the fixed numerical tolerance."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from base_station_fl.stage7_final_review import _integer_or_float_row, overlap_rows


class Stage7FinalReviewTests(unittest.TestCase):
    def test_overlap_has_both_directions_and_exclusive_counts(self):
        specification = {"formal_seeds": [11, 12], "data": {"training_samples": 3, "validation_samples": 2}}
        inputs = {11: ([1, 2, 3], [8, 9]), 12: ([2, 3, 8], [9, 10])}
        with TemporaryDirectory() as temp:
            files = {}
            for seed, (train, validation) in inputs.items():
                for partition in ("iid", "label_skew"):
                    path = Path(temp) / f"{seed}-{partition}.npz"
                    np.savez(path, train=train, validation=validation)
                    files[seed, partition] = path
            before = {path: path.read_bytes() for path in files.values()}
            pairs, counts = overlap_rows(files, specification)
            self.assertEqual({path: path.read_bytes() for path in files.values()}, before)

        def result(scope, left, right):
            return next(row for row in pairs if (row["scope"], row["left_seed"], row["right_seed"]) == (scope, left, right))

        train = result("train_vs_train", 11, 12)
        self.assertEqual(train["intersection_count"], 2)
        self.assertAlmostEqual(train["intersection_over_left"], 2 / 3)
        self.assertAlmostEqual(train["jaccard"], 1 / 2)
        self.assertEqual(result("validation_vs_validation", 11, 12)["intersection_count"], 1)
        self.assertEqual(result("cross_seed_train_vs_validation", 11, 12)["intersection_count"], 0)
        self.assertEqual(result("cross_seed_train_vs_validation", 12, 11)["intersection_count"], 1)
        self.assertTrue(all(row["exclusive_across_seeds"] == 1 for row in counts))

    def test_tolerance_applies_to_trainable_tensors_only(self):
        avg = torch.tensor([1.0])
        close = torch.tensor([1.0 + 4e-7])
        far = torch.tensor([1.001])
        self.assertTrue(_integer_or_float_row("weight", avg, close, {"weight"}, 5e-7, 1e-6)["passed"])
        self.assertFalse(_integer_or_float_row("weight", avg, far, {"weight"}, 5e-7, 1e-6)["passed"])
        self.assertFalse(_integer_or_float_row("running_mean", avg, close, set(), 5e-7, 1e-6)["passed"])
        self.assertTrue(_integer_or_float_row("num_batches_tracked", torch.tensor(48), torch.tensor(48),
                                              set(), 5e-7, 1e-6)["passed"])


class PortableAnalysisTests(unittest.TestCase):
    seeds = (10, 20)
    header = "setting,seed,arm,endpoint,endpoint_axis,opportunity,accuracy,loss,macro_f1,worst_client_accuracy"
    records = (
        "A_iid,10,B1,op79,opportunity,79,0.20,1.5,0.20,",
        "A_iid,10,B2,op79,opportunity,79,0.24,1.4,0.22,0.10",
        "A_iid,20,B1,op79,opportunity,79,0.33,2.0,0.30,",
        "A_iid,20,B2,op79,opportunity,79,0.30,1.9,0.29,0.20",
        "A_label,10,B1,op79,opportunity,79,0.10,1.1,0.10,0.05",
        "A_label,10,B2,op79,opportunity,79,0.12,1.0,0.10,0.06",
        "A_label,20,B1,op79,opportunity,79,0.22,1.3,0.21,0.09",
        "A_label,20,B2,op79,opportunity,79,0.21,1.2,0.20,0.08",
    )

    def setUp(self):
        from tools import analyze_final_results

        self.tool = analyze_final_results
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "endpoints.csv"

    def write_input(self, rows):
        self.source.write_text("\n".join((self.header, *rows, "")), encoding="utf-8")

    def test_cross_partition_arithmetic_and_missing_secondary_values(self):
        # Deliberately reverse the input order to exercise matching by seed and arm.
        self.write_input(reversed(self.records))
        interactions, stats, pairs, summaries = self.tool.analyze(self.tool.read_endpoints(self.source), self.seeds)
        self.assertEqual([row["seed"] for row in interactions], [10, 20])
        self.assertAlmostEqual(interactions[0]["interaction_pp"], 2)
        self.assertAlmostEqual(interactions[1]["interaction_pp"], -2)
        self.assertAlmostEqual(stats["interaction_pp"]["mean"], 0)
        self.assertAlmostEqual(stats["interaction_pp"]["sample_sd"], 8 ** .5)
        for actual, expected in zip(stats["interaction_pp"]["descriptive_95"], (-2, 2), strict=True):
            self.assertAlmostEqual(actual, expected)
        secondary = [row for row in summaries if row["setting"] == "A_iid" and row["metric"] == "worst_client_accuracy"]
        self.assertEqual(secondary[0]["n_seeds"], 0)
        self.assertIsNone(secondary[0]["B2_minus_B1_mean"])
        self.assertEqual(len(pairs), 16)

    def test_duplicate_non_finite_and_unpaired_inputs_are_rejected(self):
        for rows, error in (
            ((*self.records, self.records[0]), "duplicate endpoint"),
            ((self.records[0].replace("0.20,1.5", "NaN,1.5"), *self.records[1:]), "invalid accuracy"),
            (self.records[1:], "one B1/B2 pair"),
        ):
            with self.subTest(error=error):
                self.write_input(rows)
                with self.assertRaisesRegex(ValueError, error):
                    self.tool.analyze(self.tool.read_endpoints(self.source), self.seeds)

    def test_cli_writes_tables_and_figures_without_overwriting(self):
        from contextlib import redirect_stderr
        import io
        import json

        self.write_input(self.records)
        original = self.source.read_bytes()
        output = self.root / "summary"
        command = ["--endpoints", str(self.source), "--output-dir", str(output), "--seeds", "10", "20", "--plot"]
        self.assertEqual(self.tool.main(command), 0)
        self.assertEqual({path.name for path in output.iterdir()}, {
            "paired_interactions.csv", "primary_statistics.json", "model_paired_seed_differences.csv",
            "model_paired_summary.csv", "primary_interaction.png", "fixed_opportunity_accuracy.png",
        })
        values = json.loads((output / "primary_statistics.json").read_text(encoding="utf-8"))
        self.assertEqual(values["interaction_pp"]["n"], 2)
        self.assertTrue((output / "primary_interaction.png").read_bytes().startswith(b"\x89PNG"))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            self.tool.main(command)
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.source.read_bytes(), original)
