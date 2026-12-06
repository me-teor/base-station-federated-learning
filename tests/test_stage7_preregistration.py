"""Stage 7A role isolation and prospective target selection."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from base_station_fl.stage7_calibration import _plan
from base_station_fl.stage7_pilot import threshold_analysis


class Stage7PreregistrationTests(unittest.TestCase):
    def test_roles_use_disjoint_pools_and_paired_formal_indices(self):
        cfg = {"seeds": {"calibration_development": [1, 2], "calibration_audit": [3], "pilot": 4,
                         "reserved_formal": [5]},
               "data": {"partition_seed": 71, "client_count": 2, "samples_per_client": 20,
                        "validation_samples": 20, "formal_validation_pool": 50, "label_skew_alpha": 0.5}}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cal = _plan(root, SimpleNamespace(targets=np.tile(np.arange(10), 50)), cfg)
            with (root / "indices" / "manifest.json").open(encoding="utf-8") as stream:
                manifest = json.load(stream)
            self.assertEqual(len(manifest["files"]), 5)
            idx = root / "indices"
            with (np.load(idx / "formal_pools.npz") as reserved, np.load(idx / "seed-4-iid.npz") as pilot,
                  np.load(idx / "seed-5-iid.npz") as iid, np.load(idx / "seed-5-label_skew.npz") as label):
                groups = [*cal.values(), pilot["train"], pilot["validation"],
                          reserved["train_pool"], reserved["validation_pool"]]
                self.assertEqual(len(set(np.concatenate(groups))), sum(map(len, groups)))
                np.testing.assert_array_equal(iid["train"], label["train"])
                np.testing.assert_array_equal(iid["validation"], label["validation"])
                self.assertEqual(len(label["train_0"]), len(label["train_1"]))

    @staticmethod
    def _row(status, accuracy, time, bytes_used):
        return {"status": status, "accuracy": accuracy, "cumulative_simulated_seconds": time,
                "cumulative_communication_bytes": bytes_used, "aggregation_count": 1}

    def test_threshold_requires_the_reference_arm_and_an_aggregation(self):
        config = {"target_grid": [0.2, 0.3, 0.4], "minimum_arms_reached": 2, "required_arm": "reference"}
        a = self._row
        trajectories = {"reference": [a("skipped", 0.4, 1, 0), a("aggregated", 0.25, 7, 30)],
                        "candidate": [a("aggregated", 0.42, 6, 20)]}
        target, records = threshold_analysis(config, trajectories)
        self.assertEqual(target, 0.2)
        reference_low = records[0]
        self.assertEqual(reference_low["time_to_accuracy_seconds"], 7)
        self.assertEqual(reference_low["communication_to_accuracy_bytes"], 30)
        reference_high = next(r for r in records if r["arm"] == "reference" and r["target_accuracy"] == 0.4)
        self.assertTrue(reference_high["right_censored"])
        self.assertIsNone(reference_high["time_to_accuracy_seconds"])
        self.assertEqual(reference_high["censor_bytes"], 30)

    def test_no_threshold_is_selected_when_reference_is_censored(self):
        config = {"target_grid": [0.2], "minimum_arms_reached": 1, "required_arm": "reference"}
        target, _ = threshold_analysis(config, {"reference": [self._row("aggregated", 0.15, 3, 10)]})
        self.assertIsNone(target)
