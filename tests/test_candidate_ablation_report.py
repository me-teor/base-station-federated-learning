"""Regressions for development-only budget and target reporting."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from base_station_fl.candidate_ablation_report import _run_summary, _seed_summary
from base_station_fl.candidate_experiment import _write_tables


class CandidateAblationReportTests(unittest.TestCase):
    def _fixture(self, root: Path):
        def write(name, value):
            (root / name).write_text(json.dumps(value), encoding="utf-8")

        write("metadata.json", {"status": "completed", "seed": 101, "arm": root.name, "partition": "iid",
                                "monitor_cost_status": "preliminary", "wall_seconds": 0.7})
        write("reporting_endpoint.json", {"budget_seconds": 10, "final_within_budget_opportunity": 1,
                                          "validation": {"accuracy": 0.25, "loss": 1.4},
                                          "final_state_sha256": "fixture"})
        write("fairness_summary.json", {"label_total_variation": None, "label_shift_status": "missing",
                                        "clients": [{"aggregation_inclusions": 1,
                                                     "longest_consecutive_exclusion": 1}]})

        def opportunity(oid, seconds, status, accuracy, communication_round, agg, uploads, model_bytes):
            return {"opportunity_id": oid, "cumulative_simulated_seconds": seconds, "status": status,
                    "accuracy": accuracy, "communication_round": communication_round, "aggregation_count": agg,
                    "successful_upload_count": uploads, "cumulative_communication_bytes": model_bytes}

        _write_tables(root, {
            "opportunities": [opportunity(1, 7, "aggregated", 0.25, 1, 1, 1, 100),
                              opportunity(2, 9, "skipped", 0.9, "", 1, 1, 100),
                              opportunity(3, 12, "aggregated", 0.8, 2, 2, 2, 200)],
            "clients": [{"opportunity_id": 1, "waiting_seconds": 0.5, "sgd_steps": 3,
                         "training_wall_seconds": 0.02, "monitor_wall_seconds": 0.003},
                        {"opportunity_id": 3, "waiting_seconds": 4, "sgd_steps": 2,
                         "training_wall_seconds": 0.05, "monitor_wall_seconds": 0.004}],
            "client_validation": [{"client_id": 0, "validation_examples": 4, "accuracy": 0.25, "loss": 1.4}],
        })

    def test_target_on_skip_or_post_budget_is_right_censored(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "RA-MB-Observe-AVG"
            root.mkdir()
            self._fixture(root)
            row = _run_summary(root, "04_fixed_budget", "101", 0.5)
        self.assertEqual(row["target_status"], "right_censored")
        self.assertIsNone(row["time_to_accuracy_seconds"])
        self.assertIsNone(row["communication_to_accuracy_bytes"])
        self.assertEqual(row["target_censor_time_seconds"], 10)
        self.assertEqual(row["target_censor_bytes"], 100)
        self.assertEqual(row["training_steps_within_budget"], 3)
        self.assertEqual(row["training_steps_observed"], 5)
        self.assertEqual(row["mean_synchronous_client_wait_seconds"], 0.5)
        self.assertEqual(row["wait_denominator_client_paths"], 1)
        self.assertEqual(row["executions_outside_budget"], 1)
        self.assertIsNone(row["label_tv"])

    def test_time_and_bytes_refer_to_same_first_aggregation(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "RA-MB-Observe-AVG"
            root.mkdir()
            self._fixture(root)
            row = _run_summary(root, "04_fixed_budget", "101", 0.25)
            summary = _seed_summary([row], "04_fixed_budget")[0]
        self.assertEqual(row["target_status"], "reached")
        self.assertEqual(row["time_to_accuracy_seconds"], 7)
        self.assertEqual(row["communication_to_accuracy_bytes"], 100)
        self.assertEqual(summary["seed_count"], 1)
        self.assertEqual(summary["target_reached_count"], 1)
        self.assertEqual(summary["label_tv_n"], 0)
        self.assertIsNone(summary["label_tv_mean"])
