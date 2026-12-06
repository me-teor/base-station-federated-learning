"""Authorization and checkpoint boundaries for the frozen main batch."""

from copy import deepcopy
from pathlib import Path
import unittest

import yaml

from base_station_fl.stage7b1 import ARMS, SEEDS, EndpointArchive, IntegrityError, reviewed_scope


class Stage7B1Tests(unittest.TestCase):
    def test_accepts_only_the_exact_authorized_stratum(self):
        config = yaml.safe_load(Path("configs/stage7/formal.yaml").read_bytes())
        scope = reviewed_scope(config)
        self.assertEqual(scope["matrix"], [{"seed": seed, "arm": arm} for seed in SEEDS for arm in ARMS])
        self.assertEqual((scope["scenario"], scope["partition"], scope["opportunities"]),
                         ("strong_communication", "label_skew_05", 100))
        for section, key, value in (
            (config, "formal_seeds", [*SEEDS, 8001]),
            (config, "arms", list(reversed(ARMS))),
            (config, "formal_training_authorized", True),
            (config["execution_batches"]["7B-1"], "partitions", ["iid"]),
            (config["execution_batches"]["7B-1"], "scenarios", ["static_homogeneous"]),
            (config["training"], "opportunities", 101),
        ):
            with self.subTest(key=key):
                changed, changed_section = deepcopy((config, section))
                changed_section[key] = value
                with self.assertRaisesRegex(IntegrityError, "outside the authorized batch"):
                    reviewed_scope(changed)

    def test_read_only_report_accepts_the_archived_format_and_new_provenance(self):
        from tempfile import TemporaryDirectory

        from base_station_fl.local_manual_approval import MODE, canonical
        from base_station_fl.stage7b1_report import _check_archived_approval

        config = yaml.safe_load(Path("configs/stage7/formal.yaml").read_bytes())
        scope = reviewed_scope(config)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            historical_metadata = {
                "stage": "7B-1", "authorized": True, "scope": "strong_communication × label_skew_05",
                "seeds": list(SEEDS), "arms": len(ARMS), "total_runs": 35,
                "stage_7b2_authorized": False, "stage_7b3_authorized": False, "stage_7b4_authorized": False,
            }
            archive = root / "authorization.yaml"
            archive.write_text(yaml.safe_dump(historical_metadata), encoding="utf-8")
            _check_archived_approval(root, {}, config)
            payload = {"stage": "7B-1", "scope": scope}
            metadata = {"authorization_mode": MODE, "authorization_payload": payload,
                        "authorization_sha256": canonical(payload)}
            _check_archived_approval(root, metadata, config)
            with self.assertRaisesRegex(IntegrityError, "provenance differs"):
                _check_archived_approval(root, metadata | {"authorization_sha256": "invalid"}, config)
            self.assertEqual(yaml.safe_load(archive.read_bytes()), historical_metadata)

    def test_checkpoint_uses_prior_complete_model_and_marks_unobserved_support(self):
        archive = object.__new__(EndpointArchive)
        archive.thresholds = {("cumulative_simulated_seconds", 5), ("cumulative_simulated_seconds", 15),
                              ("cumulative_simulated_seconds", 30)}
        archive.points = []
        archive.progress = {"aggregation_count": 0, "cumulative_simulated_seconds": 0,
                            "cumulative_communication_bytes": 0, "cumulative_sgd_steps": 0}
        archive.last = {**archive.progress, "opportunity_id": 0}
        archive.state = "initial"
        archive._save = lambda record, state: {"checkpoint": state}
        for i, elapsed in enumerate((10, 15, 25), 1):
            archive.observe({"opportunity_id": i, "status": "aggregated", "aggregation_count": i,
                             "cumulative_simulated_seconds": elapsed, "cumulative_communication_bytes": i*100},
                            f"state-{i}", 1)
        self.assertEqual(archive.finish()["checkpoint"], "state-3")
        self.assertEqual([row.get("checkpoint") for row in archive.points], ["initial", "state-2", None])
        self.assertEqual(archive.points[-1]["status"], "outside_observed_support")
