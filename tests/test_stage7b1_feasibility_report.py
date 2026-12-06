"""Tests for Stage 7B-1 feasibility reporting from sealed CSV logs."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from base_station_fl.stage7b1_feasibility_report import (
    RB_PAIR, OpportunityCoverage, _client_metrics, _paired_agreement, _rate,
    _pair_fingerprint_rows, _roster_ranges, append_seed_feasibility, feasibility_section,
)


def _fixture(directory, arm, resource="static"):
    path = directory / arm
    path.mkdir(parents=True)
    common = [{"opportunity_id": i, "resource_sha256": resource} for i in range(1, 3)]
    rows = [{**op, "client_id": cid, "time_feasible": cid == 0, "selected_client": cid == 0,
             "included_in_aggregation": cid == 0} for op in common for cid in (0, 1)]
    scheduler = [{**op, "client_id": cid, "feasible": cid == 0,
                  "excluded_reasons": '["ert_window_insufficient"]' if cid else "[]"}
                 for op in common for cid in (0, 1)]
    opportunities = [{**op, "selected": "[0]", "included": "[0]"} for op in common]
    for name, content in (("opportunities", opportunities), ("participation", rows), ("scheduler_decisions", scheduler)):
        with (path / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=content[0].keys())
            writer.writeheader()
            writer.writerows(content)


class Stage7B1FeasibilityReportTests(unittest.TestCase):
    def test_structural_gap_is_separate_from_random_non_selection(self):
        history = [OpportunityCoverage(1, "a", (0,), (), ()), OpportunityCoverage(2, "b", (0,), (0,), (0,))]
        self.assertEqual(_client_metrics(history, 0, 2, 2), (2, 1, 1, 0, 0, 1))
        self.assertEqual(_client_metrics(history, 1, 2, 2), (0, 0, 0, 2, 2, 2))
        self.assertEqual(_client_metrics(history, 1, 5, 2), (0, 0, 0, 2, None, 2))
        self.assertEqual(_rate(0, 0), "N/A")

    def test_pairing_requires_same_resource_and_full_roster_per_opportunity(self):
        left = [OpportunityCoverage(1, "a", (0, 1), (0,), (0,))]
        self.assertTrue(_paired_agreement(left, [OpportunityCoverage(1, "a", (0, 1), (1,), (1,))]))
        self.assertFalse(_paired_agreement(left, [OpportunityCoverage(1, "a", (0,), (0,), (0,))]))
        self.assertFalse(_paired_agreement(left, [OpportunityCoverage(1, "b", (0, 1), (0,), (0,))]))

    def test_fingerprints_ignore_selection_and_rosters_keep_selection_changes(self):
        left = [OpportunityCoverage(1, "a", (0, 1), (0,), (0,)),
                OpportunityCoverage(2, "a", (0, 1), (1,), (1,))]
        right = [OpportunityCoverage(1, "a", (0, 1), (1,), (1,)),
                 OpportunityCoverage(2, "a", (0, 1), (0,), (0,))]
        digest = "463f2998327eb3a694145e6014444480b2235be84aa6cfd57871cc64f1cd816c"
        self.assertEqual(list(_pair_fingerprint_rows(left, right)), [f"| 1–2 | {digest} | {digest} |"])
        self.assertEqual(list(_roster_ranges(left, 2)),
                         ["| 1 | 0、1 | 0 | 2/2 (100.00%) |", "| 2 | 0、1 | 1 | 2/2 (100.00%) |"])

    def test_report_append_preserves_original_bytes_and_is_idempotent(self):
        config = {"data": {"registered_clients": 2}, "training": {"opportunities": 2},
                  "budget": {"minimum_long_term_participation": 0.3}}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "seed_7211"
            for arm in RB_PAIR:
                _fixture(directory, arm)
            (directory / "integrity_report.json").write_bytes(b'{"status":"passed"}')
            report = root / "seed_7211_report.md"
            raw = b"Seed report\r\n"
            report.write_bytes(raw)
            rendered = feasibility_section(directory, config, RB_PAIR)
            self.assertIn("| 1 | 0/2 (0.00%) | 2 | 2 | 0 | 0 | 0 | N/A | 0.00% | 1 | 1 |", rendered)
            self.assertIn("算术平均为 100.00%，有效客户端 1/2", rendered)
            self.assertIn("ert_window_insufficient（2 次）", rendered)
            self.assertIn("| 1–2 | 0 | 0 | 1/2 (50.00%) |", rendered)
            append_seed_feasibility(root, 7211, config, RB_PAIR)
            first = report.read_bytes()
            self.assertTrue(first.startswith(raw))
            append_seed_feasibility(root, 7211, config, RB_PAIR)
            self.assertEqual(report.read_bytes(), first)
