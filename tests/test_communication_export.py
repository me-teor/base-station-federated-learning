"""Check accounting provenance and a stable CSV header without running model training."""

import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from base_station_fl.algorithms.resource_feasibility import BudgetConfig, ClientResource
from base_station_fl.candidate import CandidateResult
from base_station_fl.candidate_experiment import TABLES, _append, _write_tables
from base_station_fl.clients.participation import ClientRegistration
from base_station_fl.server.server import ValidationMetrics
from base_station_fl.simulator.communication_export import (
    COMMUNICATION_LEDGER_FIELDS, NOT_APPLICABLE, NOT_RECORDED, candidate_communication_row, native_communication_row,
)
from base_station_fl.simulator.computation import ComputeProfile, Workload
from base_station_fl.simulator.network import Link
from base_station_fl.simulator.opportunity_ledger import ClientExecution, ModelTransfer, OpportunityLedger, TransferBytes
from base_station_fl.simulator.resources import ResourceSnapshot
from base_station_fl.simulator.simulator import ClientResources, SynchronousSimulator


def _context(arm, *, included=(0,), count=1):
    return {"arm": arm, "opportunity_id": 1, "communication_round": 1, "aggregation_count": count,
            "global_model_version": count, "phase": "training", "status": "aggregated" if included else "no_aggregation",
            "resource_version": 1, "resource_sha256": "snapshot", "selected": (0,), "included": included,
            "initial_round_state_sha256": "before", "global_state_sha256": "after" if included else "before"}


def _native_round():
    resource = ClientResources(Link(10, 10), ComputeProfile(1))
    return SynchronousSimulator(100, 0.05).run_round(1, {0: (resource, Workload(1))})[0]


def _candidate_ledger(*, deadline=None):
    ledger = OpportunityLedger([ClientRegistration(0, 10, 0.3)], 1)
    config = BudgetConfig(1, 1, 2, 3, 1, 1000, 0, deadline, 0, 0, "M0", "preliminary", 0)
    plan = ledger.prepare(config, [ClientResource(0, True, 10, 10, 0, 0, 1, 10, 100, 100)], "A")
    return ledger, plan


class CommunicationExportTests(unittest.TestCase):
    def test_native_missing_attempt_counters_do_not_replace_actual_delivery_or_zero(self):
        timing = _native_round()
        avg = native_communication_row(_context("FedAvg"), timing, control_bytes=0, cumulative_control_bytes=0,
                                       sends_control=False)
        eff = native_communication_row(_context("FedEff-Capped"), timing, control_bytes=9, cumulative_control_bytes=9,
                                       sends_control=True)
        self.assertEqual(avg["control_attempted_bytes"], 0)
        self.assertEqual(avg["control_delivered_bytes"], 0)
        self.assertEqual(eff["control_attempted_bytes"], NOT_RECORDED)
        for row, delivered in ((avg, 200), (eff, 209)):
            self.assertEqual(tuple(row), COMMUNICATION_LEDGER_FIELDS)
            self.assertEqual(row["model_attempted_bytes"], NOT_RECORDED)
            self.assertEqual(row["attempted_bytes"], NOT_RECORDED)
            self.assertEqual(row["delivered_bytes"], delivered)
            self.assertEqual(row["cumulative_bytes"], delivered)
            self.assertEqual(row["aggregation_count"], row["global_model_version"])
            self.assertEqual(row["successful_aggregations_this_opportunity"], 1)

    def test_candidate_skipped_round_is_not_applicable_and_bytes_are_known_zero(self):
        ledger, plan = _candidate_ledger(deadline=0)
        record = ledger.finalize(plan)
        resource = ResourceSnapshot(1, ())
        result = CandidateResult(resource, record, (), "AVG", None, None, 0, 0, 0, 0)
        tables = {name: [] for name in TABLES}
        _append(tables, result, ValidationMetrics(0, 1, 0, 0), 0, "M0", io.StringIO(), "before",
                arm_name="RA-M0-AVG", initial_digest="before")
        row = tables["communication_ledger"][0]
        self.assertEqual(row["communication_round"], NOT_APPLICABLE)
        for field in ("attempted_bytes", "delivered_bytes", "budget_bytes", "aggregation_count", "global_model_version"):
            self.assertEqual(row[field], 0)
        self.assertEqual(tables["opportunities"][0]["communication_round"], None)

    def test_mixed_csv_preserves_partial_delivery_and_one_schema(self):
        ledger, plan = _candidate_ledger()
        transfer = ModelTransfer(0, 0.2, TransferBytes(75, 20), False)
        record = ledger.finalize(plan, executions=[ClientExecution(0, transfer)])
        candidate = candidate_communication_row(_context("RA-M0-AVG", included=(), count=0), record)
        native = native_communication_row(_context("FedAvg"), _native_round(), control_bytes=0, cumulative_control_bytes=0,
                                          sends_control=False)
        self.assertEqual(candidate["download_bytes"], 20)
        self.assertEqual(candidate["attempted_bytes"], 75)
        self.assertEqual(candidate["delivered_bytes"], 20)
        self.assertEqual(candidate["budget_bytes"], 0)
        self.assertEqual(candidate["successful_aggregations_this_opportunity"], 0)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _write_tables(root, {"communication_ledger": [candidate, native]})
            with (root / "communication_ledger.csv").open(encoding="utf-8", newline="") as stream:
                result = csv.DictReader(stream)
                self.assertEqual(tuple(result.fieldnames), COMMUNICATION_LEDGER_FIELDS)
                candidate_csv, native_csv = list(result)
            self.assertEqual(candidate_csv["upload_bytes"], "0")
            self.assertEqual(native_csv["model_attempted_bytes"], NOT_RECORDED)
            self.assertNotIn("", (*candidate_csv.values(), *native_csv.values()))

    def test_inconsistent_model_version_is_rejected(self):
        context = {**_context("FedEff-Capped"), "global_model_version": 2}
        with self.assertRaisesRegex(ValueError, "global model version"):
            native_communication_row(context, _native_round(), control_bytes=5, cumulative_control_bytes=5, sends_control=True)
