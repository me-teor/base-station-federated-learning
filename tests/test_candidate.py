"""Integration checks for the coupled Candidate policy, SGD, transport and ledger."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml
from torch import nn
from torch.utils.data import TensorDataset

from base_station_fl.algorithms.fednova import aggregate_fednova
from base_station_fl.candidate import CandidateArm, CandidateLoop, ExecutionFaults
from base_station_fl.candidate_experiment import run
from base_station_fl.clients.monitoring import GainPrediction
from base_station_fl.clients.stopping import StopController
from base_station_fl.experiment import _hash_state
from base_station_fl.simulator.computation import ComputeProfile
from base_station_fl.simulator.network import Link
from base_station_fl.simulator.resources import ResourceSnapshot
from base_station_fl.simulator.simulator import ClientResources


def _config(*, gain=False):
    return {
        "seed": 42, "opportunities": 3,
        "training": {"batch_size": 2, "learning_rate": 0.01, "max_epochs": 5},
        "budget": {"edf": 0.5, "baseline_epochs": 5, "rho_min": 0.6, "rb_k_max": 2,
                   "minimum_long_term_participation": 0.3, "communication_budget_bytes": 1_000_000,
                   "round_deadline_seconds": None, "aggregation_time_seconds": 0.05, "control_delay_seconds": 0.01,
                   "shared_control_bytes": 4, "exclusive_control_bytes": 3, "skip_idle_seconds": 0.5},
        "monitoring": {"budget_upper_seconds": 0.1, "gain_stop_enabled": gain,
                       "predictor": {"shape": 0.302, "drift_prior": 0.118, "shrinkage": 2, "drift_price": 0.029}},
    }


def _resource(version=1, *, offline=None, slow=None, speeds=(1.0, 1.0, 1.0)):
    return ResourceSnapshot(version, tuple(
        (cid, ClientResources(
            Link(0.000001 if cid == slow else 100, 100, 0.01, 0.3, cid != offline, cid != offline),
            ComputeProfile(0.1, speed),
        )) for cid, speed in enumerate(speeds)
    ))


class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def make_loop(self, arm, *, gain=False):
        torch.manual_seed(42)
        model = nn.Sequential(nn.BatchNorm1d(2), nn.Linear(2, 2))
        data = tuple(TensorDataset(
            torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]]) + i * .1,
            torch.tensor([0, 1, 0, 1]),
        ) for i in range(3))
        return CandidateLoop(model, data, torch.device("cpu"), _config(gain=gain), arm,
                             monitor_curves={speed: (.005, .01, .015, .02, .025) for speed in (1., 2., 4.)})

    def test_ra_requires_all_and_uses_current_version_after_recovery(self):
        loop = self.make_loop(CandidateArm("A", "M0"))
        first = loop.step(1, _resource())
        self.assertEqual(first.record.global_model_version, 1)
        skipped = loop.step(2, _resource(2, offline=2))
        self.assertEqual(skipped.record.status, "skipped")
        self.assertEqual(skipped.record.communication.attempted_bytes, 0)
        self.assertEqual(skipped.record.global_model_version, 1)
        self.assertAlmostEqual(skipped.record.ended_at_seconds - first.record.ended_at_seconds, 0.5)
        last = loop.step(3, _resource(3))
        self.assertEqual(last.record.included_client_ids, (0, 1, 2))
        self.assertEqual(last.record.executions[2].work.initialization.global_model_version, 1)
        self.assertEqual(last.record.executions[2].work.initialization.optimizer_reset_key, (3, 2))
        self.assertEqual(last.record.global_model_version, 2)

    def test_b1_b2_use_same_eligible_set_and_never_promote_offline_client(self):
        left = self.make_loop(CandidateArm("B1", "M0"))
        right = self.make_loop(CandidateArm("B2", "M0"))
        for oid, resource in ((1, _resource()), (2, _resource(2, offline=2)), (3, _resource(3))):
            a, b = (loop.step(oid, resource) for loop in (left, right))
            self.assertIs(a.resource, resource)
            self.assertEqual(a.record.plan.decision.feasible_client_ids, b.record.plan.decision.feasible_client_ids)
            self.assertEqual((a.record.plan.decision.k_min, b.record.plan.decision.k_max), (2, 2))
            self.assertEqual(len(b.record.selected_client_ids), 2)
            if oid == 2:
                self.assertNotIn(2, b.record.selected_client_ids)

    def test_r0_rejects_unrepaired_budget_but_ra_can_cover_it(self):
        snapshot = _resource(slow=2)
        baseline = self.make_loop(CandidateArm("R0", "M0")).step(1, snapshot)
        repaired = self.make_loop(CandidateArm("A", "M0")).step(1, snapshot)
        self.assertEqual(baseline.record.status, "skipped")
        self.assertIsNone(baseline.record.communication_round)
        self.assertEqual(baseline.record.communication.complete_model_bytes, 0)
        self.assertEqual(repaired.record.included_client_ids, (0, 1, 2))
        self.assertEqual(baseline.record.plan.decision.ert, repaired.record.plan.decision.ert)

    def test_mb_observe_measures_real_batches_and_keeps_budget_even_without_predicting(self):
        loop = self.make_loop(CandidateArm("A"))
        result = loop.step(1, _resource())
        for client in result.clients:
            self.assertEqual(client.executed_epochs, client.cap)
            self.assertEqual(client.sgd_steps, client.cap * 2)
            self.assertTrue(all(row["path_loss"] is not None and row["predicted_next_gain"] is None
                                and row["additional_forward_calls"] == 0 for row in client.boundaries))
            self.assertGreater(client.mb_cpu_seconds, 0)
            self.assertGreater(client.simulated_monitor_seconds, 0)
        self.assertEqual(result.record.plan.decision.monitor_cost_status, "preliminary")

    def test_gain_stop_requires_opt_in_and_stops_after_only_causal_mb_prefix(self):
        arm = CandidateArm("B2", "MB-GainStop")
        with self.assertRaisesRegex(ValueError, "explicit"):
            self.make_loop(arm)
        seen = []

        def fitted(losses, drifts, k, **opts):
            seen.append((tuple(losses), tuple(drifts), k))
            return GainPrediction(0.0, 0.1, -0.001)

        def build(mode, cap, max_epochs, settings):
            return StopController(mode, cap, max_epochs, settings, predictor=fitted)

        with patch("base_station_fl.stopping_diagnostic.StopController", side_effect=build):
            result = self.make_loop(arm, gain=True).step(1, _resource())
        self.assertEqual(seen, [((1, 2), (0, 1, 2), 2)] * 2)
        self.assertTrue(all((client.executed_epochs, client.sgd_steps, client.stop_reason) == (2, 4, "gain_stop")
                            for client in result.clients))

    def test_fednova_receives_actual_steps_and_aggregates_successful_models(self):
        loop = self.make_loop(CandidateArm("A", "MB-Observe", "NOVA"))
        with patch("base_station_fl.candidate.aggregate_fednova", wraps=aggregate_fednova) as call:
            result = loop.step(1, _resource(speeds=(1., 2., 4.)))
        updates = call.call_args.args[1]
        self.assertEqual([item.local_steps for item in updates], [row.update_steps for row in result.clients])
        self.assertTrue(all(row.update_steps == row.sgd_steps for row in result.clients))
        self.assertEqual(result.effective_steps, sum(item.local_steps for item in updates) / 3)
        self.assertEqual(result.record.aggregation_count, 1)

    def test_upload_failure_does_not_credit_participation_and_counts_only_delivery(self):
        loop = self.make_loop(CandidateArm("A", "M0"))
        result = loop.step(1, _resource(), faults=ExecutionFaults(failed_uploads=(1,)))
        rec = result.record
        self.assertEqual(rec.included_client_ids, (0, 2))
        self.assertEqual(rec.communication.complete_model_bytes, 5 * loop.payload)
        self.assertEqual(rec.communication.model_attempted_bytes, 6 * loop.payload)
        self.assertEqual(rec.after[1].successful_upload_count, 0)
        self.assertEqual(rec.after[1].participation_deficit, 0.3)
        self.assertEqual(rec.after[0].participation_deficit, 0)

    def test_download_failure_neither_trains_nor_uploads_client(self):
        loop = self.make_loop(CandidateArm("A", "M0"))
        result = loop.step(1, _resource(), faults=ExecutionFaults(failed_downloads=(2,)))
        report = result.record.executions[2]
        self.assertIsNone(report.work)
        self.assertIsNone(report.upload)
        self.assertEqual(result.record.included_client_ids, (0, 1))

    def test_failed_aggregation_keeps_global_state_despite_successful_uploads(self):
        loop = self.make_loop(CandidateArm("A", "M0"))
        before = _hash_state(loop.global_state)
        rec = loop.step(1, _resource(), faults=ExecutionFaults(fail_aggregation=True)).record
        self.assertEqual((rec.status, rec.communication_round, rec.global_model_version), ("aggregation_failed", 1, 0))
        self.assertEqual(_hash_state(loop.global_state), before)
        self.assertTrue(all((row.successful_upload_count, row.aggregation_inclusion_count) == (1, 0) for row in rec.after))
        self.assertTrue(all(row.participation_deficit == 0.3 for row in rec.after))

    def test_simulated_barrier_excludes_waiting_sum_and_uses_one_commit(self):
        loop = self.make_loop(CandidateArm("A", "MB-Observe"))
        snapshot = _resource(slow=2)
        rec = loop.step(1, snapshot).record
        longest = max(row.path_seconds for row in rec.executions)
        self.assertAlmostEqual(rec.round_seconds, longest + rec.aggregate.seconds + 0.01)
        self.assertGreater(sum(longest - row.path_seconds for row in rec.executions), 0)
        self.assertAlmostEqual(rec.ended_at_seconds, rec.round_seconds)
        self.assertEqual(rec.cumulative_budget_bytes, 6 * loop.payload + 4 + 3 * 3)
        with self.assertRaises(ValueError):
            loop.step(1, snapshot)
        self.assertEqual(loop.ledger.records, (rec,))

    def test_local_wall_clock_and_simulated_workload_are_distinct(self):
        loop = self.make_loop(CandidateArm("B1", "MB-Observe"))
        result = loop.step(1, _resource())
        for row in result.clients:
            self.assertAlmostEqual(row.simulated_sgd_seconds, 0.1 * row.sgd_steps)
            self.assertGreater(row.training_wall_seconds, 0)
            self.assertNotAlmostEqual(row.simulated_sgd_seconds, row.training_wall_seconds, places=3)

    def test_mb_observe_preserves_real_sgd_on_equal_caps(self):
        resource = _resource()
        baseline = self.make_loop(CandidateArm("A", "M0"))
        observed = self.make_loop(CandidateArm("A", "MB-Observe"))
        a, b = (loop.step(1, resource) for loop in (baseline, observed))
        self.assertEqual([row.cap for row in a.clients], [row.cap for row in b.clients])
        self.assertEqual(_hash_state(baseline.global_state), _hash_state(observed.global_state))

    def test_preflight_does_not_advance_communication_or_participation(self):
        loop = self.make_loop(CandidateArm("B2", "M0"))
        before = loop.ledger.states
        plan = loop._prepare(1, _resource())
        self.assertTrue(plan.decision.selected_client_ids)
        self.assertEqual(loop.ledger.records, ())
        self.assertEqual(loop.ledger.states, before)
        self.assertEqual(plan.snapshot.config.accumulated_communication_bytes, 0)

    def test_gain_stop_stays_out_of_current_real_comparison_even_when_opted_in(self):
        config = _config(gain=True)
        config.update(max_opportunities=20, data={"clients": 3}, scenarios={"static_iid": {}},
                      arms={"gain": {"policy": "B2", "monitor": "MB-GainStop"}})
        with TemporaryDirectory() as root:
            path = Path(root) / "config.yaml"
            output = Path(root) / "run"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "insufficient_natural_nonpositive_coverage"):
                run(path, output)
            self.assertFalse(output.exists())
