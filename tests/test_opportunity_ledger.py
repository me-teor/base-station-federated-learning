import unittest
from dataclasses import replace

import numpy as np

from base_station_fl.algorithms.resource_feasibility import BudgetConfig, ClientResource
from base_station_fl.clients.participation import ClientRegistration
from base_station_fl.data.partition import summarize_partition
from base_station_fl.simulator.opportunity_ledger import (
    AggregationOutcome, ClientExecution, LocalWork, ModelTransfer, OpportunityLedger, TransferBytes,
)
from base_station_fl.utils.fairness import partition_label_counts, summarize_fairness


def config(oid, **overrides):
    base = BudgetConfig(
        oid, 1, 2, 3, 0.5, 10000, 0, None, 0.2, 0.25, "M0", "preliminary", 0,
        k_max=2, shared_control_bytes=10, selection_seed=42,
    )
    return replace(base, **overrides)


def roster():
    registrations = tuple(ClientRegistration(cid, 10 * (cid + 1), 0.5) for cid in range(3))
    resources = tuple(
        ClientResource(item.client_id, True, 10, 10, 0, 0, 1, item.num_training_samples, 100, 100,
                       exclusive_control_bytes=5)
        for item in registrations
    )
    return registrations, resources


def execution(plan, cid, *, complete=True, valid=True):
    samples = next(item.num_training_samples for item in plan.snapshot.clients if item.client_id == cid)
    download = ModelTransfer(0.1, 0.2, TransferBytes(100, 100), True)
    work = LocalWork(plan.initialization_for(cid), 0.5, 2, 1, samples, samples)
    upload = ModelTransfer(0.5, 0.75 + 0.125 * cid, TransferBytes(100, 100 if complete else 25), complete)
    return ClientExecution(cid, download, work, upload, valid and complete, TransferBytes(5, 5))


def complete(ledger, plan, included=None, success=True):
    selected = plan.decision.selected_client_ids
    reports = tuple(execution(plan, cid) for cid in selected)
    included = selected if included is None else included
    aggregate = AggregationOutcome(success, included if success else (), 0.2)
    return ledger.finalize(plan, executions=reports, aggregate=aggregate, shared_control=TransferBytes(10, 10))


class OpportunityLedgerTests(unittest.TestCase):
    def setUp(self):
        registrations, self.resources = roster()
        self.ledger = OpportunityLedger(registrations, 12)

    def test_skipped_opportunity_advances_debt_once_without_round_or_update(self):
        plan = self.ledger.prepare(config(1, round_deadline_seconds=0), self.resources, "B2")
        record = self.ledger.finalize(plan, idle_seconds=1.5)
        self.assertEqual((record.opportunity_id, record.status), (1, "skipped"))
        self.assertEqual((record.communication_round, record.aggregation_count, record.global_model_version), (None, 0, 0))
        self.assertEqual(record.ended_at_seconds, 1.5)
        self.assertEqual(record.communication.attempted_bytes, 0)
        self.assertEqual([state.participation_deficit for state in record.before], [0, 0, 0])
        self.assertEqual([state.participation_deficit for state in record.after], [0.5, 0.5, 0.5])
        self.assertEqual(record.selected_client_ids, ())
        self.assertIsNone(record.round_seconds)

    def test_plan_validation_is_atomic_and_prevents_duplicate_updates(self):
        plan = self.ledger.prepare(config(1), self.resources, "B2")
        with self.assertRaisesRegex(ValueError, "Finalize"):
            self.ledger.prepare(config(2), self.resources, "B2")
        with self.assertRaisesRegex(ValueError, "Skipping"):
            self.ledger.finalize(plan)
        self.assertEqual(self.ledger.records, ())
        record = complete(self.ledger, plan)
        with self.assertRaisesRegex(ValueError, "unfinalized"):
            self.ledger.finalize(plan)
        self.assertEqual(self.ledger.states, record.after)
        self.assertEqual(len(self.ledger.records), 1)

    def test_terminating_preflight_is_counted_once_and_closes_schedule(self):
        plan = self.ledger.prepare(config(1), self.resources, "B1")
        record = self.ledger.finalize(plan, terminal_reason="trace ended", idle_seconds=0.25)
        self.assertEqual((record.status, record.reason), ("terminated", "trace ended"))
        self.assertEqual([item.participation_deficit for item in record.after], [0.5] * 3)
        self.assertEqual(record.cumulative_communication_rounds, 0)
        with self.assertRaises(ValueError):
            self.ledger.finalize(plan, terminal_reason="again")
        with self.assertRaisesRegex(ValueError, "schedule has ended"):
            self.ledger.prepare(config(2), self.resources, "B1")

    def test_first_model_attempt_counts_even_if_download_fails(self):
        plan = self.ledger.prepare(config(1), self.resources, "B1")
        cid = plan.decision.selected_client_ids[0]
        down = ModelTransfer(0.125, 0.5, TransferBytes(70, 20), False)
        record = self.ledger.finalize(plan, executions=(ClientExecution(cid, down),))
        self.assertEqual((record.communication_round, record.cumulative_communication_rounds), (1, 1))
        self.assertEqual(record.first_model_attempt_at_seconds, 0.375)
        self.assertEqual(record.communication.model_attempted_bytes, 70)
        self.assertEqual(record.communication.model_delivered_bytes, 20)
        self.assertEqual(record.communication.complete_model_bytes, 0)
        self.assertEqual(record.cumulative_budget_bytes, 0)

    def test_no_work_or_upload_after_a_failed_download(self):
        plan = self.ledger.prepare(config(1), self.resources, "B1")
        item = execution(plan, plan.decision.selected_client_ids[0])
        failed = ModelTransfer(0, 0.2, TransferBytes(50, 0), False)
        with self.assertRaisesRegex(ValueError, "failed download"):
            self.ledger.finalize(plan, executions=(replace(item, download=failed),))
        self.assertEqual(self.ledger.records, ())

    def test_aggregation_failure_records_uploads_and_does_not_reward_debt(self):
        plan = self.ledger.prepare(config(1), self.resources, "B2")
        record = complete(self.ledger, plan, success=False)
        self.assertEqual(record.status, "aggregation_failed")
        self.assertEqual((record.aggregation_count, record.global_model_version), (0, 0))
        self.assertEqual(sum(state.successful_upload_count for state in record.after), 2)
        self.assertTrue(all(state.participation_deficit == 0.5 for state in record.after))
        self.assertTrue(record.execution_coverage_violation)
        self.assertEqual(record.communication.complete_model_bytes, 400)

    def test_uploaded_but_excluded_update_gets_no_reward(self):
        plan = self.ledger.prepare(config(1), self.resources, "B1")
        good, invalid = plan.decision.selected_client_ids
        record = self.ledger.finalize(
            plan, executions=(execution(plan, good), execution(plan, invalid, valid=False)),
            aggregate=AggregationOutcome(True, (good,), 0.1),
        )
        state = record.after[invalid]
        self.assertEqual((state.successful_upload_count, state.aggregation_inclusion_count), (1, 0))
        self.assertEqual(state.participation_deficit, 0.5)
        self.assertEqual((record.aggregation_count, record.global_model_version), (1, 1))

    def test_invalid_update_cannot_be_included_in_aggregation(self):
        plan = self.ledger.prepare(config(1), self.resources, "B1")
        cid = plan.decision.selected_client_ids[0]
        with self.assertRaisesRegex(ValueError, "validated"):
            self.ledger.finalize(plan, executions=(execution(plan, cid, valid=False),),
                                 aggregate=AggregationOutcome(True, (cid,), 0.1))
        self.assertEqual(self.ledger.records, ())

    def test_only_one_upload_attempt_per_client_per_round(self):
        plan = self.ledger.prepare(config(1), self.resources, "B1")
        item = execution(plan, plan.decision.selected_client_ids[0])
        with self.assertRaisesRegex(ValueError, "one upload"):
            self.ledger.finalize(plan, executions=(item, item))
        self.assertEqual(self.ledger.records, ())

    def test_upload_absolute_timestamp_precedes_round_end(self):
        skip = self.ledger.prepare(config(1, round_deadline_seconds=0), self.resources, "B2")
        self.ledger.finalize(skip, idle_seconds=2.0)
        second = self.ledger.prepare(config(2), self.resources, "B2")
        record = complete(self.ledger, second)
        for item in record.executions:
            state = record.after[item.client_id]
            self.assertEqual(state.last_successful_upload_time, 2.0 + 0.25 + item.upload.end_seconds)
            self.assertLess(state.last_successful_upload_time, record.ended_at_seconds)
            self.assertEqual(state.last_successful_upload_opportunity, 2)
        self.assertEqual(record.communication_round, 1)
        self.assertEqual(record.aggregation_count, 1)

    def test_failed_upload_does_not_overwrite_success_and_counts_partial_bytes(self):
        first = self.ledger.prepare(config(1, k_max=3), self.resources, "B1")
        previous = complete(self.ledger, first)
        plan = self.ledger.prepare(config(2, k_max=3), self.resources, "B1")
        reports = (execution(plan, 0, complete=False), execution(plan, 1), execution(plan, 2))
        record = self.ledger.finalize(plan, executions=reports, aggregate=AggregationOutcome(True, (1, 2), 0.2))
        self.assertEqual(record.after[0].last_successful_upload_time, previous.after[0].last_successful_upload_time)
        self.assertEqual(record.after[0].last_successful_upload_opportunity, 1)
        self.assertEqual(record.after[0].successful_upload_count, 1)
        self.assertEqual(record.communication.model_attempted_bytes, 600)
        self.assertEqual(record.communication.model_delivered_bytes, 525)
        self.assertEqual(record.communication.complete_model_bytes, 500)
        self.assertEqual(record.global_model_version, 2)

    def test_declared_online_reference_excludes_offline_but_k_min_uses_roster(self):
        resources = (*self.resources[:2], replace(self.resources[2], uplink_available=False, sigma_seconds_per_epoch=100))
        a = self.ledger.prepare(config(1), resources, "A")
        self.assertEqual(a.snapshot.reference_client_ids, (0, 1))
        self.assertEqual(len(a.snapshot.clients), 3)
        self.assertAlmostEqual(a.decision.ert_raw, 2.00016)
        self.assertEqual(a.decision.status, "infeasible")
        self.ledger.finalize(a)
        b = self.ledger.prepare(config(2, rho_min=0.8, k_max=3), resources, "B2")
        self.assertEqual(b.decision.k_min, 3)
        self.assertEqual(b.decision.feasible_client_ids, (0, 1))
        self.assertFalse(b.decision.selected_client_ids)
        self.assertEqual(b.decision.strategy, "B")

    def test_b1_with_identical_seed_and_opportunity_is_reproducible(self):
        second = OpportunityLedger(self.ledger.registrations, 12)
        left = self.ledger.prepare(config(1), self.resources, "B1")
        right = second.prepare(config(1), reversed(self.resources), "B1")
        self.assertEqual(left.decision, right.decision)

    def test_b2_prefers_largest_feasible_debt_in_next_opportunity(self):
        first = self.ledger.prepare(config(1), self.resources, "B2")
        complete(self.ledger, first)
        unpaid = max(self.ledger.states, key=lambda state: state.participation_deficit).client_id
        second = self.ledger.prepare(config(2), self.resources, "B2")
        self.assertEqual(second.decision.selected_client_ids[0], unpaid)

    def test_b2_ignores_offline_debt_and_preserves_size_and_budget(self):
        resources = (*self.resources[:2], replace(self.resources[2], online=False))
        first = self.ledger.prepare(config(1), resources, "B2")
        complete(self.ledger, first)
        self.assertEqual(self.ledger.states[2].participation_deficit, 0.5)
        second = self.ledger.prepare(config(2, k_max=2, communication_budget_bytes=840), resources, "B2")
        self.assertEqual(second.snapshot.config.accumulated_communication_bytes, 420)
        self.assertEqual(set(second.decision.selected_client_ids), {0, 1})
        self.assertEqual(second.decision.total_reserved_bytes, 420)
        result = complete(self.ledger, second)
        self.assertEqual(result.cumulative_budget_bytes, 840)

    def test_b2_does_not_dispatch_when_budget_is_one_byte_short(self):
        plan = self.ledger.prepare(config(1, communication_budget_bytes=419), self.resources, "B2")
        self.assertEqual(plan.decision.k_bytes, 1)
        self.assertFalse(plan.decision.selected_client_ids)
        self.assertIn("insufficient_communication_budget", plan.decision.infeasible_reasons)
        self.assertEqual(self.ledger.finalize(plan).communication.attempted_bytes, 0)

    def test_b2_uses_k_max_even_when_every_client_is_feasible_and_affordable(self):
        plan = self.ledger.prepare(config(1, k_max=2), self.resources, "B2")
        self.assertEqual((len(plan.decision.feasible_client_ids), plan.decision.k_bytes), (3, 3))
        self.assertEqual(len(plan.decision.selected_client_ids), 2)

    def test_resuming_client_uses_current_version_and_fresh_optimizer_key(self):
        first = self.ledger.prepare(config(1, k_max=3), self.resources, "B2")
        prev = complete(self.ledger, first)
        old = next(item.work.initialization for item in prev.executions if item.client_id == 2)
        offline = (*self.resources[:2], replace(self.resources[2], online=False))
        second = self.ledger.prepare(config(2), offline, "B2")
        complete(self.ledger, second)
        third = self.ledger.prepare(config(3), self.resources, "B2")
        self.assertEqual(third.decision.selected_client_ids[0], 2)
        fresh = execution(third, 2)
        with self.assertRaisesRegex(ValueError, "current model"):
            stale = replace(fresh, work=replace(fresh.work, initialization=old))
            self.ledger.finalize(third, executions=(stale,))
        actual = complete(self.ledger, third)
        self.assertEqual(fresh.work.initialization.global_model_version, 2)
        self.assertNotEqual(fresh.work.initialization.optimizer_reset_key, old.optimizer_reset_key)
        self.assertEqual(actual.after[2].last_successful_upload_opportunity, 3)

    def test_skip_after_valid_round_preserves_last_model_and_upload_time(self):
        first = self.ledger.prepare(config(1), self.resources, "B1")
        previous = complete(self.ledger, first)
        next_plan = self.ledger.prepare(config(2, round_deadline_seconds=0), self.resources, "B1")
        record = self.ledger.finalize(next_plan, idle_seconds=0.5)
        self.assertEqual(record.cumulative_communication_rounds, 1)
        self.assertIsNone(record.communication_round)
        self.assertEqual((record.aggregation_count, record.global_model_version), (1, 1))
        self.assertEqual(record.cumulative_budget_bytes, previous.cumulative_budget_bytes)
        self.assertEqual([item.last_successful_upload_time for item in record.after],
                         [item.last_successful_upload_time for item in previous.after])

    def test_window_reports_registered_and_eligible_denominators_and_streaks(self):
        first = self.ledger.prepare(config(1), (replace(self.resources[0], online=False), *self.resources[1:]), "B2")
        self.ledger.finalize(first, skip_reason="pre-registered maintenance")
        no_two = (*self.resources[:2], replace(self.resources[2], online=False))
        complete(self.ledger, self.ledger.prepare(config(2), no_two, "B2"))
        third = self.ledger.prepare(config(3, round_deadline_seconds=0), self.resources, "B2")
        self.ledger.finalize(third)
        window = summarize_fairness(self.ledger, 1, 3)
        client0, _, client2 = window.clients
        self.assertEqual((client0.registered_opportunities, client0.eligible_opportunities), (3, 1))
        self.assertEqual((client0.participation_rate, client0.eligible_participation_rate), (1 / 3, 1))
        self.assertEqual(client0.longest_consecutive_exclusion, 1)
        self.assertEqual(client2.longest_consecutive_exclusion, 3)
        self.assertEqual(client2.longest_consecutive_ineligible, 2)
        self.assertEqual(client2.eligible_coverage_gap, 1)
        self.assertTrue(window.structural_target_infeasible)
        self.assertFalse(window.observed_target_met)
        prefix = summarize_fairness(self.ledger, 1, 4)
        self.assertFalse(prefix.complete)
        self.assertIsNone(prefix.clients[0].eligible_coverage_gap)
        self.assertIsNone(prefix.structural_target_infeasible)

    def test_contribution_by_shard_and_actual_work_and_tv(self):
        resources = (*self.resources[:2], replace(self.resources[2], online=False))
        plan = self.ledger.prepare(config(1), resources, "B1")
        first = execution(plan, 0)
        first = replace(first, work=replace(first.work, completed_epochs=2, processed_sample_epochs=20))
        self.ledger.finalize(plan, executions=(first, execution(plan, 1)), aggregate=AggregationOutcome(True, (0, 1), 0))
        labels = np.repeat(np.arange(3), (10, 20, 30))
        summary = summarize_partition(labels, np.split(np.arange(60), (10, 30)), 3)
        counts = partition_label_counts(summary, (0, 1, 2))
        window = summarize_fairness(self.ledger, 1, 1, label_counts=counts)
        self.assertEqual([item.aggregation_contribution_weight for item in window.clients], [1 / 3, 2 / 3, 0])
        self.assertEqual([item.processed_sample_contribution for item in window.clients], [0.5, 0.5, 0])
        self.assertEqual(window.label_shift_status, "available")
        self.assertAlmostEqual(window.label_total_variation, 0.5)

    def test_missing_labels_or_missing_aggregation_does_not_fabricate_tv(self):
        plan = self.ledger.prepare(config(1, round_deadline_seconds=0), self.resources, "B1")
        self.ledger.finalize(plan)
        missing = summarize_fairness(self.ledger, 1, 1)
        self.assertEqual(missing.label_shift_status, "missing_label_counts")
        self.assertIsNone(missing.label_total_variation)
        self.assertIsNone(missing.clients[0].eligible_participation_rate)
        counts = {0: (10,), 1: (20,), 2: (30,)}
        no_aggregate = summarize_fairness(self.ledger, 1, 1, label_counts=counts)
        self.assertEqual(no_aggregate.label_shift_status, "no_successful_aggregation")
        self.assertIsNone(no_aggregate.label_total_variation)

    def test_upload_intervals_include_uploaded_models_excluded_from_aggregation(self):
        first = self.ledger.prepare(config(1, k_max=3), self.resources, "B1")
        complete(self.ledger, first)
        second = self.ledger.prepare(config(2, k_max=3), self.resources, "B1")
        complete(self.ledger, second, success=False)
        client = summarize_fairness(self.ledger, 1, 2).clients[0]
        self.assertEqual((client.successful_uploads, client.aggregation_inclusions), (2, 1))
        self.assertAlmostEqual(client.successful_upload_intervals_seconds[0], 1.45)
