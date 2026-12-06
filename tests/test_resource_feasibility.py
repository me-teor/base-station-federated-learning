import json
import math
import unittest
from dataclasses import FrozenInstanceError, replace

from base_station_fl.algorithms.fedeff import ClientEstimate
from base_station_fl.algorithms.resource_feasibility import (
    BudgetConfig, ClientResource, OpportunitySnapshot, build_feasible_set, compute_byte_feasible_count,
    compute_fedeff_ert, compute_max_feasible_epochs, decision_audit_record, evaluate_strategy_a, evaluate_strategy_b,
)


def client(client_id, **overrides):
    base = ClientResource(client_id, True, 10, 10, 0, 0, 1, 32, 0, 0)
    return replace(base, **overrides)


def snapshot(clients, reference=None, **overrides):
    config = BudgetConfig(
        opportunity_id=1, edf=0.5, baseline_epochs=2, max_local_epochs=5, rho_min=0.5,
        communication_budget_bytes=100, accumulated_communication_bytes=0, round_deadline_seconds=None,
        aggregation_time_seconds=0.25, control_delay_seconds=0.25,
        monitor_mode="M0", monitor_cost_status="preliminary", monitor_budget_upper_seconds=1,
    )
    if reference is None:
        reference = tuple(item.client_id for item in clients if item.online)
    return OpportunitySnapshot(replace(config, **overrides), clients, reference)


class ResourceFeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.paths = (client(0), client(1, uplink_latency_seconds=10))

    def test_ert_reuses_fedeff_formula_with_ceil(self):
        inputs = snapshot(
            (client(0, sigma_seconds_per_epoch=2, uplink_latency_seconds=1),
             client(1, sigma_seconds_per_epoch=4, downlink_latency_seconds=4)),
            edf=0.25, baseline_epochs=2,
        )
        estimate = compute_fedeff_ert(inputs)
        self.assertEqual((estimate.ert_raw, estimate.ert), (4, 4))
        revised = replace(inputs, config=replace(inputs.config, baseline_epochs=1))
        self.assertEqual((compute_fedeff_ert(revised).ert_raw, compute_fedeff_ert(revised).ert), (3.25, 4))

    def test_common_reference_stays_fixed_after_exclusions(self):
        inputs = snapshot((*self.paths, client(2)), reference=(0, 1))
        decision = evaluate_strategy_b(inputs)
        self.assertEqual((decision.ert_raw, decision.ert), (6, 6))
        self.assertEqual(decision.feasible_client_ids, (0,))
        self.assertEqual(decision.excluded_client_ids, (1, 2))

    def test_offline_or_one_direction_failed_client_excluded(self):
        for offline in (client(1, online=False), client(1, downlink_available=False)):
            with self.subTest(offline=offline):
                inputs = snapshot((client(0), offline), reference=(0,))
                a, b = evaluate_strategy_a(inputs), evaluate_strategy_b(inputs)
                self.assertEqual(a.status, "infeasible")
                self.assertEqual(b.selected_client_ids, (0,))
                self.assertIn("client_offline", dict(b.excluded_reasons)[1])

    def test_invalid_declared_reference_is_never_silently_shrunk(self):
        inputs = snapshot((client(0), client(1, online=False)), reference=(0, 1))
        with self.assertRaisesRegex(ValueError, "invalid_reference_resources"):
            compute_fedeff_ert(inputs)
        self.assertIn("invalid_reference_resources", evaluate_strategy_b(inputs).infeasible_reasons)
        empty = replace(inputs, reference_client_ids=())
        self.assertIn("empty_reference_set", evaluate_strategy_b(empty).infeasible_reasons)

    def test_t_min_and_a_repair_allow_all_clients_at_least_one_epoch(self):
        decision = evaluate_strategy_a(snapshot(self.paths))
        self.assertEqual((decision.ert, decision.t_min, decision.ert_feasible), (6, 11, 11))
        self.assertEqual(decision.selected_client_ids, (0, 1))
        self.assertEqual(dict(decision.per_client_epoch_cap), {0: 5, 1: 1})

    def test_a_respects_hard_deadline_control_and_aggregation(self):
        failure = evaluate_strategy_a(snapshot(self.paths, round_deadline_seconds=11.49))
        exact = evaluate_strategy_a(snapshot(self.paths, round_deadline_seconds=11.5))
        negative = evaluate_strategy_a(snapshot(self.paths, round_deadline_seconds=0.25))
        self.assertEqual(failure.status, "infeasible")
        self.assertIn("deadline_insufficient", failure.infeasible_reasons)
        self.assertEqual(exact.available_window, 11)
        self.assertEqual(exact.selected_client_ids, (0, 1))
        self.assertEqual(dict(negative.per_client_epoch_cap), {0: 0, 1: 0})

    def test_a_does_not_dispatch_when_full_roster_exceeds_bytes(self):
        clients = (client(0, model_upload_bytes=10), client(1, model_download_bytes=10))
        decision = evaluate_strategy_a(snapshot(clients, communication_budget_bytes=19))
        self.assertIn("insufficient_communication_budget", decision.infeasible_reasons)
        self.assertEqual(decision.total_reserved_bytes, 0)

    def test_a_respects_k_max_instead_of_partially_dispatching(self):
        decision = evaluate_strategy_a(snapshot(self.paths, k_max=1))
        self.assertIn("participant_cap_below_minimum", decision.infeasible_reasons)
        self.assertEqual(decision.selected_client_ids, ())

    def test_feasible_set_with_explicit_window(self):
        assessed = build_feasible_set(snapshot(self.paths), 6)
        self.assertEqual([(item.client_id, item.epoch_cap) for item in assessed], [(0, 5), (1, 0)])
        self.assertIn("ert_window_insufficient", assessed[1].reasons)

    def test_k_min_uses_registry_even_when_client_is_offline(self):
        inputs = snapshot((client(0), client(1), client(2), client(3, online=False)), rho_min=0.8)
        decision = evaluate_strategy_b(inputs)
        self.assertEqual((decision.k_min, decision.feasible_client_ids), (4, (0, 1, 2)))
        self.assertIn("insufficient_feasible_clients", decision.infeasible_reasons)

    def test_byte_count_uses_cheapest_reservations_and_integer_arithmetic(self):
        self.assertEqual(compute_byte_feasible_count((5, 3, 8), 10, 2), 2)
        self.assertEqual(compute_byte_feasible_count((1,), -1, 0), 0)
        self.assertEqual(compute_byte_feasible_count((10**20,), 10**20 + 1, 1), 1)
        with self.assertRaises(ValueError):
            compute_byte_feasible_count((-1,), 10, 0)

    def test_a_and_b_reserve_shared_once_and_exclusive_per_client(self):
        clients = (client(0, model_upload_bytes=4, exclusive_control_bytes=1),
                   client(1, model_download_bytes=7, exclusive_control_bytes=3))
        inputs = snapshot(clients, shared_control_bytes=2, communication_budget_bytes=20,
                          accumulated_communication_bytes=3)
        a, b = evaluate_strategy_a(inputs), evaluate_strategy_b(inputs)
        for decision in (a, b):
            self.assertEqual(decision.status, "feasible")
            self.assertEqual(decision.k_bytes, 2)
            self.assertEqual(dict(decision.per_client_reserved_bytes), {0: 5, 1: 10})
            self.assertEqual(decision.total_reserved_bytes, 17)

    def test_zero_byte_reservations_and_one_byte_short(self):
        self.assertEqual(compute_byte_feasible_count((0, 0), 0, 0), 2)
        self.assertEqual(compute_byte_feasible_count((0, 0), 0, 1), 0)
        inputs = snapshot((client(0),), communication_budget_bytes=0)
        decision = evaluate_strategy_b(inputs)
        self.assertEqual(decision.selected_client_ids, (0,))
        self.assertEqual(decision.total_reserved_bytes, 0)
        short = evaluate_strategy_b(replace(inputs, config=replace(inputs.config, shared_control_bytes=1)))
        self.assertIn("insufficient_shared_control_budget", short.infeasible_reasons)

    def test_k_max_bounds_dispatch_after_time_and_byte_checks(self):
        clients = (client(0), client(1), client(2))
        decision = evaluate_strategy_b(snapshot(clients, k_max=2))
        self.assertEqual((decision.k_min, decision.k_max, decision.k_bytes), (2, 2, 3))
        self.assertEqual(len(decision.selected_client_ids), 2)
        failure = evaluate_strategy_b(snapshot(clients, rho_min=1, k_max=2))
        self.assertIn("participant_cap_below_minimum", failure.infeasible_reasons)

    def test_seeded_random_is_reproducible_for_canonical_client_ids(self):
        clients = tuple(client(i) for i in range(5))
        inputs = snapshot(clients, k_max=3, selection_seed=42)
        self.assertEqual(evaluate_strategy_b(inputs), evaluate_strategy_b(inputs))
        reordered = replace(inputs, clients=tuple(reversed(clients)))
        self.assertEqual(evaluate_strategy_b(inputs), evaluate_strategy_b(reordered))

    def test_rotation_cannot_select_offline_or_break_budget_cardinality(self):
        clients = tuple(
            client(i, exclusive_control_bytes=cost, participation_deficit=deficit, online=i != 3)
            for i, (cost, deficit) in enumerate(((9, 10), (4, 3), (5, 2), (0, 100)))
        )
        inputs = snapshot(clients, k_max=2, communication_budget_bytes=10, shared_control_bytes=1,
                          selection_mode="deficit_rotation")
        rotation = evaluate_strategy_b(inputs)
        lottery = evaluate_strategy_b(replace(inputs, config=replace(inputs.config, selection_mode="seeded_random")))
        self.assertEqual(rotation.feasible_client_ids, lottery.feasible_client_ids)
        self.assertEqual(rotation.k_bytes, lottery.k_bytes)
        self.assertEqual(rotation.selected_client_ids, (1, 2))
        self.assertEqual(set(lottery.selected_client_ids), {1, 2})
        self.assertEqual(rotation.total_reserved_bytes, 10)

    def test_rotation_ties_prefer_earlier_success(self):
        clients = tuple(client(i, last_successful_upload_opportunity=i + 1) for i in range(3))
        inputs = snapshot(clients, opportunity_id=4, k_max=2, selection_mode="deficit_rotation")
        self.assertEqual(evaluate_strategy_b(inputs).selected_client_ids, (0, 1))

    def test_b_failure_does_not_switch_to_a(self):
        inputs = snapshot(self.paths, rho_min=1)
        b = evaluate_strategy_b(inputs)
        self.assertEqual((b.strategy, b.status, b.selected_client_ids, b.ert_feasible), ("B", "infeasible", (), None))
        self.assertEqual(evaluate_strategy_a(inputs).status, "feasible")

    def test_negative_or_too_small_epoch_window_returns_zero(self):
        estimate = ClientEstimate(0.75, 0.25, 0.5)
        for window in (-10, 0, 1.49):
            with self.subTest(window=window):
                self.assertEqual(compute_max_feasible_epochs(
                    estimate, available_window=window, max_local_epochs=5,
                    monitor_mode="M0", monitor_budget_upper_seconds=0,
                ), 0)

    def test_enumeration_matches_linear_formula_on_fixed_grid(self):
        sigma, up, down, h0, h_step = 0.5, 0.25, 0.75, 0.125, 0.25
        estimate = ClientEstimate(sigma, up, down)
        monitor = tuple(h0 + k * h_step for k in range(1, 6))
        for t in range(0, 41):
            for b in range(0, 9):
                window, budget = t / 8, b / 4
                with self.subTest(window=window, budget=budget):
                    expected = max(0, min(5, math.floor((window - up - down - h0) / (sigma + h_step)),
                                          math.floor((budget - h0) / h_step)))
                    computed = compute_max_feasible_epochs(
                        estimate, available_window=window, max_local_epochs=5, monitor_mode="MF",
                        monitor_budget_upper_seconds=budget, monitor_cost_upper_seconds=monitor,
                    )
                    self.assertEqual(computed, expected)

    def test_preliminary_propagates_and_first_monitor_cost_is_reserved(self):
        clients = (client(0, monitor_cost_upper_seconds=(0.5, 1, 1.5, 2, 2.5)),)
        inputs = snapshot(clients, monitor_mode="MF")
        decision = evaluate_strategy_a(inputs)
        self.assertEqual(decision.monitor_cost_status, "preliminary")
        self.assertEqual((decision.t_min, decision.t_min_with_monitor), (1, 1.5))
        self.assertEqual(dict(decision.per_client_epoch_cap), {0: 1})
        b = evaluate_strategy_b(inputs)
        self.assertIn("ert_window_insufficient", dict(b.excluded_reasons)[0])
        small = replace(inputs, config=replace(inputs.config, monitor_budget_upper_seconds=0.49))
        self.assertIn("monitor_budget_exceeded", evaluate_strategy_a(small).infeasible_reasons)

    def test_non_m0_missing_or_invalid_cost_is_never_assumed_zero(self):
        for curve, reason in (
            (None, "missing_monitor_cost_upper"), ((1, 0, 0, 0, 0), "invalid_monitor_cost_upper"),
            ((0, 0, 0, 0, float("nan")), "invalid_monitor_cost_upper"),
        ):
            with self.subTest(curve=curve):
                inputs = snapshot((client(0, monitor_cost_upper_seconds=curve),), monitor_mode="MB")
                for decision in (evaluate_strategy_a(inputs), evaluate_strategy_b(inputs)):
                    self.assertEqual(decision.status, "infeasible")
                    self.assertIn(reason, dict(decision.excluded_reasons)[0])

    def test_nonzero_subnormal_monitor_does_not_pass_zero_budget(self):
        self.assertEqual(compute_max_feasible_epochs(
            ClientEstimate(1, 0, 0), available_window=1, max_local_epochs=1,
            monitor_mode="MS", monitor_budget_upper_seconds=0, monitor_cost_upper_seconds=(math.ulp(0.0),),
        ), 0)

    def test_nonfinite_negative_and_missing_client_resources_rejected(self):
        invalid = (
            ({"uplink_rate_mbps": -1}, "invalid_communication_time"),
            ({"downlink_latency_seconds": -1}, "invalid_communication_time"),
            ({"downlink_rate_mbps": float("nan")}, "invalid_communication_time"),
            ({"uplink_latency_seconds": float("inf")}, "invalid_communication_time"),
            ({"sigma_seconds_per_epoch": 0}, "invalid_epoch_compute_time"),
            ({"sigma_seconds_per_epoch": float("-inf")}, "invalid_epoch_compute_time"),
            ({"model_download_bytes": None}, "missing_resource_data"),
            ({"num_training_samples": None}, "missing_resource_data"),
        )
        for fields, reason in invalid:
            with self.subTest(fields=fields):
                inputs = snapshot((client(0, **fields),))
                decision = evaluate_strategy_a(inputs)
                self.assertIn(reason, dict(decision.excluded_reasons)[0])
                self.assertEqual(decision.status, "infeasible")
                json.dumps(decision_audit_record(inputs, decision), allow_nan=False)

    def test_configuration_rejects_nonfinite_and_negative_time(self):
        for field, value in (("aggregation_time_seconds", float("nan")), ("control_delay_seconds", -1),
                             ("round_deadline_seconds", float("inf")), ("monitor_budget_upper_seconds", -1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                snapshot((client(0),), **{field: value})
        with self.assertRaises(ValueError):
            snapshot((client(0),), aggregation_time_seconds=1e308, control_delay_seconds=1e308)

    def test_mbps_conversion_and_directional_latency(self):
        inputs = snapshot((client(0, uplink_rate_mbps=8, downlink_rate_mbps=16,
                                  model_upload_bytes=1_000_000, model_download_bytes=1_000_000,
                                  uplink_latency_seconds=0.25, downlink_latency_seconds=0.125),))
        a = evaluate_strategy_a(inputs)
        self.assertEqual((a.ert_raw, a.ert, a.t_min), (2.875, 3, 2.875))
        self.assertEqual(dict(a.per_client_epoch_cap), {0: 1})

    def test_snapshot_and_audit_are_immutable_and_traceable(self):
        costs = [0, 0, 0, 0, 0]
        clients = [client(0, monitor_cost_upper_seconds=costs)]
        ids = [0]
        inputs = snapshot(clients, reference=ids)
        costs[0] = 9
        clients.clear()
        ids.clear()
        decision = evaluate_strategy_a(inputs)
        self.assertEqual(decision.selected_client_ids, (0,))
        with self.assertRaises(FrozenInstanceError):
            inputs.config.edf = 1
        exported = decision_audit_record(inputs, decision)
        self.assertEqual(exported["input"]["reference_client_ids"], (0,))
        self.assertEqual(exported["output"]["K_min"], 1)
        self.assertEqual(exported["output"]["ERT_raw"], 1)
        self.assertEqual(exported["output"]["per_client_epoch_cap"], {0: 1})
        json.dumps(exported, allow_nan=False)
