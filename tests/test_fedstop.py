"""Oracle traces, actual SGD steps, and normalization checks for FedStop."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

from base_station_fl.algorithms.fednova import aggregate_fednova
from base_station_fl.algorithms.fedstop import FedStop, FedStopSettings
from base_station_fl.clients.client import SgdSettings, train_client
from base_station_fl.server.server import FederatedServer

DEVICE = torch.device("cpu")


def settings(**overrides):
    base = FedStopSettings(
        max_epochs=3, drift_price=0.5, profile="geometric",
        shape_prior=0.5, shape_prior_std=0.16, drift_prior=1.0,
    )
    return replace(base, **overrides)


def setUpModule():
    global previous_threads
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)


def tearDownModule():
    torch.set_num_threads(previous_threads)


class FedStopPolicyTests(unittest.TestCase):
    def test_positive_estimated_gain_continues(self):
        policy = FedStop(settings(drift_price=0.25))
        policy.begin_round(2.0)
        result = policy.observe_epoch(1.0, 1.0)
        self.assertEqual(result.predicted_next_epoch_loss_decrease, 0.5)
        self.assertEqual(result.predicted_drift_increment, 1.0)
        self.assertEqual(result.predicted_next_epoch_gain, 0.25)
        self.assertEqual(result.stop_reason, "continue")

    def test_zero_and_negative_estimated_gain_stop(self):
        for price in (0.5, 0.75):
            with self.subTest(price=price):
                policy = FedStop(settings(drift_price=price))
                policy.begin_round(2.0)
                result = policy.observe_epoch(1.0, 1.0)
                self.assertLessEqual(result.predicted_next_epoch_gain, 0)
                self.assertEqual(result.stop_reason, "nonpositive_expected_gain")

    def test_positive_forecast_at_cap_cannot_extend_training(self):
        policy = FedStop(settings(max_epochs=1, drift_prior=0.0))
        policy.begin_round(2.0)
        result = policy.observe_epoch(1.0, 0.0)
        self.assertGreater(result.predicted_next_epoch_gain, 0)
        self.assertEqual(result.stop_reason, "max_epochs")
        with self.assertRaisesRegex(RuntimeError, "No active"):
            policy.observe_epoch(0.1, 0.0)

    def test_increased_drift_price_cannot_weaken_stopping_on_same_observation(self):
        decisions = []
        for price in (0.25, 0.6):
            policy = FedStop(settings(drift_price=price))
            policy.begin_round(2.0)
            decisions.append(policy.observe_epoch(1.0, 1.0))
        self.assertGreater(decisions[0].predicted_next_epoch_gain, decisions[1].predicted_next_epoch_gain)
        self.assertEqual([row.stop_reason for row in decisions], ["continue", "nonpositive_expected_gain"])

    def test_shape_fit_uses_prior_until_three_informative_participations(self):
        for profile, prior, prior_std, true_shape, second_profile in (
            ("geometric", 0.302, 0.160, 0.74, 0.74),
            ("power_law", 2.426, 0.561, 1.2, 2 ** -1.2),
        ):
            with self.subTest(profile=profile):
                policy = FedStop(settings(
                    profile=profile, shape_prior=prior, shape_prior_std=prior_std,
                    max_epochs=2, drift_prior=0.0,
                ))
                # Different scales per round, shared true shape.
                for round_index, amplitude in enumerate((0.7, 1.3, 0.9)):
                    policy.begin_round(4.0)
                    first_loss = 4.0 - amplitude
                    first = policy.observe_epoch(first_loss, 0.0)
                    self.assertTrue(first.used_shape_prior)
                    second = policy.observe_epoch(first_loss - amplitude * second_profile, 0.0)
                    self.assertEqual(second.informative_rounds, round_index + 1)
                    if round_index < 2:
                        self.assertEqual(second.shape, prior)
                        self.assertTrue(second.used_shape_prior)
                    else:
                        self.assertFalse(second.used_shape_prior)
                        self.assertAlmostEqual(second.shape, true_shape, places=5)

    def test_history_window_and_signed_drift_increment(self):
        policy = FedStop(settings(max_epochs=2, history_window=1, drift_price=0.01, drift_prior=0.1))
        policy.begin_round(3.0)
        first = policy.observe_epoch(2.0, 2.0)
        self.assertAlmostEqual(first.predicted_drift_increment, (0.2 + 4.0) / 3)
        second = policy.observe_epoch(1.0, 1.0)
        self.assertEqual(second.delta_squared_drift, -3.0)
        self.assertAlmostEqual(second.predicted_drift_increment, (0.2 + 1.0) / 4)
        policy.begin_round(2.0)
        next_first = policy.observe_epoch(1.0, 1.0)
        self.assertAlmostEqual(next_first.predicted_drift_increment, (2 * 0.5 + 1) / 3)

    def test_invalid_monitored_losses_and_drift_are_rejected(self):
        for loss in (-1.0, float("nan"), float("inf")):
            with self.subTest(loss=loss):
                policy = FedStop(settings())
                with self.assertRaisesRegex(ValueError, "loss"):
                    policy.begin_round(loss)
                policy.begin_round(2.0)
                with self.assertRaisesRegex(ValueError, "loss"):
                    policy.observe_epoch(loss, 1.0)
        for drift in (-1.0, float("nan"), float("inf"), 1e308):
            with self.subTest(drift=drift):
                policy = FedStop(settings())
                policy.begin_round(2.0)
                with self.assertRaisesRegex(ValueError, "drift norm"):
                    policy.observe_epoch(1.0, drift)


class FedStopTrainingTests(unittest.TestCase):
    def test_client_executes_first_epoch_and_does_not_read_unexecuted_epochs(self):
        model = nn.Linear(4, 10)
        snapshot = {key: value.clone() for key, value in model.state_dict().items()}
        dataset = TensorDataset(torch.eye(4), torch.arange(4))
        optimizer_step = torch.optim.SGD.step
        # The initial measurement and first observation are the only legal reads.
        with (
            patch("base_station_fl.clients.client._monitor_loss",
                  side_effect=[(2.0, 4), (2.0, 4), AssertionError("read an unexecuted epoch")]) as monitor,
            patch.object(torch.optim.SGD, "step", autospec=True, side_effect=optimizer_step) as step,
        ):
            result = train_client(
                model, snapshot, dataset, [0, 1, 2, 3], SgdSettings(3, 2, 0, 0.01, 0, 0), DEVICE,
                loader_seed=42, stop_policy=FedStop(settings()),
            )
        self.assertEqual(result.stats.local_epochs, 1)
        self.assertEqual(result.stats.local_steps, 2)
        self.assertEqual(result.stats.local_steps, step.call_count)
        self.assertEqual(monitor.call_count, 2)
        trace, = result.epochs
        self.assertEqual(trace.decision.stop_reason, "nonpositive_expected_gain")
        self.assertEqual(trace.monitoring_forward_examples, 8)
        self.assertEqual(trace.monitoring_forward_passes, 2)
        self.assertGreater(result.stats.actual_monitoring_overhead, 0)
        self.assertGreaterEqual(result.stats.compute_time, result.stats.actual_monitoring_overhead)

    def test_full_loss_monitoring_does_not_update_batchnorm_training_counters(self):
        model = nn.Sequential(nn.BatchNorm1d(4), nn.Linear(4, 10))
        initial = {key: value.clone() for key, value in model.state_dict().items()}
        dataset = TensorDataset(torch.eye(4), torch.arange(4))
        result = train_client(
            model, initial, dataset, [0, 1, 2, 3], SgdSettings(1, 2, 0, 0.01, 0, 0), DEVICE,
            loader_seed=7, stop_policy=FedStop(settings(max_epochs=1)),
        )
        self.assertEqual(result.epochs[0].monitoring_forward_passes, 2)
        self.assertEqual(result.state["0.num_batches_tracked"].item(), 2)
        self.assertTrue(model.training)

    def test_clients_stop_at_different_epochs_and_reuse_step_normalized_aggregation(self):
        model = nn.Linear(4, 10)
        global_state = {key: value.clone() for key, value in model.state_dict().items()}
        generator = torch.Generator().manual_seed(42)
        train = TensorDataset(torch.randn(10, 4, generator=generator), torch.arange(10))
        validation = TensorDataset(torch.ones(2, 4), torch.tensor([0, 1]))
        server = FederatedServer(
            model, train, validation, [list(range(4)), list(range(4, 10))],
            SgdSettings(2, 2, 0, 0.01, 0, 0), DEVICE, seed=42, algorithm="fedstop",
            fedstop_settings=settings(max_epochs=2, drift_price=0.001),
        )
        captured = []

        def capture(initial, updates, **kwargs):
            captured.extend(updates)
            return aggregate_fednova(initial, captured, **kwargs)

        with (
            patch("base_station_fl.clients.client._monitor_loss",
                  side_effect=[(3.0, 4), (3.0, 4), (3.0, 6), (2.0, 6), (1.0, 6)]),
            patch("base_station_fl.server.server.aggregate_fednova", side_effect=capture) as aggregate,
        ):
            outcome = server.run_round(1)
        self.assertEqual(aggregate.call_count, 1)
        self.assertEqual([stat.local_epochs for stat in outcome.clients], [1, 2])
        self.assertEqual([stat.local_steps for stat in outcome.clients], [2, 6])
        self.assertEqual([update.local_steps for update in captured], [2, 6])
        self.assertAlmostEqual(outcome.effective_local_steps, 4.4)
        for key, initial in global_state.items():
            expected = initial + 4.4 * (
                0.4 * (captured[0].state[key] - initial) / 2
                + 0.6 * (captured[1].state[key] - initial) / 6
            )
            torch.testing.assert_close(model.state_dict()[key], expected)
        self.assertEqual([len(records) for records in outcome.epochs], [1, 2])
