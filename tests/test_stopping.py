"""Causality, exceptional paths, and audit denominator checks."""

import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from base_station_fl.clients.monitoring import GainPrediction
from base_station_fl.clients.stopping import StopController
from base_station_fl.stopping_diagnostic import _online
from base_station_fl.stopping_metrics import prediction_rows, summarize_predictions


def prediction(value):
    return GainPrediction(value, 0, value)


SETTINGS = {"shape": 0.302, "drift_prior": 0.118, "shrinkage": 2, "drift_price": 0.029}


class StopControllerTests(unittest.TestCase):
    def test_zero_budget_does_not_request_observations(self):
        controller = StopController("MS", 0, 5, {})
        self.assertEqual(controller.start().reason, "budget_stop")
        with self.assertRaises(ValueError):
            controller.observe(1, 1.0, 0.1)

    def test_one_epoch_budget_precedes_mb_bootstrap(self):
        def forbidden(*args, **kwargs):
            raise AssertionError("MB must not fit at epoch 1")

        controller = StopController("MB", 1, 5, {}, predictor=forbidden)
        self.assertFalse(controller.start().should_stop)
        self.assertEqual(controller.observe(1, 1.0, 0.1).reason, "budget_stop")

    def test_mb_bootstrap_only_supplies_completed_boundaries(self):
        seen = []

        def fit(loss, drift, k, **kwargs):
            seen.append((dict(loss), dict(drift), k))
            return prediction(0)

        controller = StopController("MB", 5, 5, {}, predictor=fit)
        controller.start()
        self.assertFalse(controller.observe(1, 2.0, 0.1).should_stop)
        self.assertEqual(seen, [])
        self.assertEqual(controller.observe(2, 1.0, 0.2).reason, "gain_stop")
        self.assertEqual(seen, [({1: 2.0, 2: 1.0}, {0: 0.0, 1: 0.1, 2: 0.2}, 2)])
        with self.assertRaises(ValueError):
            controller.observe(3, 0.5, 0.3)

    def test_strict_positive_continues_and_negative_stops(self):
        values = iter((0.1, -0.01))
        controller = StopController("MF", 5, 5, {}, predictor=lambda *args: prediction(next(values)))
        controller.start(2.0)
        self.assertIsNone(controller.observe(1, 1.9, 0.01).reason)
        self.assertEqual(controller.observe(2, 1.8, 0.01).reason, "gain_stop")

    def test_max_epoch_and_budget_are_distinct(self):
        for cap, expected in ((2, "budget_stop"), (3, "max_epoch_stop")):
            controller = StopController("M0", cap, 3, {})
            controller.start()
            for epoch in range(1, cap):
                self.assertFalse(controller.observe(epoch, None, None).should_stop)
            self.assertEqual(controller.observe(cap, None, None).reason, expected)

    def test_nonfinite_observations_do_not_reach_predictor(self):
        for bad in (float("nan"), float("inf"), None, -1):
            with self.subTest(bad=bad):
                controller = StopController("MF", 3, 5, {})
                controller.start(2.0)
                self.assertEqual(controller.observe(1, bad, 0.1).reason, "invalid_observation")
        self.assertEqual(StopController("MS", 3, 5, {}).start().reason, "invalid_observation")
        controller = StopController("M0", 3, 5, {})
        controller.start()
        self.assertEqual(controller.observe(1, None, None, valid_training=False).reason, "invalid_observation")

    def test_predictor_failure_is_distinct_from_gain_stop(self):
        for broken in (lambda *args: prediction(float("nan")), lambda *args: None):
            controller = StopController("MS", 2, 5, {}, predictor=broken)
            controller.start(2.0)
            self.assertEqual(controller.observe(1, 1.0, 0.1).reason, "predictor_failure")

        def failing(*args):
            raise RuntimeError("fixture")

        controller = StopController("MS", 2, 5, {}, predictor=failing)
        controller.start(2.0)
        self.assertEqual(controller.observe(1, 1.0, 0.1).reason, "predictor_failure")

    def test_reject_duplicate_or_out_of_order_epoch(self):
        controller = StopController("M0", 3, 5, {})
        controller.start()
        with self.assertRaises(ValueError):
            controller.observe(2, None, None)
        controller.observe(1, None, None)
        with self.assertRaises(ValueError):
            controller.observe(1, None, None)


class OnlineExecutionTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.model = nn.Linear(2, 2)
        self.initial = {name: tensor.detach().clone() for name, tensor in self.model.state_dict().items()}
        self.batches = DataLoader(TensorDataset(torch.eye(2), torch.tensor([0, 1])), batch_size=2)
        self.config = {"training": {"max_epochs": 5, "learning_rate": 0.01},
                       "monitoring": {"predictor": SETTINGS}}

    def test_zero_cap_calls_neither_optimizer_nor_epoch(self):
        with patch("base_station_fl.stopping_diagnostic._optimizer") as opt, patch(
            "base_station_fl.stopping_diagnostic._epoch"
        ) as step:
            result, rows = _online(self.model, self.initial, [], {}, self.config, self.device, "MB", 0)
        opt.assert_not_called()
        step.assert_not_called()
        self.assertFalse(result["update_eligible"])
        self.assertEqual(result["local_steps"], 0)
        self.assertEqual(rows, [])

    def test_early_stop_does_not_read_future_loader_or_update_model(self):
        class Future:
            def __iter__(self):
                raise AssertionError("Execution read a future epoch")

        def controller(mode, cap, max_epochs, settings):
            return StopController(mode, cap, max_epochs, settings, predictor=lambda *args, **kwargs: prediction(-1))

        with patch("base_station_fl.stopping_diagnostic.StopController", side_effect=controller):
            result, rows = _online(self.model, self.initial, [self.batches, Future()], {"MF": self.batches},
                                   self.config, self.device, "MF", 5)
        expected = nn.Linear(2, 2)
        expected.load_state_dict(self.initial)
        optimizer = torch.optim.SGD(expected.parameters(), lr=0.01)
        for inputs, labels in self.batches:
            nn.functional.cross_entropy(expected(inputs), labels).backward()
            optimizer.step()
        self.assertEqual((result["local_steps"], result["returned_epoch"], len(rows)), (1, 1, 1))
        self.assertEqual(result["stop_reason"], "gain_stop")
        self.assertEqual(result["additional_forward_calls"], 2)
        self.assertTrue(all(torch.equal(value, expected.state_dict()[name]) for name, value in self.model.state_dict().items()))

    def test_invalid_boundary_rolls_back_to_last_legal_state(self):
        def always_continue(mode, cap, max_epochs, settings):
            return StopController(mode, cap, max_epochs, settings, predictor=lambda *args, **kwargs: prediction(1))

        bad = DataLoader(TensorDataset(torch.full((2, 2), float("nan")), torch.tensor([0, 1])), batch_size=2)
        expected, _ = _online(self.model, self.initial, [self.batches], {}, self.config, self.device, "M0", 1)
        last_valid = {key: value.clone() for key, value in self.model.state_dict().items()}
        self.assertEqual(expected["returned_epoch"], 1)
        with patch("base_station_fl.stopping_diagnostic.StopController", side_effect=always_continue):
            result, rows = _online(self.model, self.initial, [self.batches, bad], {"MF": self.batches},
                                   self.config, self.device, "MF", 5)
        self.assertEqual((result["executed_epochs"], result["returned_epoch"], result["local_steps"]), (2, 1, 2))
        self.assertEqual(result["stop_reason"], "invalid_observation")
        self.assertEqual(rows[-1]["epoch"], 2)
        self.assertTrue(all(torch.equal(value, last_valid[key]) for key, value in self.model.state_dict().items()))


class PredictionAuditTests(unittest.TestCase):
    def test_natural_targets_and_empty_class_denominators(self):
        reference = [
            {"stage": "early", "split": "iid", "client_id": 0, "epoch": k, "full_loss": value,
             "subset_loss": value + .01, "path_loss": value + .02, "drift_squared": 0,
             "MF_predicted_next_gain": .1, "MS_predicted_next_gain": -.1, "MB_predicted_next_gain": .1}
            for k, value in enumerate((2.0, 1.5, 1.0, .995))
        ]
        points = prediction_rows(reference, [], drift_price=.029, epsilon=.01)
        summary = {row["mode"]: row for row in summarize_predictions(points) if row["stage"] == "early"}
        self.assertEqual(summary["MF"]["near_zero_reference_count"], 1)
        self.assertIsNone(summary["MF"]["false_continue_rate"])
        self.assertEqual(summary["MS"]["false_stop_rate"], 1)
        self.assertEqual(summary["MB"]["sign_accuracy"], 1)
        self.assertAlmostEqual(summary["MF"]["near_zero_prediction_error"], .095)

    def test_positive_and_nonpositive_rates_use_separate_counts(self):
        refs = [
            {"stage": "later", "split": "label_skew", "client_id": 0, "epoch": k, "full_loss": value,
             "subset_loss": value, "path_loss": value, "drift_squared": 0,
             "MF_predicted_next_gain": estimate, "MS_predicted_next_gain": estimate, "MB_predicted_next_gain": estimate}
            for k, (value, estimate) in enumerate(((2., 0.), (2., 0.), (2., .1), (2., -.1), (1.8, 0.)))
        ]
        points = prediction_rows(refs, [], drift_price=.029, epsilon=.01)
        summary = next(row for row in summarize_predictions(points) if row["stage"] == "later" and row["mode"] == "MF")
        self.assertEqual((summary["positive_reference_count"], summary["nonpositive_reference_count"]), (1, 1))
        self.assertEqual((summary["false_continue_rate"], summary["false_stop_rate"], summary["sign_accuracy"]), (1, 1, 0))
