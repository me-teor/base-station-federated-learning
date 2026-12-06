import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from base_station_fl.clients.monitoring import (
    PathLoss, boundary_loss, fixed_subset_indices, marginal_decrease, predict_gain, timed,
)
from base_station_fl.monitoring_analysis import calibrate, calibration_summaries, cumulative_costs, error_rows
from base_station_fl.monitoring_diagnostic import _train_epoch


CPU = torch.device("cpu")
PRIOR = {"shape": 0.302, "drift_prior": 0.118, "shrinkage": 2, "drift_price": 0.029}


class MonitoringTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(19)
        self.inputs = torch.randn(6, 3, generator=generator)
        self.labels = torch.tensor([0, 1, 0, 1, 0, 1])
        self.data = TensorDataset(self.inputs, self.labels)
        self.batches = DataLoader(self.data, batch_size=4, generator=torch.Generator().manual_seed(17))
        self.model = nn.Sequential(nn.BatchNorm1d(3), nn.Linear(3, 2))

    def test_full_loss_matches_reference_at_same_boundary_with_short_last_batch(self):
        self.model.eval()
        with torch.no_grad():
            expected = nn.functional.cross_entropy(self.model(self.inputs), self.labels).item()
        measured = boundary_loss(self.model, self.batches, CPU, instrument_components=True)
        self.assertAlmostEqual(measured.loss, expected, places=6)
        self.assertEqual((measured.samples, measured.forward_calls), (6, 2))

    def test_path_loss_weights_batches_by_actual_sample_size(self):
        acc = PathLoss(CPU)
        acc.add(torch.tensor(2.0, requires_grad=True), 3)
        acc.add(torch.tensor(1.0), 1)
        self.assertEqual(acc.value(), 1.75)

    def test_path_no_per_batch_item_or_cuda_synchronize(self):
        acc = PathLoss(CPU)
        with patch.object(torch.Tensor, "item", side_effect=AssertionError("Premature CPU read")), \
             patch("torch.cuda.synchronize", side_effect=AssertionError("Premature GPU sync")):
            for n in (3, 1):
                acc.add(torch.tensor(2.0), n)
        self.assertEqual(acc.value(), 2.0)

    def test_fixed_subset_reproducible_and_independent_of_training_rng(self):
        before = torch.random.get_rng_state().clone()
        left = fixed_subset_indices(320, 64, .5, 19)
        self.assertEqual(left, fixed_subset_indices(320, 64, .5, 19))
        self.assertNotEqual(left, fixed_subset_indices(320, 64, .5, 29))
        self.assertEqual((len(left), len(set(left))), (64, 64))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_small_client_fixed_subset_uses_declared_fraction(self):
        subset = fixed_subset_indices(5, 64, .5, 19)
        self.assertEqual(len(subset), 3)
        self.assertTrue(all(0 <= item < 5 for item in subset))
        self.assertEqual(len(fixed_subset_indices(1, 64, .5, 19)), 1)

    def test_fixed_subset_evaluation_reuses_same_samples_across_model_changes(self):
        indices = fixed_subset_indices(6, 3, .5, 19)
        subset = torch.utils.data.Subset(self.data, indices)
        batches = DataLoader(subset, batch_size=2, generator=torch.Generator().manual_seed(17))
        before = boundary_loss(self.model, batches, CPU)
        with torch.no_grad():
            self.model[-1].bias[0] += 3
        after = boundary_loss(self.model, batches, CPU)
        self.assertEqual((before.samples, after.samples, before.forward_calls, after.forward_calls), (3, 3, 2, 2))
        self.assertNotEqual(before.loss, after.loss)

    def test_path_across_updated_models_differs_from_epoch_boundary(self):
        optimizer = torch.optim.SGD(self.model.parameters(), lr=.5)
        steps, path, used_losses, *_ = _train_epoch(self.model, optimizer, self.batches, CPU, observe=True)
        full = boundary_loss(self.model, self.batches, CPU).loss
        self.assertEqual(steps, 2)
        self.assertEqual(len(used_losses), 2)
        self.assertNotAlmostEqual(path, full, places=5)

    def test_batchnorm_and_mixed_module_modes_unchanged(self):
        self.model.train()
        self.model[0].eval()
        states = copy.deepcopy(self.model.state_dict())
        before = tuple(item.training for item in self.model.modules())
        boundary_loss(self.model, self.batches, CPU)
        self.assertEqual(tuple(item.training for item in self.model.modules()), before)
        for key, tensor in self.model.state_dict().items():
            self.assertTrue(torch.equal(tensor, states[key]), key)

    def test_monitor_leaves_momentum_optimizer_state_and_step_counts_alone(self):
        left, right = copy.deepcopy(self.model), copy.deepcopy(self.model)
        opt_left = torch.optim.SGD(left.parameters(), lr=.01, momentum=.5)
        opt_right = torch.optim.SGD(right.parameters(), lr=.01, momentum=.5)
        for _ in range(2):
            steps = _train_epoch(left, opt_left, self.batches, CPU, observe=True)[0]
            before = copy.deepcopy(opt_left.state_dict())
            boundary_loss(left, self.batches, CPU)
            self.assertEqual(steps, _train_epoch(right, opt_right, self.batches, CPU, observe=False)[0])
            self.assertEqual(before["param_groups"], opt_left.state_dict()["param_groups"])
            for index, value in before["state"].items():
                self.assertTrue(torch.equal(value["momentum_buffer"], opt_left.state_dict()["state"][index]["momentum_buffer"]))
            for key, value in left.state_dict().items():
                self.assertTrue(torch.equal(value, right.state_dict()[key]), key)

    def test_causal_predictor_never_reads_future_epoch(self):
        class Prefix(dict):
            def __getitem__(self, index):
                if index > 2:
                    raise AssertionError("Read the future")
                return super().__getitem__(index)

            def __contains__(self, index):
                if index > 2:
                    raise AssertionError("Looked up the future")
                return super().__contains__(index)

        result = predict_gain(Prefix({1: 2., 2: 1., 3: -99}), Prefix({0: 0., 1: 1., 2: 2., 3: -88}), 2, **PRIOR)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result.next_loss_decrease, 0.302)

    def test_first_marginal_difference_timing(self):
        self.assertIsNone(marginal_decrease({1: 2.0}, 1))
        self.assertIsNone(predict_gain({1: 2.0}, {0: 0.0, 1: 1.0}, 1, **PRIOR))
        self.assertEqual(marginal_decrease({1: 2., 2: .5}, 2), 1.5)
        self.assertEqual(marginal_decrease({0: 2., 1: 1.0}, 1), 1.0)
        self.assertIsNotNone(predict_gain({0: 2., 1: 1.}, {0: 0., 1: 1.}, 1, **PRIOR))

    def test_nonfinite_losses_rejected_and_eval_restores_mode_on_error(self):
        for invalid in (float("nan"), float("inf")):
            acc = PathLoss(CPU)
            acc.add(torch.tensor(invalid), 1)
            with self.assertRaisesRegex(ValueError, "finite"):
                acc.value()
            with self.assertRaisesRegex(ValueError, "finite"):
                marginal_decrease({0: 1.0, 1: invalid}, 1)
        with torch.no_grad():
            self.model[-1].bias.fill_(float("nan"))
        with self.assertRaises(ValueError):
            boundary_loss(self.model, self.batches, CPU)
        self.assertTrue(self.model.training)

    def test_cuda_wall_timer_synchronizes_both_sides(self):
        entries = []
        with patch("torch.cuda.synchronize", side_effect=lambda device: entries.append(("sync", device))):
            selected = torch.device("cuda")
            value, wall = timed(selected, lambda: entries.append("operation") or 3)
            self.assertEqual(entries, [("sync", selected), "operation", ("sync", selected)])
            self.assertEqual(value, 3)
            self.assertGreaterEqual(wall, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_boundary_collects_actual_device_forward_event_duration(self):
        device = torch.device("cuda")
        measured, wall = timed(device, lambda: boundary_loss(self.model.to(device), self.batches, device,
                                                              instrument_components=True))
        self.assertGreater(measured.forward_loss_seconds, 0)
        self.assertGreater(wall, 0)

    def test_cumulative_costs_include_initial_nonnegative_and_monotone(self):
        def row(k, value):
            return {"role": "fit", "seed": 1, "client_id": 0, "tier": "high", "mode": "MF",
                    "repeat": 0, "epoch": k, "modeled_monitor_seconds": value}

        self.assertEqual(next(iter(cumulative_costs([row(0, 1), row(1, 2), row(2, 3)], 2).values())), (3, 6))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            cumulative_costs([row(0, 1), row(1, -2)], 1)
        with self.assertRaisesRegex(ValueError, "every boundary"):
            cumulative_costs([row(1, 1)], 1)

    def test_calibration_uses_independent_audit_and_keeps_preliminary(self):
        def points(role, seed, values):
            return [
                {"role": role, "seed": seed, "client_id": 0, "tier": "high", "mode": "MF", "repeat": 0,
                 "epoch": k, "modeled_monitor_seconds": value}
                for k, value in enumerate(values)
            ]

        data = (
            points("fit", 1, (1, 1, 1)) + points("calibration", 2, (1, 1, 2)) +
            points("calibration", 3, (1, 2, 3)) + points("audit", 4, (1, 3, 3))
        )
        settings = dict(epochs=2, alpha=.5, margin_fraction=0, margin_seconds=0, minimum_blocks=2)
        rows = calibrate(data, **settings)
        self.assertEqual([item["monitor_budget_upper_seconds"] for item in rows], [5, 6])
        self.assertEqual([item["underestimated"] for item in rows], [False, True])
        self.assertEqual(calibration_summaries(rows)[0]["underestimation_rate"], 1)
        self.assertTrue(all(item["monitor_cost_status"] == "preliminary" for item in rows))
        insufficient = calibrate(data, **{**settings, "minimum_blocks": 10})
        self.assertIsNone(insufficient[0]["monitor_budget_upper_seconds"])
        self.assertIsNone(calibration_summaries(insufficient)[0]["underestimation_rate"])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            calibrate(data + points("audit", 2, (1, 1, 1)), **settings)

    def test_error_table_pairs_future_reference_only_offline(self):
        def row(k, mode, loss, decrease, prediction):
            return {
                "seed": 2, "role": "audit", "client_id": 1, "epoch": k, "mode": mode,
                "loss": loss, "marginal_loss_decrease": decrease, "squared_drift": float(k),
                "predicted_next_loss_decrease": prediction, "predicted_next_net_gain": prediction,
            }

        traces = [row(0, "MF", 3, None, None), row(1, "MF", 2, 1, .45), row(2, "MF", 1, 1, .6),
                  row(0, "MB", None, None, None), row(1, "MB", 2.5, None, None), row(2, "MB", 1.5, 1, .5)]
        errors = error_rows(traces, 0.1)
        full_future = [item for item in errors if item["mode"] == "MF" and item["metric"] == "next_net_gain"]
        self.assertEqual(len(full_future), 1)
        self.assertAlmostEqual(full_future[0]["reference"], .9)
        self.assertFalse(any(item["mode"] == "MB" and item["metric"].startswith("next") for item in errors))
