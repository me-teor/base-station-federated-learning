"""Mathematical and end-to-end checks for fixed-learning-rate FedNova."""

import csv
import logging
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from base_station_fl.algorithms.fedavg import aggregate_fedavg
from base_station_fl.algorithms.fednova import NovaUpdate, aggregate_fednova
from base_station_fl.experiment import run_experiment
from base_station_fl.utils.config import ConfigError, load_config

CONFIG = Path(__file__).resolve().parents[1] / "configs/stage3a/synthetic_fednova.yaml"


class FedNovaMathTests(unittest.TestCase):
    def setUp(self):
        self.global_state = {"weight": torch.tensor([10.0])}

    def aggregate(self, updates):
        return aggregate_fednova(
            self.global_state, iter(updates), trainable_names={"weight"}, buffer_names=set(),
        )

    def test_equal_steps_match_fedavg_even_with_different_sample_counts(self):
        first = {"weight": torch.tensor([14.0])}
        second = {"weight": torch.tensor([21.0])}
        nova = self.aggregate([NovaUpdate(first, 1, 5), NovaUpdate(second, 3, 5)])
        average = aggregate_fedavg([(first, 1), (second, 3)])
        self.assertEqual(nova.effective_steps, 5.0)
        torch.testing.assert_close(nova.state, average)

    def test_unequal_steps_normalize_delta_before_aggregation(self):
        first = {"weight": torch.tensor([12.0])}
        second = {"weight": torch.tensor([22.0])}
        result = self.aggregate([NovaUpdate(first, 3, 1), NovaUpdate(second, 3, 3)])
        self.assertEqual(result.effective_steps, 2.0)
        # 10 + 2 * (0.5 * 2/1 + 0.5 * 12/3) = 16, whereas FedAvg gives 17.
        torch.testing.assert_close(result.state["weight"], torch.tensor([16.0]))
        self.assertNotEqual(result.state["weight"].item(), 17.0)

    def test_sample_weights_apply_to_normalized_delta_and_effective_steps(self):
        first = {"weight": torch.tensor([14.0])}
        second = {"weight": torch.tensor([22.0])}
        result = self.aggregate([NovaUpdate(first, 1, 2), NovaUpdate(second, 3, 4)])
        self.assertEqual(result.effective_steps, 3.5)
        torch.testing.assert_close(result.state["weight"], torch.tensor([19.625]))
        torch.testing.assert_close(self.global_state["weight"], torch.tensor([10.0]))

    def test_zero_or_invalid_steps_have_clear_errors(self):
        for steps in (0, -1, True, 2.0):
            with self.subTest(steps=steps):
                with self.assertRaisesRegex(ValueError, "client 1.*positive actual SGD steps"):
                    self.aggregate([
                        NovaUpdate(self.global_state, 2, 1), NovaUpdate(self.global_state, 2, steps),
                    ])

    def test_incomplete_and_illegal_updates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one client"):
            self.aggregate([])
        cases = (
            (NovaUpdate({}, 2, 1), "missing"),
            (NovaUpdate({"weight": torch.ones(1), "extra": torch.zeros(1)}, 2, 1), "extra"),
            (NovaUpdate(self.global_state, 0, 1), "positive sample count"),
            (NovaUpdate({"weight": 5}, 2, 1), "must be a tensor"),
            (NovaUpdate({"weight": torch.ones(1, dtype=torch.int64)}, 2, 1), "dtype or device"),
        )
        for update, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.aggregate([update])

    def test_incompatible_parameter_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "shape mismatch for weight"):
            self.aggregate([NovaUpdate({"weight": torch.ones(2)}, 2, 1)])

    def test_batchnorm_and_frozen_parameters_follow_explicit_policies(self):
        base = {
            "weight": torch.tensor([10.0]), "frozen": torch.tensor([9.0]),
            "bn.running_mean": torch.tensor([0.0]), "bn.running_var": torch.tensor([1.0]),
            "bn.num_batches_tracked": torch.tensor(5, dtype=torch.int64),
        }
        first = dict(base, weight=torch.tensor([14.0]), **{
            "bn.running_mean": torch.tensor([2.0]), "bn.running_var": torch.tensor([1.0]),
            "bn.num_batches_tracked": torch.tensor(7),
        })
        second = dict(base, weight=torch.tensor([22.0]), **{
            "bn.running_mean": torch.tensor([6.0]), "bn.running_var": torch.tensor([5.0]),
            "bn.num_batches_tracked": torch.tensor(9),
        })
        buffer_names = {name for name in base if name.startswith("bn.")}
        output = aggregate_fednova(
            base, [NovaUpdate(first, 1, 2), NovaUpdate(second, 3, 4)],
            trainable_names={"weight"}, buffer_names=buffer_names,
        ).state
        self.assertEqual(output.keys(), base.keys())
        torch.testing.assert_close(output["weight"], torch.tensor([19.625]))
        torch.testing.assert_close(output["bn.running_mean"], torch.tensor([5.0]))
        torch.testing.assert_close(output["bn.running_var"], torch.tensor([4.0]))
        self.assertEqual(output["bn.num_batches_tracked"].item(), 9)
        self.assertEqual(output["bn.num_batches_tracked"].dtype, torch.int64)
        torch.testing.assert_close(output["frozen"], base["frozen"], rtol=0, atol=0)
        self.assertTrue(all(torch.isfinite(tensor).all() for tensor in output.values()))
        first["frozen"] = torch.tensor([4.0])
        with self.assertRaisesRegex(ValueError, "changed frozen parameter"):
            aggregate_fednova(
                base, [NovaUpdate(first, 1, 2)],
                trainable_names={"weight"}, buffer_names=buffer_names,
            )

    def test_rejects_non_finite_input_and_overflowed_result(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "non-finite.*weight"):
                self.aggregate([NovaUpdate({"weight": torch.tensor([value])}, 2, 1)])
        self.global_state = {"weight": torch.zeros(1, dtype=torch.float16)}
        with self.assertRaisesRegex(ValueError, "aggregated state has non-finite"):
            self.aggregate([
                NovaUpdate({"weight": torch.tensor([65000.0], dtype=torch.float16)}, 1, 1),
                NovaUpdate(self.global_state, 1, 9),
            ])


class FedNovaExperimentTests(unittest.TestCase):
    def test_actual_optimizer_steps_and_coefficients_are_written_to_csv(self):
        config = load_config(CONFIG)
        config["training"].update(device="cpu", batch_size=2)
        config["data"]["train_subset"] = 12
        with tempfile.TemporaryDirectory() as directory:
            config["logging"]["output_root"] = directory
            model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10))
            original_step = torch.optim.SGD.step
            with (
                patch("base_station_fl.experiment.cifar_resnet18", return_value=model),
                patch("base_station_fl.experiment._git_metadata", return_value={
                    "git_commit": "unit-test", "git_dirty": False,
                }),
                patch.object(torch.optim.SGD, "step", autospec=True, side_effect=original_step) as step,
            ):
                run = run_experiment(config, logging.getLogger("test.fednova"))
            with (run / "clients.csv").open(newline="", encoding="utf-8") as stream:
                clients = list(csv.DictReader(stream))
            with (run / "rounds.csv").open(newline="", encoding="utf-8") as stream:
                rounds = list(csv.DictReader(stream))

        self.assertEqual([int(row["num_samples"]) for row in clients], [4, 8, 4, 8])
        self.assertEqual([int(row["local_epochs"]) for row in clients], [1, 3, 1, 3])
        logged_steps = [int(row["local_steps"]) for row in clients]
        self.assertEqual(logged_steps, [2, 12, 2, 12])
        self.assertEqual(sum(logged_steps), step.call_count)
        self.assertEqual([int(row["total_local_steps"]) for row in rounds], [14, 14])
        expected_effective = 26 / 3
        for row in rounds:
            self.assertAlmostEqual(float(row["effective_local_steps"]), expected_effective)
            self.assertTrue(math.isfinite(float(row["mean_model_drift"])))
        for row in clients:
            expected = float(row["sample_weight"]) * expected_effective / int(row["local_steps"])
            self.assertAlmostEqual(float(row["normalized_update_coefficient"]), expected)
            self.assertGreater(float(row["model_drift"]), 0)

    def test_current_fednova_variant_rejects_momentum(self):
        config = load_config(CONFIG)
        config["training"]["optimizer"]["momentum"] = 0.9
        with self.assertRaisesRegex(ConfigError, "without momentum"):
            run_experiment(config, logging.getLogger("test.fednova.momentum"))
