"""Paper arithmetic and genuine SGD integration checks for FedEff."""

import csv
import json
import logging
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from base_station_fl.algorithms.fedeff import ClientEstimate, FedEffSettings, decide_epochs
from base_station_fl.clients.client import LocalStats
from base_station_fl.experiment import run_experiment
from base_station_fl.fedeff_analysis import analyze_resources
from base_station_fl.resource_training import ResourceTraining
from base_station_fl.simulator.resources import ResourceProvider
from base_station_fl.utils.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class FedEffMathTests(unittest.TestCase):
    def test_edf_domain(self):
        for edf in (0, -0.1, 1.01, float("nan"), float("inf"), True):
            with self.subTest(edf=edf), self.assertRaisesRegex(ValueError, "EDF"):
                FedEffSettings(5, edf)
        self.assertEqual(FedEffSettings(5, 1.0).edf, 1.0)

    def test_window_is_ceiled_and_epochs_are_floored(self):
        decision = decide_epochs({0: ClientEstimate(1.25, 0.5, 0.6)}, FedEffSettings(3, 0.5))
        self.assertEqual(decision.reference_epochs, 1.5)
        self.assertAlmostEqual(decision.ert_raw, 2.975)
        self.assertEqual(decision.ert, 3)
        self.assertEqual(decision.clients[0].raw_epochs, 1)
        self.assertAlmostEqual(decision.clients[0].ct, 1.9)

    def test_integer_boundaries_allow_only_numerical_noise(self):
        exact = decide_epochs({0: ClientEstimate(0.1, 0.9, 0)}, FedEffSettings(1, 1))
        self.assertEqual((exact.ert, exact.clients[0].raw_epochs), (1, 1))
        close = decide_epochs({0: ClientEstimate(0.1, math.nextafter(0.9, math.inf), 0)}, FedEffSettings(1, 1))
        self.assertEqual((close.ert, close.clients[0].raw_epochs), (1, 1))
        clearly_above = decide_epochs({0: ClientEstimate(0.1, 0.900000001, 0)}, FedEffSettings(1, 1))
        self.assertEqual(clearly_above.ert, 2)
        clearly_below = decide_epochs({
            0: ClientEstimate(0.1, 0.900000001, 0), 1: ClientEstimate(0.1, 0, 0),
        }, FedEffSettings(1, 1))
        self.assertEqual(clearly_below.clients[0].raw_epochs, 0)
        tiny = decide_epochs({0: ClientEstimate(0.1, 0, 0)}, FedEffSettings(1, 1e-322))
        self.assertGreater(tiny.ert_raw, 0)
        self.assertEqual(tiny.ert, 1)

    def test_table_7_reproduction_uses_floor_instead_of_table_8_values(self):
        timing = [
            (4.95,.36,.12), (2.52,.33,.24), (1.28,.33,.46), (1.54,.54,.47), (2.14,.60,.14),
            (3.40,.64,.43), (3.90,.27,.26), (3.55,.52,.22), (2.89,.32,.22), (1.33,.63,.42),
        ]
        decision = decide_epochs({i: ClientEstimate(*values) for i, values in enumerate(timing)}, FedEffSettings(10, .5))
        self.assertAlmostEqual(decision.mean_sigma, 2.750)
        self.assertAlmostEqual(decision.mean_beta, .454)
        self.assertAlmostEqual(decision.mean_delta, .298)
        self.assertAlmostEqual(decision.ert_raw, 14.502)
        self.assertEqual(decision.ert, 15)
        self.assertEqual([row.raw_epochs for row in decision.clients], [2,5,11,9,6,4,3,4,5,10])

    def test_baseline_and_optional_cap_are_independent(self):
        estimates = {0: ClientEstimate(0.2, 1, 1), 1: ClientEstimate(1, 1, 1)}
        default = decide_epochs(estimates, FedEffSettings(5, 1))
        capped = decide_epochs(estimates, FedEffSettings(5, 1, 2))
        self.assertEqual(default.ert, capped.ert)
        self.assertEqual([row.raw_epochs for row in default.clients], [row.raw_epochs for row in capped.clients])
        self.assertGreater(default.clients[0].assigned_epochs, 5)
        self.assertEqual(capped.clients[0].assigned_epochs, 2)

    def test_infeasible_clients_keep_zero_and_negative_epochs(self):
        result = decide_epochs(
            {0: ClientEstimate(1, 0, 0), 1: ClientEstimate(4, 5, 0), 2: ClientEstimate(1, 12, 0)},
            FedEffSettings(1, .1),
        )
        self.assertEqual(result.ert, 6)
        self.assertEqual(result.t_feasible, 13)
        self.assertEqual(result.infeasible_clients, (1, 2))
        self.assertEqual([x.raw_epochs for x in result.clients], [6, 0, -6])
        self.assertIsNone(result.clients[1].assigned_epochs)
        self.assertIsNone(result.clients[2].assigned_epochs)

    def test_strong_heterogeneity_has_no_whole_round_timing(self):
        config = load_config(CONFIGS / "stage4" / "b_heterogeneous.yaml")
        result = analyze_resources("strong", config["simulation"], [320] * 3, 32, 44_734_408, FedEffSettings(5, .5, 5))
        self.assertTrue(any(row["communication_exceeds_ert"] and row["negative_ct"] for row in result))
        self.assertTrue(any(row["raw_epochs"] < 0 for row in result))
        self.assertTrue(all(not row["plan_feasible"] and row["predicted_round_time"] is None for row in result))


def _scenario(name):
    return load_config(CONFIGS / "stage5b" / name)


def _csv(run, name):
    with (run / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class FedEffClosedLoopTests(unittest.TestCase):
    def _small(self, name):
        config = _scenario(name)
        config["data"].update(name="synthetic", train_subset=15, validation_subset=10)
        config["training"].update(device="cpu", batch_size=2)
        resources = config["simulation"]["resources"]
        resources["reference_seconds_per_step"] = 0.1
        resources["uplink_mbps"].update(client0=10, client1=3.5, client2=4, raised=7)
        resources["downlink_mbps"].update(client0=20, client1=20, client2=20)
        return config

    def _run(self, config, directory):
        config["logging"]["output_root"] = directory
        step = torch.optim.SGD.step
        with (
            patch("base_station_fl.experiment.cifar_resnet18", side_effect=lambda: nn.Sequential(nn.Flatten(), nn.Linear(3072, 10))),
            patch("base_station_fl.experiment._git_metadata", return_value={"git_commit": "test", "git_dirty": False}),
            patch.object(torch.optim.SGD, "step", autospec=True, side_effect=step) as counted,
        ):
            run = run_experiment(config, logging.getLogger("test.fedeff"))
        return run, counted.call_count

    def test_initialization_and_static_plan_are_real_and_match_e1_start(self):
        with tempfile.TemporaryDirectory() as directory:
            eff, actual_calls = self._run(self._small("fedeff_static.yaml"), directory)
            avg, _ = self._run(self._small("fedavg_e1.yaml"), directory)
            eff_info = json.loads((eff / "metadata.json").read_text(encoding="utf-8"))
            avg_info = json.loads((avg / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(eff_info["w_seed_sha256"], avg_info["initial_model_sha256"])
            self.assertEqual(eff_info["gw0_sha256"], avg_info["first_round_model_sha256"])
            self.assertNotEqual(eff_info["gw0_sha256"], eff_info["w_seed_sha256"])
            self.assertEqual(eff_info["split_sha256"], avg_info["split_sha256"])
            rounds, clients = _csv(eff, "rounds.csv"), _csv(eff, "clients.csv")
            trace = _csv(eff, "scheduler_decisions.csv")

        self.assertEqual([int(row["executed_epochs"]) for row in clients], [1,1,1] + [5,4,2] * 3)
        self.assertEqual([int(row["local_steps"]) for row in clients], [3,3,3] + [15,12,6] * 3)
        self.assertEqual(sum(int(row["local_steps"]) for row in clients), actual_calls)
        self.assertEqual([int(round_["plan_version"]) for round_ in rounds], [0,1,1,1])
        self.assertEqual([r["decision_recomputed"] for r in rounds], ["True","False","False","False"])
        bytes_per_round = 6 * eff_info["model_payload"]["total_bytes"]
        self.assertEqual([int(r["total_communication_bytes"]) for r in rounds], [bytes_per_round] * 4)
        self.assertEqual(int(rounds[-1]["cumulative_communication_bytes"]), 4 * bytes_per_round)
        initial = [row for row in trace if row["event"] == "initial_plan"]
        self.assertEqual({row["round"] for row in initial}, {"2"})
        self.assertEqual({row["plan_issued_ns"] for row in initial}, {rounds[1]["plan_issued_ns"]})
        self.assertGreater(float(rounds[0]["initialization_wall_seconds"]), 0)
        self.assertTrue(all(float(row["real_round_wall_time"]) != float(row["simulated_round_time"]) for row in rounds))

    def test_dynamic_snapshot_changes_actual_sgd_before_round_three(self):
        with tempfile.TemporaryDirectory() as directory:
            run, calls = self._run(self._small("fedeff_dynamic.yaml"), directory)
            rounds, clients = _csv(run, "rounds.csv"), _csv(run, "clients.csv")
            trace = _csv(run, "scheduler_decisions.csv")

        self.assertEqual([int(r["resource_version"]) for r in rounds], [1,1,2,2])
        self.assertEqual([int(r["plan_version"]) for r in rounds], [0,1,2,2])
        self.assertEqual([int(row["executed_epochs"]) for row in clients], [1,1,1,5,4,2,5,5,2,5,5,2])
        self.assertEqual(sum(int(row["local_steps"]) for row in clients), calls)
        changed = [row for row in clients if row["client_id"] == "1"]
        self.assertEqual([int(row["local_steps"]) for row in changed], [3,12,15,15])
        for row in changed:
            self.assertAlmostEqual(float(row["beta"]), float(row["upload_time"]))
            self.assertAlmostEqual(float(row["delta"]), float(row["download_time"]))
        dispatch = {(row["round"], row["client_id"]): row for row in trace if row["event"] == "dispatch"}
        for row in (row for row in trace if row["event"] == "execution"):
            before = dispatch[(row["round"], row["client_id"])]
            for field in ("resource_version", "plan_version", "assigned_epochs"):
                self.assertEqual(before[field], row[field])
            self.assertLess(int(before["dispatch_issued_ns"]), int(row["training_started_ns"]))

    def test_static_rejects_resource_change_before_sgd(self):
        config = self._small("fedeff_dynamic.yaml")
        config["fedeff"]["mode"] = "static"
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "invalidated.*round 3"):
                self._run(config, directory)
            run = next((Path(directory) / "logs").iterdir())
            self.assertEqual(len(_csv(run, "rounds.csv")), 2)

    def test_training_rejects_outage_before_datasets_or_sgd(self):
        config = self._small("fedeff_dynamic.yaml")
        config["simulation"]["events"] = [{"round": 3, "client_id": 1, "uplink_available": False}]
        with patch("base_station_fl.experiment._data") as data:
            with self.assertRaisesRegex(ValueError, "online links"):
                run_experiment(config, logging.getLogger("test.fedeff"))
        data.assert_not_called()

    def test_snapshot_and_single_ledger_guard(self):
        config = self._small("fedeff_static.yaml")
        provider = ResourceProvider(config["simulation"], 3, 4, require_online=True)
        loop = ResourceTraining(provider, 122920, 0.05, [5] * 3, 2, [1] * 3)
        plan = loop.prepare(1)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            loop.prepare(1)
        stats = {i: LocalStats(1, 3, 5, 5, 2.5, .1) for i in range(3)}
        self.assertIs(plan.snapshot, provider.for_round(1))
        first, _ = loop.account(plan, stats, real_round_wall_time=0.6)
        self.assertEqual(first.cumulative_communication_bytes, 6 * 122920)
        self.assertEqual(first.real_round_wall_time, 0.6)
        with self.assertRaisesRegex(ValueError, "twice"):
            loop.account(plan, stats, real_round_wall_time=0.6)
