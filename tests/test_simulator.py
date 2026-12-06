"""Verify transfer units, resource schedules, and the synchronous barrier."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from base_station_fl.models.resnet18 import cifar_resnet18
from base_station_fl.simulator.computation import ComputeProfile, Workload
from base_station_fl.simulator.network import Link, measure_model_payload, transfer_seconds
from base_station_fl.simulator.plotting import _round_caption
from base_station_fl.simulator.runner import _replay_trace, load_scenario
from base_station_fl.simulator.simulator import ClientResources, SynchronousSimulator

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def participant(up=8, down=8, steps=0, **link_options):
    return ClientResources(Link(up, down, **link_options), ComputeProfile(0.5)), Workload(steps)


class NetworkTests(unittest.TestCase):
    def test_decimal_mbps_conversion(self):
        self.assertEqual(transfer_seconds(1_000_000, 8), 1.0)
        self.assertEqual(transfer_seconds(1_000_000, 1), 8.0)

    def test_known_resnet_transfer_time(self):
        self.assertAlmostEqual(transfer_seconds(44_734_408, 10), 35.7875264, places=10)

    def test_directional_rates_and_fixed_latency(self):
        link = Link(uplink_mbps=8, downlink_mbps=16, fixed_latency_seconds=0.2)
        self.assertAlmostEqual(link.upload(1_000_000).seconds, 1.2)
        self.assertAlmostEqual(link.download(1_000_000).seconds, 0.7)
        self.assertEqual(link.upload(1_000_000).payload_bytes, 1_000_000)

    def test_actual_resnet_payload_and_dtype_changes(self):
        model = cifar_resnet18().float()
        payload = measure_model_payload(model)
        self.assertEqual(payload.parameter_bytes, 44_695_848)
        self.assertEqual(payload.floating_buffer_bytes, 38_400)
        self.assertEqual(payload.integer_buffer_bytes, 160)
        self.assertEqual(payload.total_bytes, 44_734_408)
        half = measure_model_payload(model.half())
        self.assertEqual(half.parameter_bytes, payload.parameter_bytes // 2)
        self.assertEqual(half.floating_buffer_bytes, payload.floating_buffer_bytes // 2)
        self.assertEqual(half.integer_buffer_bytes, payload.integer_buffer_bytes)

    def test_nonpersistent_buffer_is_excluded(self):
        model = nn.Linear(2, 1, bias=False)
        model.register_buffer("temporary", torch.zeros(5), persistent=False)
        self.assertEqual(measure_model_payload(model).total_bytes, 8)
        with self.assertRaisesRegex(ValueError, "positive"):
            measure_model_payload(nn.Identity())

    def test_rejects_invalid_payload_rate_and_latency(self):
        for rate in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "Mbps"):
                Link(rate, 10)
        for size in (0, -1, 2.5, True):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "payload"):
                transfer_seconds(size, 10)
        for options in ({"fixed_latency_seconds": -0.1}, {"failure_timeout_seconds": -1}):
            with self.assertRaisesRegex(ValueError, "latency"):
                Link(10, 10, **options)


class ComputationTests(unittest.TestCase):
    def test_actual_steps_speed_load_and_monitoring_are_separate(self):
        work = Workload(20, reference_monitoring_seconds=0.4, real_compute_time=3.0)
        self.assertEqual(ComputeProfile(0.1).estimate(work), (2.0, 0.4))
        self.assertEqual(ComputeProfile(0.1, 4).estimate(work), (0.5, 0.1))
        self.assertEqual(ComputeProfile(0.1, 4, 2).estimate(work), (1.0, 0.2))

    def test_invalid_computation_inputs(self):
        for invalid in (-1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "steps"):
                Workload(invalid)
        for invalid in (-1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "Reference"):
                ComputeProfile(invalid)
        with self.assertRaisesRegex(ValueError, "load factor"):
            ComputeProfile(0.1, load_factor=0.5)
        with self.assertRaisesRegex(ValueError, "part of"):
            Workload(1, 0.2, real_compute_time=0.1)


class SynchronizationTests(unittest.TestCase):
    def test_slowest_path_and_waiting_time(self):
        simulator = SynchronousSimulator(1_000_000, 0.25)
        summary, clients = simulator.run_round(1, {
            0: participant(up=8, down=16, steps=2),
            1: participant(up=4, down=8, steps=4),
            2: participant(up=16, down=32, steps=1),
        })
        self.assertEqual([c.upload_time for c in clients], [1.0, 2.0, 0.5])
        self.assertEqual([c.download_time for c in clients], [0.5, 1.0, 0.25])
        self.assertEqual([c.completion_time for c in clients], [2.5, 5.0, 1.25])
        self.assertEqual(summary.simulated_round_time, 5.25)
        self.assertEqual(summary.straggler_client_id, 1)
        self.assertEqual([c.waiting_time for c in clients], [2.5, 0.0, 3.75])
        self.assertAlmostEqual(summary.average_waiting_time, 6.25 / 3)
        self.assertEqual(summary.maximum_waiting_time, 3.75)

    def test_identical_parallel_links_do_not_sum_path_times(self):
        simulator = SynchronousSimulator(1_000_000, 0.2)
        summary, clients = simulator.run_round(1, {i: participant() for i in range(3)})
        self.assertAlmostEqual(summary.simulated_round_time, 2.2)
        self.assertEqual(summary.average_waiting_time, 0)
        self.assertEqual(summary.maximum_waiting_time, 0)
        self.assertEqual(summary.straggler_client_id, 0)
        self.assertEqual(sum(c.completion_time for c in clients), 6.0)

    def test_directional_and_cumulative_bytes_follow_participation(self):
        simulator = SynchronousSimulator(1_000_000, 0.2)
        first, _ = simulator.run_round(1, {0: participant(), 2: participant()})
        second, _ = simulator.run_round(2, {1: participant()})
        third, clients = simulator.run_round(3, {})
        self.assertEqual((first.total_upload_bytes, first.total_download_bytes), (2_000_000, 2_000_000))
        self.assertEqual(first.total_communication_bytes, 4_000_000)
        self.assertEqual(second.successful_uploads, 1)
        self.assertEqual(second.successful_downloads, 1)
        self.assertEqual(third.cumulative_upload_bytes, 3_000_000)
        self.assertEqual(third.cumulative_download_bytes, 3_000_000)
        self.assertEqual(third.cumulative_communication_bytes, 6_000_000)
        self.assertEqual(third.simulated_round_time, 0)
        self.assertIsNone(third.straggler_client_id)
        self.assertFalse(clients)

    def test_upload_failure_and_recovery_preserve_delivered_download(self):
        simulator = SynchronousSimulator(1_000_000, 0.25)
        interrupted = participant(steps=4, uplink_available=False, failure_timeout_seconds=3)
        failed, (client,) = simulator.run_round(1, {0: interrupted})
        self.assertEqual((failed.successful_uploads, failed.failed_uploads), (0, 1))
        self.assertEqual(failed.successful_downloads, 1)
        self.assertEqual(failed.total_upload_bytes, 0)
        self.assertEqual(failed.total_download_bytes, 1_000_000)
        self.assertEqual(client.upload_status, "failed")
        self.assertEqual(client.local_steps, 4)
        self.assertEqual(failed.simulated_round_time, 6)
        self.assertEqual(failed.aggregation_time, 0)
        recovered, _ = simulator.run_round(2, {0: participant(steps=4)})
        self.assertEqual(recovered.successful_uploads, 1)
        self.assertEqual(recovered.cumulative_communication_bytes, 3_000_000)

    def test_download_failure_never_attempts_upload(self):
        simulator = SynchronousSimulator(1_000_000, 0.25)
        interrupted = participant(steps=4, downlink_available=False, failure_timeout_seconds=6)
        failed, clients = simulator.run_round(1, {0: interrupted, 1: participant()})
        self.assertEqual(failed.failed_downloads, 1)
        self.assertEqual(failed.failed_uploads, 0)
        self.assertEqual(failed.successful_uploads, 1)
        self.assertEqual(failed.total_communication_bytes, 2_000_000)
        self.assertEqual(failed.straggler_client_id, 0)
        self.assertEqual(failed.simulated_round_time, 6.25)
        self.assertEqual(clients[0].upload_status, "not_attempted")
        self.assertEqual(clients[0].requested_local_steps, 4)
        self.assertEqual(clients[0].local_steps, 0)
        self.assertEqual(clients[0].computation_time, 0)
        self.assertEqual(clients[1].waiting_time, 4)

    def test_real_time_is_passed_through_independently(self):
        simulator = SynchronousSimulator(1_000_000, 0.25)
        resources, _ = participant()
        summary, (client,) = simulator.run_round(
            1, {0: (resources, Workload(2, 0.25, 31.0))}, real_round_wall_time=59.0,
        )
        self.assertEqual(client.real_compute_time, 31.0)
        self.assertEqual(client.computation_time, 1.25)
        self.assertEqual(summary.real_round_wall_time, 59.0)
        self.assertEqual(summary.simulated_round_time, 3.5)

    def test_rejects_invalid_round_or_time_without_updating_counters(self):
        with self.assertRaisesRegex(ValueError, "Aggregation time"):
            SynchronousSimulator(1_000_000, -1)
        simulator = SynchronousSimulator(1_000_000, 0.25)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            simulator.run_round(2, {})
        with self.assertRaisesRegex(ValueError, "Real round"):
            simulator.run_round(1, {}, real_round_wall_time=-1)
        result, _ = simulator.run_round(1, {0: participant()})
        self.assertEqual(result.cumulative_communication_bytes, 2_000_000)


class ScenarioTests(unittest.TestCase):
    def test_dynamic_events_apply_inclusive_and_persist(self):
        scenario = load_scenario(CONFIGS / "dynamic_network.yaml")
        simulator = SynchronousSimulator(scenario.payload.total_bytes, 0.05)
        profiles = {}
        traces = {}
        for number, workload in scenario.workloads.items():
            profiles = scenario.snapshots.get(number, profiles)
            traces[number] = simulator.run_round(number, {i: (profiles[i], w) for i, w in workload.items()})
        self.assertEqual([traces[r][1][0].uplink_rate_mbps for r in (29, 30, 59, 60)], [20, 5, 5, 20])
        self.assertEqual([traces[r][1][0].load_factor for r in (34, 35, 54, 55)], [1, 2, 2, 1])
        self.assertEqual([traces[r][0].failed_uploads for r in (44, 45, 46)], [0, 1, 0])
        self.assertEqual([traces[r][0].failed_downloads for r in (46, 47, 48)], [0, 1, 0])
        self.assertEqual([traces[r][0].selected_clients for r in (49, 50, 51)], [10, 9, 10])

    def test_f_scenario_plot_labels_match_bandwidth_events(self):
        scenario = load_scenario(CONFIGS / "stage4" / "f_bandwidth_recovery.yaml")
        settings = scenario.config["simulation"]
        labels = {str(number): label for number, label in settings["plot_round_labels"].items()}
        self.assertEqual(settings["representative_round"], 30)
        self.assertEqual(_round_caption(30, labels), "R30: Bandwidth drop")
        self.assertEqual(_round_caption(60, labels), "R60: Bandwidth recovery")
        self.assertEqual(
            [scenario.snapshots[round_number][0].link.uplink_mbps for round_number in (1, 30, 60)],
            [10, 5, 10],
        )

    def test_replay_reads_actual_steps_and_times_from_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "metadata.json").write_text(
                json.dumps({"status": "completed", "rounds": 1, "seed": 42}), encoding="utf-8",
            )
            tables = {
                "clients.csv": [
                    ["round", "client_id", "local_steps", "compute_time", "actual_monitoring_overhead",
                     "model_payload_bytes"],
                    [1, 0, 5, 1.1, 0.2, 64],
                ],
                "rounds.csv": [
                    ["round", "round_wall_time", "model_payload_bytes", "participating_clients"], [1, 2, 64, 1],
                ],
            }
            for name, rows in tables.items():
                with (path / name).open("w", newline="", encoding="utf-8") as stream:
                    csv.writer(stream).writerows(rows)
            workloads, real_rounds, provenance = _replay_trace(path, 2, 1, 64)
            self.assertEqual(workloads[1][0], Workload(5, 0.2, 1.1))
            self.assertEqual(real_rounds[1], 2.0)
            self.assertEqual(len(provenance["clients.csv_sha256"]), 64)
            with self.assertRaisesRegex(ValueError, "different model payload"):
                _replay_trace(path, 1, 1, 128)
