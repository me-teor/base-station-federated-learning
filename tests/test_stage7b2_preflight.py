"""Stage 7B-2 preflight uses synthetic state and RNG draws, with no training."""

import csv
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import pickle
import random
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch.utils.data import Subset, TensorDataset

from base_station_fl.monitoring_diagnostic import _loader, _shared_epoch_orders
from base_station_fl.stage7b2_pf import Opportunity, OpportunityStore, select_endpoint
from base_station_fl.stage7b2_rng import capture_rng, restore_rng


def digest(label):
    return sha256(label.encode()).hexdigest()


def commit_input(opportunity_id=1):
    return Opportunity(opportunity_id, "aggregated", digest(str(opportunity_id - 1)), digest(str(opportunity_id)),
                       digest("resource"), True, 200, 180, 200)


def export_roundtrip(rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    return list(csv.DictReader(io.StringIO(buffer.getvalue())))


class EndpointTests(unittest.TestCase):
    def fixture(self):
        return [
            {"opportunity_id": 1, "status": "aggregated", "time": 700, "global_model_version": 1,
             "global_state_sha256": digest("1"), "accuracy": .32},
            {"opportunity_id": 2, "status": "aggregated", "time": 1485, "global_model_version": 2,
             "global_state_sha256": digest("2"), "accuracy": .41},
            {"opportunity_id": 3, "status": "skipped", "time": 1500, "global_model_version": 2,
             "global_state_sha256": digest("2"), "accuracy": .41},
            {"opportunity_id": 4, "status": "aggregated", "time": 1522, "global_model_version": 3,
             "global_state_sha256": digest("3"), "accuracy": .47},
        ]

    def test_csv_status_is_separate_from_aggregated(self):
        observed = select_endpoint(self.fixture(), axis="time", target=1500, verified_checkpoints={2: digest("2"), 3: digest("3")})
        self.assertEqual(observed["observation"]["accuracy"], .41)
        self.assertEqual(observed["observation"]["global_model_version"], 2)
        output, = export_roundtrip([{"endpoint_status": observed["endpoint_status"], "opportunity_status": observed["opportunity_status"]}])
        self.assertEqual(output, {"endpoint_status": "observed", "opportunity_status": "aggregated"})

    def test_exact_boundary_uses_current_verified_model(self):
        rows = self.fixture()
        rows[1]["time"] = 1500
        row = select_endpoint(rows, axis="time", target=1500, verified_checkpoints={2: digest("2")})
        self.assertEqual(row["observation"]["opportunity_id"], 2)

    def test_does_not_extrapolate_unobserved_horizon(self):
        row = select_endpoint(self.fixture()[:2], axis="time", target=1500, verified_checkpoints={2: digest("2")})
        self.assertEqual(row["endpoint_status"], "outside_observed_support")
        self.assertNotIn("observation", row)

    def test_budget_outside_all_complete_models(self):
        row = select_endpoint(self.fixture()[3:], axis="time", target=1500, verified_checkpoints={3: digest("3")})
        self.assertEqual(row["endpoint_status"], "missing_complete_aggregation")
        self.assertNotIn("observation", row)

    def test_wrong_checkpoint_cannot_be_replaced_by_outside_version(self):
        row = select_endpoint(self.fixture(), axis="time", target=1500, verified_checkpoints={2: digest("wrong"),3: digest("3")})
        self.assertEqual(row["endpoint_status"], "missing_verified_checkpoint")
        self.assertEqual(row["expected_model_version"], 2)
        self.assertNotIn("observation", row)

    def test_rejects_nonmonotonic_and_duplicate_rows(self):
        rows = self.fixture()
        for bad in (rows[::-1], rows[:2] + rows[1:], [{**rows[0], "time": float("nan")}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                select_endpoint(bad, axis="time", target=1500, verified_checkpoints={})


class DurabilityTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.database = Path(temporary.name) / "audit.sqlite3"
        self.store = OpportunityStore(self.database, digest("run"), digest("0"))

    def _crash(self, phase, persisted):
        self.store.commit(commit_input(), b"synthetic checkpoint 1")
        script = """
import os, sys
from pathlib import Path
from base_station_fl.stage7b2_pf import Opportunity, OpportunityStore
db, run, first, one, two, resource, phase = sys.argv[1:]
store = OpportunityStore(Path(db), run, first)
def fault(label):
    if label == phase:
        os._exit(77)
store.commit(Opportunity(2, "aggregated", one, two, resource, True, 200, 180, 200),
             b"synthetic checkpoint 2", fault=fault)
"""
        crashed = subprocess.run([sys.executable, "-B", "-c", script, str(self.database), digest("run"),
                                  digest("0"), digest("1"), digest("2"), digest("resource"), phase],
                                 capture_output=True, timeout=30)
        self.assertEqual(crashed.returncode, 77, crashed.stderr)
        recovered = OpportunityStore(self.database, digest("run"), digest("0"))
        self.assertEqual((recovered.lookup(2) is not None), persisted)
        row, state = recovered.resume_latest()
        self.assertEqual(row["global_model_version"], 2 if persisted else 1)
        self.assertEqual(state, b"synthetic checkpoint 2" if persisted else b"synthetic checkpoint 1")
        self.assertEqual(recovered.commit(commit_input(2), b"synthetic checkpoint 2"), not persisted)
        self.assertFalse(recovered.commit(commit_input(2), b"synthetic checkpoint 2"))
        self.assertEqual([r["opportunity_id"] for r in recovered.records()], [1, 2])
        csv_rows = export_roundtrip(recovered.communication_records())
        self.assertEqual([int(r["cumulative_bytes"]) for r in csv_rows], [200, 400])
        self.assertEqual([int(r["aggregation_count"]) for r in csv_rows], [1, 2])

    def test_exit_before_commit(self):
        self._crash("before_commit", False)

    def test_exit_during_checkpoint_insert(self):
        self._crash("during_checkpoint", False)

    def test_exit_after_commit_before_completion(self):
        self._crash("after_commit", True)

    def test_repeated_reads_and_conflicting_replay(self):
        self.assertTrue(self.store.commit(commit_input(), b"model and RNG"))
        self.assertEqual(self.store.lookup(1), self.store.lookup(1))
        self.assertFalse(self.store.commit(commit_input(), b"model and RNG"))
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            self.store.commit(commit_input(), b"changed envelope")
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            self.store.commit(replace(commit_input(), delivered_bytes=170), b"model and RNG")
        self.assertEqual(self.store.communication_records()[0]["cumulative_bytes"], 200)

    def test_skips_and_failures_do_not_advance_model(self):
        skipped = Opportunity(1, "skipped", digest("0"), digest("0"), digest("resource"), False, 0, 0, 0)
        failed = Opportunity(2, "aggregation_failed", digest("0"), digest("0"), digest("resource"), True, 200, 180, 200)
        for op in (skipped, failed):
            self.store.commit(op, b"unchanged model with progressed opportunity state")
        events = self.store.records()
        comm = self.store.communication_records()
        self.assertEqual([x["communication_round"] for x in comm], [0, 1])
        self.assertEqual([x["global_model_version"] for x in events], [0, 0])
        self.assertEqual([x["cumulative_bytes"] for x in comm], [0, 200])

    def test_store_rejects_gap_chain_mismatch_and_foreign_identity(self):
        with self.assertRaisesRegex(ValueError, "sequence or model chain"):
            self.store.commit(commit_input(2), b"gap")
        with self.assertRaisesRegex(ValueError, "sequence or model chain"):
            self.store.commit(replace(commit_input(), start_model_sha256=digest("wrong")), b"bad start")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            OpportunityStore(self.database, digest("another run"), digest("0"))
        self.assertEqual(self.store.records(), [])

    def test_fails_closed_on_corrupted_checkpoint(self):
        self.store.commit(commit_input(), b"checkpoint")
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("UPDATE checkpoint_parts SET data=? WHERE ordinal=1", (b"x",))
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.store.resume_latest()


MANIFEST = {"seed": 7211, "next_opportunity": 41, "client": 6, "epoch_order": "seed+131*opportunity+client",
            "loader_workers": 0, "loader_generator_seed": 0}


def streams():
    return {"python_streams": {"custom": random.Random(31)}, "numpy_streams": {"partition": np.random.default_rng(32)},
            "torch_streams": {"sampler": torch.Generator().manual_seed(33)}}


def draw(named, cuda=False):
    draw_values = {
        "python": [random.random(), named["python_streams"]["custom"].random()],
        "numpy": [float(np.random.random()), float(named["numpy_streams"]["partition"].random())],
        "cpu": [torch.rand(5).tolist(), torch.rand(5, generator=named["torch_streams"]["sampler"]).tolist()],
        "cuda": [torch.rand(5, device=f"cuda:{i}").cpu().tolist() for i in range(torch.cuda.device_count())] if cuda else [],
    }
    data = TensorDataset(torch.arange(500))
    order_seed = MANIFEST["seed"] + 131 * MANIFEST["next_opportunity"] + MANIFEST["client"]
    orders = _shared_epoch_orders(500, 3, order_seed)
    draw_values["batch_order"] = [sha256(np.asarray([int(x) for (batch,) in
                                _loader(Subset(data, order), 32, torch.device("cpu")) for x in batch], dtype="<i8").tobytes()).hexdigest()
                                for order in orders]
    return draw_values


class RNGTests(unittest.TestCase):
    def test_cpu_rng_and_sampler_replay_in_fresh_process(self):
        test_directory = Path(__file__).resolve().parent
        script = """
import json, pickle, sys
from pathlib import Path
from test_stage7b2_preflight import MANIFEST, draw, streams, restore_rng
named = streams()
with Path(sys.argv[1]).open("rb") as source:
    state = pickle.load(source)
import torch
runtime = state["runtime"]
torch.set_num_threads(runtime["num_threads"])
torch.use_deterministic_algorithms(runtime["deterministic"], warn_only=runtime["deterministic_warn_only"])
torch.backends.cudnn.deterministic = runtime["cudnn_deterministic"]
torch.backends.cudnn.benchmark = runtime["cudnn_benchmark"]
torch.backends.cudnn.allow_tf32 = runtime["cudnn_tf32"]
torch.set_float32_matmul_precision(runtime["float32_matmul_precision"])
torch.backends.cuda.matmul.allow_tf32 = runtime["matmul_tf32"]
restore_rng(state, stream_manifest=MANIFEST, **named)
print(json.dumps([draw(named), draw(named)]))
"""
        named = streams()
        draw(named)
        snapshot = capture_rng(include_cuda=False, stream_manifest=MANIFEST, **named)
        expected = [draw(named), draw(named)]
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "synthetic_rng.pkl"
            with path.open("xb") as output:
                pickle.dump(snapshot, output)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(test_directory) + os.pathsep + env.get("PYTHONPATH", "")
            child = subprocess.run([sys.executable, "-B", "-c", script, str(path)], capture_output=True, env=env, timeout=45)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(json.loads(child.stdout), expected)

    def test_named_streams_and_manifest_are_checked_before_restore(self):
        named = streams()
        snapshot = capture_rng(include_cuda=False, stream_manifest=MANIFEST, **named)
        with self.assertRaisesRegex(ValueError, "sampler manifest"):
            restore_rng(snapshot, stream_manifest={**MANIFEST, "next_opportunity": 42}, **named)
        with self.assertRaisesRegex(ValueError, "registry"):
            restore_rng(snapshot, stream_manifest=MANIFEST, **{**named, "numpy_streams": {}})

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_rng_state_for_each_cuda_device(self):
        named = streams()
        snapshot = capture_rng(include_cuda=True, stream_manifest=MANIFEST, **named)
        expected = [draw(named, cuda=True), draw(named, cuda=True)]
        restore_rng(snapshot, stream_manifest=MANIFEST, **named)
        self.assertEqual(len(snapshot["cuda_all"]), torch.cuda.device_count())
        self.assertEqual([draw(named, cuda=True), draw(named, cuda=True)], expected)
