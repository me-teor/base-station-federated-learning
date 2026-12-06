"""PF2 integration, storage faults and true synthetic process restarts."""

from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import torch

from base_station_fl.stage7b2_pf import Opportunity
from base_station_fl.stage7b2_runtime import (
    MIB, RetainedOpportunityStore, StorageGate, publish_views, read_published_generation,
)
from base_station_fl.stage7b2_synthetic import compare_cuda_processes, invoke_worker, synthetic_policy


def digest(label):
    return sha256(str(label).encode()).hexdigest()


def opportunity(number, *, state=None, end=None, status="aggregated"):
    return Opportunity(number,status,digest(number-1 if state is None else state),digest(number if end is None else end),
                       digest("fixture"),status!="skipped",0 if status=="skipped" else 200,
                       0 if status=="skipped" else 180,0 if status=="skipped" else 200)


def push(store, number, payload=None, trace=None):
    payload = payload if payload is not None else str(number).encode()*8192
    return store.commit(opportunity(number),payload,simulated_seconds=number*2.0,trace=trace or {"fixture":number})


class RunnerIntegrationTests(unittest.TestCase):
    def _crash_at(self, phase, persisted):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            initial = invoke_worker(root,"cpu",1)
            self.assertEqual(initial.returncode,0,initial.stderr)
            crashed = invoke_worker(root,"cpu",2,fault_at=2,phase=phase)
            self.assertEqual(crashed.returncode,77,crashed.stderr)
            self.assertEqual(read_published_generation(root)[0]["opportunity_id"],1)
            resumed = invoke_worker(root,"cpu",3)
            self.assertEqual(resumed.returncode,0,resumed.stderr)
            progress,events,communication = read_published_generation(root)
            result = json.loads(resumed.stdout)
            self.assertEqual(result["restored_from_opportunity"],2 if persisted else 1)
            self.assertEqual(result["executed_opportunities"],[3] if persisted else [2,3])
            self.assertEqual([r["opportunity_id"] for r in events],[1,2,3])
            self.assertEqual([r["global_model_version"] for r in events],[1,2,3])
            self.assertEqual([int(r["cumulative_bytes"]) for r in communication],[200,400,600])
            self.assertEqual(progress["global_model_version"],3)
            for before,after in zip(events,events[1:]):
                self.assertEqual(before["model_sha256"],after["start_model_sha256"])

    def test_runner_crash_during_checkpoint(self):
        self._crash_at("during_checkpoint",False)

    def test_runner_crash_before_commit(self):
        self._crash_at("before_commit",False)

    def test_runner_crash_after_commit(self):
        self._crash_at("after_commit",True)


class StorageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder/"fixture.sqlite3"

    def store(self, policy=None, available=None):
        return RetainedOpportunityStore(self.path,digest("run"),digest(0),policy or synthetic_policy(),available=available)

    def test_rotation_keeps_two_slots_pins_and_every_event(self):
        store = self.store()
        peaks = []
        for number in range(1,10):
            self.assertTrue(push(store,number))
            peaks.append(store.last_commit_sizes["wal_bytes"])
            self.assertEqual(store.sizes()["wal_bytes"],0)
        self.assertTrue(any(peaks))
        ids,pins = store.retained()
        self.assertEqual(ids,[1,2,8,9])
        self.assertEqual(pins,{"bytes:350":1,"op:2":2,"time:3":1})
        self.assertEqual(len(store.snapshot()),9)
        self.assertEqual(store.read_checkpoint(8)[0]["global_model_version"],8)
        self.assertEqual(store.resume_latest()[0]["global_model_version"],9)
        self.assertIsNone(store.read_checkpoint(3))
        self.assertFalse(push(store,3))
        point = store.registered_endpoint("simulated_seconds",3)
        self.assertEqual((point["endpoint_status"],point["observation"]["opportunity_id"]),("observed",1))
        self.assertEqual(point["checkpoint_sha256"],store.read_checkpoint(1)[0]["checkpoint_sha256"])

    def test_crossing_after_multiple_skips_keeps_last_complete_checkpoint(self):
        store = self.store(replace(synthetic_policy(),time_targets=(11,),byte_targets=(),boundary_opportunities=()))
        push(store,1)
        for number in range(2,7):
            store.commit(opportunity(number,state=1,end=1,status="skipped"),b"same model with next cursor",
                         simulated_seconds=number*2.0,trace={})
        self.assertEqual(store.retained(),([1,5,6],{"time:11":1}))
        self.assertEqual(store.read_checkpoint(1)[0]["global_model_version"],1)

    def test_same_commit_id_cannot_change_payload_or_trace(self):
        store = self.store()
        push(store,1)
        self.assertFalse(push(store,1))
        with self.assertRaisesRegex(ValueError,"Conflicting duplicate opportunity details"):
            push(store,1,trace={"different":True})
        with self.assertRaisesRegex(ValueError,"Conflicting duplicate commit"):
            push(store,1,payload=b"different checkpoint")
        self.assertEqual(store.snapshot()[0]["cumulative_bytes"],200)

    def test_sqlite_full_from_real_page_quota_preserves_last_boundary(self):
        store = self.store(replace(synthetic_policy(),max_db_bytes=128*1024))
        push(store,1)
        with self.assertRaisesRegex(StorageGate,"SQLITE_FULL") as caught:
            push(store,2,payload=b"f"*(512*1024))
        self.assertIsInstance(caught.exception.__cause__,sqlite3.OperationalError)
        self.assertIsNone(store.lookup(2))
        self.assertEqual(store.resume_latest()[0]["opportunity_id"],1)
        self.assertTrue(push(store,2))

    def test_free_space_gate_stops_before_new_commit(self):
        allowance = [64*MIB+16*MIB+16*MIB]
        store = self.store(available=lambda _:allowance[0])
        push(store,1)
        allowance[0] = 1
        with self.assertRaisesRegex(StorageGate,"Free space"):
            push(store,2)
        self.assertIsNone(store.lookup(2))
        self.assertEqual(store.resume_latest()[0]["opportunity_id"],1)

    def test_corruption_fails_closed_and_previous_slot_is_verified(self):
        store = self.store()
        push(store,1)
        push(store,2)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE checkpoint_parts SET data=? WHERE id=2 AND ordinal=1",(b"corruption",))
        with self.assertRaisesRegex(ValueError,"integrity"):
            store.resume_latest()
        with self.assertRaisesRegex(ValueError,"SHA-256"):
            store.read_checkpoint(2)
        self.assertEqual(store.read_checkpoint(1)[0]["global_model_version"],1)
        self.assertEqual(store.snapshot()[-1]["global_model_version"],2)

    def test_incomplete_atomic_export_is_detected_then_rebuilt(self):
        store = self.store()
        push(store,1)
        publish_views(store,self.folder)
        push(store,2)

        def fail_rename(phase):
            if phase=="replace_communication.csv":
                raise OSError("fixture rename interruption")

        with self.assertRaisesRegex(OSError,"rename interruption"):
            publish_views(store,self.folder,fault=fail_rename)
        self.assertEqual(json.loads((self.folder/"progress.json").read_bytes())["opportunity_id"],1)
        self.assertEqual(len(list(self.folder.glob(".communication.csv-*.pending"))),1)
        with self.assertRaisesRegex(ValueError,"generation is incomplete"):
            read_published_generation(self.folder)
        publish_views(store,self.folder)
        progress,events,counters = read_published_generation(self.folder)
        self.assertEqual([r["opportunity_id"] for r in events],[1,2])
        self.assertEqual(counters[-1]["cumulative_bytes"],"400")
        self.assertEqual(progress["opportunity_id"],2)

    def test_checkpoint_envelope_over_limit_is_rejected_before_commit(self):
        store = self.store()
        with self.assertRaisesRegex(StorageGate,"per-state allowance"):
            push(store,1,payload=b"x"*(MIB+1))
        self.assertEqual(store.snapshot(),[])


class CudaProcessTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_across_processes_with_optimizer_bn_rng_and_sampler(self):
        with tempfile.TemporaryDirectory() as temporary:
            evidence = compare_cuda_processes(Path(temporary))
        self.assertEqual(evidence["level"],"bitwise_synthetic",evidence["different_opportunities"])
        self.assertEqual(len(evidence["opportunities"]),4)
        self.assertEqual(sum(row["batches_checked"] for row in evidence["opportunities"]),16)
