"""IID release gate, evaluation isolation and SQLite direct endpoint regression tests."""

from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from base_station_fl import stage7b2_release as legacy
from base_station_fl import stage7b3b_release as release
from base_station_fl import stage7b3b_runtime as runtime
from base_station_fl.experiment import _hash_state
from base_station_fl.stage7_preflight import _resource_provider
from base_station_fl.stage7b2_pf import Opportunity
from base_station_fl.stage7b2_runtime import RetainedOpportunityStore, StorageGate
from test_stage7b2_release_gate import released_plan_fixture


def digest(value):
    return sha256(value).hexdigest()


def plan(count=7, *, budget=14, feasible=tuple(range(10)), caps=5):
    config = SimpleNamespace(communication_budget_bytes=budget, accumulated_communication_bytes=0, shared_control_bytes=0)
    clients = tuple(SimpleNamespace(client_id=cid, num_training_samples=500, model_download_bytes=1,
                                   model_upload_bytes=1, exclusive_control_bytes=0, online=True,
                                   uplink_available=True, downlink_available=True) for cid in range(10))
    decision = SimpleNamespace(selected_client_ids=tuple(range(count)), feasible_client_ids=feasible,
                               total_reserved_bytes=2 * count, per_client_epoch_cap={cid: caps for cid in range(10)})
    return SimpleNamespace(snapshot=SimpleNamespace(config=config, clients=clients), decision=decision,
                           global_model_version=0)


class ReleaseContractTests(unittest.TestCase):
    def test_scope_order_and_cross_stage_refusal(self):
        scope = release.reviewed_scope()
        release.verify_scope(scope)
        self.assertEqual(len(scope["matrix"]), 10)
        for change in ("wrong_phase", "missing", "repeat", "order", "extra_arm", "budget", "wrong_scenario", "bool"):
            with self.subTest(change=change):
                changed = deepcopy(scope)
                if change == "wrong_phase":
                    changed["partition"] = "label_skew"
                elif change == "missing":
                    changed["matrix"].pop()
                elif change == "repeat":
                    changed["matrix"][-1] = changed["matrix"][0]
                elif change == "order":
                    changed["matrix"].reverse()
                elif change == "extra_arm":
                    changed["matrix"][0]["arm"] = "RA-M0-AVG"
                elif change == "budget":
                    changed["budget_bytes"] += 1
                elif change == "wrong_scenario":
                    changed["scenario"] = "B"
                else:
                    changed["matrix"][0]["seed"] = False
                with self.assertRaisesRegex(ValueError, "exact ordered"):
                    release.verify_scope(changed)

    def test_scope_rejects_float_workload_identity(self):
        with self.assertRaisesRegex(ValueError, "exact ordered"):
            release.verify_scope(release.reviewed_scope() | {"opportunities": 100.0})

    def test_cli_without_training_authorization_never_calls_lock_or_data(self):
        with (patch.object(release, "run_formal_jobs") as lock, patch.object(release, "frozen_metadata") as inputs,
              patch.object(release, "require_console", side_effect=ValueError("requires live Windows console"))):
            with self.assertRaisesRegex(ValueError, "live Windows console"):
                release.launch(Path("not-sealed"))
        lock.assert_not_called()
        inputs.assert_not_called()
        self.assertFalse(release.ROOT.exists())
        self.assertFalse(release.APPROVED_PROTOCOL.exists())
        with self.assertRaisesRegex(ValueError, "No reviewer key"):
            release.authorize(Path("fixture"), Path("fixture.sig"), Path("fixture.json"))
        self.assertFalse(release.APPROVER_KEY.exists())

    @unittest.skipUnless(sys.platform == "win32", "Windows release verifier")
    def test_detached_signature_rejects_tampering_and_old_stage_with_fixture_key(self):
        openssl = shutil.which("openssl")
        if openssl is None and shutil.which("git"):
            git_exec = Path(subprocess.check_output(["git", "--exec-path"], text=True).strip())
            candidate = git_exec.parent.parent / "bin" / "openssl.exe"
            if candidate.is_file():
                openssl = candidate
        if openssl is None:
            self.skipTest("OpenSSL is required to generate temporary test keys")

        def invoke(*args):
            proc = subprocess.run([str(openssl), *map(str, args)], capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr.decode(errors="replace"))

        with TemporaryDirectory() as folder:
            root = Path(folder)
            secret, public, auth, signed, manifest, approved = (
                root / x for x in ("private.pem", "public.pem", "authorization.json", "signature", "sources.json", "approved.md"))
            invoke("genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048", "-out", secret)
            invoke("pkey", "-in", secret, "-pubout", "-out", public)
            approved.write_text("SYNTHETIC ONLY", encoding="utf-8")
            manifest.write_text("{}", encoding="utf-8")
            dependency_inventory = root / "dependency-inventory.json"
            dependency_inventory.write_text("{}", encoding="utf-8")
            fixture = {"stage": "7B-3B", "authorized": True, "experiment_id": "synthetic-only",
                       "primary_endpoint": release.PRIMARY_ENDPOINT, "scope": release.reviewed_scope(),
                       "release_sources_sha256": legacy.digest(manifest), "approved_preregistration_sha256": legacy.digest(approved),
                       "stage_7b4_authorized": False, "formal_training_authorized": False}
            with patch.multiple(release, APPROVER_KEY=public, APPROVER_KEY_SHA256=legacy.digest(public),
                                APPROVED_PROTOCOL=approved, LEGACY_SOURCES=dependency_inventory,
                                LEGACY_SOURCES_SHA256=legacy.digest(dependency_inventory),
                                _openssl=lambda: openssl):
                auth.write_text(json.dumps(fixture), encoding="utf-8")
                invoke("dgst", "-sha256", "-sign", secret, "-out", signed, auth)
                self.assertEqual(release.authorize(auth, signed, manifest), fixture)
                auth.write_text(json.dumps(fixture | {"stage": "7B-2"}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "signature"):
                    release.authorize(auth, signed, manifest)
                invoke("dgst", "-sha256", "-sign", secret, "-out", signed, auth)
                with self.assertRaisesRegex(ValueError, "identity"):
                    release.authorize(auth, signed, manifest)

    @staticmethod
    def synthetic_frozen_metadata(root):
        train, held_out = np.arange(5000), np.arange(5000, 6000)
        rows = []
        for seed in release.SEEDS:
            for partition, grouping in (
                ("iid", held_out), ("label_skew", np.roll(held_out, 100)),
            ):
                bundle = root / f"{seed}-{partition}.npz"
                np.savez(bundle, train=train, validation=held_out,
                         **{f"train_{i}": row for i, row in enumerate(np.split(train, 10))},
                         **{f"validation_{i}": row for i, row in enumerate(np.split(grouping, 10))})
                rows.append({"role": "formal_indices_only", "partition": partition, "seed": seed,
                             "file": bundle.name, "sha256": legacy.digest(bundle)})
        manifest = root / "fixture-indices.json"
        manifest.write_text(json.dumps({"files": rows}), encoding="utf-8")
        track = root / "fixture-track.json"
        formal = yaml.safe_load(release.FORMAL.read_bytes())
        provider = _resource_provider(formal, formal["scenarios"]["strong_communication"])
        trajectory = []
        for number in range(1, 101):
            snapshot = asdict(provider.for_round(number))
            trajectory.append({"opportunity_id": number, "snapshot": snapshot,
                               "resource_sha256": legacy.canonical(snapshot)})
        track.write_text(json.dumps(trajectory), encoding="utf-8")
        with patch.multiple(release, INDEX_MANIFEST=manifest, INDEX_SHA256=legacy.digest(manifest),
                            TRACK=track, TRACK_SHA256=legacy.digest(track),
                            TRACK_CANONICAL=legacy.canonical(trajectory)):
            return release.frozen_metadata()

    def test_frozen_common_validation_has_only_held_out_rows(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cfg, indices, _ = self.synthetic_frozen_metadata(root)
            self.assertFalse(cfg["formal_training_authorized"])
            for seed in release.SEEDS:
                with self.subTest(seed=seed), patch.object(runtime, "_load_selected") as forbidden:
                    data = runtime.IidData(cfg, indices["iid", seed], indices["label_skew", seed], torch.device("cpu"), seed)
                    self.assertEqual(len(data.validation.dataset), 1000)
                    self.assertEqual([len(loader.dataset) for loader in data.common_validation], [100] * 10)
                    self.assertEqual([len(loader.dataset) for loader in data.native_validation], [100] * 10)
                    self.assertEqual({i for loader in data.common_validation for i in loader.dataset.indices},
                                     set(data.validation.dataset.indices))
                    for group, loader in zip(data.groups.label_skew_groups, data.common_validation, strict=True):
                        self.assertEqual([data.groups.pooled_ids[i - 5000] for i in loader.dataset.indices], list(group))
                    self.assertTrue(all(max(shard.indices) < 5000 for shard in data.shards))
                    self.assertNotEqual(data.groups.label_skew_groups, data.groups.native_iid_groups)
                    streams = data.evaluation_rng_streams()
                    self.assertEqual(len(streams), 21)
                    self.assertEqual(len({id(g) for g in streams.values()}), 21)
                    forbidden.assert_not_called()

    def test_capacities_at_and_below_threshold(self):
        envelope = runtime.storage_envelope()
        self.assertGreaterEqual(envelope["launch_floor_bytes"], 34_640_000_000)
        self.assertEqual(envelope["retained_states_upper"], 14)
        with patch.object(release.shutil, "disk_usage", return_value=SimpleNamespace(free=envelope["launch_floor_bytes"])):
            self.assertEqual(release.check_capacity(Path(".")), envelope["launch_floor_bytes"])
        with patch.object(release.shutil, "disk_usage",
                          return_value=SimpleNamespace(free=envelope["launch_floor_bytes"] - 1)):
            with self.assertRaisesRegex(ValueError, "startup threshold"):
                release.check_capacity(Path("."))

    def test_actual_pretransfer_gate_and_exact_remaining_bytes(self):
        self.assertEqual(runtime.check_dispatch(plan(), payload=1, samples_per_client=500, batch_size=32)["reserved_bytes"], 14)
        for candidate, error in (
                (plan(count=6), "strict_seven"), (plan(feasible=(1, 2, 3, 4, 5, 6, 7)), "strict_seven"),
                (plan(budget=13), "budget_exhausted"), (plan(caps=4), "workload_changed")):
            with self.assertRaisesRegex(runtime.DispatchRejected, error):
                runtime.check_dispatch(candidate, payload=1, samples_per_client=500, batch_size=32)
        duplicate = plan()
        duplicate.decision.selected_client_ids = (0, 0, 1, 2, 3, 4, 5)
        with self.assertRaisesRegex(runtime.DispatchRejected, "strict_seven"):
            runtime.check_dispatch(duplicate, payload=1, samples_per_client=500, batch_size=32)

    def test_launch_passes_exact_jobs_through_real_dual_lock(self):
        from test_local_manual_approval import FIXTURE_MANIFEST, synthetic_launcher

        with TemporaryDirectory() as name:
            root = Path(name).resolve() / "matrix"
            seen = []

            def admitted(path, item, frozen, identity, old):
                self.assertTrue((root / "writer.lock").is_file())
                self.assertTrue((path / "writer.lock").is_file())
                self.assertEqual(identity["namespace"], release.NAMESPACE)
                seen.append((item.seed, item.arm))

            with synthetic_launcher(root, admitted):
                release.launch(FIXTURE_MANIFEST)
            self.assertEqual(seen, [(seed, arm) for seed in release.SEEDS for arm in release.ARMS])

    def test_real_runner_rejects_before_transfers_or_batch_read(self):
        from base_station_fl.candidate import CandidateArm
        from base_station_fl.stage7b1 import _compiled

        with TemporaryDirectory() as folder:
            cfg, _, track = self.synthetic_frozen_metadata(Path(folder))
        provider = legacy._provider(track)
        data = SimpleNamespace(shards=(range(500),) * 10, batch=32, fingerprints={"fixture": True},
                               loaders=lambda *args: self.fail("Training batches were requested"))
        config = _compiled(cfg, 83001)
        config["opportunities"] = 1
        config["budget"] = dict(config["budget"])
        for failure in ("budget", "six"):
            with self.subTest(failure=failure), TemporaryDirectory() as folder:
                model = torch.nn.Linear(4, 10)
                config["budget"]["communication_budget_bytes"] = (
                    sum(v.numel() * v.element_size() for v in model.state_dict().values()) * 12
                    if failure == "budget" else 90_000_000_000)
                config["budget"]["rb_k_max"] = 6 if failure == "six" else 7
                runner = runtime.IidTransactionalRunner(Path(folder), model, data, torch.device("cpu"),
                    config, CandidateArm("B1", "M0", "AVG"), provider, runtime.iid_retention(),
                    streams={}, identity={"fixture": True})
                with patch("base_station_fl.candidate._transfer") as transfer:
                    with self.assertRaises(runtime.DispatchRejected):
                        runner.advance(1)
                    transfer.assert_not_called()
                self.assertEqual(runner.store.snapshot(), [])
                self.assertFalse((Path(folder) / "iid_dispatch/op-001-intent.json").exists())
                excluded = json.loads((Path(folder) / "iid_dispatch/op-001-rejected.json").read_bytes())
                self.assertFalse(excluded["transfer_started"])
                self.assertTrue(excluded["right_censored"])

    def test_legacy_release_contract_and_resealed_lock_entry(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            historical_file, current_file = root / "historical.json", root / "current.json"
            runtime = {"python_executable_sha256": legacy.digest(Path(sys.executable)),
                       "interpreter_payload_sha256": {}, "distributions": {}}
            project_sources = {f"src/base_station_fl/{part}.py": legacy.digest(Path(f"src/base_station_fl/{part}.py"))
                               for part in ("stage7b2_release", "stage7b2_runner", "stage7b2_runtime", "stage7b2_rng",
                                            "stage7b0", "candidate", "stage7b1", "formal_gpu_gate")}
            current = {"preregistration_sha256": legacy.PLAN_SHA256, "runtime": runtime,
                       "project_source_sha256": project_sources}
            historical = current | {"project_source_sha256": {
                name: value for name, value in project_sources.items() if not name.endswith("formal_gpu_gate.py")
            }}
            historical_file.write_text(json.dumps(historical), encoding="utf-8")
            current_file.write_text(json.dumps(current), encoding="utf-8")
            with patch.multiple(release, LEGACY_SOURCES=historical_file,
                                LEGACY_SOURCES_SHA256=legacy.digest(historical_file),
                                CURRENT_LEGACY_SOURCES=current_file):
                self.assertEqual(legacy.digest(release.LEGACY_SOURCES), release.LEGACY_SOURCES_SHA256)
                self.assertEqual(legacy.read(release.LEGACY_SOURCES)["runtime"],
                                 legacy.read(release.CURRENT_LEGACY_SOURCES)["runtime"])
                for path in ("src/base_station_fl/stage7b2_release.py", "src/base_station_fl/formal_gpu_gate.py"):
                    self.assertEqual(legacy.digest(Path(path)), legacy.read(current_file)["project_source_sha256"][path])
                with self.assertRaisesRegex(ValueError, "omits the formal entry or core dependencies"):
                    legacy._verify_release_sources(release.LEGACY_SOURCES)
                legacy._verify_release_sources(release.CURRENT_LEGACY_SOURCES)
        self.assertEqual(len(legacy.release_arms(released_plan_fixture())), 20)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "fixture.sqlite3"
        self.state = {"tensor": torch.arange(4)}
        self.model = _hash_state(self.state)
        self.resource = digest(b"fixture")
        policy = replace(runtime.iid_retention(), min_free_bytes=1, time_targets=(6.5,), byte_targets=(65,))
        self.store = RetainedOpportunityStore(self.path, digest(b"unique-run"), self.model, policy)

    def row(self, number, *, skip=False, version=None):
        version = number if version is None else version
        nbytes = 10 * version
        opportunity = Opportunity(number, "skipped" if skip else "aggregated", self.model, self.model,
                                  self.resource, not skip, *(0, 0, 0) if skip else (10, 10, 10))
        trace = {"validation": {"accuracy": .25}, "evidence": {}}
        if number in (79, 95) and not skip:
            buf = io.BytesIO()
            torch.save({"manifest": {"next_opportunity": number + 1}, "model": self.state,
                        "ledger_tail": [number, version, version, version, nbytes, float(number)]}, buf)
            data = buf.getvalue()
        else:
            data = b"fixture-" + str(number).encode()
        return opportunity, data, trace

    def commit(self, number, *, skip=False, version=None, fault=None):
        opportunity, payload, trace = self.row(number, skip=skip, version=version)
        return self.store.commit(opportunity, payload, simulated_seconds=float(number), trace=trace, fault=fault)

    def test_literal_endpoints_version_gap_never_substitute_and_roll(self):
        for number in range(1, 101):
            self.commit(number, skip=number in (2, 79), version=number - (number >= 2) - (number >= 79))
        self.assertEqual(runtime.exact_endpoint(self.store, 79)["reason"], "opportunity_not_aggregated")
        own = runtime.exact_endpoint(self.store, 95)
        self.assertEqual((own["opportunity_id"], own["global_model_version"]), (95, 93))
        retained, pins = self.store.retained()
        self.assertEqual(pins["op:95"], 95)
        self.assertIn(95, retained)
        self.assertNotIn(94, retained)
        self.assertIn(99, retained)
        self.assertIn(100, retained)
        self.assertEqual(pins["time:6.5"], 6)
        self.assertEqual(pins["bytes:65"], 7)

    def test_literal_pin_atomicity_replay_and_conflict(self):
        for number in range(1, 79):
            self.commit(number)
        self.assertEqual(runtime.exact_endpoint(self.store, 79)["reason"], "opportunity_not_committed")

        def crash(label):
            if label == "before_commit":
                raise RuntimeError("synthetic rollback")

        with self.assertRaisesRegex(RuntimeError, "synthetic rollback"):
            self.commit(79, fault=crash)
        self.assertIsNone(self.store.lookup(79))
        self.assertNotIn("op:79", self.store.retained()[1])
        self.assertTrue(self.commit(79))
        self.assertFalse(self.commit(79))
        self.assertEqual(runtime.exact_endpoint(self.store, 79)["global_model_version"], 79)
        event, payload, trace = self.row(79)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.store.commit(event, payload + b"x", simulated_seconds=79., trace=trace)

    def test_aggregated_but_incomplete_workload_cannot_define_exact_endpoint(self):
        for number in range(1, 79):
            self.commit(number)
        event, payload, trace = self.row(79)
        trace["evidence"]["iid_work"] = {"workload_verified": False}
        self.store.commit(event, payload, simulated_seconds=79., trace=trace)
        self.assertEqual(runtime.exact_endpoint(self.store, 79)["reason"], "opportunity_workload_not_complete")

    def test_corrupted_archive_is_refused(self):
        for number in range(1, 80):
            self.commit(number)
        with closing(self.store._connect()) as db, db:
            db.execute("UPDATE checkpoint_parts SET data=? WHERE id=79 AND ordinal=0", (b"corrupt",))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            runtime.exact_endpoint(self.store, 79)

    def test_store_refuses_low_reserve_without_advancing(self):
        self.assertTrue(self.commit(1))
        self.store.available = lambda path: 1
        with self.assertRaises(StorageGate):
            self.commit(2)
        self.assertEqual(self.store.resume_latest()[0]["opportunity_id"], 1)


if __name__ == "__main__":
    unittest.main()
