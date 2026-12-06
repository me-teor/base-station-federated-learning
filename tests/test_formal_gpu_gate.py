"""Use the production entry functions and OS lease with training-free callbacks."""

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from base_station_fl.formal_gpu_gate import FormalGpuBusy, _mutex_handle, formal_gpu_lease


def wait_until(check, timeout=75):
    end = time.monotonic() + timeout
    while not check():
        if time.monotonic() >= end:
            raise TimeoutError("Timed out waiting for an isolated Windows lock fixture")
        time.sleep(.02)


def actor(fixture, entry, token, mode):
    from base_station_fl import stage7b2_release as legacy
    from base_station_fl import stage7b3b_release as iid

    root = fixture / f"matrix-{token}"
    sources = fixture / "sources.fixture"
    entered = False

    def prepare(*args, **kwargs):
        (fixture / f"{token}.prepared").touch()

    def admitted(directory, *args):
        nonlocal entered
        if entered:
            return
        entered = True
        try:
            with formal_gpu_lease():
                raise AssertionError("The formal callback could acquire a duplicate lease")
        except FormalGpuBusy:
            pass
        if entry != "7B-1":
            if not (root / "writer.lock").is_file() or not (directory / "writer.lock").is_file():
                raise AssertionError("Both writer locks must precede the formal callback")
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "synthetic-input-access").touch()
        (directory / "synthetic-communication").touch()
        with closing(sqlite3.connect(directory / "fixture.sqlite3")) as db, db:
            db.execute("CREATE TABLE commits (opportunity INTEGER PRIMARY KEY)")
            db.execute("INSERT INTO commits VALUES (1)")
        (fixture / f"{token}.active").touch()
        if mode in ("race", "hold", "crash"):
            wait_until(lambda: (fixture / f"{token}.release").exists())
        if mode == "crash":
            os._exit(79)

    (fixture / f"{token}.ready").touch()
    if mode == "race":
        wait_until(lambda: (fixture / "race.start").exists())

    try:
        from test_local_manual_approval import FIXTURE_MANIFEST, legacy_console, synthetic_launcher
        from base_station_fl.local_manual_approval import MODE

        if entry == "7B-2":
            from test_stage7b2_release_gate import released_plan_fixture

            plan = released_plan_fixture()
            payload = {
                "stage": legacy.STAGE, "authorization_mode": MODE, "experiment_id": "fixture",
                "formal_training_authorized": False, "output": (root / "fixture").relative_to(fixture).as_posix(),
                "scope": legacy._scope(plan), "runtime_manifest_sha256": legacy.digest(sources),
                "preregistration_sha256": "fixture",
            }
            with (legacy_console(),
                  patch.multiple(legacy, PROJECT=fixture, MATRIX_ROOT=root.relative_to(fixture),
                                 _approval_payload=lambda *args: payload, _reviewed_plan=lambda: plan,
                                 _verify_release_sources=prepare, _read_frozen=lambda *args: {},
                                 _execute_arm=admitted, MIN_FREE=0)):
                legacy.run_formal_matrix("fixture", sources)
        elif entry == "IID":
            with synthetic_launcher(root, admitted, check_sources=prepare):
                iid.launch(FIXTURE_MANIFEST)
        else:
            from base_station_fl import stage7b1 as other

            class SyntheticAdmission(Exception):
                pass

            def inputs(_):
                admitted(root)
                raise SyntheticAdmission

            payload = {
                "stage": other.STAGE, "authorization_mode": MODE, "experiment_id": "fixture",
                "formal_training_authorized": False, "output": root.relative_to(fixture).as_posix(),
                "scope": {"matrix": [{"fixture": True}]},
            }
            with (legacy_console(), patch.multiple(other, PROJECT=fixture, _inputs=inputs,
                                                   _approval_payload=lambda *args: payload)):
                try:
                    other.run(None, root)
                except SyntheticAdmission:
                    pass
    except FormalGpuBusy:
        print(json.dumps({"token": token, "entry": entry, "status": "blocked", "callback_entered": entered}), flush=True)
        return 75
    print(json.dumps({"token": token, "entry": entry, "status": "admitted", "callback_entered": entered}), flush=True)
    return 0


@unittest.skipUnless(os.name == "nt", "Production gate is Windows-specific")
class WindowsFormalGateTests(unittest.TestCase):
    def scenario(self, name):
        evidence = os.environ.get("STAGE7B3C_GATE_EVIDENCE")
        if evidence:
            fixture = Path(evidence) / name
            fixture.mkdir(parents=True, exist_ok=False)
        else:
            temp = TemporaryDirectory(prefix="formal-gpu-gate-")
            self.addCleanup(temp.cleanup)
            fixture = Path(temp.name)
        for file in ("auth.fixture", "signature.fixture", "sources.fixture"):
            (fixture / file).write_bytes(b"{}")
        return fixture.resolve()

    def spawn(self, fixture, entry, token, mode):
        env = os.environ | {"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        args = [sys.executable, "-B", str(Path(__file__).resolve()), "--actor", str(fixture), entry, token, mode]
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", env=env)

        def close_fixture():
            if proc.poll() is None:
                proc.kill()
            proc.communicate(timeout=10)

        self.addCleanup(close_fixture)
        return proc

    def finish(self, proc, exit_code):
        output, error = proc.communicate(timeout=75)
        self.assertEqual(proc.returncode, exit_code, error)
        return {"pid": proc.pid, "exit_code": proc.returncode, "receipt": json.loads(output) if output else None}

    def effects(self, fixture, token):
        root = fixture / f"matrix-{token}"
        commits = 0
        for database in root.rglob("fixture.sqlite3"):
            with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                commits += db.execute("SELECT COUNT(*) FROM commits").fetchone()[0]
        return {"matrix_root_created": root.exists(), "prepare_called": (fixture / f"{token}.prepared").exists(),
                "inputs": len(list(root.rglob("synthetic-input-access"))),
                "communication": len(list(root.rglob("synthetic-communication"))), "commits": commits}

    def blocked(self, fixture, proc, token):
        result = self.finish(proc, 75)
        self.assertFalse(result["receipt"]["callback_entered"])
        observed = self.effects(fixture, token)
        self.assertFalse(any(observed.values()))
        return result | {"effects": observed}

    def report(self, fixture, value):
        with (fixture / "result.json").open("x", encoding="utf-8") as stream:
            json.dump({"synthetic_only": True, **value}, stream, indent=2)

    def test_7b2_and_iid_simultaneous_only_one_is_admitted(self):
        fixture = self.scenario("legacy_iid_race")
        race = [self.spawn(fixture, entry, name, "race") for entry, name in (("7B-2", "legacy"), ("IID", "iid"))]
        tokens = ("legacy", "iid")
        wait_until(lambda: all((fixture / f"{name}.ready").exists() for name in tokens))
        (fixture / "race.start").touch()
        wait_until(lambda: any(proc.poll() is not None for proc in race))
        losers = [i for i, proc in enumerate(race) if proc.poll() is not None]
        self.assertEqual(len(losers), 1)
        loser = losers[0]
        winner = 1 - loser
        denied = self.blocked(fixture, race[loser], tokens[loser])
        wait_until(lambda: (fixture / f"{tokens[winner]}.active").exists())
        (fixture / f"{tokens[winner]}.release").touch()
        accepted = self.finish(race[winner], 0)
        winner_effects = self.effects(fixture, tokens[winner])
        self.assertEqual(winner_effects["commits"], 1)
        self.report(fixture, {"accepted": accepted, "winner_effects": winner_effects, "blocked": denied})

    def test_iid_holds_gpu_against_other_formal_stage_and_normal_exit_releases(self):
        fixture = self.scenario("iid_other_formal")
        leader = self.spawn(fixture, "IID", "iid", "hold")
        wait_until(lambda: (fixture / "iid.active").exists())
        blocked = self.blocked(fixture, self.spawn(fixture, "7B-1", "legacy-blocked", "normal"), "legacy-blocked")
        (fixture / "iid.release").touch()
        finished = self.finish(leader, 0)
        reopened = self.finish(self.spawn(fixture, "7B-1", "legacy-after", "normal"), 0)
        self.assertEqual(self.effects(fixture, "legacy-after")["commits"], 1)
        self.report(fixture, {"leader": finished, "blocked": blocked, "reacquired_after_normal_exit": reopened})

    def test_abnormal_exit_releases_and_preserves_committed_prefix(self):
        fixture = self.scenario("abnormal_exit")
        with _mutex_handle():  # keep the kernel object alive so WAIT_ABANDONED stays observable
            leader = self.spawn(fixture, "7B-2", "crashed", "crash")
            wait_until(lambda: (fixture / "crashed.active").exists())
            denied = self.blocked(fixture, self.spawn(fixture, "IID", "iid-blocked", "normal"), "iid-blocked")
            (fixture / "crashed.release").touch()
            finished = self.finish(leader, 79)
            with formal_gpu_lease() as lease:
                self.assertTrue(lease.recovered_abandoned_mutex)
            self.assertEqual(self.effects(fixture, "crashed")["commits"], 1)
        reopened = self.finish(self.spawn(fixture, "IID", "iid-after", "normal"), 0)
        self.assertEqual(self.effects(fixture, "iid-after")["commits"], 1)
        self.report(fixture, {"crashed": finished, "blocked": denied, "recovered_abandoned_mutex": True,
                              "crashed_prefix": self.effects(fixture, "crashed"), "reacquired_by_iid": reopened})

    def test_same_process_reentry_stops_and_exception_releases(self):
        with self.assertRaisesRegex(ValueError, "fixture body"):
            with formal_gpu_lease():
                with self.assertRaises(FormalGpuBusy):
                    with formal_gpu_lease():
                        self.fail("Duplicate process lease")
                raise ValueError("fixture body")
        with formal_gpu_lease():
            pass


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--actor":
        sys.exit(actor(Path(sys.argv[2]), *sys.argv[3:]))
    unittest.main()
