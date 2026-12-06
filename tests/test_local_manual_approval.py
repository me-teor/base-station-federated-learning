"""Training-free tests of the IID manual approval and its one-use audit store."""

from contextlib import ExitStack, closing, contextmanager, nullcontext, redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch

import yaml

from base_station_fl import local_manual_approval as manual
from base_station_fl import stage7b1 as b1
from base_station_fl import stage7b2_release as b2
from base_station_fl import stage7b3b_release as iid
from base_station_fl.stage7b2_release import canonical


NONCE = "12ab34cd"
OPERATOR = {"operator_windows_user": "SYNTHETIC\\owner", "operator_machine": "SYNTHETIC"}
FIXTURE_MANIFEST = Path("non-credential-test-fixture")


def fixture_payload():
    return {"stage": manual.STAGE, "authorization_mode": manual.MODE, "experiment_id": manual.EXPERIMENT_ID,
            "formal_training_authorized": False, "scope": iid.reviewed_scope(), "preregistration_sha256": "a" * 64,
            "dataset_index_sha256": "b" * 64, "resource_trace_sha256": "c" * 64, "runtime_manifest_sha256": "d" * 64,
            "fixture": "never a formal launch"}


def phrase(payload):
    return f"APPROVE IID {canonical(payload)[:16]} {NONCE}"


@contextmanager
def synthetic_launcher(root, callback, *, check_sources=None, change_payload=None, entered_text=None):
    """Run the production lock path with synthetic inputs and no model callbacks."""
    payload = fixture_payload()
    indices = {("iid", seed): iid.INDEX_MANIFEST.parent / f"seed-{seed}-iid.npz" for seed in iid.SEEDS}
    indices |= {("label_skew", seed): None for seed in iid.SEEDS}
    if change_payload is not None:
        change_payload(payload)
    expected = phrase(payload)

    def permit_audit(directory):
        directory.mkdir(exist_ok=True)
        return OPERATOR

    with (
        TemporaryDirectory(prefix="manual-release-fixture-") as temporary,
        patch.multiple(iid, ROOT=root, HISTORY_MANIFEST=Path(temporary) / "history.json",
                       manual_payload=lambda *args: deepcopy(payload),
                       require_console=lambda: None, verify_installed_release=check_sources or (lambda *args: None),
                       frozen_metadata=lambda: (None, indices, None), protect_audit_directory=permit_audit,
                       check_capacity=lambda *args: 34_640_000_000, history_for=lambda *args: [],
                       _validate_geometry=lambda *args: None, _execute_arm=callback, certify_seed_pair=lambda *args: None),
        patch.object(iid, "authorize", side_effect=AssertionError("Manual mode must not call historical signing")),
        patch.object(manual, "require_console"),
        patch.object(manual.secrets, "token_hex", return_value=NONCE),
        patch("builtins.input", return_value=expected if entered_text is None else entered_text),
        redirect_stdout(StringIO()),
    ):
        iid.HISTORY_MANIFEST.write_text('{"files": {}}', encoding="utf-8")
        yield payload


@contextmanager
def legacy_console(answer=None):
    """Use the real prompt and audit with a synthetic console, nonce and OS user."""
    with redirect_stdout(StringIO()) as display:
        def respond(_):
            phrase = display.getvalue().rsplit("Enter exactly: ", 1)[1].splitlines()[0]
            return answer(phrase) if answer is not None else phrase

        def permit_audit(path):
            path.mkdir(exist_ok=True)
            return OPERATOR

        with (patch.object(manual, "require_console"),
              patch.object(manual.secrets, "token_hex", return_value=NONCE),
              patch("builtins.input", side_effect=respond),
              patch.object(manual, "protect_audit_directory", side_effect=permit_audit)):
            yield display


class CodeVersionTests(unittest.TestCase):
    def test_tracks_git_head_and_uncommitted_package_source_bytes(self):
        with TemporaryDirectory() as folder:
            project = Path(folder).resolve()
            package = project / "src/base_station_fl"
            package.mkdir(parents=True)
            sample = package / "sample.py"
            sample.write_text("value = 1\n", encoding="utf-8")
            with (patch.object(manual, "__file__", str(package / "local_manual_approval.py")),
                  patch.object(manual.subprocess, "check_output", return_value="fixture-head\n") as git):
                before = manual.code_version(project)
                sample.write_text("value = 2\n", encoding="utf-8")
                after = manual.code_version(project)
            git.assert_called_with(["git", "-C", str(project), "rev-parse", "--verify", "HEAD"], encoding="ascii")
            self.assertEqual(before["git_commit"], after["git_commit"])
            self.assertNotEqual(before["source_sha256"], after["source_sha256"])


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.payload = fixture_payload()
        self.addCleanup(patch.stopall)

    def prompt(self, input_effect=None, entered=None, current=None):
        with (patch.object(manual, "require_console"), patch.object(manual.secrets, "token_hex", return_value=NONCE),
              patch("builtins.input", side_effect=input_effect, return_value=entered), redirect_stdout(StringIO())):
            return manual.confirm(self.payload, current or (lambda: self.payload))

    def test_no_confirmation_is_rejected(self):
        for error in (EOFError, KeyboardInterrupt):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, "not confirmed"):
                self.prompt(input_effect=error)

    def test_empty_wrong_and_whitespace_confirmations_are_rejected(self):
        for entered in ("", "yes", phrase(self.payload) + " "):
            with self.subTest(entered=entered), self.assertRaisesRegex(ValueError, "does not match"):
                self.prompt(entered=entered)

    def test_manifest_or_other_payload_change_after_preview_is_rejected(self):
        changed = self.payload | {"runtime_manifest_sha256": "e" * 64}
        with self.assertRaisesRegex(ValueError, "changed after confirmation"):
            self.prompt(entered=phrase(self.payload), current=lambda: changed)

    def test_legacy_and_out_of_scope_requests_are_rejected(self):
        for stage in ("7B-2", "7B-4"):
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "IID local"):
                manual.validate_scope(self.payload | {"stage": stage}, iid.reviewed_scope())
        with self.assertRaisesRegex(ValueError, "local manual"):
            manual.validate_scope(self.payload | {"authorization_mode": "signed_approval"}, iid.reviewed_scope())

    def test_exact_units_and_their_order_are_required(self):
        for mode in ("reverse", "remove", "duplicate"):
            changed = deepcopy(self.payload)
            matrix = changed["scope"]["matrix"]
            if mode == "reverse":
                matrix.reverse()
            elif mode == "remove":
                matrix.pop()
            else:
                matrix[-1] = matrix[0]
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "ten-unit"):
                manual.validate_scope(changed, iid.reviewed_scope())

    def test_label_skew_cannot_use_the_iid_entry(self):
        changed = deepcopy(self.payload)
        changed["scope"]["partition"] = "label_skew"
        with self.assertRaisesRegex(ValueError, "Scenario A IID"):
            manual.validate_scope(changed, iid.reviewed_scope())


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.audit = manual.ApprovalAudit(Path(temp.name) / "synthetic.sqlite3")
        self.payload = fixture_payload()
        with (patch.object(manual, "require_console"), patch.object(manual.secrets, "token_hex", return_value=NONCE),
              patch("builtins.input", return_value=phrase(self.payload)), redirect_stdout(StringIO())):
            self.confirmation = manual.confirm(self.payload, lambda: self.payload)

    def read_db(self):
        with closing(sqlite3.connect(self.audit.path)) as db:
            row, = db.execute("SELECT record FROM approvals")
            events = [event for event, in db.execute("SELECT event FROM events ORDER BY sequence")]
        return json.loads(row[0]), events

    def test_consumed_record_cannot_be_reused(self):
        self.audit.consume(self.confirmation, self.payload, OPERATOR)
        with self.assertRaisesRegex(ValueError, "already consumed"):
            self.audit.consume(self.confirmation, self.payload, OPERATOR)
        record, events = self.read_db()
        self.assertEqual(events, ["operator_confirmed", "consumed"])
        self.assertEqual(record["authorization_status"], "consumed")
        self.assertEqual(record["exact_run_allowlist"], self.payload["scope"]["matrix"])
        self.assertEqual(canonical(record["authorization_payload"]), record["authorization_payload_sha256"])
        self.assertFalse(record["non_repudiation"])
        self.assertFalse(record["cryptographic_identity_authentication"])

    def test_changed_payload_is_refused_before_audit_write(self):
        with self.assertRaisesRegex(ValueError, "changed before consumption"):
            self.audit.consume(self.confirmation, self.payload | {"dataset_index_sha256": "e"*64}, OPERATOR)
        self.assertFalse(self.audit.path.exists())

    def test_two_consumers_admit_only_one(self):
        def attempt():
            try:
                self.audit.consume(self.confirmation, self.payload, OPERATOR)
                return "consumed"
            except ValueError as error:
                return str(error)
        with ThreadPoolExecutor(max_workers=2) as pool:
            decisions = list(pool.map(lambda _: attempt(), range(2)))
        self.assertEqual(decisions.count("consumed"), 1)
        self.assertIn("Local manual authorization was already consumed", decisions)
        self.assertEqual(len(self.read_db()[1]), 2)

    def test_completed_matrix_rejects_fresh_attempts(self):
        self.audit.consume(self.confirmation, self.payload, OPERATOR)
        self.audit.finish(self.confirmation, completed=True)
        renewed = manual.Confirmation("other-synthetic-attempt", canonical(self.payload), phrase(self.payload),
                                      self.confirmation.approval_timestamp)
        with self.assertRaisesRegex(ValueError, "already completed"):
            self.audit.consume(renewed, self.payload, OPERATOR)

    def test_interrupted_matrix_can_accept_new_confirmation_for_same_bytes(self):
        self.audit.consume(self.confirmation, self.payload, OPERATOR)
        self.audit.finish(self.confirmation, completed=False)
        altered = self.payload | {"runtime_manifest_sha256": "e" * 64}
        wrong = manual.Confirmation("other-payload",canonical(altered),phrase(altered),
                                    self.confirmation.approval_timestamp)
        with self.assertRaisesRegex(ValueError,"different approved payload"):
            self.audit.consume(wrong,altered,OPERATOR)
        resumed = manual.Confirmation("fresh-attempt",canonical(self.payload),phrase(self.payload),
                                      self.confirmation.approval_timestamp)
        self.audit.consume(resumed,self.payload,OPERATOR)
        with closing(sqlite3.connect(self.audit.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM approvals").fetchone()[0], 2)


@unittest.skipUnless(os.name == "nt", "Production approval uses a Windows console")
class WindowsManualLaunchTests(unittest.TestCase):
    def test_redirected_input_fails_before_manifest_read_or_writer(self):
        child = run([sys.executable,"-B","-m","base_station_fl.stage7b3b_release","--release-manifest",
                     "nonexistent-manifest"], input="APPROVE IID guessed 12ab34cd\n",
                    capture_output=True,text=True,timeout=45)
        self.assertNotEqual(child.returncode, 0)
        self.assertIn("requires live Windows console", child.stderr)
        self.assertFalse(iid.ROOT.exists())

    def test_no_legacy_authorization_or_yes_flags(self):
        for flag in ("--yes","--authorization","--signature","--confirmation-text"):
            with self.subTest(flag=flag):
                child=run([sys.executable,"-B","-m","base_station_fl.stage7b3b_release",
                           "--release-manifest","nonexistent",flag,"placeholder"],
                          capture_output=True,text=True,timeout=45)
                self.assertEqual(child.returncode,2)
                self.assertIn("unrecognized arguments",child.stderr)

    def test_real_windows_acl_on_an_empty_isolated_directory(self):
        with TemporaryDirectory() as folder:
            target = Path(folder).resolve()/"audit-permissions"
            operator = manual.protect_audit_directory(target)
            self.assertTrue(operator["operator_windows_user"])
            self.assertTrue(operator["operator_machine"])
            self.assertEqual(list(target.iterdir()), [])

    def test_no_confirmation_creates_no_writer_or_audit(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()/"matrix"
            with synthetic_launcher(root,lambda *args:self.fail("Started a writer"),entered_text=""):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    iid.launch(FIXTURE_MANIFEST)
            self.assertFalse(root.exists())

    def test_wrong_stage_and_partition_do_not_create_matrix(self):
        for change in (lambda payload: payload.update(stage="7B-2"),
                       lambda payload: payload.update(stage="7B-4"),
                       lambda payload: payload["scope"].update(partition="label_skew")):
            with TemporaryDirectory() as folder:
                root = Path(folder).resolve()/"matrix"
                with synthetic_launcher(root,lambda *args:self.fail("Started a writer"),change_payload=change):
                    with self.assertRaises(ValueError):
                        iid.launch(FIXTURE_MANIFEST)
                self.assertFalse(root.exists())

    def test_manifest_changes_under_locks_before_consumption(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()/"matrix"
            def mutate(*args):
                payload["runtime_manifest_sha256"] = "e" * 64
            with synthetic_launcher(root,lambda *args:self.fail("Started a writer"),check_sources=mutate) as payload:
                with self.assertRaisesRegex(ValueError,"changed inside the writer locks"):
                    iid.launch(FIXTURE_MANIFEST)
            self.assertFalse((root/".manual_approval").exists())

    def test_correct_confirmation_admits_exact_fixed_matrix_once(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()/"matrix"
            jobs = []
            def inspect(directory,item,frozen,identity,old):
                self.assertTrue((root/"writer.lock").is_file())
                self.assertTrue((directory/"writer.lock").is_file())
                self.assertEqual(identity["authorization_mode"], manual.MODE)
                audit_path = root/".manual_approval/authorization.sqlite3"
                with closing(sqlite3.connect(audit_path)) as db:
                    self.assertEqual(db.execute("SELECT COUNT(*) FROM events WHERE event='consumed'").fetchone(),(1,))
                jobs.append((item.seed,item.arm))
            with synthetic_launcher(root,inspect):
                iid.launch(FIXTURE_MANIFEST)
                with self.assertRaisesRegex(ValueError,"already completed"):
                    iid.launch(FIXTURE_MANIFEST)
            self.assertEqual(jobs,[(seed,arm) for seed in iid.SEEDS for arm in iid.ARMS])
            self.assertTrue((root/manual.EXPERIMENT_ID).is_dir())


class _SyntheticAdmission(Exception):
    pass


class LegacyManualLaunchTests(unittest.TestCase):
    def setUp(self):
        from test_stage7b2_release_gate import released_plan_fixture

        formal_bytes = b2.FORMAL.read_bytes()
        stack = ExitStack()
        self.addCleanup(stack.close)
        folder = stack.enter_context(TemporaryDirectory())
        self.project = Path(folder).resolve()
        self.formal = self.project / "frozen-fixture.yaml"
        self.formal.write_bytes(formal_bytes)
        self.config = yaml.safe_load(formal_bytes)
        self.plan = self.project / "plan.json"
        plan = released_plan_fixture() | {
            "frozen_formal_yaml_sha256": sha256(formal_bytes).hexdigest(),
            "frozen_index_manifest_sha256": "d" * 64,
        }
        self.plan.write_text(json.dumps(plan), encoding="utf-8")
        self.manifest = self.project / "release-sources.json"
        self.manifest.write_text('{"synthetic": true}', encoding="utf-8")
        self.version = {"git_commit": "fixture-commit", "source_sha256": "e" * 64}
        stack.enter_context(patch.object(Path, "cwd", return_value=self.project))
        stack.enter_context(patch.object(manual, "formal_gpu_lease", side_effect=nullcontext))
        stack.enter_context(patch.multiple(b1, PROJECT=self.project, code_version=lambda _: dict(self.version)))
        stack.enter_context(patch.multiple(
            b2, PROJECT=self.project, PLAN=self.plan, PLAN_SHA256=b2.digest(self.plan),
            FORMAL=self.formal, MIN_FREE=0, code_version=lambda _: dict(self.version),
        ))
        self.load_b1 = stack.enter_context(patch.object(b1, "_inputs", side_effect=_SyntheticAdmission))
        self.model_b1 = stack.enter_context(patch.object(b1, "cifar_resnet18"))
        self.load_b2 = stack.enter_context(patch.object(b2, "_read_frozen", return_value={"synthetic": True}))
        self.verify_b2 = stack.enter_context(patch.object(b2, "_verify_release_sources"))
        self.execute_b2 = stack.enter_context(patch.object(b2, "_execute_arm"))
        self.writer_b2 = stack.enter_context(patch.object(b2, "run_serialized_jobs", wraps=b2.run_serialized_jobs))
        self.audit_root = self.project / ".manual_approval"

    def launch(self, stage):
        if stage == b1.STAGE:
            return b1.run(self.formal, self.project / b1.MATRIX_ROOT / "fixture")
        return b2.run_formal_matrix("fixture", self.manifest)

    def audit(self, stage):
        db_path, = self.audit_root.glob(f"{stage}-*.sqlite3")
        with closing(sqlite3.connect(db_path)) as db:
            record, = db.execute("SELECT record FROM approvals").fetchone()
            events = [event for event, in db.execute("SELECT event FROM events ORDER BY sequence")]
        return json.loads(record), events

    def assert_no_formal_work(self):
        for callback in (self.load_b1, self.model_b1, self.load_b2, self.execute_b2, self.writer_b2):
            callback.assert_not_called()
        self.assertFalse((self.project / "outputs").exists())

    def test_both_entries_reject_missing_confirmation(self):
        def no_input(_):
            raise EOFError

        for stage in (b1.STAGE, b2.STAGE):
            with self.subTest(stage=stage), legacy_console(no_input):
                with self.assertRaisesRegex(ValueError, "not confirmed"):
                    self.launch(stage)
        self.assert_no_formal_work()
        self.assertFalse(self.audit_root.exists())

    def test_both_entries_reject_inexact_confirmation(self):
        for stage in (b1.STAGE, b2.STAGE):
            with self.subTest(stage=stage), legacy_console(lambda expected: expected + " "):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    self.launch(stage)
        self.assert_no_formal_work()
        self.assertFalse(self.audit_root.exists())

    def test_redirected_input_cannot_reach_either_cli_metadata_or_writer(self):
        entries = (
            ("stage7b1", ["--config", "missing-formal.yaml", "--output-dir", "unused"]),
            ("stage7b2_release", ["--experiment-id", "fixture", "--release-manifest", "missing-sources.json"]),
        )
        for module, args in entries:
            with self.subTest(module=module):
                child = run([sys.executable, "-B", "-m", f"base_station_fl.{module}", *args],
                            cwd=self.project, input="guessed confirmation\n", capture_output=True, text=True, timeout=45)
                self.assertEqual(child.returncode, 2, child.stderr)
                self.assertIn("live Windows console", child.stderr)
                self.assertNotIn("not found", child.stderr.lower())
        self.assert_no_formal_work()
        self.assertFalse(self.audit_root.exists())

    def test_old_authorization_option_is_not_a_launch_path(self):
        obsolete = self.project / "declared-approval"
        obsolete.write_text('{"authorized":true}', encoding="utf-8")
        for module, args in (
            (b1, ["--config", str(self.formal), "--output-dir", "unused"]),
            (b2, ["--experiment-id", "fixture", "--release-manifest", str(self.manifest)]),
        ):
            with (self.subTest(module=module.__name__),
                  patch.object(sys, "argv", [module.__name__, *args, "--authorization", str(obsolete)]),
                  redirect_stderr(StringIO()), self.assertRaises(SystemExit) as rejected):
                module.main()
            self.assertEqual(rejected.exception.code, 2)
        self.assert_no_formal_work()
        self.assertFalse(self.audit_root.exists())

    def test_changed_code_version_and_runtime_manifest_are_rejected_before_consumption(self):
        def change_code(expected):
            self.version["source_sha256"] = "f" * 64
            return expected

        def change_manifest(expected):
            self.manifest.write_text('{"synthetic": false}', encoding="utf-8")
            return expected

        for stage, change in ((b1.STAGE, change_code), (b2.STAGE, change_manifest)):
            with self.subTest(stage=stage), legacy_console(change):
                with self.assertRaisesRegex(ValueError, "changed after confirmation"):
                    self.launch(stage)
        self.assert_no_formal_work()
        self.assertFalse(self.audit_root.exists())

    def test_payload_changed_while_waiting_for_gpu_lease_is_rejected(self):
        @contextmanager
        def changed_lease():
            self.version["git_commit"] = "another-fixture-commit"
            yield

        with legacy_console(), patch.object(manual, "formal_gpu_lease", changed_lease):
            with self.assertRaisesRegex(ValueError, "changed before consumption"):
                self.launch(b1.STAGE)
        self.assert_no_formal_work()
        self.assertFalse(self.audit_root.exists())

    def test_scope_mismatch_stops_before_audit_and_train_inputs(self):
        bad_plan = json.loads(self.plan.read_bytes())
        bad_plan["arms"].reverse()
        self.plan.write_text(json.dumps(bad_plan), encoding="utf-8")
        with legacy_console(), patch.object(b2, "PLAN_SHA256", b2.digest(self.plan)):
            with self.assertRaisesRegex(ValueError, "exactly A/B"):
                self.launch(b2.STAGE)
        self.assert_no_formal_work()
        self.assertFalse(self.audit_root.exists())

    def test_consumed_attempt_cannot_pass_either_historical_entry_twice(self):
        with legacy_console(), patch.object(manual, "uuid4", return_value=SimpleNamespace(hex="fixed-attempt")):
            with self.assertRaises(_SyntheticAdmission):
                self.launch(b1.STAGE)
            with self.assertRaisesRegex(ValueError, "already consumed"):
                self.launch(b1.STAGE)
            self.execute_b2.side_effect = _SyntheticAdmission
            with self.assertRaises(_SyntheticAdmission):
                self.launch(b2.STAGE)
            with self.assertRaisesRegex(ValueError, "already consumed"):
                self.launch(b2.STAGE)
        self.load_b1.assert_called_once_with(self.formal)
        self.load_b2.assert_called_once()
        self.writer_b2.assert_called_once()
        self.execute_b2.assert_called_once()
        for stage in (b1.STAGE, b2.STAGE):
            self.assertEqual(self.audit(stage)[1], ["operator_confirmed", "consumed", "matrix_interrupted"])

    def test_7b1_consumes_only_the_35_unit_scope_before_input(self):
        def observe(path):
            record, events = self.audit(b1.STAGE)
            self.assertEqual(path, self.formal)
            self.assertEqual(events, ["operator_confirmed", "consumed"])
            scope = record["authorization_payload"]["scope"]
            self.assertEqual(scope, b1.reviewed_scope(self.config))
            self.assertEqual(len(scope["matrix"]), 35)
            self.assertEqual(record["authorization_payload"]["code_version"], self.version)
            self.assertEqual(record["authorization_payload"]["formal_config_sha256"], b1.FORMAL_SHA)
            raise _SyntheticAdmission

        self.load_b1.side_effect = observe
        with legacy_console(), self.assertRaises(_SyntheticAdmission):
            self.launch(b1.STAGE)
        self.model_b1.assert_not_called()

    def test_7b1_does_not_start_a_changed_scope_after_consumption(self):
        changed = deepcopy(self.config)
        changed["formal_seeds"].reverse()
        self.load_b1.side_effect = None
        self.load_b1.return_value = (changed, self.formal.read_bytes(), {}, {}, {})
        with legacy_console(), self.assertRaisesRegex(b1.IntegrityError, "outside the authorized batch"):
            self.launch(b1.STAGE)
        self.model_b1.assert_not_called()
        self.assertFalse((self.project / "outputs").exists())

    def test_7b2_only_dispatches_units_bound_in_the_consumed_payload(self):
        def observe(plan):
            record, events = self.audit(b2.STAGE)
            self.assertEqual(events, ["operator_confirmed", "consumed"])
            self.assertEqual(record["authorization_payload"]["scope"], b2._scope(plan))
            self.assertEqual(record["authorization_payload"]["runtime_manifest_sha256"], b2.digest(self.manifest))
            return {"synthetic": True}

        self.load_b2.side_effect = observe
        with legacy_console():
            self.launch(b2.STAGE)
        record, events = self.audit(b2.STAGE)
        scope = record["authorization_payload"]["scope"]
        calls = self.execute_b2.call_args_list
        self.assertEqual([vars(call.args[1]) for call in calls], scope["matrix"])
        self.assertEqual(len(calls), 20)
        output = self.project / b2.MATRIX_ROOT / "fixture"
        for call in calls:
            directory, arm, frozen, identity = call.args
            self.assertEqual(directory, arm.directory(output))
            self.assertEqual(frozen, {"synthetic": True})
            self.assertEqual(identity["authorization_sha256"], record["authorization_payload_sha256"])
        self.assertEqual(events, ["operator_confirmed", "consumed", "matrix_completed"])

    def test_7b2_resumes_an_interrupted_output_with_a_fresh_confirmation_for_the_same_payload(self):
        self.execute_b2.side_effect = _SyntheticAdmission
        with legacy_console(), self.assertRaises(_SyntheticAdmission):
            self.launch(b2.STAGE)
        self.execute_b2.side_effect = None
        with legacy_console():
            self.launch(b2.STAGE)
        db_path, = self.audit_root.glob(f"{b2.STAGE}-*.sqlite3")
        with closing(sqlite3.connect(db_path)) as db:
            records = db.execute("SELECT authorization_id, payload_sha256 FROM approvals").fetchall()
            events = [event for event, in db.execute("SELECT event FROM events ORDER BY sequence")]
        self.assertEqual(len({authorization for authorization, _ in records}), 2)
        self.assertEqual(len({fingerprint for _, fingerprint in records}), 1)
        self.assertEqual(events, ["operator_confirmed", "consumed", "matrix_interrupted",
                                  "operator_confirmed", "consumed", "matrix_completed"])
        self.assertEqual(self.execute_b2.call_count, 21)

    def test_7b2_legacy_output_cannot_be_reopened_without_matching_manual_audit(self):
        output = self.project / b2.MATRIX_ROOT / "fixture"
        output.mkdir(parents=True)
        archived = output / "archived-checkpoint"
        archived.write_bytes(b"synthetic archive")
        with legacy_console(), self.assertRaisesRegex(ValueError, "no matching local approval"):
            self.launch(b2.STAGE)
        self.load_b2.assert_not_called()
        self.writer_b2.assert_not_called()
        self.execute_b2.assert_not_called()
        self.assertFalse(self.audit_root.exists())
        self.assertEqual(list(output.iterdir()), [archived])
        self.assertEqual(archived.read_bytes(), b"synthetic archive")


if __name__ == "__main__":
    unittest.main()
