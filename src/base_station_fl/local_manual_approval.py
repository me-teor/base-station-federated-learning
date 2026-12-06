"""Interactive Windows approval and a durable, one-use local audit record."""

from contextlib import closing, contextmanager
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import sqlite3
import subprocess
import sys
from typing import Callable
from uuid import uuid4

from .formal_gpu_gate import formal_gpu_lease


MODE = "local_manual_approval"
STAGE = "7B-3C"
EXPERIMENT_ID = "release-7b3c-iid-a"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(obj) -> str:
    """Hash the deterministic JSON representation shared by the release checks."""
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def code_version(project: Path) -> dict[str, str]:
    """Bind both the Git revision and the actual Python source bytes on disk."""
    package = project / "src/base_station_fl"
    require(package.resolve() == Path(__file__).resolve().parent, "Run from the loaded project checkout")
    commit = subprocess.check_output(
        ["git", "-C", str(project), "rev-parse", "--verify", "HEAD"], encoding="ascii",
    ).strip()
    sources = {
        file.relative_to(package).as_posix(): sha256(file.read_bytes()).hexdigest()
        for file in sorted(package.rglob("*.py"))
    }
    return {"git_commit": commit, "source_sha256": canonical(sources)}


@dataclass(frozen=True)
class Confirmation:
    authorization_id: str
    payload_sha256: str
    confirmation_text: str
    approval_timestamp: str


def validate_scope(payload: dict, expected_scope: dict) -> None:
    """Reject changed stage, mode, matrix, order and alternate output IDs."""
    require(payload.get("stage") == STAGE and payload.get("authorization_mode") == MODE
            and payload.get("experiment_id") == EXPERIMENT_ID
            and payload.get("formal_training_authorized") is False,
            "Expected the reviewed IID local manual authorization stage")
    require(canonical(payload.get("scope")) == canonical(expected_scope),
            "Expected the exact ordered ten-unit Scenario A IID scope")


def require_console() -> None:
    """Accept live Windows console handles for both display and confirmation."""
    if os.name != "nt" or not all(stream and stream.isatty() for stream in (sys.stdin, sys.stdout)):
        raise ValueError("Local manual approval requires live Windows console input and output")
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetConsoleMode.restype = wintypes.BOOL
    for stream in (sys.stdin, sys.stdout):
        mode = wintypes.DWORD()
        if not kernel.GetConsoleMode(msvcrt.get_osfhandle(stream.fileno()), ctypes.byref(mode)):
            raise ValueError("Redirected input or output cannot approve a formal run")


def confirm(payload: dict, current_payload: Callable[[], dict], *, label: str = "IID") -> Confirmation:
    """Ask once with a fresh prompt and recheck the confirmed payload."""
    require_console()
    fingerprint = canonical(payload)
    phrase = f"APPROVE {label} {fingerprint[:16]} {secrets.token_hex(4)}"
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    print(f"Authorization payload SHA-256: {fingerprint}", flush=True)
    print(f"Enter exactly: {phrase}", flush=True)
    try:
        entered = input("> ")
    except (EOFError, KeyboardInterrupt):
        raise ValueError("Local manual approval was not confirmed") from None
    require(entered == phrase, "Local manual approval confirmation does not match")
    timestamp = datetime.now(timezone.utc).isoformat()
    require(canonical(current_payload()) == fingerprint, "Authorization payload changed after confirmation")
    return Confirmation(uuid4().hex, fingerprint, entered, timestamp)


def protect_audit_directory(path: Path) -> dict[str, str]:
    """Limit Windows ACLs to the effective process user and Local System."""
    require(os.name == "nt" and path.resolve() == path, "Expected a non-redirected Windows approval directory")
    path.mkdir(exist_ok=True)
    require(path.resolve() == path, "Approval audit directory was redirected")
    program = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = r"""
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$system = [Security.Principal.SecurityIdentifier]::new('S-1-5-18')
$acl = [Security.AccessControl.DirectorySecurity]::new()
$acl.SetAccessRuleProtection($true,$false)
$inherit = [Security.AccessControl.InheritanceFlags]'ContainerInherit,ObjectInherit'
foreach ($sid in @($identity.User,$system)) {
    $rule = [Security.AccessControl.FileSystemAccessRule]::new(
        $sid,[Security.AccessControl.FileSystemRights]::FullControl,$inherit,
        [Security.AccessControl.PropagationFlags]::None,[Security.AccessControl.AccessControlType]::Allow)
    $acl.AddAccessRule($rule)
}
$target=$env:STAGE7B3C_LOCAL_APPROVAL_AUDIT_DIRECTORY
$directory=[IO.DirectoryInfo]::new($target)
$directory.SetAccessControl($acl)
$actual=$directory.GetAccessControl()
$actualRules=@($actual.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier]))
$allowed=@($identity.User.Value,$system.Value)
if (-not $actual.AreAccessRulesProtected -or @($actualRules | Where-Object {
    $_.IdentityReference.Value -notin $allowed -or $_.AccessControlType -ne 'Allow' -or $_.IsInherited
}).Count -ne 0 -or @($actualRules.IdentityReference.Value | Sort-Object -Unique).Count -ne @($allowed | Sort-Object -Unique).Count) {
    throw 'Unexpected approval audit ACL'
}
@{operator_windows_user=$identity.Name;operator_machine=[Environment]::MachineName} | ConvertTo-Json -Compress
"""
    result = subprocess.run([str(program), "-NoProfile", "-NonInteractive", "-Command", script],
                            env=os.environ | {"STAGE7B3C_LOCAL_APPROVAL_AUDIT_DIRECTORY": str(path)},
                            capture_output=True, encoding="utf-8", errors="replace", timeout=30)
    if result.returncode != 0:
        raise RuntimeError(f"Cannot restrict the approval audit ACL: {result.stderr.strip()}")
    operator = json.loads(result.stdout)
    require(operator.get("operator_windows_user") and operator.get("operator_machine"),
            "Could not identify the local approval process user and machine")
    return operator


class ApprovalAudit:
    """Persist confirmations and consume them exactly once, before training."""

    def __init__(self, path: Path):
        self.path = path.absolute()

    def _connect(self):
        require(self.path.resolve() == self.path, "Approval audit database was redirected")
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA synchronous = FULL")
            return db
        except BaseException:
            db.close()
            raise

    def consume(self, confirmation: Confirmation, payload: dict, operator: dict, *, resume=False) -> None:
        fingerprint = canonical(payload)
        require(fingerprint == confirmation.payload_sha256, "Authorization payload changed before consumption")
        record = {
            "authorization_id": confirmation.authorization_id,
            "authorization_mode": MODE,
            "operator_windows_user": operator["operator_windows_user"],
            "operator_machine": operator["operator_machine"],
            "approval_timestamp": confirmation.approval_timestamp,
            "authorization_payload_sha256": fingerprint,
            "exact_run_allowlist": payload["scope"]["matrix"],
            "confirmation_text": confirmation.confirmation_text,
            "authorization_status": "consumed",
            "authorization_payload": payload,
            "stage": payload["stage"],
            "experiment_id": payload["experiment_id"],
            "cryptographic_identity_authentication": False,
            "non_repudiation": False,
        }
        for field in ("preregistration_sha256", "dataset_index_sha256",
                      "resource_trace_sha256", "runtime_manifest_sha256"):
            if field in payload:
                record[field] = payload[field]
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS approvals (
                       authorization_id TEXT PRIMARY KEY, payload_sha256 TEXT NOT NULL, record TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                       sequence INTEGER PRIMARY KEY, authorization_id TEXT NOT NULL REFERENCES approvals,
                       event TEXT NOT NULL, recorded_utc TEXT NOT NULL, UNIQUE(authorization_id,event))""")
            require(db.execute("SELECT 1 FROM approvals WHERE authorization_id=?", (confirmation.authorization_id,)).fetchone()
                    is None, "Local manual authorization was already consumed")
            require(db.execute("SELECT 1 FROM events WHERE event='matrix_completed'").fetchone() is None,
                    "This matrix has already completed")
            require(db.execute("SELECT 1 FROM approvals WHERE payload_sha256<>?", (fingerprint,)).fetchone() is None,
                    "This matrix already has a different approved payload")
            if resume:
                require(db.execute(
                    "SELECT 1 FROM approvals JOIN events USING (authorization_id) "
                    "WHERE payload_sha256=? AND event='consumed'", (fingerprint,),
                ).fetchone() is not None, "Existing output has no matching local approval")
            db.execute("INSERT INTO approvals VALUES (?,?,?)", (confirmation.authorization_id, fingerprint,
                       json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)))
            self._event(db, confirmation.authorization_id, "operator_confirmed", confirmation.approval_timestamp)
            self._event(db, confirmation.authorization_id, "consumed")

    @staticmethod
    def _event(db, authorization_id, event, timestamp=None):
        db.execute("INSERT INTO events(authorization_id,event,recorded_utc) VALUES (?,?,?)",
                   (authorization_id,event,timestamp or datetime.now(timezone.utc).isoformat()))

    def finish(self, confirmation: Confirmation, *, completed: bool) -> None:
        with closing(self._connect()) as db, db:
            self._event(db, confirmation.authorization_id, "matrix_completed" if completed else "matrix_interrupted")


@contextmanager
def approved_run(project: Path, stage: str, payload_factory: Callable[[], dict]):
    """Consume one live console confirmation before any formal input or writer is opened."""
    require_console()
    payload = payload_factory()
    require(payload["stage"] == stage and payload["authorization_mode"] == MODE
            and payload["formal_training_authorized"] is False,
            "The approval payload does not match this formal stage")
    confirmation = confirm(payload, payload_factory, label=stage)
    with formal_gpu_lease():
        fingerprint = canonical(payload_factory())
        require(fingerprint == confirmation.payload_sha256 and canonical(payload) == fingerprint,
                "Authorization payload changed before consumption")
        output = project / payload["output"]
        require(output != project and output.is_relative_to(project) and output.resolve() == output,
                "The approved output must be contained in this project")
        audit_root = project / ".manual_approval"
        matrix_id = canonical({"stage": stage, "output": payload["output"]})
        audit = ApprovalAudit(audit_root / f"{stage}-{matrix_id}.sqlite3")
        resume = output.exists()
        require(not resume or audit.path.is_file(), "Existing output has no matching local approval")
        operator = protect_audit_directory(audit_root)
        audit.consume(confirmation, payload, operator, resume=resume)
        try:
            yield payload, fingerprint
        except BaseException:
            try:
                audit.finish(confirmation, completed=False)
            except (sqlite3.Error, OSError, ValueError) as audit_error:
                print(f"Could not append the interruption audit event: {audit_error}", file=sys.stderr)
            raise
        else:
            audit.finish(confirmation, completed=True)
