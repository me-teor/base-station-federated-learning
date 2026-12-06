"""Endpoint and durable-opportunity primitives for the Stage 7B-2 preflight.

These primitives have no training entry point. The SQLite ledger is a local
transactional reference implementation for crash testing.
"""

from collections.abc import Callable, Iterable, Mapping
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sqlite3


def _is_sha256(value: str) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def select_endpoint(
    records: Iterable[Mapping],
    *,
    axis: str,
    target: float,
    verified_checkpoints: Mapping[int, str],
) -> dict:
    """Select the last committed aggregation at/below a supported budget."""
    if not isfinite(target) or target < 0:
        raise ValueError("Endpoint target must be finite and nonnegative")
    last = None
    horizon = 0
    prior_id = 0
    for row in records:
        value = row[axis]
        if not isfinite(value) or value < horizon or row["opportunity_id"] <= prior_id:
            raise ValueError("Endpoint input must be ordered and cumulative")
        if row["status"] == "aggregated" and value <= target:
            last = row
        horizon = value
        prior_id = row["opportunity_id"]
    endpoint = {"axis": axis, "target": target, "last_observed_axis_value": horizon}
    if not prior_id or horizon < target:
        return endpoint | {"endpoint_status": "outside_observed_support"}
    if last is None:
        return endpoint | {"endpoint_status": "missing_complete_aggregation"}
    version = last["global_model_version"]
    fingerprint = last["global_state_sha256"]
    if not _is_sha256(fingerprint) or verified_checkpoints.get(version) != fingerprint:
        return endpoint | {"endpoint_status": "missing_verified_checkpoint", "expected_model_version": version}
    # Use a nested round export to keep its status and metrics independent.
    return endpoint | {"endpoint_status": "observed", "opportunity_status": last["status"], "observation": dict(last)}


@dataclass(frozen=True)
class Opportunity:
    """One complete logical opportunity and its simulated byte delta."""

    opportunity_id: int
    status: str
    start_model_sha256: str
    model_sha256: str
    resource_sha256: str
    transfer_started: bool
    attempted_bytes: int
    delivered_bytes: int
    accounted_bytes: int

    def __post_init__(self) -> None:
        if type(self.opportunity_id) is not int or self.opportunity_id < 1:
            raise ValueError("Opportunity ID must be a positive integer")
        if self.status not in ("aggregated", "aggregation_failed", "skipped"):
            raise ValueError("Unknown opportunity status")
        if not all(_is_sha256(v) for v in (self.start_model_sha256, self.model_sha256, self.resource_sha256)):
            raise ValueError("Malformed fingerprint")
        counts = (self.attempted_bytes, self.delivered_bytes, self.accounted_bytes)
        if any(type(v) is not int or v < 0 for v in counts) or not self.delivered_bytes <= self.accounted_bytes <= self.attempted_bytes:
            raise ValueError("Invalid communication amounts")
        if type(self.transfer_started) is not bool or (any(counts) and not self.transfer_started):
            raise ValueError("Transfer accounting requires a started round")
        if self.status == "skipped" and self.transfer_started:
            raise ValueError("A skipped opportunity has no transfer")
        if self.status == "aggregated" and not self.delivered_bytes:
            raise ValueError("Aggregation requires delivered bytes")
        if self.status != "aggregated" and self.model_sha256 != self.start_model_sha256:
            raise ValueError("Only a successful aggregation may change the model")


class OpportunityStore:
    """Atomic local checkpoint and ledger commit with idempotent replay.

    The database retains every synthetic checkpoint. A formal adapter needs a
    reviewed retention/quota policy before using real-sized model envelopes.
    """

    def __init__(self, database: Path, run_sha256: str, initial_model_sha256: str):
        if not _is_sha256(run_sha256) or not _is_sha256(initial_model_sha256):
            raise ValueError("Malformed run or initial model fingerprint")
        self.database = Path(database)
        self.initial_model_sha256 = initial_model_sha256
        with closing(self._connect()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY CHECK(id=1), run TEXT, initial TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS commits (id INTEGER PRIMARY KEY, record TEXT NOT NULL, checkpoint_sha TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS checkpoint_parts (
                id INTEGER NOT NULL REFERENCES commits(id), ordinal INTEGER NOT NULL, data BLOB NOT NULL, PRIMARY KEY(id, ordinal))""")
            db.execute("INSERT OR IGNORE INTO identity VALUES (1, ?, ?)", (run_sha256, initial_model_sha256))
            if db.execute("SELECT run, initial FROM identity").fetchone() != (run_sha256, initial_model_sha256):
                raise ValueError("Store identity mismatch")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database)
        db.execute("PRAGMA synchronous = FULL")
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def records(self) -> list[dict]:
        """Read authoritative rows in opportunity order for both exports."""
        with closing(self._connect()) as db:
            return [json.loads(row) for (row,) in db.execute("SELECT record FROM commits ORDER BY id")]

    def lookup(self, opportunity_id: int) -> dict | None:
        """Check before dispatching work, including after reopening a store."""
        with closing(self._connect()) as db:
            row = db.execute("SELECT record FROM commits WHERE id = ?", (opportunity_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def resume_latest(self) -> tuple[dict, bytes] | None:
        """Read and verify the most recent committed checkpoint envelope."""
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            last = db.execute("SELECT id, record, checkpoint_sha FROM commits ORDER BY id DESC LIMIT 1").fetchone()
            if last is None:
                return None
            opportunity_id, record, digest = last
            payload = b"".join(chunk for (chunk,) in db.execute(
                "SELECT data FROM checkpoint_parts WHERE id=? ORDER BY ordinal", (opportunity_id,)))
            if sha256(payload).hexdigest() != digest:
                raise ValueError("Checkpoint envelope failed its integrity check")
            return json.loads(record), payload

    def commit(self, opportunity: Opportunity, checkpoint: bytes, *, fault: Callable[[str], None] | None = None) -> bool:
        """Return True once; identical replay returns False, conflicts fail."""
        if not isinstance(checkpoint, bytes) or not checkpoint:
            raise ValueError("Checkpoint envelope must be nonempty bytes")
        input_record = asdict(opportunity)
        opportunity_id = opportunity.opportunity_id
        digest = sha256(checkpoint).hexdigest()
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT record, checkpoint_sha FROM commits WHERE id=?", (opportunity_id,)).fetchone()
            if existing:
                prior_record, prior_digest = existing
                prior = json.loads(prior_record)
                if prior_digest != digest or any(prior[k] != v for k, v in input_record.items()):
                    raise ValueError("Conflicting duplicate commit")
                return False
            previous_row = db.execute("SELECT record FROM commits ORDER BY id DESC LIMIT 1").fetchone()
            previous = json.loads(previous_row[0]) if previous_row else {
                "opportunity_id": 0, "global_model_version": 0, "communication_round": 0, "cumulative_bytes": 0,
                "model_sha256": self.initial_model_sha256}
            if opportunity_id != previous["opportunity_id"] + 1 or opportunity.start_model_sha256 != previous["model_sha256"]:
                raise ValueError("Opportunity sequence or model chain mismatch")
            version = previous["global_model_version"] + int(opportunity.status == "aggregated")
            record = input_record | {
                "global_model_version": version, "aggregation_count": version,
                "communication_round": previous["communication_round"] + int(opportunity.transfer_started),
                "cumulative_bytes": previous["cumulative_bytes"] + opportunity.accounted_bytes,
                "checkpoint_sha256": digest,
            }
            db.execute("INSERT INTO commits VALUES (?, ?, ?)", (opportunity_id, json.dumps(record, allow_nan=False), digest))
            middle = max(1, len(checkpoint) // 2)
            db.execute("INSERT INTO checkpoint_parts VALUES (?, 0, ?)", (opportunity_id, checkpoint[:middle]))
            if fault is not None:
                fault("during_checkpoint")
            db.execute("INSERT INTO checkpoint_parts VALUES (?, 1, ?)", (opportunity_id, checkpoint[middle:]))
            if fault is not None:
                fault("before_commit")
        if fault is not None:
            fault("after_commit")
        return True

    def communication_records(self) -> list[dict]:
        """Derive the communication view from the same committed rows."""
        keys = ("opportunity_id", "communication_round", "aggregation_count", "global_model_version",
                "attempted_bytes", "delivered_bytes", "accounted_bytes", "cumulative_bytes")
        return [{key: row[key] for key in keys} for row in self.records()]
