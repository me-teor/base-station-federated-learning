"""PF2 retention and derived exports over the existing opportunity transaction."""

from collections.abc import Callable, Mapping
from contextlib import closing
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import csv
from hashlib import sha256
import io
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import NamedTemporaryFile

from .stage7b2_pf import Opportunity, OpportunityStore, select_endpoint


MIB = 1024**2


class StorageGate(RuntimeError):
    """The previous logical commit remains the recovery boundary."""


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class RetentionPolicy:
    """Two restart slots, registered endpoint pins, and event-boundary pins."""

    time_targets: tuple[float, ...]
    byte_targets: tuple[int, ...]
    boundary_opportunities: tuple[int, ...]
    max_envelope_bytes: int
    max_db_bytes: int
    max_wal_bytes: int
    min_free_bytes: int
    max_export_bytes: int = 16 * MIB

    def __post_init__(self):
        limits = (self.max_envelope_bytes, self.max_db_bytes, self.max_wal_bytes, self.min_free_bytes, self.max_export_bytes)
        if any(type(v) is not int or v <= 0 for v in limits) or self.max_db_bytes < 4096:
            raise ValueError("Storage limits must be positive integers")
        if any(not isfinite(v) or v <= 0 for v in self.time_targets):
            raise ValueError("Invalid time endpoint")
        if any(type(v) is not int or v <= 0 for v in (*self.byte_targets, *self.boundary_opportunities)):
            raise ValueError("Invalid byte endpoint or boundary opportunity")

    @property
    def pins(self):
        return ([(f"time:{t:g}", "simulated_seconds", t) for t in self.time_targets]
                + [(f"bytes:{b}", "cumulative_bytes", b) for b in self.byte_targets])


def formal_storage_proposal() -> RetentionPolicy:
    """Bound disk use for one serial writer; formal execution needs authorization."""
    return RetentionPolicy((1500, 2500), (30_000_000_000, 60_000_000_000), (24, 25, 59, 60, 100),
                           48 * MIB, 800 * MIB, 1608 * MIB, 10 * 1024 * MIB, 128 * MIB)


class RetainedOpportunityStore(OpportunityStore):
    """Use the PF commit hook to include metrics, pins, and pruning atomically."""

    def __init__(self, database: Path, run_sha256: str, initial_model_sha256: str,
                 policy: RetentionPolicy, *, available: Callable[[Path], int] | None = None):
        self.policy = policy
        self.available = available if available is not None else lambda p: shutil.disk_usage(p).free
        self._active_connection: ContextVar[dict | None] = ContextVar("pf2_connection", default=None)
        self._page_size = None
        self._check_free(Path(database).parent)
        super().__init__(database, run_sha256, initial_model_sha256)
        with closing(self._connect()) as db:
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise StorageGate("Could not enable SQLite WAL")
            self._page_size = db.execute("PRAGMA page_size").fetchone()[0]
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS retention_policy (id INTEGER PRIMARY KEY CHECK(id=1), policy TEXT NOT NULL)")
                db.execute("""CREATE TABLE IF NOT EXISTS details (id INTEGER PRIMARY KEY REFERENCES commits(id),
                            simulated_seconds REAL NOT NULL, trace TEXT NOT NULL)""")
                db.execute("CREATE TABLE IF NOT EXISTS pins (label TEXT PRIMARY KEY, id INTEGER NOT NULL REFERENCES commits(id))")
                contract = _json(asdict(policy))
                db.execute("INSERT OR IGNORE INTO retention_policy VALUES (1, ?)", (contract,))
                if db.execute("SELECT policy FROM retention_policy").fetchone()[0] != contract:
                    raise ValueError("Retention policy differs from the existing store")

    def _check_free(self, directory: Path) -> None:
        reserve = self.policy.min_free_bytes + self.policy.max_wal_bytes + self.policy.max_export_bytes
        if self.available(directory) < reserve:
            raise StorageGate("Free space is below the reserve plus one WAL/export allowance")

    def _connect(self):
        db = super()._connect()
        try:
            db.execute("PRAGMA wal_autocheckpoint=0")
            db.execute("PRAGMA cache_spill=OFF")
            db.execute("PRAGMA temp_store=MEMORY")
            if self._page_size is not None:
                cap = self.policy.max_db_bytes // self._page_size
                effective = db.execute(f"PRAGMA max_page_count={cap}").fetchone()[0]
                if effective > cap:
                    raise StorageGate("Database already exceeds its page allowance")
            active = self._active_connection.get()
            if active is not None:
                active["connection"] = db
            return db
        except BaseException:
            db.close()
            raise

    def sizes(self) -> dict:
        def length(path):
            return path.stat().st_size if path.exists() else 0
        return {"database_bytes":length(self.database), "wal_bytes":length(Path(str(self.database)+"-wal")),
                "shm_bytes":length(Path(str(self.database)+"-shm"))}

    def prepare(self) -> None:
        """Require an empty WAL before new work and preserve the free-space floor."""
        self._check_free(self.database.parent)
        with closing(self._connect()) as db:
            busy, _, _ = db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if busy or self.sizes()["wal_bytes"]:
                raise StorageGate("Active reader prevented a clean WAL checkpoint")

    def _retain(self, db, number: int, elapsed: float, trace: Mapping) -> None:
        previous = db.execute("SELECT MAX(simulated_seconds) FROM details").fetchone()[0]
        if previous is not None and elapsed < previous:
            raise ValueError("Cumulative time moved backwards")
        db.execute("INSERT INTO details VALUES (?, ?, ?)", (number, elapsed, _json(dict(trace))))
        if number in self.policy.boundary_opportunities:
            db.execute("INSERT INTO pins VALUES (?, ?)", (f"op:{number}", number))

        row = db.execute("SELECT record FROM commits WHERE id=?", (number,)).fetchone()
        current = json.loads(row[0])
        if previous is not None and current["status"] == "aggregated" and elapsed == previous:
            raise ValueError("A completed aggregation must advance simulated time")
        for label, axis, target in self.policy.pins:
            if db.execute("SELECT 1 FROM pins WHERE label=?", (label,)).fetchone():
                continue
            horizon = elapsed if axis == "simulated_seconds" else current["cumulative_bytes"]
            if horizon < target:
                continue
            value = "details.simulated_seconds" if axis == "simulated_seconds" else "json_extract(commits.record,'$.cumulative_bytes')"
            picked = db.execute(f"""SELECT commits.id FROM commits JOIN details USING(id)
                              WHERE json_extract(commits.record,'$.status')='aggregated' AND {value}<=?
                              ORDER BY commits.id DESC LIMIT 1""", (target,)).fetchone()
            if picked:
                if db.execute("SELECT COUNT(*) FROM checkpoint_parts WHERE id=?", picked).fetchone()[0] != 2:
                    raise ValueError("Endpoint checkpoint unavailable inside the transaction")
                db.execute("INSERT INTO pins VALUES (?, ?)", (label, picked[0]))

        # Consecutive skips can span an endpoint crossing. Keep the last
        # complete model until the cutoff is decided, even after two skips.
        db.execute("""DELETE FROM checkpoint_parts WHERE id<? AND id NOT IN (SELECT id FROM pins)
                    AND id<>COALESCE((SELECT MAX(id) FROM commits
                                      WHERE json_extract(record,'$.status')='aggregated'),0)""", (number - 1,))

    def commit(self, opportunity: Opportunity, checkpoint: bytes, *, simulated_seconds: float,
               trace: Mapping, fault: Callable[[str], None] | None = None) -> bool:
        """Commit the ledger with exact-once storage effects; a stop can be post-commit."""
        if not isfinite(simulated_seconds) or simulated_seconds < 0:
            raise ValueError("Invalid simulated clock")
        if len(checkpoint) > self.policy.max_envelope_bytes:
            raise StorageGate("Checkpoint envelope exceeds its per-state allowance")
        encoded = _json(dict(trace))
        self.prepare()
        pending = {}
        token = self._active_connection.set(pending)
        telemetry = {}

        def integrate(phase):
            if phase == "before_commit":
                self._retain(pending["connection"], opportunity.opportunity_id, simulated_seconds, trace)
            if fault:
                fault(phase)

        # Keep the connection open through COMMIT and measurement. The base hook
        # fires after its connection closes, so measure while a reader owns WAL.
        try:
            with closing(super()._connect()) as observer:
                observer.execute("SELECT COUNT(*) FROM commits").fetchone()
                created = super().commit(opportunity, checkpoint, fault=integrate)
                telemetry = self.sizes()
        except sqlite3.OperationalError as exc:
            if (getattr(exc, "sqlite_errorcode", None) == getattr(sqlite3, "SQLITE_FULL", 13)
                    or "database or disk is full" in str(exc).lower()):
                raise StorageGate("SQLite returned SQLITE_FULL; consult the committed ledger") from exc
            raise
        finally:
            self._active_connection.reset(token)

        self.last_commit_sizes = telemetry
        if not created:
            with closing(self._connect()) as db:
                persisted = db.execute("SELECT simulated_seconds, trace FROM details WHERE id=?",
                                       (opportunity.opportunity_id,)).fetchone()
            if persisted != (simulated_seconds, encoded):
                raise ValueError("Conflicting duplicate opportunity details")
        if telemetry["wal_bytes"] > self.policy.max_wal_bytes:
            raise StorageGate("Committed WAL exceeded allowance; stop before the next opportunity")
        self.prepare()
        return created

    def read_checkpoint(self, number: int) -> tuple[dict, bytes] | None:
        """Verify an archived or current/previous logical opportunity."""
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            record = db.execute("SELECT record, checkpoint_sha FROM commits WHERE id=?", (number,)).fetchone()
            parts = db.execute("SELECT ordinal, data FROM checkpoint_parts WHERE id=? ORDER BY ordinal", (number,)).fetchall()
        if not parts:
            return None
        if record is None or [i for i, _ in parts] != [0, 1]:
            raise ValueError("Incomplete checkpoint parts")
        payload = b"".join(blob for _, blob in parts)
        if sha256(payload).hexdigest() != record[1]:
            raise ValueError("Checkpoint SHA-256 mismatch")
        return json.loads(record[0]), payload

    def retained(self) -> tuple[list[int], dict[str, int]]:
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            ids = [i for (i,) in db.execute("SELECT DISTINCT id FROM checkpoint_parts ORDER BY id")]
            pins = dict(db.execute("SELECT label, id FROM pins ORDER BY label"))
        return ids, pins

    def registered_endpoint(self, axis: str, target: float) -> dict:
        """Select a registered endpoint using its transaction-pinned checkpoint."""
        label, = [name for name,key,value in self.policy.pins if (axis,target)==(key,value)]
        events = [row | {"global_state_sha256":row["model_sha256"]} for row in self.snapshot()]
        _, pins = self.retained()
        pinned = self.read_checkpoint(pins[label]) if label in pins else None
        certified = {pinned[0]["global_model_version"]:pinned[0]["model_sha256"]} if pinned else {}
        result = select_endpoint(events,axis=axis,target=target,verified_checkpoints=certified)
        if result["endpoint_status"]=="observed":
            if pinned[0]["opportunity_id"] != result["observation"]["opportunity_id"]:
                raise ValueError("Endpoint pin and selected opportunity differ")
            result["checkpoint_sha256"] = pinned[0]["checkpoint_sha256"]
        return result

    def snapshot(self) -> list[dict]:
        """Give event and counter exporters the same committed read generation."""
        with closing(self._connect()) as db:
            records = db.execute("""SELECT commits.record, details.simulated_seconds, details.trace FROM commits
                                  JOIN details USING (id) ORDER BY id""").fetchall()
            return [json.loads(record) | {"simulated_seconds":elapsed,"trace":json.loads(trace)}
                    for record,elapsed,trace in records]


def _publish(path: Path, data: bytes, fault, phase: str) -> None:
    with NamedTemporaryFile(prefix=f".{path.name}-", suffix=".pending", dir=path.parent, delete=False) as target:
        target.write(data)
        target.flush()
        os.fsync(target.fileno())
        pending = Path(target.name)
    if fault:
        fault(phase)
    os.replace(pending, path)


def publish_views(store: RetainedOpportunityStore, directory: Path, *, fault=None) -> dict:
    """Repairable local exports; readers verify generation hashes in progress.json."""
    events = store.snapshot()
    if not events:
        raise ValueError("There is no committed generation to publish")
    columns = ("opportunity_id", "communication_round", "aggregation_count", "global_model_version",
               "attempted_bytes", "delivered_bytes", "accounted_bytes", "cumulative_bytes")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer,fieldnames=columns,extrasaction="ignore")
    writer.writeheader()
    writer.writerows(events)
    files = {"events.jsonl": "".join(_json(row)+"\n" for row in events).encode(),
             "communication.csv": buffer.getvalue().encode()}
    previous_temps = sum(p.stat().st_size for p in directory.glob(".*.pending"))
    if sum(map(len,files.values())) + previous_temps + 4096 > store.policy.max_export_bytes:
        raise StorageGate("Export and pending-file allowance exhausted")
    store._check_free(directory)
    last = events[-1]
    progress = {k:last[k] for k in ("opportunity_id","global_model_version","cumulative_bytes")}
    progress["files"] = {name:sha256(data).hexdigest() for name,data in files.items()}
    for name, data in files.items():
        _publish(directory/name, data, fault, "replace_"+name)
    _publish(directory/"progress.json", (_json(progress)+"\n").encode(), fault, "replace_progress.json")
    return progress


def read_published_generation(directory: Path) -> tuple[dict, list[dict], list[dict]]:
    """Read only a coherent committed generation from the repairable exports."""
    progress = json.loads((directory/"progress.json").read_bytes())
    files = {name:(directory/name).read_bytes() for name in ("events.jsonl","communication.csv")}
    if any(sha256(data).hexdigest()!=progress["files"][name] for name,data in files.items()):
        raise ValueError("Export generation is incomplete; rebuild views from the ledger")
    events = [json.loads(row) for row in files["events.jsonl"].splitlines()]
    comm = list(csv.DictReader(io.StringIO(files["communication.csv"].decode())))
    if len(events)!=len(comm) or any(any(event[key]!=int(value) for key,value in row.items())
                                     for event,row in zip(events,comm,strict=True)):
        raise ValueError("Derived communication counters disagree with the events")
    if any(events[-1][key]!=progress[key] for key in ("opportunity_id","global_model_version","cumulative_bytes")):
        raise ValueError("Derived progress disagrees with the ledger generation")
    return progress,events,comm
