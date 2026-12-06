"""IID-only dispatch, evaluation, archival and recovery atop the existing runner."""

from dataclasses import asdict, dataclass, replace
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from .experiment import _hash_state
from .server.server import evaluate
from .stage7b0 import PairedData, _canonical_sha, _indices_sha, _load_selected, _loader, _source_indices
from .stage7b2_release import require
from .stage7b2_runner import TransactionalCandidateRunner
from .stage7b2_runtime import _publish, formal_storage_proposal


BUDGET = 90_000_000_000
MIN_FREE = 34_640_000_000
PARTICIPANTS = 7
SAMPLES = 500
EPOCHS = 5
BATCH = 32
STEPS_PER_EPOCH = 16
STEPS_PER_CLIENT = EPOCHS * STEPS_PER_EPOCH
STEPS_PER_OPPORTUNITY = PARTICIPANTS * STEPS_PER_CLIENT
OPPORTUNITIES = 100
DIRECT_PINS = (79, 95)


def iid_retention():
    """Use the proven rolling store, with independent direct opportunity pins."""
    policy = formal_storage_proposal()
    return replace(policy, boundary_opportunities=tuple(sorted((*policy.boundary_opportunities, *DIRECT_PINS))))


def storage_envelope():
    """Budget the serial matrix including one active WAL and duplicate publication buffers."""
    policy = iid_retention()
    states = len(policy.boundary_opportunities) + len(policy.pins) + 3
    require(states * policy.max_envelope_bytes < policy.max_db_bytes, "Retained envelopes exceed the database")
    peak = 10 * policy.max_db_bytes + policy.max_wal_bytes + 11 * policy.max_export_bytes + policy.min_free_bytes
    return {"retained_states_upper": states, "retained_payload_upper_bytes": states * policy.max_envelope_bytes,
            "storage_arithmetic_peak_bytes": peak, "launch_floor_bytes": max(peak, MIN_FREE), **asdict(policy)}


@dataclass(frozen=True)
class CommonValidation:
    """Describe evaluation positions relative to the frozen pooled validation order."""

    pooled_ids: tuple[int, ...]
    label_skew_groups: tuple[tuple[int, ...], ...]
    native_iid_groups: tuple[tuple[int, ...], ...]

    @classmethod
    def from_files(cls, iid: Path, label_skew: Path):
        train, pooled, _, groups = _source_indices(iid)
        old_train, old_pooled, _, old_groups = _source_indices(label_skew)
        if not np.array_equal(train, old_train) or not np.array_equal(pooled, old_pooled):
            raise ValueError("Cross-partition ordered train or validation pools differ")
        return cls(tuple(map(int, pooled)), tuple(tuple(map(int, g)) for g in old_groups),
                   tuple(tuple(map(int, g)) for g in groups))

    def fingerprints(self):
        return {"pooled_sha256": _indices_sha(self.pooled_ids),
                "common_label_skew_groups_sha256": [_indices_sha(group) for group in self.label_skew_groups],
                "native_iid_groups_sha256": [_indices_sha(group) for group in self.native_iid_groups],
                "common_group_sizes": list(map(len, self.label_skew_groups))}

    def loaders(self, dataset, offset, device):
        positions = {value: offset + i for i, value in enumerate(self.pooled_ids)}
        return tuple(tuple(_loader(Subset(dataset, [positions[i] for i in group]), BATCH, device)
                           for group in groups) for groups in (self.label_skew_groups, self.native_iid_groups))


class DeferredCifar(Dataset):
    """Build all shard views from indices without opening image batches until iteration."""

    def __init__(self, root, indices):
        self.root, self.indices = root, indices
        self.dataset = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        if self.dataset is None:
            self.dataset = _load_selected(self.root, self.indices)
        return self.dataset[item]


class IidData(PairedData):
    """Retain the audited training sampler while evaluating on separate held-out views."""

    def __init__(self, cfg, bundle, label_skew, device, seed):
        from .stage7b2_release import digest

        self.seed, self.device, self.batch = seed, device, cfg["training"]["batch_size"]
        train, pooled, self.source_clients, _ = _source_indices(bundle)
        self.groups = CommonValidation.from_files(bundle, label_skew)
        data = DeferredCifar(Path(cfg["data"]["root"]), np.concatenate((train, pooled)))
        position = {int(value): index for index, value in enumerate(train)}
        self.shards = tuple(Subset(data, [position[int(value)] for value in shard]) for shard in self.source_clients)
        self.validation = _loader(Subset(data, range(len(train), len(data))), self.batch, device)
        self.common_validation, self.native_validation = self.groups.loaders(data, len(train), device)
        self.fingerprints = {"index_bundle_sha256": digest(bundle), "common_index_bundle_sha256": digest(label_skew),
                             "train_indices_sha256": _indices_sha(train),
                             "validation_indices_sha256": _indices_sha(pooled),
                             "client_indices_sha256": [_indices_sha(s) for s in self.source_clients],
                             "groups": self.groups.fingerprints()}

    def evaluation_rng_streams(self):
        """Expose persistent loader streams to the existing transaction RNG envelope."""
        groups = (("common", self.common_validation), ("iid_native", self.native_validation))
        return {"pooled_validation": self.validation.generator} | {
            f"{kind}_validation_{cid}": loader.generator
            for kind, loaders in groups for cid, loader in enumerate(loaders)
        }

    def endpoint_groups(self, model, device):
        def scores(loaders):
            values = [evaluate(model, loader, device).accuracy for loader in loaders]
            return {"accuracy_by_group": values, "worst_accuracy": min(values)}
        return {"common_label_skew": scores(self.common_validation),
                "iid_native": scores(self.native_validation), "groups": self.groups.fingerprints()}


class DispatchRejected(RuntimeError):
    """The opportunity was blocked before model transfer or a training batch."""


def check_dispatch(plan, *, payload, samples_per_client, batch_size, required_bytes=None):
    """Validate the actual CandidateLoop plan at its pre-transfer boundary."""
    decision, settings = plan.decision, plan.snapshot.config
    ids = tuple(decision.selected_client_ids)
    caps = dict(decision.per_client_epoch_cap)
    clients = {client.client_id: client for client in plan.snapshot.clients}
    remaining = settings.communication_budget_bytes - settings.accumulated_communication_bytes
    reserved = PARTICIPANTS * 2 * payload if required_bytes is None else required_bytes
    if remaining < reserved:
        raise DispatchRejected("communication_budget_exhausted")
    if (len(ids) != PARTICIPANTS or len(set(ids)) != PARTICIPANTS
            or not set(ids) <= set(decision.feasible_client_ids) or not set(ids) <= clients.keys()):
        raise DispatchRejected("strict_seven_feasible_clients_required")
    selected = [clients[cid] for cid in ids]
    if (batch_size != BATCH or any(caps[cid] != EPOCHS for cid in ids)
            or any(client.num_training_samples != samples_per_client or not client.online
                   or not client.uplink_available or not client.downlink_available for client in selected)):
        raise DispatchRejected("frozen_dispatch_workload_changed")
    exact = settings.shared_control_bytes + sum(client.model_download_bytes + client.model_upload_bytes
                                                + client.exclusive_control_bytes for client in selected)
    if (any((c.model_download_bytes, c.model_upload_bytes) != (payload, payload) for c in selected)
            or exact != reserved or decision.total_reserved_bytes != exact):
        raise DispatchRejected("communication_reservation_disagrees_with_frozen_payload")
    return {"selected_client_ids": list(ids), "feasible_client_ids": list(decision.feasible_client_ids),
            "reserved_bytes": exact, "remaining_bytes": remaining, "start_model_version": plan.global_model_version}


def _work_evidence(record, payload, expected_steps, samples_per_client):
    executions = record.executions
    downloads = sum(x.download.traffic.delivered_bytes for x in executions)
    uploads = sum(x.upload.traffic.delivered_bytes for x in executions if x.upload)
    steps = sum(x.work.local_steps for x in executions if x.work)
    included = set(record.included_client_ids)
    accepted_steps = sum(x.work.local_steps for x in executions if x.work and x.client_id in included)
    full = (record.status == "aggregated" and len(included) == len(executions) == PARTICIPANTS
            and included == set(record.selected_client_ids) and steps == accepted_steps == PARTICIPANTS * expected_steps
            and all(x.work and x.work.completed_epochs == EPOCHS and
                    x.work.local_steps == expected_steps and x.work.processed_samples == samples_per_client and
                    x.download.complete and x.upload and x.upload.complete and x.update_valid
                    for x in executions)
            and downloads == uploads == PARTICIPANTS * payload
            and record.communication.budget_bytes == downloads + uploads)
    return {"workload_verified": bool(full), "actual_sgd_steps": steps, "included_sgd_steps": accepted_steps,
            "actual_download_bytes": downloads, "actual_upload_bytes": uploads}


def checkpoint_identity(store, event):
    """Tie envelope SHA and contents to the exact opportunity and SQLite model/counters."""
    number = event["opportunity_id"]
    checkpoint = store.read_checkpoint(number)
    if checkpoint is None:
        raise ValueError(f"Retained checkpoint is missing at opportunity {number}")
    record, payload = checkpoint
    if any(record[k] != event[k] for k in ("opportunity_id", "global_model_version", "checkpoint_sha256", "model_sha256")):
        raise ValueError("Retained checkpoint points to another transaction")
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    cursor = [event[key] for key in ("opportunity_id", "communication_round", "aggregation_count",
                                     "global_model_version", "cumulative_bytes", "simulated_seconds")]
    if (saved["ledger_tail"] != cursor or saved["manifest"]["next_opportunity"] != number + 1
            or _hash_state(saved["model"]) != event["model_sha256"]):
        raise ValueError("Checkpoint cursor or tensor fingerprint differs from SQLite")
    return {"checkpoint_sha256": record["checkpoint_sha256"], "model_sha256": record["model_sha256"],
            "global_model_version": record["global_model_version"], "envelope_bytes": len(payload)}


def exact_endpoint(store, number):
    """Require that exact fulfilled opportunity, independently of budget endpoints."""
    if number not in DIRECT_PINS:
        raise ValueError("Unregistered direct endpoint")
    events = store.snapshot()
    event = next((row for row in events if row["opportunity_id"] == number), None)
    result = {"endpoint": f"op:{number}", "opportunity_id": number, "endpoint_status": "missing"}
    if event is None or event["status"] != "aggregated":
        return result | {"reason": "opportunity_not_committed" if event is None else "opportunity_not_aggregated"}
    if event["trace"]["evidence"].get("iid_work", {}).get("workload_verified") is False:
        return result | {"reason": "opportunity_workload_not_complete"}
    _, pins = store.retained()
    if pins.get(f"op:{number}") != number:
        raise ValueError("The direct archive has a missing or wrong opportunity pin")
    return result | checkpoint_identity(store, event) | {
        "endpoint_status": "observed", "validation": event["trace"]["validation"],
        "group_validation": event["trace"]["evidence"].get("group_validation"),
        "simulated_seconds": event["simulated_seconds"], "cumulative_bytes": event["cumulative_bytes"]}


def write_evidence(path, evidence):
    """Create an immutable evidence record with atomic publication."""
    data = (json.dumps(evidence, sort_keys=True, allow_nan=False) + "\n").encode()
    if path.exists():
        require(path.read_bytes() == data, f"Existing evidence differs: {path.name}")
        return
    _publish(path, data, None, path.stem)


class IidTransactionalRunner(TransactionalCandidateRunner):
    """Insert a guard into the exact planning call before CandidateLoop sends a model."""

    def __init__(self, *args, previous_partition=None, fixture=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.previous_partition = previous_partition
        self.samples_per_client = len(self.data.shards[0]) if fixture else SAMPLES
        self.expected_client_steps = EPOCHS * ((self.samples_per_client + BATCH - 1) // BATCH)
        require(len(self.data.shards) == 10 and all(len(s) == self.samples_per_client for s in self.data.shards),
                "IID participant roster or shard sizes differ")
        require(fixture or self.expected_client_steps == STEPS_PER_CLIENT, "Formal workload differs")
        self.journal_dir = self.directory / "iid_dispatch"
        self.journal_dir.mkdir(exist_ok=True)
        pending = [p.name for p in self.journal_dir.glob("*.pending")]
        for marker in self.journal_dir.glob("op-*.json"):
            number = int(marker.name.split("-")[1])
            if number > self.restored_from:
                pending.append(marker.name)
        if pending:
            raise RuntimeError(f"Uncommitted IID dispatch evidence requires operator review: {sorted(pending)}")
        for row in self.store.snapshot():
            if not row["trace"]["evidence"]["iid_work"]["workload_verified"]:
                raise RuntimeError("Committed partial or failed IID opportunity requires operator review")

    def advance(self, number, *, before_commit_evidence=None, fault=None):
        if self.store.lookup(number) is not None:
            return super().advance(number, fault=fault)
        original_prepare = self.loop._prepare
        marker_path = self.journal_dir / f"op-{number:03d}-intent.json"
        rejected_path = self.journal_dir / f"op-{number:03d}-rejected.json"

        def guarded_prepare(opportunity, resource):
            plan = original_prepare(opportunity, resource)
            gate = check_dispatch(plan, payload=self.payload, samples_per_client=self.samples_per_client,
                                  batch_size=self.data.batch)
            resource_sha = _canonical_sha(asdict(resource))
            if self.previous_partition is not None:
                old = self.previous_partition[opportunity - 1]
                old_record = old["trace"]["candidate_record"]
                if (resource_sha != old["resource_sha256"]
                        or gate["selected_client_ids"] != old_record["selected_client_ids"]
                        or gate["feasible_client_ids"] != old_record["plan"]["decision"]["feasible_client_ids"]
                        or gate["reserved_bytes"] != old["accounted_bytes"]
                        or old["global_model_version"] != gate["start_model_version"] + 1):
                    raise DispatchRejected("historical_dispatch_pairing_changed")
            write_evidence(marker_path, gate | {"opportunity_id": opportunity, "resource_sha256": resource_sha})
            return plan

        def collect(result):
            work = _work_evidence(result.record, self.payload, self.expected_client_steps, self.samples_per_client)
            extra = before_commit_evidence(result) if before_commit_evidence else {}
            if result.record.status == "aggregated" and number in DIRECT_PINS:
                if hasattr(self.data, "endpoint_groups"):
                    extra["group_validation"] = self.data.endpoint_groups(self.model, self.device)
            return extra | {"iid_work": work}

        self.loop._prepare = guarded_prepare
        try:
            committed = super().advance(number, before_commit_evidence=collect, fault=fault)
            if committed and not self.store.snapshot()[-1]["trace"]["evidence"]["iid_work"]["workload_verified"]:
                raise RuntimeError("Committed incomplete IID workload. Stop and retain the observed transfers")
            return committed
        except DispatchRejected as exc:
            write_evidence(rejected_path, {"opportunity_id": number, "reason": str(exc), "status": "blocked_before_transfer",
                                          "transfer_started": False, "right_censored": True})
            raise
        except Exception as exc:
            write_evidence(self.journal_dir / f"op-{number:03d}-failure.json",
                           {"opportunity_id": number, "reason": str(exc), "status": "execution_or_publication_failed",
                            "sqlite_commit_exists": self.store.lookup(number) is not None,
                            "local_events": self.journal.getvalue().splitlines()})
            raise
        finally:
            self.loop._prepare = original_prepare
