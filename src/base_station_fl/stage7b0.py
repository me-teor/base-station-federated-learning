"""Execute only the separately authorized, two-opportunity Stage 7B-0 interface check."""

import argparse
import ctypes
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
from time import perf_counter
import traceback

import numpy as np
import torch
import torchvision
from torch.utils.data import Subset, TensorDataset
from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import check_integrity
import yaml

from .algorithms.fedavg import aggregate_fedavg
from .algorithms.fedeff import FedEffSettings, decide_epochs
from .candidate import CandidateArm, CandidateLoop
from .candidate_experiment import TABLES, _append, _json, _read_csv, _write_tables
from .clients.monitoring import synchronize
from .experiment import _git_metadata, _hash_state
from .models.resnet18 import cifar_resnet18
from .monitoring_diagnostic import _loader, _shared_epoch_orders
from .resource_training import InfeasibleFedEffPlan, ResourceTraining, estimate_clients
from .server.server import evaluate
from .simulator.communication_export import native_communication_row
from .simulator.network import measure_model_payload
from .simulator.resources import ResourceProvider
from .stage7_calibration import _digest
from .stage7_preflight import _budget_decision, _validate_frozen
from .stopping_diagnostic import _copy_state, _online
from .utils.reproducibility import seed_everything


FORMAL_SHA = "bb6d1ba4af513b28703c5e56dbefdbbd94fca56241afb1af7d6a62fc090261f9"
INDEX_SHA = "12fc17f7a74c235af9ccd1eb487703b9beb11e80792d6df2ea60cc5e0fed9acf"
SHARD_SHA = "82a5ea14ed8e581051c6519548b73719ec16e1d80f24365a62d4eea8627d14c4"
FROZEN_COMMIT = "58dc86bfaefcf7d17364d742216c99709b01d4cf"
ARMS = ("FedAvg", "FedEff-Capped", "RA-M0-AVG", "RB-B1-M0-AVG", "RB-B2-M0-AVG",
        "RA-MB-Observe-AVG", "RB-B2-MB-Observe-NOVA")
SCENARIO = "static_homogeneous"
PARTITION = "label_skew_05"
SEED = 7211
OPPORTUNITIES = 2
FLAGS = {"classification": "INTERFACE_PREFLIGHT_ONLY", "statistics_status": "NOT_INCLUDED_IN_FORMAL_STATISTICS"}


def _canonical_sha(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def _indices_sha(values):
    return sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def _emit(stream, event, **fields):
    stream.write(json.dumps({"event": event, **fields}, allow_nan=False) + "\n")
    stream.flush()


def _memory():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (name, ctypes.c_uint64) for name in ("total", "available", "total_pagefile", "available_pagefile",
                                                 "total_virtual", "available_virtual", "available_extended_virtual")]
    class Counters(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("page_faults", ctypes.c_uint32)] + [
            (name, ctypes.c_size_t) for name in ("peak_working_set", "working_set", "peak_paged", "paged",
                                                 "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]

    system = MemoryStatus()
    system.length = ctypes.sizeof(system)
    process = Counters()
    process.length = ctypes.sizeof(process)
    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = ctypes.c_void_p
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(system)):
        raise OSError("Cannot read system memory status")
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle()), ctypes.byref(process), process.length):
        raise OSError("Cannot read process memory status")
    free, total = torch.cuda.mem_get_info()
    return {"system_total_bytes": system.total, "system_available_bytes": system.available,
            "process_working_set_bytes": process.working_set, "process_peak_working_set_bytes": process.peak_working_set,
            "gpu_free_bytes": free, "gpu_total_bytes": total,
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def _frozen(path):
    if _digest(path) != FORMAL_SHA:
        raise ValueError("Frozen formal YAML SHA-256 differs")
    cfg = yaml.safe_load(path.read_bytes())
    manifest = Path(cfg["data"]["split_indices_manifest"])
    if (cfg["formal_training_authorized"] is not False or cfg["monitoring"]["gain_stop_enabled"]
            or _digest(manifest) != INDEX_SHA or cfg["data"]["split_indices_manifest_sha256"] != INDEX_SHA):
        raise ValueError("Frozen index manifest or authorization state differs")
    if subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() != "main":
        raise ValueError("Stage 7B-0 requires main")
    subprocess.run(["git", "merge-base", "--is-ancestor", FROZEN_COMMIT, "HEAD"], check=True)
    stage = cfg["execution_batches"]["7B-0"]
    required = ([SEED], [PARTITION], [SCENARIO], OPPORTUNITIES, False)
    if tuple(stage[key] for key in ("seeds", "partitions", "scenarios", "interface_check_opportunities",
                                    "included_in_formal_statistics")) != required or tuple(cfg["arms"]) != ARMS:
        raise ValueError("The requested stage differs from the registered Stage 7B-0")
    if cfg["scenarios"][SCENARIO]["events"] or cfg["data"]["partitions"][PARTITION]["alpha"] != 0.5:
        raise ValueError("Wrong resource or data condition")
    root = manifest.parent.parent
    # Reuse the frozen read-only hash validator, including the 13 index bundles.
    curves = _validate_frozen(cfg, root)
    index_manifest = json.loads(manifest.read_text(encoding="utf-8"))
    row = next(r for r in index_manifest["files"] if (r.get("seed"), r.get("partition")) == (SEED, "label_skew"))
    shard = manifest.parent / row["file"]
    if row["sha256"] != SHARD_SHA or _digest(shard) != SHARD_SHA:
        raise ValueError("Frozen 7211 Label Skew bundle differs")
    return cfg, manifest, shard, curves


def _source_indices(shard):
    with np.load(shard, allow_pickle=False) as data:
        train, validation = data["train"], data["validation"]
        training_clients = tuple(data[f"train_{cid}"] for cid in range(10))
        validation_clients = tuple(data[f"validation_{cid}"] for cid in range(10))
    for indices, parts, size in ((train, training_clients, 500), (validation, validation_clients, 100)):
        merged = np.concatenate(parts)
        if (len(indices) != 10 * size or np.unique(indices).size != len(indices)
                or len(merged) != len(indices) or np.unique(merged).size != len(indices)
                or set(merged) != set(indices) or any(len(part) != size for part in parts)
                or indices.dtype.kind not in "iu" or min(indices) < 0 or max(indices) >= 50000):
            raise ValueError("Frozen client partition coverage differs from the protocol")
    if np.intersect1d(train, validation).size:
        raise ValueError("Frozen train and validation sets overlap")
    return train, validation, training_clients, validation_clients


def _load_selected(root, combined):
    """Decode only frozen samples, one integrity-checked CIFAR training batch at a time."""
    pixels = np.empty((len(combined), 3072), dtype=np.uint8)
    labels = np.empty(len(combined), dtype=np.int64)
    offset = 0
    for name, checksum in CIFAR10.train_list:
        path = root / CIFAR10.base_folder / name
        if not check_integrity(str(path), checksum):
            raise ValueError(f"Missing or invalid cached CIFAR-10 batch {name}")
        with path.open("rb") as stream:
            batch = pickle.load(stream, encoding="latin1")
        end = offset + len(batch["labels"])
        indices = np.flatnonzero((combined >= offset) & (combined < end))
        source = combined[indices] - offset
        pixels[indices] = batch["data"][source]
        labels[indices] = np.asarray(batch["labels"])[source]
        del batch
        offset = end
    if offset != 50000:
        raise ValueError("Unexpected CIFAR-10 official training size")
    images = torch.from_numpy(pixels).reshape(-1, 3, 32, 32).to(torch.float32).div_(255)
    images.sub_(images.new_tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1))
    images.div_(images.new_tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1))
    return TensorDataset(images, torch.from_numpy(labels))


class PairedData:
    def __init__(self, cfg, index_file, device, *, seed=SEED, local_validation=False):
        self.seed = seed
        train, validation, self.source_clients, validation_clients = _source_indices(index_file)
        combined = np.concatenate((train, validation))
        data = _load_selected(Path(cfg["data"]["root"]), combined)
        position = {int(value): i for i, value in enumerate(train)}
        self.shards = tuple(Subset(data, [position[int(i)] for i in shard]) for shard in self.source_clients)
        self.batch = cfg["training"]["batch_size"]
        self.device = device
        self.validation = _loader(Subset(data, range(len(train), len(combined))), self.batch, device)
        if local_validation:
            validation_position = {int(value): len(train) + i for i, value in enumerate(validation)}
            self.validation_shards = tuple(_loader(Subset(data, [validation_position[int(i)] for i in ids]),
                                                   self.batch, device) for ids in validation_clients)
            self.client_label_counts = {cid: np.bincount(data.tensors[1][shard.indices].numpy(), minlength=10).tolist()
                                        for cid, shard in enumerate(self.shards)}
        self.fingerprints = {"index_bundle_sha256": _digest(index_file), "train_indices_sha256": _indices_sha(train),
                             "validation_indices_sha256": _indices_sha(validation),
                             "client_indices_sha256": [_indices_sha(s) for s in self.source_clients]}

    def loaders(self, opportunity, cid, count, journal, evidence):
        order_seed = self.seed + 131 * opportunity + cid
        orders = _shared_epoch_orders(len(self.shards[cid]), count, order_seed)
        record = {"batch_order_seed": order_seed, "epoch_order_sha256": [
            _indices_sha(self.source_clients[cid][index]) for index in orders]}
        evidence[cid] = record
        _emit(journal, "client_training_started", opportunity_id=opportunity, client_id=cid, **record)
        return [_loader(Subset(self.shards[cid], order), self.batch, self.device) for order in orders]


class AuditedCandidate(CandidateLoop):
    def __init__(self, model, data, device, cfg, arm, curves, journal):
        super().__init__(model, data.shards, device, cfg, arm, monitor_curves=curves)
        self.data = data
        self.journal = journal
        self.batch_evidence = {}
        self.hashes = []

    def _epoch_loaders(self, opportunity, cid, cap):
        return self.data.loaders(opportunity, cid, cap, self.journal, self.batch_evidence)

    def _aggregate(self, updates):
        self.hashes = [_hash_state(update.state) for update in updates]
        _emit(self.journal, "aggregation_inputs", client_state_hashes_in_dispatch_order=self.hashes,
              actual_update_steps=[u.local_steps for u in updates], method=self.arm.aggregation)
        return super()._aggregate(updates)


def _provider(cfg):
    profile = cfg["resource_profiles"][cfg["scenarios"][SCENARIO]["profile"]]
    roster = [{k: v for k, v in spec.items() if k != "count"} for spec in profile for _ in range(spec["count"])]
    provider = ResourceProvider({"round_mode": "synchronous", "resources": {**cfg["resources"], "clients": roster},
                                 "events": []}, 10, OPPORTUNITIES, require_online=True)
    if provider.for_round(1) is not provider.for_round(2) or len(set(x for _, x in provider.for_round(1).clients)) != 1:
        raise ValueError("Expected the same homogeneous snapshot for both opportunities")
    return provider

def _hashes(model, state):
    parameters = set(dict(model.named_parameters()))
    bn_buffers = {f"{name}.{key}" for name, layer in model.named_modules()
                  if isinstance(layer, torch.nn.BatchNorm2d) for key, _ in layer.named_buffers(recurse=False)}
    return {"state_sha256": _hash_state(state),
            "parameters_sha256": _hash_state({key: value for key, value in state.items() if key in parameters}),
            "batchnorm_buffers_sha256": _hash_state({key: value for key, value in state.items() if key in bn_buffers})}


def _round_keys(opportunity, resource, phase, status, selected, included, state_before, state_after):
    return {"opportunity_id": opportunity, "resource_version": resource.version,
            "resource_sha256": _canonical_sha(asdict(resource)), "phase": phase, "status": status,
            "selected": tuple(selected), "included": tuple(included),
            "initial_round_state_sha256": state_before["state_sha256"], "global_state_sha256": state_after["state_sha256"]}


def _augment_round(row, metrics, validation_wall, started):
    row.update(macro_f1=metrics.macro_f1, balanced_accuracy=metrics.balanced_accuracy, accuracy=metrics.accuracy,
               validation_loss=metrics.loss, validation_wall_seconds=validation_wall,
               actual_opportunity_wall_seconds=perf_counter() - started)


def _append_client_participation(rows, keys, selected, included, eligible, histories):
    seen = set(selected)
    accepted = set(included)
    elig = set(eligible)
    for cid in range(10):
        state = histories.get(cid, {})
        rows.append({**keys, "client_id": cid, "time_feasible": cid in elig, "selected_client": cid in seen,
                     "included_in_aggregation": cid in accepted, **state})


def _candidate_runner(arm_name, arm, cfg, model, data, provider, curves, tables, versions, journal, audit,
                      *, after_opportunity=None):
    device = data.device
    loop = AuditedCandidate(model, data, device, cfg, arm, curves, journal)
    metrics = evaluate(model, data.validation, device)
    for opportunity in range(1, cfg["opportunities"] + 1):
        started = perf_counter()
        _emit(journal, "opportunity_started", opportunity_id=opportunity, before=versions[-1])
        loop.batch_evidence.clear()
        loop.hashes = []
        result = loop.step(opportunity, provider.for_round(opportunity))
        rec = result.record
        after = _hashes(model, loop.global_state)
        versions.append({"opportunity_id": opportunity, "global_model_version": rec.global_model_version, **after})
        validation_wall = 0.0
        if rec.included_client_ids:
            model.load_state_dict(loop.global_state)
            begin = perf_counter()
            metrics = evaluate(model, data.validation, device)
            validation_wall = perf_counter() - begin
        start_client = len(tables["clients"])
        _append(tables, result, metrics, validation_wall, arm.monitor, audit, after["state_sha256"],
                arm_name=arm_name, initial_digest=versions[-2]["state_sha256"])
        keys = _round_keys(opportunity, result.resource, "training", rec.status, rec.selected_client_ids,
                           rec.included_client_ids, versions[-2], after)
        opportunity_row = tables["opportunities"][-1]
        opportunity_row.update(keys)
        _augment_round(opportunity_row, metrics, validation_wall, started)
        if rec.communication_round is not None:
            tables["rounds"][-1].update(opportunity_row, aggregation_method=arm.aggregation)
        transfer = {execution.client_id: execution for execution in rec.executions}
        sent_hashes = dict(zip(rec.included_client_ids, loop.hashes, strict=True)) if rec.included_client_ids else {}
        for row in tables["clients"][start_client:]:
            cid = row["client_id"]
            execution = transfer[cid]
            row.update(loop.batch_evidence.get(cid, {}))
            row.update(phase="training", download_bytes=execution.download.traffic.delivered_bytes,
                       upload_bytes=execution.upload.traffic.delivered_bytes if execution.upload else 0,
                       control_bytes=execution.control.delivered_bytes,
                       state_before_sha256=versions[-2]["state_sha256"], returned_update_sha256=sent_hashes.get(cid))
        _append_client_participation(tables["participation"], keys, rec.selected_client_ids, rec.included_client_ids,
                                     rec.plan.decision.feasible_client_ids, {s.client_id: asdict(s) for s in rec.after})
        _emit(journal, "opportunity_logged", **opportunity_row)
        if after_opportunity is not None:
            after_opportunity(loop.global_state, opportunity_row)


class CompletedWork:
    """Actual counters consumed by the existing FedEff resource timing interface."""

    def __init__(self, report):
        self.local_epochs = report["executed_epochs"]
        self.local_steps = report["local_steps"]
        self.compute_time = report["local_wall_seconds"]


def _native_runner(arm_name, spec, cfg, model, data, provider, tables, versions, journal, audit, payload,
                   *, after_opportunity=None, expected_infeasible_initial_plan=False):
    device = data.device
    budget = cfg["budget"]
    is_fedeff = spec["dispatch"] == "fedeff"
    native = ResourceTraining(provider, payload, budget["aggregation_time_seconds"], [len(s) for s in data.shards],
                              data.batch, [spec.get("fixed_epochs", 1)] * 10,
                              settings=FedEffSettings(budget["baseline_epochs"], budget["edf"], spec["max_epochs"]) if is_fedeff else None,
                              mode=spec.get("mode", "static"))
    if budget["control_delay_seconds"] != 0:
        raise ValueError("The native Stage 7B-0 interface assumes zero control delay")
    state = _copy_state(model)
    for opportunity in range(1, cfg["opportunities"] + 1):
        started = perf_counter()
        _emit(journal, "opportunity_started", opportunity_id=opportunity, before=versions[-1])
        dispatch = native.prepare(opportunity)
        evidence, completion, local = {}, {}, {}
        training_started = perf_counter()

        def updates():
            for cid, epochs in dispatch.assignments:
                loaders = data.loaders(opportunity, cid, epochs, journal, evidence)
                report, trace = _online(model, state, loaders, {}, cfg, device, "M0", epochs)
                experience = CompletedWork(report)
                if (experience.local_epochs != epochs or report["returned_epoch"] != epochs or
                        sum(r["epoch_steps"] for r in trace) != experience.local_steps):
                    raise RuntimeError("Native local SGD did not complete the signed assignment")
                completion[cid] = experience
                sha = _hash_state(model.state_dict())
                local[cid] = {**evidence[cid], "executed_epochs": experience.local_epochs,
                              "sgd_steps": experience.local_steps, "update_steps": experience.local_steps,
                              "training_wall_seconds": experience.compute_time, "monitor_wall_seconds": 0.0,
                              "mb_cpu_seconds": 0.0, "mb_device_seconds": 0.0, "simulated_monitor_seconds": 0.0,
                              "returned_update_sha256": sha}
                _emit(journal, "client_update_ready", opportunity_id=opportunity, client_id=cid, **local[cid])
                # FedAvg accumulates synchronously before this single reusable model is overwritten.
                yield model.state_dict(), len(data.shards[cid])

        state = aggregate_fedavg(updates())
        synchronize(device)
        training_wall = perf_counter() - training_started
        timing, paths = native.account(dispatch, completion, real_round_wall_time=perf_counter() - started)
        if timing.successful_uploads != len(dispatch.assignments) or timing.successful_downloads != len(dispatch.assignments):
            raise RuntimeError("Native interface received a failed directional transfer")
        after = _hashes(model, state)
        model.load_state_dict(state)
        versions.append({"opportunity_id": opportunity, "global_model_version": opportunity, **after})
        next_plan, plan_error = None, None
        if is_fedeff and opportunity == 1:
            try:
                next_plan = native.initialize_next(dispatch, completion)
            except InfeasibleFedEffPlan as exc:
                plan_error = exc
        eval_started = perf_counter()
        metrics = evaluate(model, data.validation, device)
        validation_wall = perf_counter() - eval_started

        ids = tuple(cid for cid, _ in dispatch.assignments)
        key = _round_keys(opportunity, dispatch.snapshot, dispatch.phase, "aggregated", ids, ids, versions[-2], after)
        control = dict(dispatch.control_bytes)
        own_control = sum(control.values())
        cumulative_control = native._control_total
        total_bytes = timing.cumulative_communication_bytes + cumulative_control
        row = {**key, "communication_round": opportunity, "aggregation_count": opportunity,
               "global_model_version": opportunity, "round_seconds": timing.simulated_round_time,
               "cumulative_simulated_seconds": timing.cumulative_simulated_time,
               "cumulative_communication_bytes": total_bytes, "successful_upload_count": opportunity * len(ids),
               "successful_aggregation_count": opportunity, "idle_seconds": 0,
               "scheduler_wall_seconds": dispatch.scheduler_seconds + (next_plan.scheduler_seconds if next_plan else 0),
               "native_plan_version": dispatch.signed.version if dispatch.signed else None,
               "native_ert": (next_plan or dispatch.signed).decision.ert if (next_plan or dispatch.signed) else None,
               "reason": str(plan_error) if plan_error else None}
        _augment_round(row, metrics, validation_wall, started)
        tables["opportunities"].append(row)
        tables["rounds"].append({**row, "aggregation_method": "AVG",
                                 "effective_local_steps": sum(r.local_steps for r in completion.values()) / len(ids),
                                 "barrier_seconds": timing.simulated_round_time - timing.aggregation_time,
                                 "mean_wait_seconds": timing.average_waiting_time, "max_wait_seconds": timing.maximum_waiting_time,
                                 "simulated_aggregation_seconds": timing.aggregation_time,
                                 "training_and_aggregation_wall_seconds": timing.real_round_wall_time,
                                 "whole_local_phase_wall_seconds": training_wall})
        traffic_context = {**key, "arm": arm_name, **{field: row[field] for field in
                           ("communication_round", "aggregation_count", "global_model_version")}}
        tables["communication_ledger"].append(native_communication_row(
            traffic_context, timing, control_bytes=own_control, cumulative_control_bytes=cumulative_control,
            sends_control=is_fedeff,
        ))
        for path in paths:
            cid = path.client_id
            tables["clients"].append({**key, **local[cid], "client_id": cid, "cap": dict(dispatch.assignments)[cid],
                                      "steps_per_epoch": native.steps_per_epoch[cid], "upload_bytes": path.upload_bytes,
                                      "download_bytes": path.download_bytes, "control_bytes": control[cid],
                                      "simulated_client_seconds": path.completion_time, "waiting_seconds": path.waiting_time,
                                      "simulated_sgd_seconds": path.sgd_time, "download_seconds": path.download_time,
                                      "upload_seconds": path.upload_time, "successful_upload_count": opportunity,
                                      "state_before_sha256": versions[-2]["state_sha256"],
                                      "start_model_version": opportunity - 1, "included": True, "successfully_uploaded": True})
        _append_client_participation(tables["participation"], key, ids, ids, ids,
                                     {cid: {"successful_upload_count": opportunity,
                                            "aggregation_inclusion_count": opportunity} for cid in ids})
        tables["scheduler_decisions"].extend(native.decision_rows(dispatch, "execution", completion))
        if next_plan is not None:
            tables["scheduler_decisions"].extend(native.initial_plan_rows(next_plan, dispatch))
        _emit(audit, "native_dispatch", **key, resource_snapshot=asdict(dispatch.snapshot), assignments=dispatch.assignments,
              next_plan=asdict(next_plan) if next_plan else None)
        _emit(journal, "opportunity_logged", **row)
        if after_opportunity is not None:
            after_opportunity(state, row)
        if plan_error is not None:
            if expected_infeasible_initial_plan:
                return str(plan_error)
            raise RuntimeError("FedEff initial plan is infeasible") from plan_error
        if is_fedeff and opportunity == 1 and expected_infeasible_initial_plan:
            raise RuntimeError("FedEff initial plan contradicts the frozen resource preflight")
    return None

def _check_run(tables, versions, payload, expected, arm, data):
    cumulative = 0
    endpoints = {}
    if len(tables["opportunities"]) != OPPORTUNITIES or len(versions) != OPPORTUNITIES + 1:
        raise RuntimeError("The arm did not complete the two planned opportunities")
    for opportunity in range(1, OPPORTUNITIES + 1):
        event = tables["opportunities"][opportunity - 1]
        led = tables["communication_ledger"][opportunity - 1]
        round_row = tables["rounds"][opportunity - 1]
        if any(r["opportunity_id"] != opportunity or r["communication_round"] != opportunity for r in (event, led, round_row)):
            raise RuntimeError("Mismatched opportunity or duplicated communication round")
        clients = [r for r in tables["clients"] if r["opportunity_id"] == opportunity]
        ids = [r["client_id"] for r in clients]
        if (event["status"] != "aggregated" or len(ids) != len(set(ids)) or sorted(ids) != sorted(event["included"])
                or any(row["global_model_version"] != opportunity or row["aggregation_count"] != opportunity
                       for row in (event, led, round_row))):
            raise RuntimeError("Missing/duplicate update or model-version advancement")
        participation = [r for r in tables["participation"] if r["opportunity_id"] == opportunity]
        if len(participation) != 10 or {r["client_id"] for r in participation} != set(range(10)):
            raise RuntimeError("Participation ledger must include every registered client")
        endpoints[opportunity] = tuple(r["client_id"] for r in participation if r["time_feasible"])

        direction = len(clients) * payload
        cumulative += led["budget_bytes"]
        if (led["download_bytes"] != led["upload_bytes"] or led["upload_bytes"] != direction
                or led["successful_uploads_this_opportunity"] != len(ids)
                or led["successful_downloads_this_opportunity"] != len(ids)
                or led["successful_aggregations_this_opportunity"] != 1
                or led["budget_bytes"] != 2 * direction + led["control_delivered_bytes"]
                or cumulative != led["cumulative_bytes"] or cumulative != event["cumulative_communication_bytes"]):
            raise RuntimeError("Directional bytes or once-only communication accounting differ")
        if led["control_delivered_bytes"] != sum(r["control_bytes"] for r in clients):
            raise RuntimeError("Control bytes differ from the serial dispatch")
        work = expected[arm, opportunity]
        if len(ids) != work["participants"] or any(r["executed_epochs"] != work["cap"] for r in clients):
            raise RuntimeError("Actual selection or Epochs differ from the static preflight")
        if event["resource_sha256"] != work["resource_sha256"] or event.get("execution_coverage_violation"):
            raise RuntimeError("The closed loop departed from the pinned static snapshot or quorum")
        for r in clients:
            cid = r["client_id"]
            expected_seed = SEED + 131 * opportunity + cid
            order = [_indices_sha(data.source_clients[cid][indices])
                     for indices in _shared_epoch_orders(500, r["executed_epochs"], expected_seed)]
            if (r["batch_order_seed"] != expected_seed or r["epoch_order_sha256"] != order
                    or r["sgd_steps"] != 16 * r["executed_epochs"] or r["update_steps"] != r["sgd_steps"]
                    or r["start_model_version"] != opportunity - 1
                    or r["state_before_sha256"] != versions[opportunity - 1]["state_sha256"]
                    or not r.get("returned_update_sha256")):
                raise RuntimeError("Batch-order, actual optimizer step or broadcast evidence differs")
        barrier = max(r["simulated_client_seconds"] for r in clients)
        if not math.isclose(event["round_seconds"], barrier + round_row["simulated_aggregation_seconds"], abs_tol=1e-10):
            raise RuntimeError("Simulated time overcounts the synchronization barrier")
        if not all(math.isfinite(event[key]) for key in ("accuracy", "validation_loss", "macro_f1")):
            raise RuntimeError("Nonfinite validation metrics")
        if arm == "RB-B2-MB-Observe-NOVA":
            effective = sum(r["sgd_steps"] for r in clients) / len(clients)
            if round_row["aggregation_method"] != "NOVA" or round_row["effective_local_steps"] != effective:
                raise RuntimeError("FedNova must use actual successful SGD steps")
    if arm == "FedEff-Capped" and [r["phase"] for r in tables["opportunities"]] != ["initialization", "training"]:
        raise RuntimeError("FedEff initialization must occupy the first opportunity")
    return endpoints


def _plan(cfg, provider, curves, payload):
    budget = cfg["budget"]
    out = {}
    for opportunity in range(1, OPPORTUNITIES + 1):
        resource = provider.for_round(opportunity)
        resource_sha = _canonical_sha(asdict(resource))
        for arm, spec in cfg["arms"].items():
            policy = spec["dispatch"]
            if policy == "fixed":
                caps = [spec["fixed_epochs"]] * 10
            elif policy == "fedeff":
                if opportunity == 1:
                    caps = [spec["initial_epochs"]] * 10
                else:
                    plan = decide_epochs(estimate_clients(resource, payload, dict.fromkeys(range(10), 16)),
                                         FedEffSettings(budget["baseline_epochs"], budget["edf"], spec["max_epochs"]))
                    caps = [row.assigned_epochs for row in plan.clients]
            else:
                mode = policy + "_mb" if spec["monitor"] == "MB-Observe" else policy
                decision = _budget_decision(cfg, resource, mode, opportunity, 0, 16, curves,
                                            cfg["monitoring"]["main_curve_multiplier"], payload)
                caps = [dict(decision.per_client_epoch_cap)[cid] for cid in decision.selected_client_ids]
            if not caps or caps[0] is None or min(caps) != max(caps) or caps[0] < 1:
                raise ValueError(f"No common valid Epoch assignment in static preflight: {arm}")
            out[arm, opportunity] = {"arm": arm, "opportunity_id": opportunity, "participants": len(caps),
                                      "cap": caps[0], "resource_sha256": resource_sha}
    return out


def _run_arm(loc, arm, spec, cfg, data, initial, fingerprints, provider, curves, expected, payload):
    loc.mkdir()
    provenance = {**FLAGS, **fingerprints, "arm": arm, "seed": SEED, "scenario": SCENARIO, "partition": PARTITION,
                  "registered_opportunities": OPPORTUNITIES, "formal_training_authorized": False}
    with (loc / "config.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump({**provenance, **cfg, "selected_arm": spec, "resource_snapshot": asdict(provider.for_round(1))},
                       stream, sort_keys=False)
    payload_record = {**provenance, "effective_config_sha256": _digest(loc / "config.yaml")}
    device = data.device
    torch.cuda.reset_peak_memory_stats(device)
    began = perf_counter()
    model = cifar_resnet18().to(device)
    model.load_state_dict(initial)
    initial_digest = _hashes(model, model.state_dict())
    if initial_digest != fingerprints["initial_model"]:
        raise RuntimeError("The independent arm did not load the common initial model")
    versions = [{"opportunity_id": 0, "global_model_version": 0, **initial_digest}]
    tables = {name: [] for name in (*TABLES, "participation")}
    error = None
    eligible = None
    try:
        with ((loc / "journal.jsonl").open("x", encoding="utf-8") as journal,
              (loc / "opportunity_snapshots.jsonl").open("x", encoding="utf-8") as audit):
            if spec["dispatch"] in ("fixed", "fedeff"):
                _native_runner(arm, spec, cfg, model, data, provider, tables, versions, journal, audit, payload)
            else:
                candidate = CandidateArm(spec["dispatch"], spec["monitor"], spec["aggregation"])
                _candidate_runner(arm, candidate, cfg, model, data, provider, curves, tables, versions, journal, audit)
        eligible = _check_run(tables, versions, payload, expected, arm, data)
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        raise
    finally:
        hit = next((row for row in tables["opportunities"] if row["status"] == "aggregated"
                    and row["accuracy"] >= cfg["accuracy_target"]), None)
        _json(loc / "model_hashes.json", {"global_versions": versions, "client_update_hashes": [
            {key: row.get(key) for key in ("opportunity_id", "client_id", "returned_update_sha256")}
            for row in tables["clients"]]})
        _write_tables(loc, tables)
        _json(loc / "metadata.json", {**payload_record, "status": "failed" if error else "completed",
              "completed_opportunities": len(tables["opportunities"]), "target_status": "reached" if hit else "right_censored",
              "first_hit_opportunity": hit["opportunity_id"] if hit else None, "error": error,
              "wall_seconds": perf_counter() - began, "memory": _memory()})
    return tables, eligible


def run(config_path, output):
    cfg, manifest, index_file, curves = _frozen(config_path)
    expected_parent = Path("outputs/experiments/stage7b0").resolve()
    if output.resolve().parent != expected_parent:
        raise ValueError("Use a new subdirectory of outputs/experiments/stage7b0")
    output.mkdir(parents=True, exist_ok=False)
    (output / "formal_snapshot.yaml").write_bytes(config_path.read_bytes())
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available() or "RTX 4060 Laptop GPU" not in torch.cuda.get_device_name():
        raise RuntimeError("The authorized GPU is unavailable")
    device = torch.device("cuda")
    torch.set_num_threads(cfg["training"]["cpu_threads"])
    seed_everything(SEED, seed_torch=True, deterministic_torch=cfg["training"]["deterministic"])
    start = perf_counter()
    base_meta = {**FLAGS, **_git_metadata(), "seed": SEED, "scenario": SCENARIO, "partition": PARTITION,
                 "allowed_arms": ARMS, "planned_opportunities": 14, "formal_training_authorized": False,
                 "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
                 "torchvision": torchvision.__version__, "memory_before": _memory()}
    compiled = {"opportunities": OPPORTUNITIES, "device": "cuda", "seed": SEED, "training": {**cfg["training"], "opportunities": OPPORTUNITIES},
                "formal_reference_opportunities": cfg["training"]["opportunities"],
                "budget": cfg["budget"], "monitoring": {**cfg["monitoring"],
                "budget_upper_seconds": cfg["monitoring"]["per_client_monitor_limit_seconds"]},
                "accuracy_target": cfg["endpoints"]["accuracy_target"]}
    done, all_tables, paired, current = [], {key: [] for key in ("opportunities", "rounds", "clients", "communication_ledger",
                                                                 "participation")}, {}, None
    summary = []
    failure = None
    protection = {config_path: FORMAL_SHA, manifest: INDEX_SHA, index_file: SHARD_SHA}
    try:
        provider = _provider(cfg)
        template = cifar_resnet18()
        initial = _copy_state(template)
        payload = measure_model_payload(template).total_bytes
        expected = _plan(cfg, provider, curves, payload)
        _write_tables(output, {"analytical_precheck": list(expected.values())})
        data = PairedData(cfg, index_file, device)
        fingerprints = {**data.fingerprints, "formal_yaml_sha256": FORMAL_SHA, "index_manifest_sha256": INDEX_SHA,
                        "calibration_curve_sha256": cfg["monitoring"]["calibration_curve_sha256"],
                        "resource_sha256": _canonical_sha(asdict(provider.for_round(1))), "initial_model": _hashes(template, initial),
                        "runner_sha256": _digest(Path(__file__))}
        _json(output / "preflight_identity.json", {**fingerprints, "payload_bytes_per_direction": payload,
                                                   "resource_snapshot": asdict(provider.for_round(1))})
        with (output / "config.yaml").open("x", encoding="utf-8") as stream:
            yaml.safe_dump({**FLAGS, **compiled, **fingerprints, "resource_snapshot": asdict(provider.for_round(1)),
                            "arms": cfg["arms"], "formal_training_authorized": False}, stream, sort_keys=False)
        scaled = {speed: tuple(curves[speed, k] * cfg["monitoring"]["main_curve_multiplier"]
                               for k in range(1, cfg["training"]["max_epochs"] + 1))
                  for speed in set(cfg["resources"]["compute_multipliers"].values())}
        for current in ARMS:
            loc = output / current
            tables, paired[current] = _run_arm(loc, current, cfg["arms"][current], compiled, data, initial,
                                                fingerprints, provider, scaled, expected, payload)
            for name in all_tables:
                all_tables[name].extend({"arm": current, **record} for record in tables[name])
            last = tables["opportunities"][-1]
            arm_meta = json.loads((loc / "metadata.json").read_text(encoding="utf-8"))
            summary.append({"arm": current, "status": "completed", "completed_opportunities": len(tables["opportunities"]),
                            "total_sgd_steps": sum(r["sgd_steps"] for r in tables["clients"]),
                            "total_upload_bytes": sum(r["upload_bytes"] for r in tables["communication_ledger"]),
                            "total_download_bytes": sum(r["download_bytes"] for r in tables["communication_ledger"]),
                            "total_control_bytes": sum(r["control_delivered_bytes"] for r in tables["communication_ledger"]),
                            "successful_uploads": last["successful_upload_count"], "aggregation_count": last["aggregation_count"],
                            "last_accuracy": last["accuracy"], "last_loss": last["validation_loss"], "last_macro_f1": last["macro_f1"],
                            "simulated_seconds": last["cumulative_simulated_seconds"], "wall_seconds": arm_meta["wall_seconds"],
                            "target_status": arm_meta["target_status"], "monitor_wall_seconds": sum(
                                r["monitor_wall_seconds"] for r in tables["clients"]),
                            **arm_meta["memory"]})
            done.append(current)
            print(f"{current}: 2/2 opportunities completed", flush=True)
        if paired["RB-B1-M0-AVG"] != paired["RB-B2-M0-AVG"]:
            raise RuntimeError("B1/B2 used different time-feasible sets")
        if len(all_tables["opportunities"]) != 14:
            raise RuntimeError("Expected exactly 14 finalized opportunities")
    except Exception as exc:
        failure = {"arm": current, "type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        raise
    finally:
        protected = {p.as_posix(): {"expected": value, "observed_after": _digest(p)}
                    for p, value in protection.items()}
        _write_tables(output, {**all_tables, "arm_summary": summary})
        _json(output / "model_hashes.json", {arm: json.loads((output / arm / "model_hashes.json").read_text(encoding="utf-8"))
                                             for arm in done})
        _json(output / "metadata.json", {**base_meta, "status": "failed" if failure else "completed",
                                          "completed_arms": done, "completed_opportunities": len(all_tables["opportunities"]),
                                          "real_run_wall_seconds": perf_counter() - start, "memory_after": _memory(),
                                          "protected_sha256": protected, "error": failure})
        if any(v["expected"] != v["observed_after"] for v in protected.values()):
            raise RuntimeError("A frozen input changed during Stage 7B-0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
