"""Execute the separately authorized and frozen Stage 7B-1 main stratum."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter
import traceback

import torch
import torchvision
import yaml

from .algorithms.fedeff import FedEffSettings, decide_epochs
from .candidate import CandidateArm
from .candidate_experiment import TABLES, _json, _write_tables
from .experiment import _git_metadata, _hash_state
from .local_manual_approval import MODE, approved_run, code_version
from .models.resnet18 import cifar_resnet18
from .resource_training import estimate_clients
from .server.server import evaluate
from .simulator.communication_export import NOT_APPLICABLE
from .simulator.network import measure_model_payload
from .stage7_calibration import _digest as _small_digest
from .stage7_preflight import _resource_provider, _validate_frozen
from .stage7b0 import (
    ARMS, FORMAL_SHA, INDEX_SHA, FROZEN_COMMIT, PairedData, _candidate_runner,
    _canonical_sha, _emit, _hashes, _indices_sha, _memory, _native_runner,
)
from .monitoring_diagnostic import _shared_epoch_orders
from .utils.reproducibility import seed_everything


SEEDS = (7211, 7213, 7219, 7229, 7237)
SCENARIO = "strong_communication"
PARTITION = "label_skew_05"
OPPORTUNITIES = 100
INTERFACE_COMMIT = "1a8bb7ce818ba1e89b690e6eb3d6df06a8006015"
PROJECT = Path(__file__).resolve().parents[2]
MATRIX_ROOT = Path("outputs/experiments/stage7b1")
STAGE = "7B-1"


class IntegrityError(RuntimeError):
    """An invalid run or an unpaired input interrupts the approved sequence."""


def require(condition, reason):
    if not condition:
        raise IntegrityError(reason)


def _sha_file(path):
    hasher = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_frozen(paths):
    for path, digest in paths.items():
        require(_small_digest(path) == digest, f"Frozen SHA-256 differs for {path}")


def reviewed_scope(cfg):
    """Only the registered static Label Skew matrix may be confirmed."""
    plan = cfg["execution_batches"][STAGE]
    require(tuple(cfg["formal_seeds"]) == SEEDS and tuple(cfg["arms"]) == ARMS
            and plan["seeds"] == "all_formal" and plan["partitions"] == [PARTITION]
            and plan["scenarios"] == [SCENARIO] and cfg["training"]["opportunities"] == OPPORTUNITIES
            and cfg["formal_training_authorized"] is False and cfg["monitoring"]["gain_stop_enabled"] is False,
            "The loaded configuration is outside the authorized batch")
    return {
        "scenario": SCENARIO, "partition": PARTITION, "opportunities": OPPORTUNITIES,
        "matrix": [{"seed": seed, "arm": arm} for seed, arm in product(SEEDS, ARMS)],
    }


def _formal_configuration(config_path):
    contents = config_path.read_bytes()
    require(sha256(contents).hexdigest() == FORMAL_SHA, "Frozen formal YAML SHA-256 differs")
    return yaml.safe_load(contents), contents


def _approval_payload(config_path, output):
    require(Path.cwd().resolve() == PROJECT, "Start from the project root")
    require(output.parent == PROJECT / MATRIX_ROOT and output.resolve() == output and not output.exists(),
            "The approved output must be a new subdirectory of outputs/experiments/stage7b1")
    cfg, _ = _formal_configuration(config_path)
    scope = reviewed_scope(cfg)
    return {
        "stage": STAGE, "experiment_id": output.name, "authorization_mode": MODE,
        "formal_training_authorized": False, "output": output.relative_to(PROJECT).as_posix(),
        "formal_config_sha256": FORMAL_SHA, "dataset_index_sha256": INDEX_SHA,
        "code_version": code_version(PROJECT), "scope": scope,
    }


def _inputs(config_path):
    cfg, snapshot = _formal_configuration(config_path)
    reviewed_scope(cfg)
    require(subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() == "main", "Expected main")
    for commit in (FROZEN_COMMIT, INTERFACE_COMMIT):
        subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], check=True)
    manifest_path = Path(cfg["data"]["split_indices_manifest"])
    _assert_frozen({manifest_path: INDEX_SHA})
    manifest = _read(manifest_path)
    reference_curves = _validate_frozen(cfg, manifest_path.parent.parent)
    index = {r["seed"]: (manifest_path.parent / r["file"], r["sha256"]) for r in manifest["files"]
             if r["role"] == "formal_indices_only" and r["partition"] == "label_skew"}
    require(set(index) == set(SEEDS), "Missing registered Label Skew index file")
    protected = {config_path: FORMAL_SHA, manifest_path: INDEX_SHA,
                 Path(cfg["monitoring"]["calibration_curve_path"]): cfg["monitoring"]["calibration_curve_sha256"],
                 Path(cfg["endpoints"]["pilot_threshold_source"]): cfg["endpoints"]["pilot_threshold_sha256"],
                 **{manifest_path.parent / r["file"]: r["sha256"] for r in manifest["files"]}}
    curves = {speed: tuple(reference_curves[speed, i] * cfg["monitoring"]["main_curve_multiplier"]
                           for i in range(1, cfg["training"]["max_epochs"] + 1))
              for speed in cfg["resources"]["compute_multipliers"].values()}
    return cfg, snapshot, index, protected, curves


def _progress(root, **record):
    temporary = root / ".progress-pending.json"
    with temporary.open("w", encoding="utf-8") as out:
        json.dump(record, out, allow_nan=False, indent=2)
    temporary.replace(root / "progress.json")


def _compiled(cfg, seed):
    return {"seed": seed, "opportunities": cfg["training"]["opportunities"], "device": cfg["training"]["device"],
            "training": cfg["training"], "budget": cfg["budget"], "accuracy_target": cfg["endpoints"]["accuracy_target"],
            "monitoring": {**cfg["monitoring"],
                           "budget_upper_seconds": cfg["monitoring"]["per_client_monitor_limit_seconds"]}}


def _checkpoint_thresholds(endpoints):
    return {(axis, value) for axis, name in (
        ("aggregation_count", "matched_aggregations"), ("cumulative_simulated_seconds", "matched_simulated_seconds"),
        ("cumulative_communication_bytes", "matched_total_bytes"), ("cumulative_sgd_steps", "matched_sgd_steps"),
    ) for value in endpoints[name]}


class EndpointArchive:
    """Keep the last complete model at each registered checkpoint without rewriting files."""

    def __init__(self, directory, cfg, data, initial, initial_metrics):
        self.directory = directory
        (directory / "checkpoints").mkdir()
        self.data = data
        self.verifier = cifar_resnet18().to(data.device)
        self.thresholds = _checkpoint_thresholds(cfg["endpoints"])
        self.points = []
        self.saved = {}
        self.progress = {"aggregation_count": 0, "cumulative_simulated_seconds": 0,
                         "cumulative_communication_bytes": 0, "cumulative_sgd_steps": 0}
        self.last = {"opportunity_id": 0, **self.progress, **asdict(initial_metrics),
                     "validation_loss": initial_metrics.loss, "global_state_sha256": _hash_state(initial)}
        self.state = initial

    def _save(self, record, state):
        ordinal = int(record["aggregation_count"])
        if ordinal not in self.saved:
            digest = record["global_state_sha256"]
            host = {name: tensor.detach().cpu() for name, tensor in state.items()}
            require(_hash_state(host) == digest, "Checkpoint state drifted from the committed global model")
            relative = Path("checkpoints") / f"global-v{ordinal:03d}.pt"
            destination = self.directory / relative
            with destination.open("xb") as stream:
                torch.save(host, stream)
            self.verifier.load_state_dict(host)
            self.saved[ordinal] = {
                "checkpoint": relative.as_posix(), "checkpoint_file_sha256": _sha_file(destination),
                "global_state_sha256": digest,
                "client_validation": [{"client_id": i, "validation_examples": len(loader.dataset),
                                       **asdict(evaluate(self.verifier, loader, self.data.device))}
                                      for i, loader in enumerate(self.data.validation_shards)],
            }
        return self.saved[ordinal]

    def observe(self, row, state, sgd_steps):
        self.progress = {key: row[key] for key in self.progress if key != "cumulative_sgd_steps"} | {
            "cumulative_sgd_steps": self.progress["cumulative_sgd_steps"] + sgd_steps}
        joined = {**row, **self.progress}
        is_update = row["status"] == "aggregated"
        for axis, value in sorted(self.thresholds.copy()):
            if self.progress[axis] >= value:
                current = self.progress[axis] == value and is_update
                record, source = (joined, state) if current else (self.last, self.state)
                saved = self._save(record, source)
                self.points.append({"axis": axis, "target": value, "status": "observed",
                                    **record, **{k: v for k, v in saved.items() if k != "client_validation"}})
                self.thresholds.remove((axis, value))
        if is_update:
            self.last, self.state = joined, state

    def finish(self):
        end = self._save(self.last, self.state)
        for axis, value in sorted(self.thresholds):
            self.points.append({"axis": axis, "target": value, "status": "outside_observed_support",
                                "last_observed_value": self.progress[axis]})
        return end

def _fairness(tables, data, opportunities):
    included = defaultdict(set)
    selected = Counter()
    feasible = Counter()
    uploads = Counter(r["client_id"] for r in tables["clients"] if r["successfully_uploaded"])
    contribution = Counter()
    for row in tables["participation"]:
        cid, i = row["client_id"], row["opportunity_id"]
        if row["included_in_aggregation"]:
            included[cid].add(i)
        selected[cid] += row["selected_client"]
        feasible[cid] += row["time_feasible"]
    for row in tables["opportunities"]:
        accepted = row["included"]
        for cid in accepted:
            contribution[cid] += 1 / len(accepted)
    rows = []
    for cid in range(10):
        streak = longest = 0
        for i in range(1, opportunities + 1):
            streak = 0 if i in included[cid] else streak + 1
            longest = max(streak, longest)
        observations = len(tables["opportunities"])
        accepted_count = len(included[cid])
        rows.append({"client_id": cid, "planned_opportunities": opportunities, "observed_opportunities": observations,
                     "eligible_opportunities": feasible[cid], "selected_opportunities": selected[cid],
                     "successful_uploads": uploads[cid], "aggregation_inclusion_count": accepted_count,
                     "participation_rate_planned": accepted_count / opportunities,
                     "participation_rate_observed": accepted_count / observations if observations else None,
                     "participation_rate_conditional": accepted_count / feasible[cid] if feasible[cid] else None,
                     "longest_exclusion_with_unexecuted_tail": longest, "contribution": contribution[cid]})
    normalization = sum(contribution.values())
    tv = None
    if normalization:
        pooled = [sum(counts[k] for counts in data.client_label_counts.values()) / 5000 for k in range(10)]
        mix = [sum(contribution[c] * values[k] for c, values in data.client_label_counts.items())
               / (500 * normalization) for k in range(10)]
        tv = 0.5 * sum(abs(x - y) for x, y in zip(pooled, mix, strict=True))
    return rows, tv


def _verify_arm(tables, versions, payload, resource_trace, data, arm, terminal):
    ops = tables["opportunities"]
    comm = tables["communication_ledger"]
    clients = defaultdict(list)
    for row in tables["clients"]:
        clients[row["opportunity_id"]].append(row)
    require(len(ops) == len(comm) == len(versions) - 1 == (1 if terminal else OPPORTUNITIES),
            f"{arm} has an unregistered opportunity count")
    require(len(tables["participation"]) == 10 * len(ops), "Incorrect participation roster length")
    require(len(tables["rounds"]) == sum(row["communication_round"] is not None for row in ops), "Wrong physical round count")
    cumulative_bytes = model_version = simulated_round = 0
    for i, (op, link) in enumerate(zip(ops, comm, strict=True), 1):
        participants = clients[i]
        ids = {r["client_id"] for r in participants}
        require(op["opportunity_id"] == link["opportunity_id"] == i and len(ids) == len(participants),
                "Duplicated or missing client / opportunity record")
        require(op["resource_sha256"] == link["resource_sha256"] == resource_trace[i - 1]["sha256"],
                f"{arm} departed from the frozen resource trajectory")
        if op["communication_round"] is not None:
            simulated_round += 1
            require(simulated_round == link["communication_round"] == op["communication_round"], "Duplicate communication round")
        else:
            require(link["communication_round"] == NOT_APPLICABLE and not participants, "Skipped opportunity transmitted")
        require(set(op["included"]) == {r["client_id"] for r in participants if r["included"]}, "Included updates differ from the roster")
        model_version += int(bool(op["included"]))
        require(model_version == op["aggregation_count"] == link["aggregation_count"] == op["global_model_version"]
                == link["global_model_version"] == versions[i]["global_model_version"], "Model version does not match live aggregation")
        require(op["global_state_sha256"] == versions[i]["state_sha256"] == link["global_state_sha256"]
                and op["initial_round_state_sha256"] == versions[i - 1]["state_sha256"] == link["initial_round_state_sha256"],
                "Committed model fingerprints disagree")
        uploads = sum(r["successfully_uploaded"] for r in participants)
        cumulative_bytes += link["budget_bytes"]
        require(uploads == link["successful_uploads_this_opportunity"] and model_version <= simulated_round
                and link["successful_aggregations_this_opportunity"] == int(bool(op["included"]))
                and link["upload_bytes"] == uploads * payload
                and link["download_bytes"] == sum(r["download_bytes"] for r in participants)
                and link["upload_bytes"] == sum(r["upload_bytes"] for r in participants)
                and cumulative_bytes == link["cumulative_bytes"] == op["cumulative_communication_bytes"]
                and cumulative_bytes <= 90_000_000_000, "Transfer bytes or cumulative budgets disagree")
        require(all(math.isfinite(op[key]) for key in ("accuracy", "validation_loss", "macro_f1")), "Invalid validation metrics")
        for row in participants:
            cid = row["client_id"]
            seed = data.seed + 131 * i + cid
            epochs = row["executed_epochs"]
            hashes = [_indices_sha(data.source_clients[cid][order]) for order in _shared_epoch_orders(500, epochs, seed)]
            require(row["batch_order_seed"] == seed and row["epoch_order_sha256"] == hashes
                    and 1 <= epochs <= row["cap"] and row["sgd_steps"] == 16 * epochs
                    and row["update_steps"] == row["sgd_steps"] and row["start_model_version"] == versions[i - 1]["global_model_version"]
                    and row["state_before_sha256"] == versions[i - 1]["state_sha256"] and row.get("returned_update_sha256"),
                    "The paired sampler, broadcast, or executed local SGD differs")
    if arm == "FedEff-Capped":
        require(bool(terminal) and ops[0]["phase"] == "initialization"
                and all(r["executed_epochs"] == 1 for r in clients[1]),
                "Expected one native FedEff initialization with an infeasible follow-on plan")
    elif arm == "FedAvg":
        require(all(r["executed_epochs"] == 3 for batch in clients.values() for r in batch), "FedAvg E3 drifted")
    elif arm.endswith("NOVA"):
        for row in tables["rounds"]:
            accepted = [r["sgd_steps"] for r in clients[row["opportunity_id"]] if r["included"]]
            if accepted:
                require(row["aggregation_method"] == "NOVA"
                        and math.isclose(sum(accepted) / len(accepted), row["effective_local_steps"], rel_tol=1e-12),
                        "FedNova did not normalize using actual equal-sample work")


def _run_arm(root, name, cfg, provider, curves, resource_trace, initial, initial_metrics, data, provenance, progress):
    location = root / name
    location.mkdir()
    compiled = _compiled(cfg, data.seed)
    spec = cfg["arms"][name]
    raw = {**compiled, "arm": name, "arm_spec": spec, "scenario": SCENARIO, "partition": PARTITION,
           "formal_training_authorized": False, **provenance}
    with (location / "config.yaml").open("x", encoding="utf-8") as out:
        yaml.safe_dump(raw, out, sort_keys=False)
    arm_meta = {**provenance, "arm": name, "seed": data.seed, "config_sha256": _small_digest(location / "config.yaml")}
    _json(location / "started.json", arm_meta)
    tables = {key: [] for key in (*TABLES, "participation")}
    versions = [{"opportunity_id": 0, "global_model_version": 0, **provenance["initial_model"]}]
    torch.cuda.reset_peak_memory_stats(data.device)
    began = perf_counter()
    status = "technical_failure"
    terminal = error = summary = None
    archive = None
    try:
        model = cifar_resnet18().to(data.device)
        model.load_state_dict(initial)
        require(_hashes(model, model.state_dict()) == provenance["initial_model"], "The arm initial fingerprint is not paired")
        payload = measure_model_payload(model).total_bytes
        archive = EndpointArchive(location, cfg, data, initial, initial_metrics)
        offsets = dict.fromkeys(tables, 0)
        with ((location / "journal.jsonl").open("x", encoding="utf-8") as journal,
              (location / "opportunity_snapshots.jsonl").open("x", encoding="utf-8") as audit,
              (location / "durable_events.jsonl").open("x", encoding="utf-8") as durable):

            def after_opportunity(state, row):
                batches = {key: value[offsets[key]:] for key, value in tables.items()}
                counts = sum(r["sgd_steps"] for r in batches["clients"])
                _emit(durable, "committed_opportunity", opportunity_id=row["opportunity_id"],
                      model_fingerprint=versions[-1], records=batches)
                offsets.update({key: len(value) for key, value in tables.items()})
                archive.observe(row, state, counts)
                progress(name, row["opportunity_id"])
                if row["opportunity_id"] in (1, 10, 25, 50, 75, OPPORTUNITIES):
                    print(f"seed={data.seed} arm={name} opportunity={row['opportunity_id']}/{OPPORTUNITIES}", flush=True)

            if spec["dispatch"] in ("fedeff", "fixed"):
                terminal = _native_runner(name, spec, compiled, model, data, provider, tables, versions, journal, audit, payload,
                                          after_opportunity=after_opportunity,
                                          expected_infeasible_initial_plan=name == "FedEff-Capped")
            else:
                arm = CandidateArm(spec["dispatch"], spec["monitor"], spec["aggregation"])
                _candidate_runner(name, arm, compiled, model, data, provider, curves, tables, versions, journal, audit,
                                  after_opportunity=after_opportunity)
        _verify_arm(tables, versions, payload, resource_trace, data, name, terminal)
        end = archive.finish()
        status = "protocol_infeasible" if terminal else "completed"
        reached = next((r for r in tables["opportunities"] if r["status"] == "aggregated"
                        and r["accuracy"] >= cfg["endpoints"]["accuracy_target"]), None)
        last = tables["opportunities"][-1]
        fairness, tv = _fairness(tables, data, OPPORTUNITIES)
        _write_tables(location, {"fairness": fairness, "matched_endpoints": archive.points,
            "checkpoint_client_validation": [
                {"global_model_version": ver, **row} for ver, evidence in sorted(archive.saved.items())
                for row in evidence["client_validation"]]})
        _json(location / "checkpoint_manifest.json", archive.saved)
        accuracy = min(r["accuracy"] for r in end["client_validation"])
        summary = {"seed": data.seed, "arm": name, "status": status, "protocol_terminal_reason": terminal,
                   "planned_opportunities": OPPORTUNITIES, "observed_opportunities": len(tables["opportunities"]),
                   "successful_opportunities": sum(row["status"] == "aggregated" for row in tables["opportunities"]),
                   "aggregation_count": last["aggregation_count"], "accuracy": last["accuracy"], "loss": last["validation_loss"],
                   "macro_f1": last["macro_f1"], "balanced_accuracy": last["balanced_accuracy"],
                   "target_status": "reached" if reached else "right_censored",
                   "time_to_accuracy_seconds": reached["cumulative_simulated_seconds"] if reached else None,
                   "communication_to_accuracy_bytes": reached["cumulative_communication_bytes"] if reached else None,
                   "simulated_seconds": last["cumulative_simulated_seconds"], "communication_bytes": last["cumulative_communication_bytes"],
                   "sgd_steps": sum(r["sgd_steps"] for r in tables["clients"]),
                   "successful_uploads": last["successful_upload_count"],
                   "monitor_wall_seconds": sum(r["monitor_wall_seconds"] for r in tables["clients"]),
                   "local_wall_seconds": sum(r["training_wall_seconds"] for r in tables["clients"]),
                   "real_run_wall_seconds": perf_counter() - began, "label_tv": tv,
                   "min_client_participation": min(r["participation_rate_planned"] for r in fairness),
                   "max_client_exclusion": max(r["longest_exclusion_with_unexecuted_tail"] for r in fairness),
                   "worst_client_accuracy": accuracy,
                   "worst_client_ids": [r["client_id"] for r in end["client_validation"] if r["accuracy"] == accuracy],
                   "worst_client_validation_examples_each": 100, "final_model_sha256": end["global_state_sha256"]}
        _json(location / "summary.json", summary)
    except Exception as exc:
        status = "integrity_failure" if isinstance(exc, IntegrityError) else "technical_failure"
        error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        raise
    finally:
        _write_tables(location, tables)
        observed = {r["opportunity_id"]: r["status"] for r in tables["opportunities"]}
        _write_tables(location, {"planned_opportunities": [
            {"opportunity_id": i, "status": observed.get(i, "unobserved_after_protocol_termination" if terminal else "not_executed")}
            for i in range(1, OPPORTUNITIES + 1)]})
        _json(location / "model_hashes.json", {"global_versions": versions,
            "client_updates": [{k: r.get(k) for k in ("opportunity_id", "client_id", "returned_update_sha256")} for r in tables["clients"]]})
        _json(location / "metadata.json", {**arm_meta, "status": status, "protocol_terminal_reason": terminal,
                                          "observed_opportunities": len(observed), "error": error,
                                          "wall_seconds": perf_counter() - began, "memory": _memory()})
    return summary

def _sheet(path):
    from .candidate_experiment import _read_csv

    return _read_csv(path)


def _audit_seed(directory, cfg, seed, records, provenance, protected):
    paired_orders = {}
    reference_feasible = {}
    accountable = {}
    require(tuple(record["arm"] for record in records) == ARMS, "Incomplete seven-arm seed")
    for row in records:
        arm = row["arm"]
        loc = directory / arm
        meta = _read(loc / "metadata.json")
        cfg_path = loc / "config.yaml"
        saved = yaml.safe_load(cfg_path.read_bytes())
        require(saved == {**_compiled(cfg, seed), "arm": arm, "arm_spec": cfg["arms"][arm],
                          "scenario": SCENARIO, "partition": PARTITION, "formal_training_authorized": False, **provenance},
                "Effective arm configuration changed")
        require(_small_digest(cfg_path) == meta["config_sha256"], "Effective configuration SHA-256 differs")
        for key, value in provenance.items():
            require(meta[key] == value, f"Paired provenance changed for {arm} {key}")
        for entry in _sheet(loc / "clients.csv"):
            key = (int(entry["opportunity_id"]), int(entry["client_id"]))
            sequence = json.loads(entry["epoch_order_sha256"])
            overlap = paired_orders.setdefault(key, {})
            for k, digest in enumerate(sequence, 1):
                require(overlap.setdefault(k, digest) == digest, "Cross-arm batch order mismatch")
        if arm.startswith("RB-"):
            reference_feasible[arm] = [(r["opportunity_id"], r["client_id"])
                                       for r in _sheet(loc / "participation.csv") if r["time_feasible"] == "True"]
        checkpoints = _read(loc / "checkpoint_manifest.json")
        for point in checkpoints.values():
            require(_sha_file(loc / point["checkpoint"]) == point["checkpoint_file_sha256"], "Checkpoint SHA-256 differs")
        accountable[arm] = {"status": row["status"], "config_sha256": meta["config_sha256"],
                            "final_model_sha256": row["final_model_sha256"], "checkpoint_count": len(checkpoints),
                            "communication_bytes": row["communication_bytes"], "sgd_steps": row["sgd_steps"]}
    require(reference_feasible["RB-B1-M0-AVG"] == reference_feasible["RB-B2-M0-AVG"],
            "B1 and B2 have different frozen eligibility sets")
    _assert_frozen(protected)
    return {**provenance, "seed": seed, "status": "passed", "paired_order_groups": len(paired_orders),
            "arms": accountable, "formal_training_authorized": False}


def _seed_report(path, seed, records, provenance):
    rows = ["# 阶段 7B-1 种子 " + str(seed), "",
            "正式主实验，强通信异构 × Label Skew α=0.5。本报告与 7B-0 独立。", "",
            f"配对完整模型 SHA-256 为 `{provenance['initial_model']['state_sha256']}`。",
            f"训练与验证索引包 SHA-256 为 `{provenance['index_bundle_sha256']}`。", "",
            "| 实验臂 | 状态 | 成功机会／聚合 | Accuracy | Loss | Macro-F1 | 达标时间（模拟秒） | 累计模拟秒 | 通信 Bytes | SGD Step | 最低参与率 | 最长排除 | 最差客户端 Acc |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in records:
        tta = row["time_to_accuracy_seconds"]
        target = f"{tta:.3f}" if tta is not None else "右截尾"
        rows.append(f"| {row['arm']} | {row['status']} | {row['successful_opportunities']}／{row['aggregation_count']} "
                    f"| {row['accuracy']:.4f} | {row['loss']:.4f} | {row['macro_f1']:.4f} | {target} "
                    f"| {row['simulated_seconds']:.3f} | {row['communication_bytes']} | {row['sgd_steps']} "
                    f"| {row['min_client_participation']:.2%} | {row['max_client_exclusion']} "
                    f"| {row['worst_client_accuracy']:.2%} |")
    rows.extend(("", "参与率以 100 个预定机会为分母。最长排除列含协议终止后未执行机会。固定客户端验证分割各有 100 张图。"))
    for row in records:
        if row["protocol_terminal_reason"]:
            rows.append(f"- {row['arm']} 的原生预算终止记录为 `{row['protocol_terminal_reason']}`。已保留一次 E1 聚合。")
    with path.open("x", encoding="utf-8") as out:
        out.write("\n".join(rows) + "\n")


def run(config_path, output):
    """Run the frozen stratum only after consuming live local approval."""
    output = Path(os.path.abspath(output))
    with approved_run(PROJECT, STAGE, lambda: _approval_payload(config_path, output)) as (payload, fingerprint):
        cfg, snapshot, indices, protected, curves = _inputs(config_path)
        require(reviewed_scope(cfg) == payload["scope"] and sha256(snapshot).hexdigest() == payload["formal_config_sha256"],
                "The training inputs differ from the approved scope")
        require(shutil.disk_usage(Path.cwd()).free >= 25 * 1024 ** 3, "Insufficient disk reserve for registered checkpoint retention")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        require(torch.cuda.is_available() and "RTX 4060 Laptop GPU" in torch.cuda.get_device_name(), "Expected RTX 4060 Laptop GPU")
        torch.set_num_threads(cfg["training"]["cpu_threads"])
        device = torch.device("cuda")
        output.mkdir(parents=True, exist_ok=False)
        (output / "formal_snapshot.yaml").write_bytes(snapshot)
        provider = _resource_provider(cfg, cfg["scenarios"][SCENARIO])
        scenario = [{"opportunity_id": i, "sha256": _canonical_sha(asdict(provider.for_round(i))),
                     "snapshot": asdict(provider.for_round(i))} for i in range(1, OPPORTUNITIES + 1)]
        _json(output / "resource_trajectory.json", scenario)
        cal = cfg["arms"]["FedEff-Capped"]
        payload = measure_model_payload(cifar_resnet18()).total_bytes
        window = decide_epochs(estimate_clients(provider.for_round(1), payload, dict.fromkeys(range(10), 16)),
                               FedEffSettings(cfg["budget"]["baseline_epochs"], cfg["budget"]["edf"], cal["max_epochs"]))
        require(window.infeasible_clients, "The frozen forecast requires the native FedEff follow-on plan to be infeasible")
        _json(output / "analytical_dispatch.json", {"native_fedeff_initial_epochs": 1, "fedeff_next_window": asdict(window),
                                                   "payload_per_direction_bytes": payload})
        base_meta = {**_git_metadata(), "stage": "7B-1", "status": "running", "formal_training_authorized": False,
                     "scope": f"{SCENARIO} × {PARTITION}", "pid": os.getpid(), "plan_runs": len(ARMS) * len(SEEDS),
                     "authorization_mode": MODE, "authorization_payload": payload,
                     "authorization_sha256": fingerprint, "formal_sha256": FORMAL_SHA,
                     "index_manifest_sha256": INDEX_SHA, "resource_trajectory_sha256": _small_digest(output / "resource_trajectory.json"),
                     "runner_source_sha256": _small_digest(Path(__file__)),
                     "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
                     "torchvision": torchvision.__version__, "memory_before": _memory()}
        _json(output / "started.json", base_meta)
        begin = perf_counter()
        records = []
        passed_seeds = []
        current_seed = current_arm = None
        failure = None
        try:
            for seed in SEEDS:
                _assert_frozen(protected)
                current_seed, current_arm = seed, None
                print(f"seed={seed} starting seven-arm batch", flush=True)
                seed_folder = output / f"seed_{seed}"
                seed_folder.mkdir()
                seed_everything(seed, seed_torch=True, deterministic_torch=cfg["training"]["deterministic"])
                path, sha = indices[seed]
                data = PairedData(cfg, path, device, seed=seed, local_validation=True)
                require(data.fingerprints["index_bundle_sha256"] == sha, "Wrong formal data archive")
                model = cifar_resnet18().to(device)
                initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                initial_metrics = evaluate(model, data.validation, device)
                provenance = {**data.fingerprints, "initial_model": _hashes(model, initial), "formal_yaml_sha256": FORMAL_SHA,
                              "index_manifest_sha256": INDEX_SHA, "resource_trajectory_sha256": base_meta["resource_trajectory_sha256"]}
                del model
                _json(seed_folder / "identity.json", {**provenance, "seed": seed, "block_initial_validation": asdict(initial_metrics)})
                seed_records = []
                def progress(arm, opportunity):
                    _progress(output, status="running", seed=seed, arm=arm, opportunity=opportunity,
                              passed_seeds=passed_seeds, completed_plan_runs=len(records),
                              wall_seconds=perf_counter() - begin, planned_runs=35)
                for arm in ARMS:
                    current_arm = arm
                    _assert_frozen({config_path: FORMAL_SHA, path: sha, Path(cfg["data"]["split_indices_manifest"]): INDEX_SHA})
                    progress(arm, 0)
                    record = _run_arm(seed_folder, arm, cfg, provider, curves, scenario, initial, initial_metrics, data, provenance, progress)
                    records.append(record)
                    seed_records.append(record)
                    print(f"seed={seed} arm={arm} status={record['status']}", flush=True)
                audit = _audit_seed(seed_folder, cfg, seed, seed_records, provenance, protected)
                _json(seed_folder / "integrity_report.json", audit)
                _seed_report(output / f"seed_{seed}_report.md", seed, seed_records, provenance)
                passed_seeds.append(seed)
                print(f"seed={seed} accepted", flush=True)
                del data, initial
            require(len(records) == 35 and tuple(passed_seeds) == SEEDS, "Run matrix incomplete")
        except Exception as exc:
            failure = {"seed": current_seed, "arm": current_arm, "type": type(exc).__name__,
                       "message": str(exc), "traceback": traceback.format_exc()}
            raise
        finally:
            _write_tables(output, {"run_summary": records})
            metadata = {**base_meta, "status": "stopped_on_failure" if failure else "completed",
                        "formal_result_count": len(records), "completed_training_runs": sum(r["status"] == "completed" for r in records),
                        "protocol_infeasible_runs": sum(r["status"] == "protocol_infeasible" for r in records),
                        "technical_or_integrity_failures": int(failure is not None), "passed_seeds": passed_seeds,
                        "gpu_serial_wall_seconds": perf_counter() - begin, "memory_after": _memory(), "failure": failure}
            _json(output / "metadata.json", metadata)
            _progress(output, **{k: metadata[k] for k in ("status", "formal_result_count", "passed_seeds", "gpu_serial_wall_seconds", "failure")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.config, args.output_dir)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
