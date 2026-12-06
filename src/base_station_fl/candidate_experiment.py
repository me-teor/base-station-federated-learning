"""Run paired, pre-registered Candidate integration diagnostics with real local SGD."""

import argparse
import csv
import json
import os
import platform
from dataclasses import asdict, fields
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
import torchvision
import yaml
from torch.utils.data import Subset, TensorDataset

from .algorithms.resource_feasibility import decision_audit_record
from .candidate import CandidateArm, CandidateLoop, CandidateResult, GAIN_VALIDATION_STATUS
from .data.dataset import NUM_CLASSES, load_cifar10
from .data.partition import partition_clients, summarize_partition
from .experiment import _git_metadata, _hash_state
from .models.resnet18 import cifar_resnet18
from .server.server import evaluate
from .simulator.communication_export import COMMUNICATION_LEDGER_FIELDS, candidate_communication_row
from .simulator.resources import ResourceProvider
from .stopping_diagnostic import _copy_state
from .monitoring_diagnostic import _loader
from .utils.fairness import ClientFairness, partition_label_counts, summarize_fairness
from .utils.reproducibility import seed_everything


TABLES = (
    "opportunities", "rounds", "clients", "scheduler_decisions", "monitoring_trace", "stopping_decisions",
    "participation_fairness", "communication_ledger", "runtime_costs",
)
EMPTY_FIELDS = {
    "rounds": ("opportunity_id", "communication_round"), "clients": ("opportunity_id", "client_id"),
    "monitoring_trace": ("opportunity_id", "client_id", "epoch"), "stopping_decisions": ("opportunity_id", "client_id", "reason"),
    "participation_fairness": tuple(field.name for field in fields(ClientFairness)),
}


def _read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def _curves(config):
    monitoring = config["monitoring"]
    roles = config["resources"]["compute_multipliers"]
    upper = {}
    for row in _read_csv(monitoring["preliminary_cost_source"]):
        if row["mode"] == "MB":
            key = (roles[row["tier"]], int(row["epoch"]))
            value = float(row["monitor_budget_upper_seconds"])
            if row["monitor_cost_status"] != "preliminary" or (key in upper and upper[key] != value):
                raise ValueError("Expected one preliminary MB bound per tier and Epoch")
            upper[key] = value
    curves = {speed: tuple(upper[speed, k] for k in range(1, config["training"]["max_epochs"] + 1))
              for speed in sorted(set(roles.values()))}
    natural = next(row for row in _read_csv(monitoring["validation_source"])
                   if (row["scope"], row["stage"], row["split"]) == ("all_reference_transitions", "all", "all"))
    if int(natural["nonpositive"]) != 0:
        raise ValueError("The new natural-gain evidence must be reviewed before this frozen diagnostic is used")
    return curves, natural


def _tensor_data(dataset):
    examples, labels = zip(*(dataset[i] for i in range(len(dataset))))
    return TensorDataset(torch.stack(examples), torch.tensor(labels, dtype=torch.long))


def _paired_data(config, output):
    settings = config["data"]
    seed = config["seed"]
    bundle = load_cifar10(Path(settings["root"]), seed=seed, download=False, train_subset=settings["training"],
                          validation_subset=settings["validation"], include_test=False)
    train = _tensor_data(bundle.train)
    validation = _tensor_data(bundle.validation)
    parts = partition_clients(bundle.train_labels, settings["clients"], kind=settings.get("partition", "iid"),
                              seed=seed, alpha=settings.get("alpha"))
    summary = summarize_partition(bundle.train_labels, parts, NUM_CLASSES)
    with (output / "paired_indices.npz").open("xb") as stream:
        np.savez_compressed(stream, train=bundle.train_ids, validation=bundle.validation_ids,
                            **{f"client_{cid}": bundle.train_ids[indices] for cid, indices in enumerate(parts)})
    return [Subset(train, indices.tolist()) for indices in parts], validation, partition_label_counts(summary, range(len(parts)))


def _row(value):
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return value


def _write_tables(output, tables):
    for name, rows in tables.items():
        if name == "communication_ledger":
            columns = COMMUNICATION_LEDGER_FIELDS
        else:
            columns = list(dict.fromkeys(key for row in rows for key in row)) or EMPTY_FIELDS.get(name, ("opportunity_id",))
        with (output / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows({key: _row(value) for key, value in row.items()} for row in rows)


def _json(path, values):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(values, stream, ensure_ascii=False, indent=2, allow_nan=False)


def _resource_digest(result: CandidateResult) -> str:
    encoded = json.dumps(asdict(result.resource), sort_keys=True, allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def _append(tables, result, metrics, validation_wall, adaptation, audit_stream, global_digest, *, arm_name, initial_digest):
    rec = result.record
    plan = rec.plan
    decision = plan.decision
    resource_sha = _resource_digest(result)
    keys = {
        "opportunity_id": rec.opportunity_id, "communication_round": rec.communication_round,
        "aggregation_count": rec.aggregation_count, "global_model_version": rec.global_model_version,
        "resource_version": result.resource.version, "resource_sha256": resource_sha,
    }
    round_fields = {
        **keys, "status": rec.status, "reason": rec.reason or result.aggregation_error,
        "round_seconds": rec.round_seconds, "cumulative_simulated_seconds": rec.ended_at_seconds,
        "idle_seconds": rec.idle_seconds, "cumulative_communication_bytes": rec.cumulative_budget_bytes,
        "successful_upload_count": sum(state.successful_upload_count for state in rec.after),
        "successful_aggregation_count": rec.aggregation_count, "covered_clients": len(rec.included_client_ids),
        "selected": rec.selected_client_ids, "included": rec.included_client_ids,
        "accuracy": metrics.accuracy, "validation_loss": metrics.loss, "global_state_sha256": global_digest,
        "execution_coverage_violation": rec.execution_coverage_violation, "deadline_exceeded": rec.deadline_exceeded,
    }
    tables["opportunities"].append(round_fields)
    attempts = {item.client_id: item for item in rec.executions}
    barrier = max((report.path_seconds for report in rec.executions), default=0.0)
    waits = [barrier - report.path_seconds for report in rec.executions]
    if rec.communication_round is not None:
        tables["rounds"].append({
            **round_fields, "barrier_seconds": barrier, "max_wait_seconds": max(waits), "mean_wait_seconds": mean(waits),
            "straggler": max(rec.executions, key=lambda report: report.path_seconds).client_id,
            "simulated_aggregation_seconds": rec.aggregate.seconds if rec.aggregate else 0.0,
            "simulated_control_delay_seconds": plan.snapshot.config.control_delay_seconds,
            "effective_local_steps": result.effective_steps,
        })
    traffic_context = {**keys, "arm": arm_name, "phase": "training", "status": rec.status,
                       "selected": rec.selected_client_ids, "included": rec.included_client_ids,
                       "initial_round_state_sha256": initial_digest, "global_state_sha256": global_digest}
    tables["communication_ledger"].append(candidate_communication_row(traffic_context, rec))
    tables["runtime_costs"].append({
        **keys, "scheduler_wall_seconds": result.scheduler_wall_seconds,
        "aggregation_wall_seconds": result.aggregation_wall_seconds, "ledger_wall_seconds": result.ledger_wall_seconds,
        "opportunity_training_execution_wall_seconds": result.opportunity_wall_seconds,
        "validation_wall_seconds": validation_wall, "monitor_status": decision.monitor_cost_status,
        "local_wall_seconds_total": sum(row.training_wall_seconds for row in result.clients),
        "exclusive_monitor_wall_seconds_total": sum(row.monitor_wall_seconds for row in result.clients),
        "serial_modeled_monitor_seconds_sum": sum(row.simulated_monitor_seconds for row in result.clients),
    })

    before = {row.client_id: row for row in rec.before}
    after = {row.client_id: row for row in rec.after}
    local = {row.client_id: row for row in result.clients}
    for client in plan.snapshot.clients:
        cid = client.client_id
        cap = dict(decision.per_client_epoch_cap)[cid]
        entry = {
            **keys, "client_id": cid, "policy": plan.policy, "full_resource_online": client.online,
            "reference_online": cid in plan.snapshot.reference_client_ids,
            "feasible": cid in decision.feasible_client_ids, "selected": cid in decision.selected_client_ids,
            "decision_status": decision.status, "decision_reasons": decision.infeasible_reasons,
            "excluded_reasons": dict(decision.excluded_reasons).get(cid, ()), "ert": decision.ert,
            "window_seconds": decision.available_window, "cap": cap, "minimum_clients": decision.k_min,
            "maximum_clients": decision.k_max, "byte_feasible_clients": decision.k_bytes,
            "reserved_bytes": decision.total_reserved_bytes, "uplink_mbps": client.uplink_rate_mbps,
            "downlink_mbps": client.downlink_rate_mbps, "sigma_seconds": client.sigma_seconds_per_epoch,
            "deficit_before": before[cid].participation_deficit, "deficit_after": after[cid].participation_deficit,
            "monitor_cost_status": decision.monitor_cost_status, "mode": adaptation,
        }
        tables["scheduler_decisions"].append(entry)
        transport = attempts.get(cid)
        if transport is None:
            continue
        cost = local.get(cid)
        tables["clients"].append({
            **keys, "client_id": cid, "cap": cap, "successfully_uploaded": bool(transport.upload and transport.upload.complete),
            "included": cid in rec.included_client_ids, "successful_upload_count": after[cid].successful_upload_count,
            "last_successful_upload_time": after[cid].last_successful_upload_time,
            "start_model_version": transport.work.initialization.global_model_version if transport.work else None,
            "optimizer_reset_key": transport.work.initialization.optimizer_reset_key if transport.work else None,
            "simulated_client_seconds": transport.path_seconds, "waiting_seconds": barrier - transport.path_seconds,
            "download_seconds": transport.download.end_seconds,
            "upload_seconds": (transport.upload.end_seconds - transport.upload.start_seconds) if transport.upload else 0,
            **({key: value for key, value in asdict(cost).items() if key != "boundaries"} if cost else {}),
        })
        if cost is not None:
            for observation in cost.boundaries:
                info = {**keys, "client_id": cid, "mode": adaptation, "cap": cap, **observation}
                if adaptation != "M0":
                    tables["monitoring_trace"].append(info)
                tables["stopping_decisions"].append(info)
    audit_stream.write(json.dumps({
        **keys, "resource_snapshot": asdict(result.resource),
        "decision": decision_audit_record(plan.snapshot, decision),
        "history_before": [asdict(row) for row in rec.before], "history_after": [asdict(row) for row in rec.after],
        "included": rec.included_client_ids, "execution_reports": [asdict(item) for item in rec.executions],
    }, ensure_ascii=False, allow_nan=False) + "\n")
    audit_stream.flush()


def _run_arm(output, config, provider, arm, datasets, validation, label_counts, curves, initial, initial_metrics, metadata,
             *, validation_shards=None):
    output.mkdir()
    _json(output / "config_effective.json", {"arm": asdict(arm), "experiment": config})
    with (output / "config.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump({**config, "selected_arm": asdict(arm), "selected_scenario": metadata["scenario"]}, stream, sort_keys=False)
    model = cifar_resnet18().to(config["device"])
    model.load_state_dict(initial)
    device = torch.device(config["device"])
    runtime = {**config, "budget": dict(config["budget"])}
    time_budget = config["budget"].get("cumulative_simulated_seconds")
    loop = CandidateLoop(model, datasets, device, runtime, arm, monitor_curves=curves)
    tables = {name: [] for name in TABLES}
    start = perf_counter()
    try:
        metrics = initial_metrics
        digest = metadata["initial_state_sha256"]
        accepted_state = loop.global_state
        accepted_opportunity = 0
        accepted_metrics = initial_metrics
        cumulative_simulated = 0.0
        with (output / "opportunity_snapshots.jsonl").open("x", encoding="utf-8") as audit:
            for oid in range(1, config["opportunities"] + 1):
                if time_budget is not None:
                    remaining = max(0.0, time_budget - cumulative_simulated)
                    hard_round = config["budget"]["round_deadline_seconds"]
                    runtime["budget"]["round_deadline_seconds"] = min(remaining, hard_round) if hard_round is not None else remaining
                    runtime["budget"]["skip_idle_seconds"] = min(remaining, config["budget"]["skip_idle_seconds"])
                snapshot = provider.for_round(oid)
                initial_digest = digest
                result = loop.step(oid, snapshot)
                validation_wall = 0.0
                if result.record.included_client_ids:
                    model.load_state_dict(loop.global_state)
                    tic = perf_counter()
                    metrics = evaluate(model, validation, device)
                    validation_wall = perf_counter() - tic
                    digest = _hash_state(loop.global_state)
                cumulative_simulated = result.record.ended_at_seconds
                if result.record.included_client_ids and (time_budget is None or cumulative_simulated <= time_budget):
                    accepted_state = loop.global_state
                    accepted_opportunity = oid
                    accepted_metrics = metrics
                _append(tables, result, metrics, validation_wall, arm.monitor, audit, digest,
                        arm_name=metadata["arm"], initial_digest=initial_digest)
        fairness = summarize_fairness(loop.ledger, 1, config["opportunities"], label_counts=label_counts)
        tables["participation_fairness"] = [asdict(item) for item in fairness.clients]
        _json(output / "fairness_summary.json", asdict(fairness))
        if validation_shards is not None:
            model.load_state_dict(accepted_state)
            tables["client_validation"] = [
                {"client_id": cid, "validation_examples": len(shard.dataset), "opportunity_id": accepted_opportunity,
                 **asdict(evaluate(model, shard, device))}
                for cid, shard in enumerate(validation_shards)
            ]
        if time_budget is not None or validation_shards is not None:
            _json(output / "reporting_endpoint.json", {
                "budget_seconds": time_budget, "final_within_budget_opportunity": accepted_opportunity,
                "final_state_sha256": _hash_state(accepted_state), "validation": asdict(accepted_metrics),
            })
    except Exception as exc:
        _json(output / "metadata.json", {**metadata, "status": "technical_failure", "error": str(exc)})
        raise
    else:
        _json(output / "metadata.json", {**metadata, "status": "completed", "wall_seconds": perf_counter() - start,
                                        "completed_opportunities": len(loop.ledger.records)})
    finally:
        _write_tables(output, tables)
    return tuple((row["resource_sha256"], row["feasible"]) for row in tables["scheduler_decisions"])


def run(config_path: Path, output: Path) -> None:
    raw = config_path.read_bytes()
    config = yaml.safe_load(raw)
    count = config["data"]["clients"]
    if not 1 <= config["opportunities"] <= config["max_opportunities"] <= 20 or count != 3:
        raise ValueError("Stage 6B-4 expects three clients and no more than 20 opportunities")
    if next(iter(config["scenarios"])) != "static_iid":
        raise ValueError("Run static IID before the paired dynamic scenarios")
    arms = {label: CandidateArm(**values) for label, values in config["arms"].items()}
    if any(arm.monitor == "MB-GainStop" for arm in arms.values()):
        raise ValueError(GAIN_VALIDATION_STATUS)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(config["seed"], seed_torch=True, deterministic_torch=True)
    torch.set_num_threads(config["cpu_threads"])
    curves, natural = _curves(config)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "config.yaml").open("xb") as stream:
        stream.write(raw)
    metadata = {
        **_git_metadata(), "seed": config["seed"], "device": config["device"],
        "python_version": platform.python_version(), "torch_version": str(torch.__version__),
        "torchvision_version": torchvision.__version__,
        "monitor_cost_status": "preliminary", "gain_stop_validation_status": GAIN_VALIDATION_STATUS,
        "natural_gain_reference": natural, "gain_stop_closed_loop_performance_run": False,
        "config_sha256": sha256(raw).hexdigest(),
    }
    try:
        datasets, val, labels = _paired_data(config, output)
        metadata["paired_indices_sha256"] = sha256((output / "paired_indices.npz").read_bytes()).hexdigest()
        device = torch.device(config["device"])
        metadata["gpu"] = torch.cuda.get_device_name(device) if device.type == "cuda" else None
        val_loader = _loader(val, config["training"]["batch_size"], device)
        base = cifar_resnet18().to(device)
        initial = _copy_state(base)
        initial_metrics = evaluate(base, val_loader, device)
        metadata.update(initial_state_sha256=_hash_state(initial), initial_accuracy=initial_metrics.accuracy)
        del base
        for name, scene in config["scenarios"].items():
            provider = ResourceProvider({
                "round_mode": "synchronous", "resources": {
                    **config["resources"], "clients": config["resource_profiles"][scene["profile"]],
                },
                "events": scene.get("events", []),
            }, count, config["opportunities"])
            (output / name).mkdir()
            feasibility = {}
            for label, arm in arms.items():
                feasibility[label] = _run_arm(output / name / label, config, provider, arm, datasets, val_loader,
                                             labels, curves, initial, initial_metrics, {**metadata, "scenario": name, "arm": label})
                print(f"{name} {label}", flush=True)
            if feasibility.get("RB-B1-M0-AVG") != feasibility.get("RB-B2-M0-AVG"):
                raise RuntimeError(f"B1 and B2 used different resource or feasible sets in {name}")
    except Exception as exc:
        _json(output / "metadata.json", {**metadata, "status": "technical_failure", "error": str(exc)})
        raise
    _json(output / "metadata.json", {**metadata, "status": "completed", "scenario_count": len(config["scenarios"]),
                                    "arm_count": len(arms), "b1_b2_feasible_sets_verified": True})
    print(json.dumps({"output": str(output), "scenarios": len(config["scenarios"]), "arms": len(arms)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
