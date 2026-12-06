"""Validate the frozen manifest and estimate workload without model training."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from math import ceil
from pathlib import Path
from statistics import mean

import yaml

from .algorithms.fedeff import FedEffSettings, decide_epochs
from .algorithms.resource_feasibility import (
    BudgetConfig, ClientResource, OpportunitySnapshot, evaluate_strategy_a, evaluate_strategy_b,
    evaluate_unrepaired_budget,
)
from .candidate_experiment import _json, _read_csv, _write_tables
from .models.resnet18 import cifar_resnet18
from .resource_training import estimate_clients
from .simulator.computation import Workload
from .simulator.network import measure_model_payload
from .simulator.resources import ResourceProvider
from .stage7_calibration import _digest


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _resource_provider(config, schedule):
    profiles = config["resource_profiles"][schedule["profile"]]
    roster = [{key: val for key, val in group.items() if key != "count"}
              for group in profiles for _ in range(group["count"])]
    return ResourceProvider({"round_mode": "synchronous", "resources": {**config["resources"], "clients": roster},
                             "events": schedule["events"]}, config["data"]["registered_clients"],
                            config["training"]["opportunities"])


def _budget_decision(config, snapshot, mode, number, reference_bytes, steps, curves, scale, payload):
    spec = config["budget"]
    n = config["data"]["registered_clients"]
    use_mb = mode.endswith("_mb")
    selection = "deficit_rotation" if mode.startswith("B2") else "seeded_random"
    settings = BudgetConfig(opportunity_id=number, edf=spec["edf"], baseline_epochs=spec["baseline_epochs"],
                            max_local_epochs=config["training"]["max_epochs"], rho_min=spec["rho_min"],
                            k_max=spec["rb_k_max"] if mode.startswith("B") else n,
                            communication_budget_bytes=spec["communication_budget_bytes"], accumulated_communication_bytes=reference_bytes,
                            round_deadline_seconds=spec["round_deadline_seconds"], aggregation_time_seconds=spec["aggregation_time_seconds"],
                            control_delay_seconds=spec["control_delay_seconds"], monitor_mode="MB" if use_mb else "M0",
                            monitor_cost_status="preliminary", monitor_budget_upper_seconds=config["monitoring"]["per_client_monitor_limit_seconds"],
                            selection_mode=selection, selection_seed=config["formal_seeds"][0],
                            shared_control_bytes=spec["shared_control_bytes"])
    clients = tuple(ClientResource(
        cid, item.link.uplink_available and item.link.downlink_available, item.link.uplink_mbps, item.link.downlink_mbps,
        item.link.fixed_latency_seconds, item.link.fixed_latency_seconds, item.compute.estimate(Workload(steps))[0],
        config["data"]["training_samples_per_client"], payload, payload, item.link.uplink_available, item.link.downlink_available,
        spec["exclusive_control_bytes"],
        tuple(curves[item.compute.speed_multiplier, k] * scale * item.compute.load_factor
              for k in range(1, settings.max_local_epochs + 1)) if use_mb else None,
    ) for cid, item in snapshot.clients)
    estimator = evaluate_unrepaired_budget if mode == "R0" else evaluate_strategy_b if mode.startswith("B") else evaluate_strategy_a
    return estimator(OpportunitySnapshot(settings, clients, tuple(row.client_id for row in clients if row.online)))


def _validate_frozen(config, root):
    if config["formal_training_authorized"] is not False or config["monitoring"]["gain_stop_enabled"]:
        raise ValueError("Stage 7A permits analytical preflight only")
    if len(config["formal_seeds"]) != 5:
        raise ValueError("The frozen protocol requires five seeds")
    sentinel = config.get("numerical_sentinel")
    if sentinel is None:
        if len(config["arms"]) != 8:
            raise ValueError("The original Stage 7A fixture contains eight matrix arms")
    elif len(config["arms"]) != 7 or "FedNova" in config["arms"] or sentinel["label"] in config["arms"]:
        raise ValueError("The revised matrix has seven arms and one independent numerical sentinel")
    manifest_path = Path(config["data"]["split_indices_manifest"])
    curve_path = Path(config["monitoring"]["calibration_curve_path"])
    pilot_path = Path(config["endpoints"]["pilot_threshold_source"])
    for path, digest in (
        (manifest_path, config["data"]["split_indices_manifest_sha256"]),
        (curve_path, config["monitoring"]["calibration_curve_sha256"]),
        (pilot_path, config["endpoints"]["pilot_threshold_sha256"]),
    ):
        if _digest(path) != digest:
            raise ValueError(f"Frozen artifact differs from its recorded SHA-256: {path}")
    manifest = _read(manifest_path)
    if manifest["roles"]["reserved_formal"] != config["formal_seeds"]:
        raise ValueError("Seeds do not match the frozen index manifest")
    formal = [row for row in manifest["files"] if row["role"] == "formal_indices_only"]
    required = set(product(config["formal_seeds"], ("iid", "label_skew")))
    if {(row["seed"], row["partition"]) for row in formal} != required:
        raise ValueError("Missing formal index file")
    if any(_digest(manifest_path.parent / row["file"]) != row["sha256"] for row in manifest["files"]):
        raise ValueError("An index bundle changed")
    if config["endpoints"]["accuracy_target"] != _read(root / "pilot" / "metadata.json")["selected_accuracy_target"]:
        raise ValueError("Accuracy target is not the prospectively selected pilot result")
    curves = {}
    for row in _read_csv(curve_path):
        if row["mode"] == "MB":
            if row["monitor_cost_status"] != "preliminary":
                raise ValueError("Unsupported evidence status for the new MB envelope")
            curves[float(row["speed_multiplier"]), int(row["epoch"])] = float(row["monitor_budget_upper_seconds"])
    return curves


def _whole_gpu_estimate(config, summaries, timing, pilot, mb_service, one_epoch_gpu, longer_epoch_wall):
    total_epoch_wall = timing["mean_single_epoch_wall_seconds"]
    # Extra per-client overhead inferred from the ten-client whole execution once, with no network simulation.
    fixed_dispatch_overhead = max(0, pilot["mean_ten_client_E1_execution_wall_seconds"] -
                                  10 * total_epoch_wall)
    val_seconds = pilot["mean_validation_wall_seconds"]
    fold = len(config["data"]["partitions"]) * len(config["formal_seeds"])
    outputs = []
    for arm, values in summaries.items():
        workload = values["epochs"]
        monitor = workload * mb_service if config["arms"][arm]["monitor"] == "MB-Observe" else 0
        dispatch = fixed_dispatch_overhead * values["rounds"]
        eval_wall = val_seconds * values["rounds"]
        seconds = workload * total_epoch_wall + monitor + dispatch + eval_wall
        outputs.append({"arm": arm, "scenario_count": len(config["scenarios"]),
                        "seed_partition_repetitions": fold, "estimated_successful_rounds": values["rounds"] * fold,
                        "planned_client_calls": values["clients"] * fold,
                        "planned_client_epochs_upper": workload * fold, "planned_sgd_steps_upper": values["steps"] * fold,
                        "estimated_sgd_device_hours_from_plan": workload * one_epoch_gpu * fold / 3600,
                        "estimated_training_wall_hours_upper": workload * total_epoch_wall * fold / 3600,
                        "estimated_monitor_hours": monitor * fold / 3600,
                        "estimated_validation_and_round_overhead_hours": (dispatch + eval_wall) * fold / 3600,
                        "estimated_serial_gpu_job_hours": seconds * fold / 3600,
                        "estimated_serial_gpu_job_hours_longer_epoch_reference": (
                            seconds + workload * (longer_epoch_wall - total_epoch_wall)) * fold / 3600,
                        "scenario_native_infeasibility_count": values["native_failures"]})
    return outputs


def run(path, root, output=None):
    cfg = yaml.safe_load(path.read_bytes())
    curves = _validate_frozen(cfg, root)
    output = output if output is not None else root / "preflight"
    output.mkdir()
    (output / "formal.yaml").write_bytes(path.read_bytes())
    payload = measure_model_payload(cifar_resnet18()).total_bytes
    n, training, budget = cfg["data"]["registered_clients"], cfg["training"], cfg["budget"]
    steps = ceil(cfg["data"]["training_samples_per_client"] / training["batch_size"])
    timing = _read(root / "compute_reference.json")
    pilot = _read(root / "pilot" / "throughput.json")
    cost_rows = [_read_csv(root / f"prefix_timing_s{seed}.csv")
                 for seed in yaml.safe_load((root / "calibration.yaml").read_bytes())["seeds"]["calibration_development"]]
    mb_service = mean(float(r["monitor_reference_service_seconds"]) for block in cost_rows for r in block
                      if r["mode"] == "MB" and r["epoch"] == "1")
    one_epoch_gpu = mean(float(r["sgd_device_seconds"]) for block in cost_rows for r in block
                         if r["mode"] == "M0" and r["epoch"] == "1")
    endpoints = (1, 3, 5)
    longer_epoch_wall = max(mean(float(r["training_epoch_wall_seconds"]) / k for block in cost_rows for r in block
                                 if r["mode"] == "M0" and int(r["epoch"]) == k) for k in endpoints)
    main_scale = cfg["monitoring"]["main_curve_multiplier"]
    preview, sensitivity, summary = [], [], defaultdict(Counter)
    for scenario, schedule in cfg["scenarios"].items():
        provider = _resource_provider(cfg, schedule)
        native_alive = True
        native_decision = None
        last_version = None
        bytes_by_arm = Counter()
        stress_bytes = Counter()
        for number in range(1, training["opportunities"] + 1):
            snapshot = provider.for_round(number)
            native_failure = False
            if native_alive and snapshot.version != last_version:
                native_decision = decide_epochs(estimate_clients(snapshot, payload, dict.fromkeys(range(n), steps)),
                                               FedEffSettings(budget["baseline_epochs"], budget["edf"], training["max_epochs"]))
                last_version = snapshot.version
            for arm, arm_spec in cfg["arms"].items():
                assignment = ()
                why = ()
                policy = arm_spec["dispatch"]
                if policy == "fixed":
                    assignment = (arm_spec["fixed_epochs"],) * n
                elif policy == "fedeff":
                    if number == 1:
                        assignment = (arm_spec["initial_epochs"],) * n
                        native_failure = bool(native_decision.infeasible_clients)
                    elif native_alive and not native_decision.infeasible_clients:
                        assignment = tuple(row.assigned_epochs for row in native_decision.clients)
                    elif native_alive:
                        native_failure = True
                    if native_failure or not native_alive:
                        why = ("native_fedeff_infeasible_stop",)
                else:
                    mode = f"{policy}_mb" if arm_spec["monitor"] == "MB-Observe" else policy
                    decision = _budget_decision(cfg, snapshot, mode, number, bytes_by_arm[arm], steps, curves, main_scale, payload)
                    caps = dict(decision.per_client_epoch_cap)
                    if policy.startswith("B"):
                        # Bound the workload over possible ordering paths, with the same selected count.
                        assignment = tuple(sorted((caps[cid] for cid in decision.feasible_client_ids), reverse=True)
                                           [:len(decision.selected_client_ids)])
                    else:
                        assignment = tuple(caps[cid] for cid in decision.selected_client_ids)
                    why = decision.infeasible_reasons
                bytes_by_arm[arm] += len(assignment) * 2 * payload
                summary[arm].update(rounds=int(bool(assignment)), clients=len(assignment), epochs=sum(assignment),
                                    steps=sum(assignment) * steps, native_failures=int(policy == "fedeff" and native_failure))
                preview.append({"scenario": scenario, "opportunity_id": number, "resource_version": snapshot.version,
                                "arm": arm, "planning_epochs_upper": sum(assignment), "participants": len(assignment),
                                "planned_sgd_steps_upper": sum(assignment) * steps, "failure_reasons": why,
                                "not_a_training_result": True})
            if native_failure:
                native_alive = False

            for policy, scale in product(("A_mb", "B2_mb"), cfg["monitoring"]["budget_sensitivity_multipliers"]):
                key = policy, scale
                decision = _budget_decision(cfg, snapshot, policy, number, stress_bytes[key], steps, curves, scale, payload)
                stress_bytes[key] += decision.total_reserved_bytes
                sensitivity.append({"scenario": scenario, "opportunity_id": number, "resource_version": snapshot.version,
                                    "policy": policy, "monitor_curve_multiplier": scale, "status": decision.status,
                                    "selected": decision.selected_client_ids, "feasible": decision.feasible_client_ids,
                                    "epoch_caps": dict(decision.per_client_epoch_cap), "bytes_reserved": decision.total_reserved_bytes,
                                    "failure_reasons": decision.infeasible_reasons, "monitor_cost_status": "preliminary"})
    estimates = _whole_gpu_estimate(cfg, summary, timing, pilot, mb_service, one_epoch_gpu, longer_epoch_wall)
    _write_tables(output, {"planned_workload_by_opportunity": preview, "monitor_budget_sensitivity": sensitivity,
                           "formal_gpu_work_estimate": estimates})
    _json(output / "metadata.json", {"training_jobs": 0, "formal_seed_count": len(cfg["formal_seeds"]), "planned_arms": len(cfg["arms"]),
                                     "preview_rows": len(preview), "sensitivity_rows": len(sensitivity),
                                     "model_payload_bytes": payload, "formal_manifest_sha256": _digest(path),
                                     "estimated_serial_gpu_job_hours_total": sum(r["estimated_serial_gpu_job_hours"] for r in estimates),
                                     "estimated_serial_gpu_job_hours_longer_epoch_reference_total": sum(
                                         r["estimated_serial_gpu_job_hours_longer_epoch_reference"] for r in estimates)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--calibration-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run(args.config, args.calibration_run, args.output_dir)


if __name__ == "__main__":
    main()
