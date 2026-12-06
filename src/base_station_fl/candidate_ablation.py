"""Frozen development batches over the existing Candidate and feasibility interfaces."""

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
import yaml
from torch.utils.data import Subset

from .algorithms.fedavg import aggregate_fedavg
from .algorithms.resource_feasibility import (
    BudgetConfig, ClientResource, OpportunitySnapshot, decision_audit_record,
    evaluate_strategy_a, evaluate_strategy_b, evaluate_unrepaired_budget,
)
from .candidate import CandidateArm, GAIN_VALIDATION_STATUS
from .candidate_experiment import _curves, _json, _paired_data, _read_csv, _run_arm, _write_tables
from .data.partition import partition_clients
from .experiment import _git_metadata, _hash_state
from .models.resnet18 import cifar_resnet18
from .monitoring_diagnostic import _loader
from .server.server import evaluate
from .simulator.computation import Workload
from .simulator.network import measure_model_payload
from .simulator.resources import ResourceProvider
from .stopping_diagnostic import _copy_state, _online, _training_loaders
from .utils.reproducibility import seed_everything


def _profiles(repeated):
    return [{field: value for field, value in record.items() if field != "count"}
            for record in repeated for _ in range(record["count"])]


def _provider(resources, clients, opportunities, events=()):
    return ResourceProvider({"round_mode": "synchronous", "resources": {**resources, "clients": clients},
                             "events": list(events)}, len(clients), opportunities)


def _configured(base, manifest, *, seed, clients, opportunities, partition="iid", alpha=None):
    current = deepcopy(base)
    current["seed"] = seed
    current["opportunities"] = opportunities
    current["data"].update(clients=clients, training=clients * manifest["samples_per_client"],
                           validation=clients * manifest["validation_per_client"], partition=partition, alpha=alpha)
    current["budget"].update(
        rb_k_max=manifest["screening"]["rb_k_max"] if clients == 10 else 2,
        communication_budget_bytes=manifest["screening"]["communication_budget_bytes"],
    )
    current["stage"] = "6B-5 development"
    current["accuracy_target"] = manifest["accuracy_target"]
    return current


def _preflight(output, config, manifest, profile, payload):
    clients = deepcopy(profile)
    for key, changes in manifest["preflight"]["overridden_clients"].items():
        clients[key].update(changes)
    resources = _provider(config["resources"], clients, 1).for_round(1)
    output.mkdir()
    budget = config["budget"]
    n = manifest["samples_per_client"]
    max_epochs = config["training"]["max_epochs"]
    steps = (n + config["training"]["batch_size"] - 1) // config["training"]["batch_size"]
    calibration = {}
    for row in _read_csv(config["monitoring"]["preliminary_cost_source"]):
        key = row["mode"], row["tier"], int(row["epoch"])
        calibration[key] = float(row["monitor_budget_upper_seconds"])
    by_speed = {speed: tier for tier, speed in config["resources"]["compute_multipliers"].items()}
    out = []
    with (output / "decision_snapshots.jsonl").open("x", encoding="utf-8") as audit:
        for (policy, stage), mode, aggregation in product(
            (("R0", evaluate_unrepaired_budget), ("RA", evaluate_strategy_a), ("RB", evaluate_strategy_b)),
            ("M0", "MF", "MB", "MS"), ("AVG", "NOVA"),
        ):
            settings = BudgetConfig(
                opportunity_id=1, edf=budget["edf"], baseline_epochs=budget["baseline_epochs"],
                max_local_epochs=max_epochs, rho_min=budget["rho_min"],
                communication_budget_bytes=budget["communication_budget_bytes"], accumulated_communication_bytes=0,
                round_deadline_seconds=budget["round_deadline_seconds"], aggregation_time_seconds=budget["aggregation_time_seconds"],
                control_delay_seconds=budget["control_delay_seconds"], monitor_mode=mode, monitor_cost_status="preliminary",
                monitor_budget_upper_seconds=config["monitoring"]["budget_upper_seconds"], selection_seed=config["seed"],
                k_max=budget["rb_k_max"] if policy == "RB" else len(clients),
                shared_control_bytes=budget["shared_control_bytes"],
            )
            specs = tuple(
                ClientResource(
                    client_id=cid, online=r.link.uplink_available and r.link.downlink_available,
                    uplink_rate_mbps=r.link.uplink_mbps, downlink_rate_mbps=r.link.downlink_mbps,
                    uplink_latency_seconds=r.link.fixed_latency_seconds, downlink_latency_seconds=r.link.fixed_latency_seconds,
                    sigma_seconds_per_epoch=r.compute.estimate(Workload(steps))[0], num_training_samples=n,
                    model_upload_bytes=payload, model_download_bytes=payload,
                    uplink_available=r.link.uplink_available, downlink_available=r.link.downlink_available,
                    exclusive_control_bytes=budget["exclusive_control_bytes"],
                    monitor_cost_upper_seconds=(tuple(calibration[mode, by_speed[r.compute.speed_multiplier], k]
                                                      * r.compute.load_factor for k in range(1, max_epochs + 1))
                                                if mode != "M0" else None),
                )
                for cid, r in resources.clients
            )
            snapshot = OpportunitySnapshot(settings, specs, tuple(c.client_id for c in specs if c.online))
            decision = stage(snapshot)
            key = f"{policy}-{mode}-{aggregation}"
            out.append({
                "cell": key, "policy": policy, "monitor": mode, "aggregation": aggregation,
                "resource_feasible": decision.status == "feasible", "participants": decision.selected_client_ids,
                "participant_count": len(decision.selected_client_ids), "k_min": decision.k_min,
                "k_max": decision.k_max, "k_bytes": decision.k_bytes, "epoch_caps": dict(decision.per_client_epoch_cap),
                "communication_reserved_bytes": decision.total_reserved_bytes,
                "monitor_budget_seconds": settings.monitor_budget_upper_seconds,
                "monitor_upper_seconds": {c.client_id: c.monitor_cost_upper_seconds for c in specs},
                "monitor_cost_status": decision.monitor_cost_status, "aggregation_compatible": True,
                "aggregation_contract": "positive_actual_sgd_steps" if aggregation == "NOVA" else "valid_full_model",
                "closed_loop_monitor_supported": mode in ("M0", "MB"),
                "ert": decision.ert, "available_window_seconds": decision.available_window,
                "failure_reasons": decision.infeasible_reasons, "client_exclusions": dict(decision.excluded_reasons),
                "registered_clients": [c.client_id for c in specs], "reference_online": snapshot.reference_client_ids,
            })
            audit.write(json.dumps({"cell": key, **decision_audit_record(snapshot, decision)}, allow_nan=False) + "\n")
    _write_tables(output, {"precheck": out})
    _json(output / "metadata.json", {"cells": len(out), "payload_bytes": payload,
                                    "monitor_cost_scope": "preliminary_320_to_32_extrapolation", "training": False})
    return out


def _context(output, config, metadata):
    output.mkdir()
    torch_device = torch.device(config["device"])
    seed_everything(config["seed"], seed_torch=True, deterministic_torch=True)
    datasets, validation, labels = _paired_data(config, output)
    val_loader = _loader(validation, config["training"]["batch_size"], torch_device)
    partitions = partition_clients(validation.tensors[1].numpy(), config["data"]["clients"],
                                   kind=config["data"]["partition"], alpha=config["data"]["alpha"], seed=config["seed"])
    with np.load(output / "paired_indices.npz", allow_pickle=False) as source:
        original = source["validation"]
    with (output / "client_validation_indices.npz").open("xb") as f:
        np.savez_compressed(f, **{f"client_{i}": original[idx] for i, idx in enumerate(partitions)})
    validation_shards = [_loader(Subset(validation, idx.tolist()), config["training"]["batch_size"], torch_device)
                         for idx in partitions]
    initial_model = cifar_resnet18().to(torch_device)
    metrics = evaluate(initial_model, val_loader, torch_device)
    initial = {key: value.detach().cpu().clone() for key, value in initial_model.state_dict().items()}
    provenance = {
        **metadata, "seed": config["seed"], "partition": config["data"]["partition"],
        "initial_state_sha256": _hash_state(initial), "initial_accuracy": metrics.accuracy, "initial_loss": metrics.loss,
        "partition_sha256": sha256((output / "paired_indices.npz").read_bytes()).hexdigest(),
        "client_validation_sha256": sha256((output / "client_validation_indices.npz").read_bytes()).hexdigest(),
    }
    _json(output / "pairing.json", provenance)
    return datasets, val_loader, labels, initial, metrics, validation_shards, provenance

def _paired_work(output, config, context, epochs):
    output.mkdir()
    datasets, validation, _, initial, _, _, provenance = context
    device = torch.device(config["device"])
    model = cifar_resnet18().to(device)
    paired = {"M0": [], "MB-Observe": []}
    local_rows, trace = [], []
    for cid, data in enumerate(datasets):
        loaders = _training_loaders(data, config, device, config["seed"] + 131 + cid, epochs)
        hashes = {}
        modes = ("M0", "MB-Observe") if cid % 2 == 0 else ("MB-Observe", "M0")
        for mode in modes:
            observed = mode == "MB-Observe"
            result, boundaries = _online(model, initial, loaders, {}, config, device, "MB" if observed else "M0",
                                         epochs, observe_only=observed)
            state = _copy_state(model)
            hashes[mode] = _hash_state(state)
            paired[mode].append((state, len(data)))
            local_rows.append({
                "client_id": cid, "mode": mode, "state_sha256": hashes[mode],
                "mb_accumulate_cpu_seconds": sum(row["mb_accumulate_cpu_seconds"] for row in boundaries),
                "mb_accumulate_device_seconds": sum(row["mb_accumulate_device_seconds"] for row in boundaries),
                "predictor_and_control_seconds": sum(row["predictor_and_control_wall_seconds"] for row in boundaries),
                **result,
            })
            trace.extend({"client_id": cid, "mode": mode, **row} for row in boundaries)
            if result["executed_epochs"] != epochs or result["local_steps"] != epochs:
                raise RuntimeError("Fixed-work configuration requires exactly one optimizer step per epoch")
        if hashes["M0"] != hashes["MB-Observe"]:
            _write_tables(output, {"clients": local_rows, "monitoring_trace": trace})
            _json(output / "metadata.json", {**provenance, "status": "fixed_work_state_mismatch", "client_id": cid})
            raise RuntimeError(f"Fixed-work model differs for seed {config['seed']} client {cid}")
    results = []
    for mode, updates in paired.items():
        trained = aggregate_fedavg(updates)
        model.load_state_dict(trained)
        results.append({"mode": mode, "global_state_sha256": _hash_state(trained), **asdict(evaluate(model, validation, device))})
    _write_tables(output, {"clients": local_rows, "monitoring_trace": trace, "validation": results})
    if results[0]["global_state_sha256"] != results[1]["global_state_sha256"]:
        _json(output / "metadata.json", {**provenance, "status": "fixed_work_aggregate_mismatch"})
        raise RuntimeError("Fixed-work global models differ")
    _json(output / "metadata.json", {**provenance, "status": "completed", "matched_client_models": len(datasets),
                                    "local_epochs": epochs, "matched_aggregate": True, "config": config})


def _matrix(directory, config, provider, context, arms, curves, *, scene):
    directory.mkdir()
    datasets, validation, labels, initial, metrics, shards, provenance = context
    visibility = {}
    for name, arm in arms.items():
        visibility[name] = _run_arm(directory / name, config, provider, arm, datasets, validation, labels, curves,
                                    initial, metrics, {**provenance, "scenario": scene, "arm": name},
                                    validation_shards=shards)
        print(f"{directory.parent.name} {directory.name} {name}", flush=True)
    if "RB-B1-M0-AVG" in visibility and visibility["RB-B1-M0-AVG"] != visibility.get("RB-B2-M0-AVG"):
        raise RuntimeError(f"Resource references or time-feasible sets differ between B1 and B2 in {directory}")


def run(path: Path, output: Path):
    manifest = yaml.safe_load(path.read_bytes())
    base_path = Path(manifest["base"])
    base = yaml.safe_load(base_path.read_bytes())
    for name, rates in manifest["resources"].items():
        base["resources"][name].update(rates)
    if manifest["seeds"] != [101, 102, 103] or manifest["screening"]["clients"] != 10:
        raise ValueError("Development preregistration fixes ten clients and seeds 101, 102 and 103")
    if manifest["screening"]["opportunities"] != 20 or base["monitoring"]["gain_stop_enabled"]:
        raise ValueError("Use twenty opportunities and keep MB-GainStop disabled")
    arms = {key: CandidateArm(**values) for key, values in base["arms"].items()}
    if any(arm.monitor == "MB-GainStop" for arm in arms.values()):
        raise ValueError(GAIN_VALIDATION_STATUS)
    output.mkdir(parents=True, exist_ok=False)
    _json(output / "resolved_design.json", {"manifest": manifest, "base": base})
    (output / "config.yaml").write_bytes(path.read_bytes())
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(base["cpu_threads"])
    curves, natural = _curves(base)
    metadata = {
        **_git_metadata(), "stage": "6B-5 development", "seeds": manifest["seeds"],
        "monitor_cost_status": "preliminary", "gain_stop_validation_status": GAIN_VALIDATION_STATUS,
        "gain_stop_closed_loop_performance_run": False, "natural_gain_reference": natural,
        "torch_version": str(torch.__version__), "device": base["device"],
        "gpu": torch.cuda.get_device_name() if base["device"] == "cuda" else None,
    }
    start = perf_counter()
    configured = {}
    contexts = {}
    profile = _profiles(manifest["screening"]["profile"])
    completed = []
    try:
        template = _configured(base, manifest, seed=101, clients=10, opportunities=20)
        payload = measure_model_payload(cifar_resnet18()).total_bytes
        cells = _preflight(output / "01_preflight", template, manifest, profile, payload)
        completed.append("01_preflight")
        print(f"Preflight: {sum(row['resource_feasible'] for row in cells)}/{len(cells)} feasible", flush=True)
        (output / "02_screening").mkdir()
        (output / "pairing").mkdir()
        for seed in manifest["seeds"]:
            config = _configured(base, manifest, seed=seed, clients=10, opportunities=20)
            context = _context(output / "pairing" / str(seed), config, metadata)
            configured[seed], contexts[seed] = config, context
            provider = _provider(config["resources"], profile, config["opportunities"])
            _matrix(output / "02_screening" / str(seed), config, provider, context, arms, curves, scene="iid")
        completed.append("02_screening")

        (output / "03_fixed_work").mkdir()
        for seed in manifest["seeds"]:
            _paired_work(output / "03_fixed_work" / str(seed), configured[seed], contexts[seed],
                         manifest["fixed_work"]["local_epochs"])
        completed.append("03_fixed_work")
        print("Fixed-work local and aggregate states matched", flush=True)

        (output / "04_fixed_budget").mkdir()
        for seed in manifest["seeds"]:
            config = deepcopy(configured[seed])
            config["budget"].update(round_deadline_seconds=manifest["fixed_budget"]["per_opportunity_seconds"],
                                    cumulative_simulated_seconds=manifest["fixed_budget"]["cumulative_seconds"])
            provider = _provider(config["resources"], profile, config["opportunities"])
            chosen = {name: arms[name] for name in ("RA-M0-AVG", "RA-MB-Observe-AVG")}
            _matrix(output / "04_fixed_budget" / str(seed), config, provider, contexts[seed], chosen, curves,
                    scene="fixed_budget")
        completed.append("04_fixed_budget")

        dynamic = manifest["dynamic"]
        config = _configured(base, manifest, seed=dynamic["seed"], clients=dynamic["clients"],
                             opportunities=dynamic["opportunities"], partition="label_skew", alpha=dynamic["dirichlet_alpha"])
        context = _context(output / "pairing" / "label_skew", config, metadata)
        (output / "05_dynamic").mkdir()
        chosen = {name: arms[name] for name in ("RA-M0-AVG", "RB-B1-M0-AVG", "RB-B2-M0-AVG")}
        for scene, schedule in dynamic["scenarios"].items():
            initial = deepcopy(dynamic["profile"])
            for cid, overrides in schedule.get("overrides", {}).items():
                initial[cid].update(overrides)
            provider = _provider(config["resources"], initial, config["opportunities"], schedule["events"])
            _matrix(output / "05_dynamic" / scene, config, provider, context, chosen, curves, scene=scene)
        completed.append("05_dynamic")
    except Exception as exc:
        _json(output / "metadata.json", {**metadata, "status": "technical_failure", "completed_batches": completed,
                                        "error": str(exc), "wall_seconds": perf_counter() - start})
        raise
    _json(output / "metadata.json", {**metadata, "status": "completed", "completed_batches": completed,
                                    "wall_seconds": perf_counter() - start})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
