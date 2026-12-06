"""Run the four independent threshold-pilot arms with frozen 500-sample clients."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import json
import os
from statistics import mean
from time import perf_counter

import numpy as np
import torch
import yaml
from torch.utils.data import Subset

from .candidate import CandidateArm, GAIN_VALIDATION_STATUS
from .candidate_experiment import _curves, _json, _read_csv, _run_arm, _tensor_data, _write_tables
from .data.partition import summarize_partition
from .experiment import _git_metadata, _hash_state
from .models.resnet18 import cifar_resnet18
from .monitoring_diagnostic import _loader
from .server.server import evaluate
from .simulator.resources import ResourceProvider
from .stage7_calibration import _dataset, _digest
from .utils.fairness import partition_label_counts
from .utils.reproducibility import seed_everything
from .clients.monitoring import timed


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load_pilot(root, settings, device):
    seed = settings["seeds"]["pilot"]
    file = root / "indices" / f"seed-{seed}-iid.npz"
    index_hash = _digest(file)
    record = next(r for r in _read(root / "indices" / "manifest.json")["files"] if r["role"] == "pilot")
    if record["sha256"] != index_hash:
        raise ValueError("Frozen pilot index digest does not match")
    dataset = _dataset(settings["data"]["root"])
    clients = settings["data"]["client_count"]
    with np.load(file, allow_pickle=False) as index:
        train = [index[f"train_{i}"].tolist() for i in range(clients)]
        val = [index[f"validation_{i}"].tolist() for i in range(clients)]
        train_ids, val_ids = index["train"].tolist(), index["validation"].tolist()
    if set(train_ids) & set(val_ids):
        raise ValueError("Pilot validation overlap with training")
    shards = [_tensor_data(Subset(dataset, indices)) for indices in train]
    batch = settings["training"]["batch_size"]
    val_dataset = _tensor_data(Subset(dataset, val_ids))
    mapping = {idx: local for local, idx in enumerate(val_ids)}
    client_val = [_loader(Subset(val_dataset, [mapping[idx] for idx in sample]), batch, device) for sample in val]
    lookup = {idx: local for local, idx in enumerate(train_ids)}
    label_counts = partition_label_counts(summarize_partition(np.asarray(dataset.targets)[train_ids],
                                        [np.asarray([lookup[i] for i in indices]) for indices in train], 10), range(clients))
    return shards, _loader(val_dataset, batch, device), client_val, label_counts, index_hash


def threshold_analysis(config, trajectories):
    """Select the highest declared level meeting the prospective count rule."""
    output = []
    admissible = []
    for level in config["target_grid"]:
        observed = set()
        for label, rows in trajectories.items():
            valid = [row for row in rows if row["status"] == "aggregated"]
            hit = next((row for row in valid if float(row["accuracy"]) >= level), None)
            last = rows[-1]
            if hit:
                observed.add(label)
            output.append({"arm": label, "target_accuracy": level, "reached": bool(hit),
                           "time_to_accuracy_seconds": float(hit["cumulative_simulated_seconds"]) if hit else None,
                           "communication_to_accuracy_bytes": int(hit["cumulative_communication_bytes"]) if hit else None,
                           "first_aggregation": int(hit["aggregation_count"]) if hit else None,
                           "right_censored": not hit,
                           "censor_time_seconds": None if hit else float(last["cumulative_simulated_seconds"]),
                           "censor_bytes": None if hit else int(last["cumulative_communication_bytes"])})
        if len(observed) >= config["minimum_arms_reached"] and config["required_arm"] in observed:
            admissible.append(level)
    return max(admissible, default=None), output


def run(root):
    config = yaml.safe_load((root / "calibration.yaml").read_bytes())
    pilot, training = config["pilot"], config["training"]
    cal = _read(root / "calibration_metadata.json")
    if cal["status"] != "completed" or cal["monitor_curve_sha256"] != _digest(root / "monitor_cost_calibration.csv"):
        raise ValueError("Pilot requires the completed independent calibration and matching curve")
    output = root / "pilot"
    output.mkdir()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(training["cpu_threads"])
    device = torch.device("cuda")
    seed = config["seeds"]["pilot"]
    seed_everything(seed, seed_torch=True, deterministic_torch=True)
    cfg = yaml.safe_load(Path(pilot["resource_base"]).read_bytes())
    options = {"training": config["data"]["samples_per_client"] * config["data"]["client_count"],
               "validation": config["data"]["validation_samples"], "clients": config["data"]["client_count"],
               "root": config["data"]["root"], "partition": "iid", "alpha": None}
    cfg.update(seed=seed, opportunities=pilot["opportunities"], max_opportunities=pilot["opportunities"], data=options)
    cfg["training"] = {key: training[key] for key in ("batch_size", "learning_rate", "momentum", "weight_decay", "max_epochs")}
    cfg["budget"].update(rb_k_max=7, communication_budget_bytes=5_000_000_000)
    cfg["monitoring"].update(preliminary_cost_source=(root / "monitor_cost_calibration.csv").as_posix(),
                             budget_upper_seconds=config["calibration"]["per_client_monitor_limit_seconds"])
    cfg["resources"]["reference_seconds_per_step"] = _read(root / "compute_reference.json")["reference_seconds_per_step"]
    cfg["resources"]["compute_multipliers"] = config["calibration"]["speed_multipliers"]
    resource_clients = [{k: v for k, v in group.items() if k != "count"}
                        for group in pilot["profiles"] for _ in range(group["count"])]
    provider = ResourceProvider({"round_mode": "synchronous", "resources": {**cfg["resources"], "clients": resource_clients},
                                 "events": []}, options["clients"], pilot["opportunities"])
    _json(output / "resource_trace.json", [asdict(provider.for_round(k)) for k in range(1, pilot["opportunities"] + 1)])
    curves, natural = _curves(cfg)
    datasets, val, val_shards, counts, index_hash = _load_pilot(root, config, device)
    initial_model = cifar_resnet18().to(device)
    initial = {key: value.detach().cpu().clone() for key, value in initial_model.state_dict().items()}
    validation_times = []
    for rep in range(-pilot["validation_warmups"], pilot["validation_repeats"]):
        metrics, duration = timed(device, lambda: evaluate(initial_model, val, device))
        if rep >= 0:
            validation_times.append({"repeat": rep, "validation_examples": options["validation"], "wall_seconds": duration,
                                     **asdict(metrics)})
    del initial_model
    _write_tables(output, {"validation_timing": validation_times})
    provenance = {**_git_metadata(), "seed": seed, "partition": "iid", "initial_state_sha256": _hash_state(initial),
                  "partition_sha256": index_hash, "monitor_cost_status": "preliminary",
                  "gain_stop_validation_status": GAIN_VALIDATION_STATUS, "natural_gain_reference": natural,
                  "gain_stop_closed_loop_performance_run": False, "scenario": "pilot-static-mixed-compute"}
    trajectories = {}
    wall_rows = []
    begin = perf_counter()
    try:
        for name in pilot["arms"]:
            current = deepcopy(cfg)
            if name == "FedAvg-E1":
                # With an open wall-clock window, all online clients, and cap 1, the common
                # ledger dispatches exactly one Epoch to each client and uses ordinary FedAvg.
                arm = CandidateArm("A", "M0", "AVG")
                current["training"]["max_epochs"] = 1
            else:
                arm = CandidateArm(**cfg["arms"][name])
            loc = output / name
            torch.cuda.reset_peak_memory_stats(device)
            _run_arm(loc, current, provider, arm, datasets, val, counts, curves, initial, metrics,
                     {**provenance, "arm": name}, validation_shards=val_shards)
            trajectories[name] = _read_csv(loc / "opportunities.csv")
            costs = _read_csv(loc / "runtime_costs.csv")
            if name == "FedAvg-E1":
                local = _read_csv(loc / "clients.csv")
                if len(local) != options["clients"] * pilot["opportunities"] or any(int(r["sgd_steps"]) != 16 for r in local):
                    raise RuntimeError("Pilot fixed-work baseline did not produce one Epoch per registered client")
            for row in costs:
                wall_rows.append({"arm": name, "opportunity_id": row["opportunity_id"],
                                  "scheduler_wall_seconds": float(row["scheduler_wall_seconds"]),
                                  "ten_or_selected_clients_serial_local_wall_seconds": float(row["local_wall_seconds_total"]),
                                  "training_execution_wall_seconds": float(row["opportunity_training_execution_wall_seconds"]),
                                  "peak_gpu_allocated_bytes_for_arm": torch.cuda.max_memory_allocated(device)})
            print(f"pilot {name} complete", flush=True)
        target, observations = threshold_analysis(pilot, trajectories)
        _write_tables(output, {"threshold_reach": observations, "pilot_runtime": wall_rows})
        baseline = [r for r in wall_rows if r["arm"] == "FedAvg-E1"]
        _json(output / "throughput.json", {"client_count": options["clients"],
            "mean_ten_client_serial_E1_wall_seconds": mean(r["ten_or_selected_clients_serial_local_wall_seconds"] for r in baseline),
            "mean_ten_client_E1_execution_wall_seconds": mean(r["training_execution_wall_seconds"] for r in baseline),
            "mean_validation_wall_seconds": mean(r["wall_seconds"] for r in validation_times),
            "mean_scheduler_wall_seconds": mean(r["scheduler_wall_seconds"] for r in wall_rows),
            "serial_E1_repeats": len(baseline), "validation_repeats": len(validation_times)})
        _figures(output, trajectories, target)
    except Exception as exc:
        _json(output / "metadata.json", {**provenance, "status": "failed", "error": str(exc), "completed_arms": list(trajectories)})
        raise
    _json(output / "metadata.json", {**provenance, "status": "completed", "selected_accuracy_target": target,
                                      "selection_rule": pilot, "wall_seconds": perf_counter() - begin})


def _figures(output, trajectories, target):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    for name, label, scale in (("cumulative_simulated_seconds", "Cumulative simulated seconds", 1),
                               ("cumulative_communication_bytes", "Cumulative communication (GB, decimal)", 1e9)):
        fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
        for arm, rows in trajectories.items():
            ax.step([float(r[name]) / scale for r in rows], [float(r["accuracy"]) for r in rows],
                    where="post", marker="o", label=arm)
        if target is not None:
            ax.axhline(target, linestyle="--", color="#525252", label=f"Selected target ({target:.0%})")
        ax.set(xlabel=label, ylabel="Validation accuracy", title="Stage 7A independent development pilot")
        ax.grid(alpha=0.2)
        ax.legend()
        with (output / f"accuracy_{name}.png").open("xb") as channel:
            fig.savefig(channel, format="png", dpi=170)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration_run", type=Path)
    run(parser.parse_args().calibration_run)


if __name__ == "__main__":
    main()
