"""Run analytical FedEff feasibility and EDF sweeps with no dataset or optimizer."""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml

from .algorithms.fedeff import FedEffSettings, decide_epochs
from .resource_training import estimate_clients
from .simulator.computation import Workload
from .simulator.network import measure_model_payload
from .simulator.resources import ResourceProvider
from .simulator.runner import _git_state
from .simulator.simulator import SynchronousSimulator
from .utils.config import load_config
from .utils.records import CsvRecordWriter


FIELDS = (
    "scenario", "edf", "client_id", "num_samples", "steps_per_epoch", "sigma", "beta", "delta",
    "communication_time", "ert_raw", "ert", "ct", "t_feasible", "raw_epochs", "allowed_epochs",
    "communication_exceeds_ert", "negative_ct", "client_feasible", "plan_feasible",
    "infeasible_client_count", "predicted_round_time", "predicted_average_waiting_time", "predicted_waiting_time",
)


def analyze_resources(label, simulation, sample_counts, batch_size, payload, settings):
    """Produce CSV rows; a plan with any infeasible client has no simulated whole-round metrics."""
    snapshot = ResourceProvider(simulation, len(sample_counts), 1, require_online=True).for_round(1)
    steps = {i: (count + batch_size - 1) // batch_size for i, count in enumerate(sample_counts)}
    decision = decide_epochs(estimate_clients(snapshot, payload, steps), settings)
    round_stats, waiting = None, {}
    if not decision.infeasible_clients:
        resources = dict(snapshot.clients)
        simulator = SynchronousSimulator(payload, simulation["aggregation_time_seconds"])
        round_stats, clients = simulator.run_round(1, {
            row.client_id: (resources[row.client_id], Workload(steps[row.client_id] * row.assigned_epochs))
            for row in decision.clients
        })
        waiting = {client.client_id: client.waiting_time for client in clients}
    output = []
    for row in decision.clients:
        cid = row.client_id
        sigma, beta, delta = row.estimate.sigma, row.estimate.beta, row.estimate.delta
        output.append({
            "scenario": label, "edf": settings.edf, "client_id": cid,
            "num_samples": sample_counts[cid], "steps_per_epoch": steps[cid], "sigma": sigma,
            "beta": beta, "delta": delta, "communication_time": beta + delta,
            "ert_raw": decision.ert_raw, "ert": decision.ert, "ct": row.ct, "t_feasible": decision.t_feasible,
            "raw_epochs": row.raw_epochs, "allowed_epochs": row.assigned_epochs,
            "communication_exceeds_ert": beta + delta > decision.ert, "negative_ct": row.ct < 0,
            "client_feasible": row.assigned_epochs is not None, "plan_feasible": not decision.infeasible_clients,
            "infeasible_client_count": len(decision.infeasible_clients),
            "predicted_round_time": round_stats.simulated_round_time if round_stats else None,
            "predicted_average_waiting_time": round_stats.average_waiting_time if round_stats else None,
            "predicted_waiting_time": waiting.get(cid),
        })
    return output


def run_analysis(path: Path) -> Path:
    """Write the strong-heterogeneity study and paired EDF sweep to a new directory."""
    from dataclasses import asdict

    from .fedeff_plotting import plot_analysis
    from .models.resnet18 import cifar_resnet18

    config = load_config(path)
    strong = load_config(path.parent / config["analysis"]["strong_config"])
    training, policy = config["training"], config["fedeff"]
    count = training["clients"]
    samples, remainder = divmod(config["data"]["train_subset"], count)
    if remainder or samples == 0 or strong["training"]["clients"] != count:
        raise ValueError("Analytical profiles require matching clients and equally divisible training samples")
    payload = measure_model_payload(cifar_resnet18())
    options = (policy["baseline_epochs"], policy["max_local_epochs"])
    edfs = config["analysis"]["edf_values"]
    if not edfs or len(set(edfs)) != len(edfs) or policy["edf"] not in edfs:
        raise ValueError("Unique EDF sweep values must include the feasibility reference EDF")
    profiles = {"weak": config["simulation"], "strong": strong["simulation"]}
    rows = [
        row for label, simulation in profiles.items() for edf in edfs
        for row in analyze_resources(
            label, simulation, [samples] * count, training["batch_size"], payload.total_bytes,
            FedEffSettings(options[0], edf, options[1]),
        )
    ]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = Path(config["logging"]["output_root"]).resolve() / "simulations" / f"stage5b-{stamp}-{uuid4().hex[:8]}"
    output.mkdir(parents=True, exist_ok=False)
    with (output / "config.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump({"analysis_config": config, "strong_resource_config": strong}, stream, sort_keys=False)
    with (output / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump({"kind": "analytical", "model_payload": asdict(payload), **_git_state()}, stream, indent=2)
    with (
        CsvRecordWriter(output / "feasibility_analysis.csv", FIELDS) as feasibility,
        CsvRecordWriter(output / "edf_sensitivity.csv", FIELDS) as sweep,
    ):
        for row in rows:
            sweep.write(row)
            if row["scenario"] == "strong" and row["edf"] == policy["edf"]:
                feasibility.write(row)
    plot_analysis(rows, output / "figures")
    return output
