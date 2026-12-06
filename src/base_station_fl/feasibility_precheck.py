"""Analytical 24-cell budget preflight. No dataset, weights or optimizer are loaded."""

import argparse
import csv
import json
import math
import platform
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path

import yaml

from .algorithms.resource_feasibility import (
    BudgetConfig, ClientResource, OpportunitySnapshot, decision_audit_record,
    evaluate_strategy_a, evaluate_strategy_b, evaluate_unrepaired_budget,
)
from .simulator.computation import Workload
from .simulator.resources import ResourceProvider
from .simulator.runner import _git_state
from .utils.config import load_config
from .utils.records import CsvRecordWriter


POLICIES = {"R0": evaluate_unrepaired_budget, "RA": evaluate_strategy_a, "RB": evaluate_strategy_b}
AGGREGATION_TAGS = ("AVG", "NOVA")
FIELDS = (
    "scenario", "cell", "policy", "monitor_mode", "aggregation_tag", "status", "monitor_cost_status",
    "ERT_raw", "ERT", "T_min", "T_min_with_monitor", "available_window", "K_min", "K_max", "K_bytes",
    "feasible_count", "selected_count", "selected_ids", "epoch_caps", "total_reserved_bytes", "failure_reasons",
)


def _profile_snapshot(settings: dict, config_path: Path, payload: int) -> OpportunitySnapshot:
    source = load_config(config_path)
    simulation = source["simulation"]
    count = source["training"]["clients"]
    snapshot = ResourceProvider(simulation, count, source["training"]["rounds"]).for_round(1)
    if len(snapshot.clients) != count:
        raise ValueError("Preflight profiles must expose every registered client at opportunity 1")
    samples, batch_size = settings["samples_per_client"], settings["batch_size"]
    if any(type(value) is not int or value < 1 for value in (samples, batch_size)):
        raise ValueError("Preflight sample and batch sizes must be positive integers")
    steps = (samples + batch_size - 1) // batch_size
    clients = tuple(
        ClientResource(
            client_id=cid, online=resources.link.uplink_available and resources.link.downlink_available,
            uplink_available=resources.link.uplink_available, downlink_available=resources.link.downlink_available,
            uplink_rate_mbps=resources.link.uplink_mbps, downlink_rate_mbps=resources.link.downlink_mbps,
            uplink_latency_seconds=resources.link.fixed_latency_seconds,
            downlink_latency_seconds=resources.link.fixed_latency_seconds,
            sigma_seconds_per_epoch=resources.compute.estimate(Workload(steps))[0], num_training_samples=samples,
            model_upload_bytes=payload, model_download_bytes=payload,
            exclusive_control_bytes=settings["exclusive_control_bytes"],
        )
        for cid, resources in snapshot.clients
    )
    keys = (
        "opportunity_id", "edf", "baseline_epochs", "max_local_epochs", "rho_min", "k_max",
        "communication_budget_bytes", "accumulated_communication_bytes", "round_deadline_seconds",
        "control_delay_seconds", "shared_control_bytes", "selection_mode", "selection_seed",
        "monitor_budget_upper_seconds", "monitor_cost_status",
    )
    config = BudgetConfig(
        **{key: settings[key] for key in keys}, aggregation_time_seconds=simulation["aggregation_time_seconds"],
        monitor_mode="M0",
    )
    return OpportunitySnapshot(config, clients, tuple(client.client_id for client in clients if client.online))


def _with_monitor(
    snapshot: OpportunitySnapshot, mode: str, curve: dict | None,
) -> OpportunitySnapshot:
    costs = None if curve is None else tuple(
        curve["initial_seconds"] + k * curve["per_epoch_seconds"]
        for k in range(1, snapshot.config.max_local_epochs + 1)
    )
    return replace(
        snapshot,
        config=replace(snapshot.config, monitor_mode=mode),
        clients=tuple(replace(client, monitor_cost_upper_seconds=costs) for client in snapshot.clients),
    )


def _historical_regression(snapshot: OpportunitySnapshot, path: Path) -> dict:
    with (path / "feasibility_analysis.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(snapshot.clients):
        raise ValueError("Historical strong-case cohort size differs")
    baseline = evaluate_unrepaired_budget(snapshot)
    expected = rows[0]
    if not (
        baseline.ert == int(expected["ert"])
        and math.isclose(baseline.ert_raw, float(expected["ert_raw"]), rel_tol=1e-12)
        and math.isclose(baseline.t_min, float(expected["t_feasible"]), rel_tol=1e-12)
        and baseline.status == "infeasible"
    ):
        raise ValueError("Strong-case replay differs from the archived stage 5B budget")
    return {
        "source": "Stage 5B feasibility_analysis.csv",
        "archived_ERT": int(expected["ert"]), "archived_T_min": float(expected["t_feasible"]),
        "matched": True,
        "decisions": {key: decision_audit_record(snapshot, evaluate(snapshot)) for key, evaluate in POLICIES.items()},
    }


def _artificial_example() -> dict:
    # The highest-deficit feasible client cannot be included without crowding out the second slot.
    clients = tuple(
        ClientResource(
            cid, cid != 3, 10, 10, 0, 0, 1, 32, 0, 0,
            exclusive_control_bytes=cost, participation_deficit=deficit,
        )
        for cid, (cost, deficit) in enumerate(((9, 10), (4, 3), (5, 2), (0, 100)))
    )
    config = BudgetConfig(1, 1.0, 1, 2, 0.5, 10, 0, None, 0, 0, "M0", "preliminary", 0,
                          k_max=2, shared_control_bytes=1, selection_mode="deficit_rotation")
    snapshot = OpportunitySnapshot(config, clients, (0, 1, 2))
    decision = evaluate_strategy_b(snapshot)
    if decision.selected_client_ids != (1, 2) or decision.total_reserved_bytes != 10:
        raise ValueError("Artificial byte boundary and deficit ordering failed")
    return decision_audit_record(snapshot, decision)


def run_precheck(config_path: Path, output: Path) -> dict:
    """Write a new local preflight ledger with both pure inputs and outputs."""
    with config_path.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    root = config_path.parent
    source = root / settings["historical_analysis"]
    with (source / "metadata.json").open(encoding="utf-8") as stream:
        payload = json.load(stream)["model_payload"]["total_bytes"]
    profiles = {
        label: _profile_snapshot(settings, root / name, payload)
        for label, name in settings["profiles"].items()
    }
    regression = _historical_regression(profiles["strong"], source)
    example = _artificial_example()
    if set(settings["monitor_curves"]) != {"M0", "MF", "MB", "MS"}:
        raise ValueError("Preflight needs the four approved monitoring arms")
    output.mkdir(parents=True, exist_ok=False)
    failures = Counter()
    statuses = Counter()
    with (
        CsvRecordWriter(output / "precheck.csv", FIELDS) as table,
        (output / "decisions.jsonl").open("x", encoding="utf-8") as records,
    ):
        for (label, base), (policy, evaluate), (mode, curve), aggregation in product(
            profiles.items(), POLICIES.items(), settings["monitor_curves"].items(), AGGREGATION_TAGS,
        ):
            snapshot = _with_monitor(base, mode, curve)
            decision = evaluate(snapshot)
            cell = f"{policy}-{mode}-{aggregation}"
            row = decision.to_dict()
            table.write({
                "scenario": label, "cell": cell, "policy": policy, "monitor_mode": mode,
                "aggregation_tag": aggregation,
                **{key: row[key] for key in (
                    "status", "monitor_cost_status", "ERT_raw", "ERT", "T_min", "T_min_with_monitor",
                    "available_window", "K_min", "K_max", "K_bytes", "total_reserved_bytes",
                )},
                "feasible_count": len(decision.feasible_client_ids),
                "selected_count": len(decision.selected_client_ids),
                "selected_ids": json.dumps(decision.selected_client_ids),
                "epoch_caps": json.dumps(row["per_client_epoch_cap"], sort_keys=True),
                "failure_reasons": "|".join(decision.infeasible_reasons),
            })
            record = decision_audit_record(snapshot, decision)
            records.write(json.dumps({"scenario": label, "cell": cell, **record}, allow_nan=False) + "\n")
            statuses[(label, decision.status)] += 1
            for reason in decision.infeasible_reasons:
                failures[(label, "decision", reason)] += 1
            for _, reasons in decision.excluded_reasons:
                for reason in reasons:
                    failures[(label, "excluded_client", reason)] += 1
    with CsvRecordWriter(output / "failure_reasons.csv", ("scenario", "scope", "reason", "count")) as table:
        for (label, scope, reason), count in sorted(failures.items()):
            table.write({"scenario": label, "scope": scope, "reason": reason, "count": count})
    summary = {
        **_git_state(),
        "python_version": platform.python_version(), "pyyaml_version": yaml.__version__,
        "selection_seed": settings["selection_seed"],
        "archive_sha256": {
            name: sha256((source / name).read_bytes()).hexdigest()
            for name in ("feasibility_analysis.csv", "metadata.json")
        },
        "cells_per_profile": len(POLICIES) * len(settings["monitor_curves"]) * len(AGGREGATION_TAGS),
        "profiles": {label: {status: statuses[(label, status)] for status in ("feasible", "infeasible")} for label in profiles},
        "model_payload_bytes": payload, "monitor_cost_status": settings["monitor_cost_status"],
        "monitor_curves_are_synthetic": True, "aggregation_tags_do_not_change_resource_decisions": True,
    }
    for name, document in (
        ("summary.json", summary), ("stage5b_regression.json", regression), ("artificial_example.json", example),
    ):
        with (output / name).open("x", encoding="utf-8") as stream:
            json.dump(document, stream, indent=2, allow_nan=False)
    with (output / "config.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump(settings, stream, sort_keys=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run_precheck(args.config, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
