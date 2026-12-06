"""Replay paired artificial B1/B2 events without loading models or datasets."""

import argparse
import json
import platform
from collections import Counter
from dataclasses import asdict, fields, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml

from .algorithms.resource_feasibility import BudgetConfig, ClientResource, decision_audit_record
from .clients.participation import ClientParticipation, ClientRegistration
from .data.partition import summarize_partition
from .simulator.network import transfer_seconds
from .simulator.opportunity_ledger import (
    AggregationOutcome, ClientExecution, LocalWork, ModelTransfer, OpportunityLedger, TransferBytes,
)
from .simulator.runner import _git_state
from .utils.fairness import ClientFairness, aggregation_weights, partition_label_counts, summarize_fairness
from .utils.records import CsvRecordWriter


def _partition(settings: dict) -> tuple[tuple[ClientRegistration, ...], dict[int, tuple[int, ...]]]:
    clients = sorted(settings["clients"], key=lambda item: item["client_id"])
    labels = np.concatenate([np.repeat(np.arange(len(item["labels"])), item["labels"]) for item in clients])
    registrations = tuple(
        ClientRegistration(item["client_id"], sum(item["labels"]), item["minimum_participation"])
        for item in clients
    )
    parts = np.split(np.arange(labels.size), np.cumsum([item.num_training_samples for item in registrations])[:-1])
    summary = summarize_partition(labels, parts, len(clients[0]["labels"]))
    return registrations, partition_label_counts(summary, (item.client_id for item in registrations))


def _resources(settings: dict, roster: tuple[ClientRegistration, ...]) -> tuple[ClientResource, ...]:
    base = {item["client_id"]: item for item in settings["clients"]}
    return tuple(ClientResource(
        client_id=item.client_id, num_training_samples=item.num_training_samples,
        sigma_seconds_per_epoch=base[item.client_id]["sigma_seconds_per_epoch"], **settings["resources"],
    ) for item in roster)


def _complete_transfer(start: float, payload: int, rate: float, latency: float) -> ModelTransfer:
    seconds = (transfer_seconds(payload, rate) if payload else 0) + latency
    return ModelTransfer(start, start + seconds, TransferBytes(payload, payload), complete=True)


def _execute(plan, settings: dict) -> tuple[ClientExecution, ...]:
    resources = {item.client_id: item for item in plan.snapshot.clients}
    caps = dict(plan.decision.per_client_epoch_cap)
    executed = []
    for cid in plan.decision.selected_client_ids:
        client = resources[cid]
        download = _complete_transfer(
            0, client.model_download_bytes, client.downlink_rate_mbps, client.downlink_latency_seconds,
        )
        epochs = min(caps[cid], settings["local_epochs"])
        samples = client.num_training_samples
        batch_size = settings["batch_size"]
        work = LocalWork(
            plan.initialization_for(cid), download.end_seconds + epochs * client.sigma_seconds_per_epoch,
            epochs * ((samples + batch_size - 1) // batch_size), epochs, samples, epochs * samples,
        )
        upload = _complete_transfer(work.end_seconds, client.model_upload_bytes,
                                    client.uplink_rate_mbps, client.uplink_latency_seconds)
        control = TransferBytes(client.exclusive_control_bytes, client.exclusive_control_bytes)
        executed.append(ClientExecution(cid, download, work, upload, update_valid=True, control=control))
    return tuple(executed)


def _run_policy(settings: dict, roster: tuple[ClientRegistration, ...], policy: str) -> OpportunityLedger:
    ledger = OpportunityLedger(roster, settings["opportunities"])
    base = _resources(settings, roster)
    for oid in range(1, ledger.max_opportunities + 1):
        resources = {item.client_id: item for item in base}
        for event in settings["resource_events"]:
            if event["first"] <= oid <= event["last"]:
                cid = event["client_id"]
                resources[cid] = replace(resources[cid], **event["changes"])
        budget = BudgetConfig(opportunity_id=oid, accumulated_communication_bytes=0, **settings["budget"])
        plan = ledger.prepare(budget, resources.values(), policy)
        if not plan.decision.selected_client_ids:
            ledger.finalize(plan, idle_seconds=settings["idle_seconds_on_skip"])
            continue
        selected = plan.decision.selected_client_ids
        successful = oid not in settings["failed_aggregations"]
        ledger.finalize(
            plan, executions=_execute(plan, settings),
            aggregate=AggregationOutcome(successful, selected if successful else (), budget.aggregation_time_seconds),
            shared_control=TransferBytes(budget.shared_control_bytes, budget.shared_control_bytes),
        )
    return ledger


OPPORTUNITY_FIELDS = (
    "policy", "opportunity_id", "status", "reason", "reference_client_ids", "feasible_client_ids",
    "selected_client_ids", "included_client_ids", "excluded_reasons", "ERT", "K_min", "K_max", "K_bytes",
    "communication_round", "cumulative_communication_rounds", "aggregation_count", "global_model_version",
    "started_at_seconds", "first_model_attempt_at_seconds", "round_seconds", "idle_seconds", "ended_at_seconds",
    "attempted_bytes", "delivered_bytes", "complete_model_bytes", "budget_bytes", "cumulative_budget_bytes",
    "execution_coverage_violation",
)
STATE_FIELDS = (
    "policy", "opportunity_id", "eligible", "selected", "included", "successful_upload_at_seconds",
    "debt_before", "debt_after", "received_global_model_version", "fresh_optimizer_key",
    "processed_samples", "processed_sample_epochs", "aggregation_weight",
    *(field.name for field in fields(ClientParticipation)),
)


def _write_ledger(tables, records, ledger: OpportunityLedger, policy: str) -> None:
    opportunities, states = tables
    for record in ledger.records:
        decision = record.plan.decision
        audit = decision_audit_record(record.plan.snapshot, decision)
        data = asdict(record)
        del data["plan"]
        weights = aggregation_weights(ledger.registrations, record.included_client_ids)
        records.write(json.dumps({
            "policy": policy, "opportunity_id": record.opportunity_id, "budget": audit,
            "record": data, "aggregation_weights": weights,
        }, allow_nan=False) + "\n")
        traffic = record.communication
        row = {key: data[key] for key in OPPORTUNITY_FIELDS if key in data}
        row.update(
            policy=policy, opportunity_id=record.opportunity_id, ERT=decision.ert,
            K_min=decision.k_min, K_max=decision.k_max, K_bytes=decision.k_bytes,
            reference_client_ids=record.plan.snapshot.reference_client_ids,
            feasible_client_ids=decision.feasible_client_ids, excluded_reasons=dict(decision.excluded_reasons),
            attempted_bytes=traffic.attempted_bytes, delivered_bytes=traffic.delivered_bytes,
            complete_model_bytes=traffic.complete_model_bytes, budget_bytes=traffic.budget_bytes,
        )
        opportunities.write({key: json.dumps(value) if isinstance(value, (tuple, dict)) else value
                             for key, value in row.items()})
        work = {execution.client_id: execution.work for execution in record.executions if execution.work is not None}
        for before, after, (_, event) in zip(record.before, record.after, record.events):
            local = work.get(after.client_id)
            states.write({
                **asdict(after), "policy": policy, "opportunity_id": record.opportunity_id,
                "eligible": event.eligible, "selected": event.selected, "included": event.included,
                "successful_upload_at_seconds": event.successful_upload_time,
                "debt_before": before.participation_deficit, "debt_after": after.participation_deficit,
                "received_global_model_version": local.initialization.global_model_version if local else None,
                "fresh_optimizer_key": json.dumps(local.initialization.optimizer_reset_key) if local else None,
                "processed_samples": event.processed_samples, "processed_sample_epochs": event.processed_sample_epochs,
                "aggregation_weight": weights.get(after.client_id, 0.0) if weights else None,
            })

def _plot_debt(ledgers: dict[str, OpportunityLedger], destination: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    roster = ledgers["B1"].registrations
    fig, axes = plt.subplots(len(roster), 1, sharex=True, figsize=(8, 2.15 * len(roster)), squeeze=False)
    for index, (axis, registration) in enumerate(zip(axes[:, 0], roster)):
        for policy, ledger in ledgers.items():
            timeline = ledger.records
            axis.step([0, *(row.opportunity_id for row in timeline)],
                      [0, *(row.after[index].participation_deficit for row in timeline)],
                      label=policy, where="post", linewidth=1.8)
        axis.set_ylabel(f"Client {registration.client_id}\nparticipation debt")
        axis.grid(alpha=0.24)
    axes[0, 0].legend(frameon=False)
    axes[-1, 0].set_xlabel("Registered opportunity")
    axes[-1, 0].xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    with destination.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=170)
    plt.close(fig)


def run_replay(config_path: Path, output: Path) -> dict:
    raw = config_path.read_bytes()
    settings = yaml.safe_load(raw)
    if any(type(settings[key]) is not int or settings[key] <= 0 for key in ("batch_size", "local_epochs")):
        raise ValueError("Replay batch size and local epochs must be positive integers")
    roster, label_counts = _partition(settings)
    ledgers = {policy: _run_policy(settings, roster, policy) for policy in ("B1", "B2")}
    paired = zip(ledgers["B1"].records, ledgers["B2"].records)
    if any(left.plan.decision.feasible_client_ids != right.plan.decision.feasible_client_ids for left, right in paired):
        raise ValueError("The replay is not a paired comparison of identical feasible sets")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "config.yaml").open("xb") as stream:
        stream.write(raw)
    summary = {
        **_git_state(), "python_version": platform.python_version(), "pyyaml_version": yaml.__version__,
        "config_sha256": sha256(raw).hexdigest(), "synthetic_events": True,
        "selection_seed": settings["budget"]["selection_seed"], "label_counts": label_counts, "policies": {},
    }
    with (
        CsvRecordWriter(output / "opportunities.csv", OPPORTUNITY_FIELDS) as opportunities,
        CsvRecordWriter(output / "client_states.csv", STATE_FIELDS) as states,
        CsvRecordWriter(output / "client_fairness.csv", ("policy", *(field.name for field in fields(ClientFairness)))) as fairness,
        (output / "opportunity_ledger.jsonl").open("x", encoding="utf-8") as records,
    ):
        for policy, ledger in ledgers.items():
            _write_ledger((opportunities, states), records, ledger, policy)
            window = summarize_fairness(ledger, 1, ledger.max_opportunities, label_counts=label_counts)
            for client in window.clients:
                fairness.write({"policy": policy, **{
                    key: json.dumps(value) if isinstance(value, tuple) else value for key, value in asdict(client).items()
                }})
            summary["policies"][policy] = {
                **asdict(window), "status_counts": dict(Counter(row.status for row in ledger.records)),
                "client_exclusion_reasons": dict(Counter(
                    reason for row in ledger.records for _, reasons in row.plan.decision.excluded_reasons
                    for reason in reasons
                )),
                "attempted_bytes": sum(row.communication.attempted_bytes for row in ledger.records),
                "delivered_bytes": sum(row.communication.delivered_bytes for row in ledger.records),
                "complete_model_bytes": sum(row.communication.complete_model_bytes for row in ledger.records),
                "cumulative_budget_bytes": ledger.records[-1].cumulative_budget_bytes,
                "simulated_end_seconds": ledger.records[-1].ended_at_seconds,
            }
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    _plot_debt(ledgers, output / "participation_debt.png")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    summary = run_replay(args.config, args.output_dir)
    print(json.dumps({
        policy: {key: result[key] for key in (
            "status_counts", "cumulative_budget_bytes", "label_total_variation", "structural_target_infeasible",
        )} for policy, result in summary["policies"].items()
    }, indent=2))


if __name__ == "__main__":
    main()
