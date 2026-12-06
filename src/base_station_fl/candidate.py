"""Stage 6B-4 synchronous orchestration with a single committing opportunity ledger."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import fsum
from time import perf_counter

import torch

from .algorithms.fedavg import aggregate_fedavg
from .algorithms.fednova import NovaUpdate, _check_finite, aggregate_fednova
from .algorithms.resource_feasibility import BudgetConfig, ClientResource
from .clients.monitoring import synchronize
from .clients.participation import ClientRegistration
from .simulator.computation import Workload
from .simulator.network import Link, Transfer, measure_model_payload
from .simulator.opportunity_ledger import (
    AggregationOutcome, ClientExecution, LocalWork, ModelTransfer, OpportunityLedger,
    OpportunityRecord, TransferBytes,
)
from .simulator.resources import ResourceSnapshot
from .stopping_diagnostic import _copy_state, _online, _training_loaders


GAIN_VALIDATION_STATUS = "insufficient_natural_nonpositive_coverage"


@dataclass(frozen=True)
class CandidateArm:
    policy: str
    monitor: str = "MB-Observe"
    aggregation: str = "AVG"

    def __post_init__(self) -> None:
        if self.policy not in ("R0", "A", "B1", "B2"):
            raise ValueError("Unknown candidate resource policy")
        if self.monitor not in ("M0", "MB-Observe", "MB-GainStop"):
            raise ValueError("Unknown candidate monitoring mode")
        if self.aggregation not in ("AVG", "NOVA"):
            raise ValueError("Unknown candidate aggregation rule")


@dataclass(frozen=True)
class ExecutionFaults:
    """Deterministic post-dispatch delivery/aggregation faults for integration tests."""

    failed_downloads: tuple[int, ...] = ()
    failed_uploads: tuple[int, ...] = ()
    fail_aggregation: bool = False


@dataclass(frozen=True)
class CandidateClientRun:
    client_id: int
    cap: int
    steps_per_epoch: int
    sgd_steps: int
    update_steps: int
    executed_epochs: int
    returned_epoch: int | None
    training_wall_seconds: float
    monitor_wall_seconds: float
    mb_cpu_seconds: float
    mb_device_seconds: float
    simulated_sgd_seconds: float
    simulated_monitor_seconds: float
    monitor_upper_seconds: float | None
    monitor_upper_exceeded: bool | None
    stop_reason: str
    boundaries: tuple[dict, ...]


@dataclass(frozen=True)
class CandidateResult:
    resource: ResourceSnapshot
    record: OpportunityRecord
    clients: tuple[CandidateClientRun, ...]
    proposed_aggregator: str
    effective_steps: float | None
    aggregation_error: str | None
    scheduler_wall_seconds: float
    aggregation_wall_seconds: float
    ledger_wall_seconds: float
    opportunity_wall_seconds: float


def _transfer(link: Link, payload: int, start: float, *, upload: bool, failed: bool) -> ModelTransfer:
    result = Transfer(False, link.failure_timeout_seconds, 0) if failed else (
        link.upload(payload) if upload else link.download(payload))
    return ModelTransfer(start, start + result.seconds, TransferBytes(payload, result.payload_bytes), result.success)


class CandidateLoop:
    """Couple existing resource and training components without writing a second timing ledger."""

    def __init__(self, model, datasets: Sequence, device: torch.device, config: dict, arm: CandidateArm,
                 *, monitor_curves: Mapping[float, tuple[float, ...]]):
        if arm.monitor == "MB-GainStop" and config["monitoring"].get("gain_stop_enabled") is not True:
            raise ValueError("MB-GainStop requires explicit activation")
        train = config["training"]
        if train.get("momentum", 0) != 0 or train.get("weight_decay", 0) != 0:
            raise ValueError("Candidate training uses plain fixed-learning-rate SGD")
        self.model = model
        self.device = device
        self.config = config
        self.arm = arm
        self.datasets = tuple(datasets)
        self.counts = tuple(map(len, datasets))
        self.steps_per_epoch = tuple((n + train["batch_size"] - 1) // train["batch_size"] for n in self.counts)
        self.payload = measure_model_payload(model).total_bytes
        self.global_state = _copy_state(model)
        self.trainable = {name for name, tensor in model.named_parameters() if tensor.requires_grad}
        self.buffers = set(dict(model.named_buffers())) & self.global_state.keys()
        self.monitor_curves = dict(monitor_curves)
        roster = [ClientRegistration(i, n, config["budget"]["minimum_long_term_participation"])
                  for i, n in enumerate(self.counts)]
        self.ledger = OpportunityLedger(roster, config["opportunities"])

    def _prepare(self, opportunity: int, resource: ResourceSnapshot):
        budget = self.config["budget"]
        mb = self.arm.monitor != "M0"
        epochs = self.config["training"]["max_epochs"]
        settings = BudgetConfig(
            opportunity_id=opportunity, edf=budget["edf"], baseline_epochs=budget["baseline_epochs"],
            max_local_epochs=epochs, rho_min=budget["rho_min"],
            communication_budget_bytes=budget["communication_budget_bytes"], accumulated_communication_bytes=0,
            round_deadline_seconds=budget["round_deadline_seconds"], aggregation_time_seconds=budget["aggregation_time_seconds"],
            control_delay_seconds=budget["control_delay_seconds"], monitor_mode="MB" if mb else "M0",
            monitor_cost_status="preliminary", monitor_budget_upper_seconds=self.config["monitoring"]["budget_upper_seconds"],
            k_max=budget["rb_k_max"] if self.arm.policy in ("B1", "B2") else len(self.counts),
            shared_control_bytes=budget["shared_control_bytes"], selection_seed=self.config["seed"],
        )
        clients = []
        for cid, client in resource.clients:
            link, compute = client.link, client.compute
            curve = None
            if mb:
                # Stage 6B-3A curves are already scaled by their respective speed tier.
                baseline = self.monitor_curves.get(compute.speed_multiplier)
                if baseline is not None:
                    curve = tuple(value * compute.load_factor for value in baseline[:epochs])
            clients.append(ClientResource(
                cid, link.uplink_available and link.downlink_available, link.uplink_mbps, link.downlink_mbps,
                link.fixed_latency_seconds, link.fixed_latency_seconds,
                compute.estimate(Workload(self.steps_per_epoch[cid]))[0], self.counts[cid], self.payload, self.payload,
                link.uplink_available, link.downlink_available, budget["exclusive_control_bytes"], curve,
            ))
        return self.ledger.prepare(settings, clients, self.arm.policy)

    def _epoch_loaders(self, opportunity: int, cid: int, cap: int):
        return _training_loaders(self.datasets[cid], self.config, self.device,
                                 self.config["seed"] + 131 * opportunity + cid, cap)

    def _aggregate(self, updates: list[NovaUpdate]) -> tuple[dict, float]:
        if self.arm.aggregation == "NOVA":
            result = aggregate_fednova(self.global_state, updates, trainable_names=self.trainable, buffer_names=self.buffers)
            return result.state, result.effective_steps
        state = aggregate_fedavg((item.state, item.num_samples) for item in updates)
        _check_finite(state, "Candidate FedAvg output")
        return state, sum(u.local_steps * u.num_samples for u in updates) / sum(u.num_samples for u in updates)

    def step(self, opportunity: int, resource: ResourceSnapshot,
             *, faults: ExecutionFaults = ExecutionFaults()) -> CandidateResult:
        """Read an immutable profile, run real local updates, then commit once."""
        started = perf_counter()
        plan = self._prepare(opportunity, resource)
        scheduler = perf_counter() - started
        if not plan.decision.selected_client_ids:
            ledger_start = perf_counter()
            record = self.ledger.finalize(plan, idle_seconds=self.config["budget"]["skip_idle_seconds"])
            return CandidateResult(resource, record, (), self.arm.aggregation, None, None,
                                   scheduler, 0.0, perf_counter() - ledger_start, perf_counter() - started)

        caps = dict(plan.decision.per_client_epoch_cap)
        profiles = dict(resource.clients)
        used = {client.client_id: client for client in plan.snapshot.clients}
        updates = {}
        executions = []
        results = []
        for cid in plan.decision.selected_client_ids:
            profile = profiles[cid]
            client = used[cid]
            control_bytes = TransferBytes(client.exclusive_control_bytes, client.exclusive_control_bytes)
            down = _transfer(profile.link, self.payload, 0.0, upload=False, failed=cid in faults.failed_downloads)
            if not down.complete:
                executions.append(ClientExecution(cid, down, control=control_bytes))
                continue
            cap = caps[cid]
            loaders = self._epoch_loaders(opportunity, cid, cap)
            real_mode = "M0" if self.arm.monitor == "M0" else "MB"
            report, epochs = _online(
                self.model, self.global_state, loaders, {}, self.config, self.device, real_mode, cap,
                observe_only=self.arm.monitor == "MB-Observe",
            )
            steps = sum(row["epoch_steps"] for row in epochs)
            if steps != report["local_steps"] or steps != len(epochs) * self.steps_per_epoch[cid] or len(epochs) > cap:
                raise RuntimeError("Actual SGD steps or Epochs do not match the local execution report")
            cpu = fsum(row["mb_accumulate_cpu_seconds"] for row in epochs)
            gpu = fsum(row["mb_accumulate_device_seconds"] for row in epochs)
            monitor_wall = report["monitor_wall_seconds"]
            # The device accumulation interval is a separate modeled service term. CPU submit may overlap SGD.
            comp, monitor = profile.compute.estimate(Workload(steps, monitor_wall + gpu))
            end = fsum((down.end_seconds, comp, monitor))
            initialization = plan.initialization_for(cid)
            work = LocalWork(initialization, end, steps, len(epochs), self.counts[cid] if steps else 0,
                             self.counts[cid] * len(epochs))
            upload = None
            valid = False
            update_steps = (report["returned_epoch"] or 0) * self.steps_per_epoch[cid]
            if report["update_eligible"]:
                upload = _transfer(profile.link, self.payload, end, upload=True, failed=cid in faults.failed_uploads)
                if upload.complete:
                    state = _copy_state(self.model)
                    try:
                        _check_finite(state, f"Candidate client {cid}")
                    except ValueError:
                        pass
                    else:
                        updates[cid] = NovaUpdate(state, self.counts[cid], update_steps)
                        valid = True
            executions.append(ClientExecution(cid, down, work, upload, valid, control_bytes))
            upper = client.monitor_cost_upper_seconds[len(epochs) - 1] if client.monitor_cost_upper_seconds and epochs else None
            results.append(CandidateClientRun(
                cid, cap, self.steps_per_epoch[cid], steps, update_steps, len(epochs), report["returned_epoch"],
                report["local_wall_seconds"], monitor_wall, cpu, gpu, comp, monitor, upper,
                monitor > upper if upper is not None else None, report["stop_reason"], tuple(epochs),
            ))

        aggregate = state = effective = error = None
        aggregation_wall = 0.0
        if updates:
            start = perf_counter()
            try:
                if faults.fail_aggregation:
                    raise ValueError("Injected aggregation failure")
                state, effective = self._aggregate(list(updates.values()))
            except ValueError as exc:
                error = str(exc)
            synchronize(self.device)
            aggregation_wall = perf_counter() - start
            aggregate = AggregationOutcome(state is not None, tuple(updates) if state is not None else (),
                                           plan.snapshot.config.aggregation_time_seconds)
        ledger_start = perf_counter()
        control = TransferBytes(plan.snapshot.config.shared_control_bytes, plan.snapshot.config.shared_control_bytes)
        record = self.ledger.finalize(plan, executions=executions, aggregate=aggregate, shared_control=control)
        if state is not None:
            self.global_state = state
        return CandidateResult(resource, record, tuple(results), self.arm.aggregation, effective, error,
                               scheduler, aggregation_wall, perf_counter() - ledger_start, perf_counter() - started)
