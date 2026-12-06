"""Synchronous opportunity accounting backed by the stage 6B-1 budget decision."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from math import fsum

from ..algorithms.resource_feasibility import (
    BudgetConfig, ClientResource, FeasibilityDecision, OpportunitySnapshot,
    evaluate_strategy_a, evaluate_strategy_b, evaluate_unrepaired_budget,
)
from ..clients.participation import (
    ClientParticipation, ClientRegistration, ParticipationEvent, apply_participation_event,
)
from .computation import validate_seconds


def _validate_count(value: int, field: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")


@dataclass(frozen=True)
class TransferBytes:
    attempted_bytes: int = 0
    delivered_bytes: int = 0

    def __post_init__(self) -> None:
        _validate_count(self.attempted_bytes, "attempted_bytes")
        _validate_count(self.delivered_bytes, "delivered_bytes")
        if self.delivered_bytes > self.attempted_bytes:
            raise ValueError("Delivered bytes exceed attempted bytes")


@dataclass(frozen=True)
class ModelTransfer:
    """One directional attempt. Times are offsets from the parallel paths' start."""

    start_seconds: float
    end_seconds: float
    traffic: TransferBytes
    complete: bool

    def __post_init__(self) -> None:
        validate_seconds(self.start_seconds, "start_seconds")
        validate_seconds(self.end_seconds, "end_seconds")
        if self.end_seconds < self.start_seconds or type(self.complete) is not bool:
            raise ValueError("Transfer needs ordered times and a boolean completion flag")


@dataclass(frozen=True)
class LocalInitialization:
    """Fresh optimizer identity and the global version delivered for this client."""

    opportunity_id: int
    client_id: int
    global_model_version: int

    @property
    def optimizer_reset_key(self) -> tuple[int, int]:
        return self.opportunity_id, self.client_id


@dataclass(frozen=True)
class LocalWork:
    """Reported simulated work. Sample occurrences count repeated presentations."""

    initialization: LocalInitialization
    end_seconds: float
    local_steps: int
    completed_epochs: int
    processed_samples: int
    processed_sample_epochs: int

    def __post_init__(self) -> None:
        validate_seconds(self.end_seconds, "Local work end")
        for field in ("local_steps", "completed_epochs", "processed_samples", "processed_sample_epochs"):
            _validate_count(getattr(self, field), field)
        if (self.processed_sample_epochs < self.processed_samples or
                bool(self.processed_samples) != bool(self.processed_sample_epochs) or
                (self.local_steps and not self.processed_samples) or
                self.completed_epochs > self.local_steps):
            raise ValueError("Inconsistent local work counts")


@dataclass(frozen=True)
class ClientExecution:
    client_id: int
    download: ModelTransfer
    work: LocalWork | None = None
    upload: ModelTransfer | None = None
    update_valid: bool = False
    control: TransferBytes = TransferBytes()

    @property
    def path_seconds(self) -> float:
        if self.upload is not None:
            return self.upload.end_seconds
        if self.work is not None:
            return self.work.end_seconds
        return self.download.end_seconds


@dataclass(frozen=True)
class AggregationOutcome:
    """A server aggregation attempt and its successfully included clients."""

    success: bool
    included_client_ids: tuple[int, ...]
    seconds: float

    def __post_init__(self) -> None:
        validate_seconds(self.seconds, "Aggregation time")
        ids = tuple(self.included_client_ids)
        object.__setattr__(self, "included_client_ids", ids)
        if len(set(ids)) != len(ids) or any(type(cid) is not int or cid < 0 for cid in ids):
            raise ValueError("Aggregation needs unique, registered client IDs")
        if type(self.success) is not bool or self.success != bool(ids):
            raise ValueError("Only successful aggregation can include a nonempty client set")


@dataclass(frozen=True)
class Communication:
    model_attempted_bytes: int = 0
    model_delivered_bytes: int = 0
    complete_model_bytes: int = 0
    control_attempted_bytes: int = 0
    control_delivered_bytes: int = 0

    @property
    def attempted_bytes(self) -> int:
        return self.model_attempted_bytes + self.control_attempted_bytes

    @property
    def delivered_bytes(self) -> int:
        return self.model_delivered_bytes + self.control_delivered_bytes

    @property
    def budget_bytes(self) -> int:
        # Stage 6A: complete directional model payloads plus delivered control fields.
        return self.complete_model_bytes + self.control_delivered_bytes


@dataclass(frozen=True)
class OpportunityPlan:
    policy: str
    snapshot: OpportunitySnapshot
    decision: FeasibilityDecision
    global_model_version: int

    def initialization_for(self, client_id: int) -> LocalInitialization:
        """Initialization to use after a selected client receives the current global model."""
        if client_id not in self.decision.selected_client_ids:
            raise ValueError("Only selected clients can initialize local work")
        return LocalInitialization(self.snapshot.config.opportunity_id, client_id, self.global_model_version)


@dataclass(frozen=True)
class OpportunityRecord:
    plan: OpportunityPlan
    communication_round: int | None
    cumulative_communication_rounds: int
    aggregation_count: int
    global_model_version: int
    status: str
    reason: str | None
    started_at_seconds: float
    first_model_attempt_at_seconds: float | None
    round_seconds: float | None
    idle_seconds: float
    ended_at_seconds: float
    communication: Communication
    cumulative_budget_bytes: int
    selected_client_ids: tuple[int, ...]
    included_client_ids: tuple[int, ...]
    execution_coverage_violation: bool
    deadline_exceeded: bool
    aggregate: AggregationOutcome | None
    shared_control: TransferBytes
    executions: tuple[ClientExecution, ...]
    events: tuple[tuple[int, ParticipationEvent], ...]
    before: tuple[ClientParticipation, ...]
    after: tuple[ClientParticipation, ...]

    @property
    def opportunity_id(self) -> int:
        return self.plan.snapshot.config.opportunity_id


def _validate_transfer(attempt: ModelTransfer, payload: int) -> None:
    traffic = attempt.traffic
    if traffic.attempted_bytes > payload or (attempt.complete and traffic.delivered_bytes != payload):
        raise ValueError("Directional attempt exceeds its payload or does not deliver the complete model")


def _validate_execution(execution: ClientExecution, plan: OpportunityPlan, resource: ClientResource, cap: int) -> None:
    _validate_transfer(execution.download, resource.model_download_bytes)
    if execution.control.attempted_bytes > resource.exclusive_control_bytes:
        raise ValueError("Exclusive control traffic exceeds its reservation")
    work, upload = execution.work, execution.upload
    if not execution.download.complete and (work is not None or upload is not None):
        raise ValueError("A failed download precludes local work and upload")
    if work is not None:
        if work.initialization != plan.initialization_for(execution.client_id):
            raise ValueError("Local work must initialize from the current model with a fresh optimizer")
        if work.end_seconds < execution.download.end_seconds:
            raise ValueError("Local work cannot finish before the download")
        if (work.completed_epochs > cap or work.processed_samples > resource.num_training_samples or
                work.processed_sample_epochs > cap * resource.num_training_samples or
                work.processed_sample_epochs < work.completed_epochs * resource.num_training_samples):
            raise ValueError("Local work exceeds or conflicts with the dispatched workload")
    if upload is not None:
        if work is None or upload.start_seconds < work.end_seconds:
            raise ValueError("An upload requires completed local work before it starts")
        _validate_transfer(upload, resource.model_upload_bytes)
    if type(execution.update_valid) is not bool or (
        execution.update_valid and (upload is None or not upload.complete or work.local_steps == 0)
    ):
        raise ValueError("A valid update requires a complete upload and at least one SGD step")


def _communication(executions: tuple[ClientExecution, ...], shared_control: TransferBytes) -> Communication:
    transfers = [attempt for client in executions for attempt in (client.download, client.upload) if attempt is not None]
    control = [shared_control] + [client.control for client in executions]
    return Communication(
        sum(item.traffic.attempted_bytes for item in transfers),
        sum(item.traffic.delivered_bytes for item in transfers),
        sum(item.traffic.delivered_bytes for item in transfers if item.complete),
        sum(item.attempted_bytes for item in control),
        sum(item.delivered_bytes for item in control),
    )

class OpportunityLedger:
    """Finalize chronological opportunity reports atomically, exactly once per ID."""

    def __init__(self, registrations: Iterable[ClientRegistration], max_opportunities: int) -> None:
        self.registrations = tuple(sorted(registrations, key=lambda item: item.client_id))
        ids = tuple(item.client_id for item in self.registrations)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Pre-register a nonempty roster of unique client IDs")
        _validate_count(max_opportunities, "max_opportunities")
        if max_opportunities == 0:
            raise ValueError("Pre-register at least one opportunity")
        self.max_opportunities = max_opportunities
        self._states = tuple(ClientParticipation(cid) for cid in ids)
        self._records: list[OpportunityRecord] = []
        self._pending: OpportunityPlan | None = None

    @property
    def states(self) -> tuple[ClientParticipation, ...]:
        return self._states

    @property
    def records(self) -> tuple[OpportunityRecord, ...]:
        return tuple(self._records)

    def prepare(self, config: BudgetConfig, resources: Iterable[ClientResource], policy: str) -> OpportunityPlan:
        """Pin the roster, online reference cohort, and prior history before any transfer."""
        if self._pending is not None:
            raise ValueError("Finalize the current opportunity before preparing another")
        prior = self._records[-1] if self._records else None
        next_id = len(self._records) + 1
        if config.opportunity_id != next_id:
            raise ValueError(f"Expected opportunity {next_id}")
        if next_id > self.max_opportunities or (prior is not None and prior.status == "terminated"):
            raise ValueError("The opportunity schedule has ended")
        modes = {"R0": config.selection_mode, "A": config.selection_mode, "B1": "seeded_random", "B2": "deficit_rotation"}
        if policy not in modes:
            raise ValueError("Policy must be R0, A, B1, or B2")
        roster = tuple(sorted(resources, key=lambda item: item.client_id))
        if tuple(client.client_id for client in roster) != tuple(state.client_id for state in self._states):
            raise ValueError("Each opportunity needs the full registered roster exactly once")
        clients = []
        for client, registration, state in zip(roster, self.registrations, self._states):
            if client.num_training_samples != registration.num_training_samples:
                raise ValueError("Resource snapshot sample counts must match the registered training partition")
            clients.append(replace(
                client, participation_deficit=state.participation_deficit,
                last_successful_upload_opportunity=state.last_successful_upload_opportunity,
            ))
        online_ids = tuple(client.client_id for client in clients if
                           all(flag is True for flag in (client.online, client.uplink_available,
                                                         client.downlink_available)))
        config = replace(config, selection_mode=modes[policy],
                         accumulated_communication_bytes=prior.cumulative_budget_bytes if prior else 0)
        snapshot = OpportunitySnapshot(config, tuple(clients), online_ids)
        evaluate = {"R0": evaluate_unrepaired_budget, "A": evaluate_strategy_a}.get(policy, evaluate_strategy_b)
        decision = evaluate(snapshot)
        self._pending = OpportunityPlan(policy, snapshot, decision, prior.global_model_version if prior else 0)
        return self._pending

    def finalize(
        self, plan: OpportunityPlan, *, executions: Iterable[ClientExecution] = (),
        aggregate: AggregationOutcome | None = None, shared_control: TransferBytes = TransferBytes(),
        idle_seconds: float = 0, skip_reason: str | None = None, terminal_reason: str | None = None,
    ) -> OpportunityRecord:
        """Validate a full report before appending it. Bad or stale reports never advance state."""
        if plan is not self._pending or plan is None:
            raise ValueError("Only the current unfinalized plan can be finalized")
        validate_seconds(idle_seconds, "Outside-round idle seconds")
        for reason in (skip_reason, terminal_reason):
            if reason is not None and (not isinstance(reason, str) or not reason.strip()):
                raise ValueError("A skip or terminal reason must be nonempty")
        config, decision = plan.snapshot.config, plan.decision
        executions = tuple(executions)
        executed = {item.client_id: item for item in executions}
        started = bool(executions)
        eligible = frozenset(decision.feasible_client_ids)
        selected = decision.selected_client_ids if started else ()
        included = aggregate.included_client_ids if aggregate is not None else ()
        if len(executions) != len(executed) or not executed.keys() <= set(selected):
            raise ValueError("Each selected client has at most one execution and one upload per round")
        if started and skip_reason is not None:
            raise ValueError("A communication round cannot also be a preflight skip")
        if not started:
            if aggregate is not None or shared_control.attempted_bytes:
                raise ValueError("Aggregation and communication bytes require a model transfer attempt")
            if not (skip_reason or terminal_reason or decision.infeasible_reasons):
                raise ValueError("Skipping a feasible opportunity requires a reason")
        if shared_control.attempted_bytes > config.shared_control_bytes:
            raise ValueError("Shared control traffic exceeds its reservation")
        resources = {client.client_id: client for client in plan.snapshot.clients}
        caps = dict(decision.per_client_epoch_cap)
        for client_id, report in executed.items():
            _validate_execution(report, plan, resources[client_id], caps[client_id])
        if not set(included) <= {cid for cid, item in executed.items() if item.update_valid}:
            raise ValueError("Aggregation can only include successfully uploaded and validated updates")
        communication = _communication(executions, shared_control)
        if communication.attempted_bytes > decision.total_reserved_bytes:
            raise ValueError("Reported traffic exceeds the dispatch reservation")

        previous = self._records[-1] if self._records else None
        start = previous.ended_at_seconds if previous else 0.0
        first_attempt = None
        round_seconds = None
        if started:
            first_attempt = fsum((start, config.control_delay_seconds,
                                  min(item.download.start_seconds for item in executions)))
            round_seconds = fsum((config.control_delay_seconds, max(item.path_seconds for item in executions),
                                  aggregate.seconds if aggregate is not None else 0))
        end = fsum((start, round_seconds or 0, idle_seconds))
        cumulative_rounds = (previous.cumulative_communication_rounds if previous else 0) + started
        count = plan.global_model_version + bool(included)
        event_pairs = []
        updated_states = []
        for registration, state in zip(self.registrations, self._states):
            cid = registration.client_id
            report = executed.get(cid)
            work = report.work if report is not None else None
            upload = report.upload if report is not None else None
            upload_time = (fsum((start, config.control_delay_seconds, upload.end_seconds))
                           if upload is not None and upload.complete else None)
            event = ParticipationEvent(cid in eligible, cid in selected, cid in included, upload_time,
                                       work.processed_samples if work else 0, work.processed_sample_epochs if work else 0)
            event_pairs.append((cid, event))
            updated_states.append(apply_participation_event(state, registration, config.opportunity_id, event))
        if terminal_reason is not None:
            status = "terminated"
        elif not started:
            status = "skipped"
        elif aggregate is None:
            status = "no_aggregation"
        else:
            status = "aggregated" if aggregate.success else "aggregation_failed"
        reason = terminal_reason or skip_reason
        if not started and reason is None:
            reason = "|".join(decision.infeasible_reasons)
        record = OpportunityRecord(
            plan=plan, communication_round=cumulative_rounds if started else None,
            cumulative_communication_rounds=cumulative_rounds, aggregation_count=count, global_model_version=count,
            status=status, reason=reason, started_at_seconds=start, first_model_attempt_at_seconds=first_attempt,
            round_seconds=round_seconds, idle_seconds=idle_seconds, ended_at_seconds=end, communication=communication,
            cumulative_budget_bytes=config.accumulated_communication_bytes + communication.budget_bytes,
            selected_client_ids=selected, included_client_ids=included,
            execution_coverage_violation=started and len(included) < decision.k_min,
            deadline_exceeded=(round_seconds is not None and config.round_deadline_seconds is not None
                               and round_seconds > config.round_deadline_seconds),
            aggregate=aggregate, shared_control=shared_control, executions=executions, events=tuple(event_pairs),
            before=self._states, after=tuple(updated_states),
        )
        self._records.append(record)
        self._states = record.after
        self._pending = None
        return record
