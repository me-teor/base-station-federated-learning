"""Sign resource-backed training plans and account for the actual synchronous updates."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from time import perf_counter_ns
from typing import Protocol

from .algorithms.fedeff import ClientEstimate, FedEffDecision, FedEffSettings, decide_epochs
from .simulator.computation import Workload
from .simulator.resources import ResourceProvider, ResourceSnapshot
from .simulator.simulator import ClientTiming, RoundTiming, SynchronousSimulator


FED_FIELDS = (
    "edf", "baseline_epochs", "max_local_epochs", "reference_epochs", "mean_sigma", "mean_beta",
    "mean_delta", "ert_raw", "ert", "t_feasible",
)
CLIENT_PLAN_FIELDS = (
    "sigma", "beta", "delta", "ct", "raw_epochs", "assigned_epochs", "steps_per_epoch",
    "predicted_completion_time", "control_bytes",
)
PLAN_FIELDS = (
    "phase", "paper_round", "resource_version", "plan_version", "plan_issued_ns", "dispatch_issued_ns",
    "training_started_ns", "training_finished_ns",
)
ROUND_LEDGER_FIELDS = tuple(f.name for f in fields(RoundTiming) if f.name != "round")
CLIENT_LEDGER_FIELDS = tuple(
    f.name for f in fields(ClientTiming) if f.name not in ("round", "client_id", "local_steps")
)
ROUND_RESOURCE_FIELDS = (
    *PLAN_FIELDS, *FED_FIELDS, *ROUND_LEDGER_FIELDS, "decision_recomputed",
    "scheduler_wall_seconds", "scheduler_state_update_wall_seconds", "scheduler_state_bytes",
    "initialization_wall_seconds", "control_bytes", "cumulative_control_bytes",
)
CLIENT_RESOURCE_FIELDS = (*PLAN_FIELDS, *CLIENT_PLAN_FIELDS, *CLIENT_LEDGER_FIELDS, "executed_epochs")
DECISION_FIELDS = (
    "event", "round", "client_id", *PLAN_FIELDS, *FED_FIELDS, *CLIENT_PLAN_FIELDS,
    "decision_recomputed", "scheduler_wall_seconds", "scheduler_state_update_wall_seconds",
    "scheduler_state_bytes", "executed_epochs", "actual_sgd_steps",
)


@dataclass(frozen=True)
class SignedDecision:
    decision: FedEffDecision
    resource_version: int
    version: int
    issued_ns: int
    scheduler_seconds: float
    state_seconds: float
    state_bytes: int


@dataclass(frozen=True)
class Dispatch:
    number: int
    phase: str
    snapshot: ResourceSnapshot
    estimates: tuple[tuple[int, ClientEstimate], ...]
    assignments: tuple[tuple[int, int], ...]
    signed: SignedDecision | None
    issued_ns: int
    recomputed: bool
    scheduler_seconds: float
    state_seconds: float
    control_bytes: tuple[tuple[int, int], ...]

    def timestamps(self, started: int | None = None, finished: int | None = None) -> dict:
        return {
            "phase": self.phase,
            "paper_round": 0 if self.phase == "initialization" else self.number - int(self.signed is not None),
            "resource_version": self.snapshot.version,
            "plan_version": self.signed.version if self.signed is not None else 0,
            "plan_issued_ns": self.signed.issued_ns if self.signed is not None else self.issued_ns,
            "dispatch_issued_ns": self.issued_ns,
            "training_started_ns": started,
            "training_finished_ns": finished,
        }


def estimate_clients(
    snapshot: ResourceSnapshot, payload: int, steps_per_epoch: Mapping[int, int],
) -> dict[int, ClientEstimate]:
    """Read both link directions and the one-epoch workload without advancing a ledger."""
    return {
        cid: ClientEstimate(
            sigma=resources.compute.estimate(Workload(steps_per_epoch[cid]))[0],
            beta=resources.link.upload(payload).seconds,
            delta=resources.link.download(payload).seconds,
        )
        for cid, resources in snapshot.clients
    }


def _fed_fields(signed: SignedDecision | None) -> dict:
    values = dict.fromkeys(FED_FIELDS)
    if signed is not None:
        decision = signed.decision
        values.update(asdict(decision.settings))
        values.update({key: getattr(decision, key) for key in FED_FIELDS if hasattr(decision, key)})
    return values


def _encoded_size(values: dict) -> int:
    return len(json.dumps(values, sort_keys=True, separators=(",", ":")).encode("utf-8"))


class InfeasibleFedEffPlan(ValueError):
    """A valid FedEff resource snapshot cannot support its native plan."""


class LocalExecutionSummary(Protocol):
    """Observed local work required by dispatch accounting."""

    @property
    def local_epochs(self) -> int: ...

    @property
    def local_steps(self) -> int: ...

    @property
    def compute_time(self) -> float: ...


class ResourceTraining:
    """Orchestrate online-only rounds using one resource snapshot from dispatch through accounting."""

    def __init__(
        self, provider: ResourceProvider, payload: int, aggregation_seconds: float,
        sample_counts: Sequence[int], batch_size: int, fixed_epochs: Sequence[int],
        *, settings: FedEffSettings | None = None, mode: str = "static",
    ):
        self.provider = provider
        self.payload = payload
        self.ledger = SynchronousSimulator(payload, aggregation_seconds)
        self.steps_per_epoch = {i: (n + batch_size - 1) // batch_size for i, n in enumerate(sample_counts)}
        self.fixed_epochs = tuple(fixed_epochs)
        self.settings = settings
        self.mode = mode
        self._signed = None
        self._pending = None
        self._last_accounted = 0
        self._control_total = 0
        if settings is not None and {i for i, _ in provider.for_round(1).clients} != set(self.steps_per_epoch):
            raise ValueError("FedEff initialization requires all configured clients")

    def _sign(
        self, snapshot: ResourceSnapshot, estimates: Mapping[int, ClientEstimate],
    ) -> SignedDecision:
        started = perf_counter_ns()
        decision = decide_epochs(estimates, self.settings)
        if decision.infeasible_clients:
            raw = {client.client_id: client.raw_epochs for client in decision.clients}
            raise InfeasibleFedEffPlan(
                f"Infeasible FedEff budget (resource version {snapshot.version}): ERT={decision.ert}, "
                f"T_feasible={decision.t_feasible:.9g}, raw_epochs={raw}, "
                f"clients={decision.infeasible_clients}"
            )
        finished = perf_counter_ns()
        version = 1 if self._signed is None else self._signed.version + 1
        size = _encoded_size({
            "decision": asdict(decision), "version": version, "resource_version": snapshot.version,
            "issued_ns": finished, "steps_per_epoch": self.steps_per_epoch,
        })
        self._signed = SignedDecision(
            decision, snapshot.version, version, finished, (finished - started) / 1e9,
            (perf_counter_ns() - finished) / 1e9, size,
        )
        return self._signed

    def prepare(self, number: int) -> Dispatch:
        """Issue the exact epochs the server will hand to SGD before this round starts."""
        if self._pending is not None or number != self._last_accounted + 1:
            raise ValueError("Resource round must be prepared and accounted exactly once in order")
        started = perf_counter_ns()
        snapshot = self.provider.for_round(number)
        estimates = estimate_clients(snapshot, self.payload, self.steps_per_epoch)
        recomputed = False
        signed = self._signed
        if self.settings is None:
            phase = "training"
            assignments = tuple((i, self.fixed_epochs[i]) for i, _ in snapshot.clients)
        elif number == 1:
            phase = "initialization"
            assignments = tuple((i, 1) for i, _ in snapshot.clients)
        else:
            phase = "training"
            if signed is None:
                raise ValueError("FedEff initialization must sign a training plan")
            if snapshot.version != signed.resource_version:
                if self.mode == "static":
                    raise ValueError(f"FedEff static plan invalidated by resource change before round {number}")
                signed = self._sign(snapshot, estimates)
                recomputed = True
            assignments = tuple((item.client_id, item.assigned_epochs) for item in signed.decision.clients)
        control = tuple(
            (i, _encoded_size({
                "round": number, "assigned_epochs": epoch, "plan_version": signed.version if signed else 0,
                "resource_version": snapshot.version,
            }) if self.settings is not None else 0)
            for i, epoch in assignments
        )
        issued = perf_counter_ns()
        state_seconds = signed.state_seconds if recomputed else 0.0
        self._pending = Dispatch(
            number, phase, snapshot, tuple(estimates.items()), assignments, signed, issued, recomputed,
            max(0.0, (issued - started) / 1e9 - state_seconds), state_seconds, control,
        )
        return self._pending

    def account(
        self, dispatch: Dispatch, stats: Mapping[int, LocalExecutionSummary], *, real_round_wall_time: float,
    ) -> tuple[RoundTiming, tuple[ClientTiming, ...]]:
        """Close one ledger round against the exact resource snapshot used for dispatch."""
        if dispatch is not self._pending:
            raise ValueError("Cannot account a resource round twice or replace its dispatched snapshot")
        assigned = dict(dispatch.assignments)
        if stats.keys() != assigned.keys():
            raise ValueError("Completed clients must match the online dispatch")
        participants = {}
        for cid, resources in dispatch.snapshot.clients:
            result = stats[cid]
            if result.local_epochs != assigned[cid] or result.local_steps != assigned[cid] * self.steps_per_epoch[cid]:
                raise ValueError(f"Executed epoch or optimizer steps differ from dispatch for client {cid}")
            participants[cid] = (resources, Workload(result.local_steps, real_compute_time=result.compute_time))
        summary, clients = self.ledger.run_round(
            dispatch.number, participants, real_round_wall_time=real_round_wall_time,
        )
        self._control_total += sum(size for _, size in dispatch.control_bytes)
        self._last_accounted = dispatch.number
        self._pending = None
        return summary, clients

    def initialize_next(self, dispatch: Dispatch, stats: Mapping[int, LocalExecutionSummary]) -> SignedDecision:
        """Calibrate with the real initialization steps and issue the next round's plan."""
        if dispatch.phase != "initialization" or self._last_accounted != 1 or self._signed is not None:
            raise ValueError("Only the completed FedEff initialization can issue the first plan")
        self.steps_per_epoch = {cid: result.local_steps for cid, result in stats.items()}
        return self._sign(dispatch.snapshot, estimate_clients(dispatch.snapshot, self.payload, self.steps_per_epoch))

    def round_fields(
        self, dispatch: Dispatch, summary: RoundTiming, started: int, finished: int,
        next_plan: SignedDecision | None = None,
    ) -> dict:
        ledger = asdict(summary)
        del ledger["round"]
        signed = next_plan or dispatch.signed
        return {
            **dispatch.timestamps(started, finished), **_fed_fields(signed), **ledger,
            "decision_recomputed": dispatch.recomputed or next_plan is not None,
            "scheduler_wall_seconds": dispatch.scheduler_seconds + (next_plan.scheduler_seconds if next_plan else 0.0),
            "scheduler_state_update_wall_seconds": dispatch.state_seconds + (next_plan.state_seconds if next_plan else 0.0),
            "scheduler_state_bytes": signed.state_bytes if signed is not None else 0,
            "initialization_wall_seconds": (perf_counter_ns() - dispatch.issued_ns) / 1e9 if next_plan else None,
            "control_bytes": sum(size for _, size in dispatch.control_bytes),
            "cumulative_control_bytes": self._control_total,
        }

    def client_plan_fields(self, dispatch: Dispatch, cid: int) -> dict:
        estimate = dict(dispatch.estimates)[cid]
        assigned = dict(dispatch.assignments)[cid]
        decision = next((row for row in dispatch.signed.decision.clients if row.client_id == cid), None) if dispatch.signed else None
        return {
            **asdict(estimate), "ct": decision.ct if decision else None,
            "raw_epochs": decision.raw_epochs if decision else None,
            "assigned_epochs": assigned, "steps_per_epoch": self.steps_per_epoch[cid],
            "predicted_completion_time": estimate.beta + estimate.delta + assigned * estimate.sigma,
            "control_bytes": dict(dispatch.control_bytes)[cid],
        }

    def decision_rows(
        self, dispatch: Dispatch, event: str, stats: Mapping[int, LocalExecutionSummary] | None = None,
        started: int | None = None, finished: int | None = None,
    ):
        for cid, _ in dispatch.assignments:
            yield {
                "event": event, "round": dispatch.number, "client_id": cid,
                **dispatch.timestamps(started, finished), **_fed_fields(dispatch.signed),
                **self.client_plan_fields(dispatch, cid), "decision_recomputed": dispatch.recomputed,
                "scheduler_wall_seconds": dispatch.scheduler_seconds,
                "scheduler_state_update_wall_seconds": dispatch.state_seconds,
                "scheduler_state_bytes": dispatch.signed.state_bytes if dispatch.signed else 0,
                "executed_epochs": stats[cid].local_epochs if stats is not None else None,
                "actual_sgd_steps": stats[cid].local_steps if stats is not None else None,
            }

    def initial_plan_rows(self, signed: SignedDecision, initial: Dispatch):
        decision = signed.decision
        next_dispatch = Dispatch(
            2, "training", initial.snapshot, tuple((row.client_id, row.estimate) for row in decision.clients),
            tuple((row.client_id, row.assigned_epochs) for row in decision.clients), signed, signed.issued_ns,
            True, signed.scheduler_seconds, signed.state_seconds, tuple((row.client_id, 0) for row in decision.clients),
        )
        yield from self.decision_rows(next_dispatch, "initial_plan")
