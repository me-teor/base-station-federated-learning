"""Pure Proposed Candidate budgeting for one synchronous training opportunity."""

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from fractions import Fraction
from heapq import nsmallest
from math import ceil, fsum, isfinite, ulp
from random import Random

from ..simulator.computation import validate_seconds
from ..simulator.network import transfer_seconds
from .fedeff import ClientEstimate, FedEffSettings, decide_epochs


MONITOR_MODES = ("M0", "MF", "MB", "MS")
SELECTION_MODES = ("seeded_random", "deficit_rotation")


def _is_byte_count(value: object) -> bool:
    return type(value) is int and value >= 0


def _finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class ClientResource:
    """Registered client's resource facts. None represents a missing observation."""

    client_id: int
    online: bool | None
    uplink_rate_mbps: float | None
    downlink_rate_mbps: float | None
    uplink_latency_seconds: float | None
    downlink_latency_seconds: float | None
    sigma_seconds_per_epoch: float | None
    num_training_samples: int | None
    model_upload_bytes: int | None
    model_download_bytes: int | None
    uplink_available: bool | None = True
    downlink_available: bool | None = True
    exclusive_control_bytes: int | None = 0
    monitor_cost_upper_seconds: tuple[float, ...] | None = None
    participation_deficit: float = 0.0
    last_successful_upload_opportunity: int | None = None

    def __post_init__(self) -> None:
        if type(self.client_id) is not int or self.client_id < 0:
            raise ValueError("client_id must be a nonnegative integer")
        if self.monitor_cost_upper_seconds is not None:
            if not isinstance(self.monitor_cost_upper_seconds, (tuple, list)):
                raise ValueError("Monitor cost curve must be a sequence of cumulative costs")
            object.__setattr__(self, "monitor_cost_upper_seconds", tuple(self.monitor_cost_upper_seconds))
        if not _finite_number(self.participation_deficit) or self.participation_deficit < 0:
            raise ValueError("participation_deficit must be finite and nonnegative")
        last = self.last_successful_upload_opportunity
        if last is not None and (type(last) is not int or last < 1):
            raise ValueError("Last successful upload must refer to an earlier positive opportunity ID")


@dataclass(frozen=True)
class BudgetConfig:
    """Global limits in seconds, bytes, and client or epoch counts."""

    opportunity_id: int
    edf: float
    baseline_epochs: int
    max_local_epochs: int
    rho_min: float
    communication_budget_bytes: int
    accumulated_communication_bytes: int
    round_deadline_seconds: float | None
    aggregation_time_seconds: float
    control_delay_seconds: float
    monitor_mode: str
    monitor_cost_status: str
    monitor_budget_upper_seconds: float
    k_max: int | None = None
    shared_control_bytes: int = 0
    selection_mode: str = "seeded_random"
    selection_seed: int = 0

    def __post_init__(self) -> None:
        if type(self.opportunity_id) is not int or self.opportunity_id < 1:
            raise ValueError("opportunity_id must be a positive integer")
        FedEffSettings(self.baseline_epochs, self.edf, self.max_local_epochs)
        if self.max_local_epochs is None:
            raise ValueError("max_local_epochs must be a positive integer")
        if not _finite_number(self.rho_min) or not 0 < self.rho_min <= 1:
            raise ValueError("rho_min must be in (0, 1]")
        if self.k_max is not None and (type(self.k_max) is not int or self.k_max < 1):
            raise ValueError("k_max must be null or a positive integer")
        for name in ("communication_budget_bytes", "accumulated_communication_bytes", "shared_control_bytes"):
            if not _is_byte_count(getattr(self, name)):
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("aggregation_time_seconds", "control_delay_seconds", "monitor_budget_upper_seconds"):
            validate_seconds(getattr(self, name), name)
        try:
            fsum((self.aggregation_time_seconds, self.control_delay_seconds))
        except OverflowError as exc:
            raise ValueError("Combined aggregation and control delay must be finite") from exc
        if self.round_deadline_seconds is not None:
            validate_seconds(self.round_deadline_seconds, "round_deadline_seconds")
        if self.monitor_mode not in MONITOR_MODES:
            raise ValueError("monitor_mode must explicitly choose M0, MF, MB or MS")
        if self.monitor_cost_status not in ("preliminary", "certified"):
            raise ValueError("monitor_cost_status must be preliminary or certified")
        if self.selection_mode not in SELECTION_MODES or type(self.selection_seed) is not int:
            raise ValueError("Choose a supported selection mode and an integer seed")


@dataclass(frozen=True)
class OpportunitySnapshot:
    """Immutable registry and explicitly supplied common ERT reference cohort."""

    config: BudgetConfig
    clients: tuple[ClientResource, ...]
    reference_client_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "clients", tuple(self.clients))
        object.__setattr__(self, "reference_client_ids", tuple(self.reference_client_ids))
        if not self.clients or not all(isinstance(client, ClientResource) for client in self.clients):
            raise ValueError("Provide at least one registered ClientResource")
        ids = {client.client_id for client in self.clients}
        if len(ids) != len(self.clients):
            raise ValueError("Registered client IDs must be unique")
        ref = self.reference_client_ids
        if any(type(cid) is not int or cid not in ids for cid in ref) or len(set(ref)) != len(ref):
            raise ValueError("Reference client IDs must be unique and registered")
        if self.config.k_max is not None and self.config.k_max > len(ids):
            raise ValueError("k_max cannot exceed the registered client count")
        if any(
            client.last_successful_upload_opportunity is not None
            and client.last_successful_upload_opportunity >= self.config.opportunity_id
            for client in self.clients
        ):
            raise ValueError("Rotation history must precede the opportunity")


@dataclass(frozen=True)
class EstimatedWindow:
    ert_raw: float
    ert: int


@dataclass(frozen=True)
class ClientFeasibility:
    client_id: int
    epoch_cap: int
    reserved_bytes: int | None
    one_epoch_path_seconds: float | None
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class FeasibilityDecision:
    opportunity_id: int
    strategy: str
    status: str
    monitor_cost_status: str
    ert_raw: float | None
    ert: int | None
    t_min: float | None
    t_min_with_monitor: float | None
    ert_feasible: float | None
    deadline: float | None
    available_window: float | None
    feasible_client_ids: tuple[int, ...]
    excluded_client_ids: tuple[int, ...]
    excluded_reasons: tuple[tuple[int, tuple[str, ...]], ...]
    selected_client_ids: tuple[int, ...]
    k_min: int
    k_max: int
    k_bytes: int
    per_client_epoch_cap: tuple[tuple[int, int], ...]
    per_client_reserved_bytes: tuple[tuple[int, int | None], ...]
    total_reserved_bytes: int
    infeasible_reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        """Export the audit schema while leaving the typed decision immutable."""
        result = asdict(self)
        fields = {"ert_raw": "ERT_raw", "ert": "ERT", "t_min": "T_min", "t_min_with_monitor": "T_min_with_monitor",
                  "ert_feasible": "ERT_feasible", "k_min": "K_min", "k_max": "K_max", "k_bytes": "K_bytes"}
        for attr, field in fields.items():
            result[field] = result.pop(attr)
        for field in ("excluded_reasons", "per_client_epoch_cap", "per_client_reserved_bytes"):
            result[field] = dict(result[field])
        return result


@dataclass(frozen=True)
class _ClientFacts:
    resource: ClientResource
    estimate: ClientEstimate | None
    monitor: tuple[float, ...] | None
    reserved_bytes: int | None
    reasons: tuple[str, ...]


def _availability_reason(client: ClientResource) -> str | None:
    flags = (client.online, client.uplink_available, client.downlink_available)
    if any(flag is False for flag in flags):
        return "client_offline"
    if any(flag is None for flag in flags):
        return "missing_resource_data"
    if any(type(flag) is not bool for flag in flags):
        return "invalid_availability"
    return None


def _estimate(client: ClientResource) -> tuple[ClientEstimate | None, tuple[str, ...]]:
    sigma = client.sigma_seconds_per_epoch
    up = (client.model_upload_bytes, client.uplink_rate_mbps, client.uplink_latency_seconds)
    down = (client.model_download_bytes, client.downlink_rate_mbps, client.downlink_latency_seconds)
    reasons = []
    if sigma is None or None in up or None in down:
        reasons.append("missing_resource_data")
    if sigma is not None and (not _finite_number(sigma) or sigma <= 0):
        reasons.append("invalid_epoch_compute_time")
    if any(
        (size is not None and not _is_byte_count(size))
        or (rate is not None and (not _finite_number(rate) or rate <= 0))
        or (latency is not None and (not _finite_number(latency) or latency < 0))
        for size, rate, latency in (up, down)
    ):
        reasons.append("invalid_communication_time")
    if reasons:
        return None, tuple(reasons)
    try:
        # Zero-byte synthetic directions still incur their configured latency.
        beta, delta = (
            fsum((latency, transfer_seconds(size, rate))) if size else float(latency)
            for size, rate, latency in (up, down)
        )
        fsum((sigma, beta, delta))
        return ClientEstimate(sigma, beta, delta), ()
    except (ValueError, OverflowError):
        return None, ("invalid_communication_time",)


def _monitor_curve(
    mode: str, costs: tuple[float, ...] | None, max_epochs: int,
) -> tuple[float, ...]:
    if mode not in MONITOR_MODES:
        raise ValueError("invalid_monitor_mode")
    if costs is None:
        if mode != "M0":
            raise ValueError("missing_monitor_cost_upper")
        return (0.0,) * max_epochs
    if len(costs) != max_epochs or not all(_finite_number(cost) and cost >= 0 for cost in costs):
        raise ValueError("invalid_monitor_cost_upper")
    if any(right < left for left, right in zip(costs, costs[1:])) or (mode == "M0" and any(costs)):
        raise ValueError("invalid_monitor_cost_upper")
    return tuple(costs)


def _client_facts(snapshot: OpportunitySnapshot) -> tuple[_ClientFacts, ...]:
    cfg = snapshot.config
    facts = []
    for client in sorted(snapshot.clients, key=lambda item: item.client_id):
        estimate, issues = _estimate(client)
        reasons = list(issues)
        availability = _availability_reason(client)
        if availability is not None:
            reasons.append(availability)
        if client.num_training_samples is None:
            reasons.append("missing_resource_data")
        elif type(client.num_training_samples) is not int or client.num_training_samples < 1:
            reasons.append("invalid_training_samples")
        byte_parts = (client.model_upload_bytes, client.model_download_bytes, client.exclusive_control_bytes)
        reserved = sum(byte_parts) if all(_is_byte_count(value) for value in byte_parts) else None
        if client.exclusive_control_bytes is None:
            reasons.append("missing_resource_data")
        elif not _is_byte_count(client.exclusive_control_bytes):
            reasons.append("invalid_control_bytes")
        try:
            monitor = _monitor_curve(cfg.monitor_mode, client.monitor_cost_upper_seconds, cfg.max_local_epochs)
        except ValueError as exc:
            monitor = None
            reasons.append(str(exc))
        facts.append(_ClientFacts(client, estimate, monitor, reserved, tuple(dict.fromkeys(reasons))))
    return tuple(facts)


def _reference_window(snapshot: OpportunitySnapshot, facts: tuple[_ClientFacts, ...]) -> EstimatedWindow:
    if not snapshot.reference_client_ids:
        raise ValueError("empty_reference_set")
    by_id = {item.resource.client_id: item for item in facts}
    estimates = {}
    for cid in snapshot.reference_client_ids:
        item = by_id[cid]
        if _availability_reason(item.resource) is not None or item.estimate is None:
            raise ValueError("invalid_reference_resources")
        estimates[cid] = item.estimate
    try:
        # The existing FedEff implementation owns Eq. (12) and its ceil tolerance.
        decision = decide_epochs(estimates, FedEffSettings(snapshot.config.baseline_epochs, snapshot.config.edf))
    except (ValueError, OverflowError) as exc:
        raise ValueError("invalid_reference_resources") from exc
    return EstimatedWindow(decision.ert_raw, decision.ert)


def compute_fedeff_ert(snapshot: OpportunitySnapshot) -> EstimatedWindow:
    """Compute Eq. (12) from the predeclared online reference, before budget filtering."""
    return _reference_window(snapshot, _client_facts(snapshot))


def _path(estimate: ClientEstimate, epochs: int, monitoring: float) -> float:
    # Valid finite inputs can still overflow at a large epoch count.
    try:
        return fsum((estimate.delta, estimate.beta, epochs * estimate.sigma, monitoring))
    except OverflowError:
        return float("inf")


def _fits(cost: float, limit: float) -> bool:
    # Give a mathematically tight boundary a few ULPs, never accept a negative window.
    return limit >= 0 and isfinite(cost) and (cost <= limit or (limit > 0 and cost - limit <= 4 * ulp(limit)))


def _epoch_cap(estimate: ClientEstimate, available_window: float, monitor: tuple[float, ...], budget: float) -> int:
    for k, cost in enumerate(monitor, 1):
        if not _fits(cost, budget) or not _fits(_path(estimate, k, cost), available_window):
            return k - 1
    return len(monitor)


def compute_max_feasible_epochs(
    estimate: ClientEstimate, *, available_window: float, max_local_epochs: int, monitor_mode: str,
    monitor_budget_upper_seconds: float, monitor_cost_upper_seconds: tuple[float, ...] | None = None,
) -> int:
    """Enumerate cumulative costs from one epoch up to the hard epoch cap."""
    if type(max_local_epochs) is not int or max_local_epochs < 1:
        raise ValueError("max_local_epochs must be a positive integer")
    if not _finite_number(available_window):
        raise ValueError("available_window must be finite")
    validate_seconds(monitor_budget_upper_seconds, "monitor_budget_upper_seconds")
    monitor = _monitor_curve(monitor_mode, monitor_cost_upper_seconds, max_local_epochs)
    return _epoch_cap(estimate, available_window, monitor, monitor_budget_upper_seconds)


def _feasible_clients(
    facts: tuple[_ClientFacts, ...], available_window: float | None, monitor_budget: float,
    raw_window: float | None, deadline_window: float | None,
    allowed_client_ids: frozenset[int] | None = None,
) -> tuple[ClientFeasibility, ...]:
    results = []
    for item in facts:
        reasons = list(item.reasons)
        if allowed_client_ids is not None and item.resource.client_id not in allowed_client_ids:
            if _availability_reason(item.resource) is None:
                reasons.append("not_in_reference_set")
        estimate, monitor = item.estimate, item.monitor
        path = _path(estimate, 1, monitor[0]) if estimate is not None and monitor is not None else None
        if path is not None and not isfinite(path):
            path = None
            reasons.append("invalid_client_path")
        if monitor is not None and not _fits(monitor[0], monitor_budget):
            reasons.append("monitor_budget_exceeded")
        if path is not None:
            if raw_window is not None and not _fits(path, raw_window):
                reasons.append("ert_window_insufficient")
            if deadline_window is not None and not _fits(path, deadline_window):
                reasons.append("deadline_insufficient")
        if available_window is None:
            reasons.append("window_unavailable")
        cap = 0 if reasons else _epoch_cap(estimate, available_window, monitor, monitor_budget)
        if cap == 0 and not reasons:
            reasons.append("insufficient_epoch_budget")
        results.append(ClientFeasibility(item.resource.client_id, cap, item.reserved_bytes, path, tuple(reasons)))
    return tuple(results)


def build_feasible_set(
    snapshot: OpportunitySnapshot, available_window: float,
) -> tuple[ClientFeasibility, ...]:
    """Assess the roster against a supplied window and the declared B reference cohort."""
    if not _finite_number(available_window):
        raise ValueError("available_window must be finite")
    return _feasible_clients(
        _client_facts(snapshot), available_window, snapshot.config.monitor_budget_upper_seconds,
        available_window, None, frozenset(snapshot.reference_client_ids),
    )


def compute_byte_feasible_count(
    client_reserved_bytes: Iterable[int], remaining_budget_bytes: int, shared_control_bytes: int,
) -> int:
    """Count the cheapest affordable client reservations after paying shared control once."""
    costs = tuple(client_reserved_bytes)
    if type(remaining_budget_bytes) is not int or not _is_byte_count(shared_control_bytes):
        raise ValueError("Remaining budget must be an integer and shared control bytes must be nonnegative")
    if not all(_is_byte_count(item) for item in costs):
        raise ValueError("Each client reservation must be a nonnegative integer byte count")
    remaining = remaining_budget_bytes - shared_control_bytes
    if remaining < 0:
        return 0
    for index, cost in enumerate(sorted(costs)):
        if cost > remaining:
            return index
        remaining -= cost
    return len(costs)


def _select(
    available: Mapping[int, int], clients: tuple[ClientResource, ...],
    cfg: BudgetConfig, count: int, remaining: int,
) -> tuple[int, ...]:
    priority = sorted(available)
    Random(f"{cfg.selection_seed}:{cfg.opportunity_id}").shuffle(priority)
    if cfg.selection_mode == "deficit_rotation":
        history = {client.client_id: client for client in clients}
        priority.sort(key=lambda cid: (
            -history[cid].participation_deficit,
            history[cid].last_successful_upload_opportunity or 0,
        ))
    selected = []
    for index, cid in enumerate(priority):
        needed = count - len(selected) - 1
        suffix = priority[index + 1:]
        cost = available[cid]
        if len(suffix) >= needed and cost + sum(nsmallest(needed, (available[i] for i in suffix))) <= remaining:
            selected.append(cid)
            remaining -= cost
            if len(selected) == count:
                return tuple(selected)
    raise RuntimeError("Byte-feasible cardinality was not reached")


def _full_minimums(facts: tuple[_ClientFacts, ...]) -> tuple[float | None, float | None]:
    if any(_availability_reason(item.resource) or item.estimate is None for item in facts):
        return None, None
    without_monitor = max(_path(item.estimate, 1, 0) for item in facts)
    if any(item.monitor is None for item in facts):
        return without_monitor, None
    monitored = max(_path(item.estimate, 1, item.monitor[0]) for item in facts)
    return without_monitor, monitored if isfinite(monitored) else None


def _evaluate(snapshot: OpportunitySnapshot, strategy: str) -> FeasibilityDecision:
    cfg = snapshot.config
    facts = _client_facts(snapshot)
    n = len(facts)
    k_min = ceil(Fraction(str(cfg.rho_min)) * n)
    k_max = n if cfg.k_max is None else cfg.k_max
    unmonitored, monitored = _full_minimums(facts)
    remaining = cfg.communication_budget_bytes - cfg.accumulated_communication_bytes
    deadline_window = None if cfg.round_deadline_seconds is None else fsum((
        cfg.round_deadline_seconds, -cfg.aggregation_time_seconds, -cfg.control_delay_seconds,
    ))
    reasons = []
    ert = None
    try:
        ert = _reference_window(snapshot, facts)
    except ValueError as exc:
        reasons.append(str(exc))
    raw_window = ert.ert if ert is not None else None
    adjusted = None
    if strategy == "A":
        adjusted = max(raw_window, monitored) if raw_window is not None and monitored is not None else None
        raw_window = adjusted
    window = raw_window
    if raw_window is not None and deadline_window is not None:
        window = min(raw_window, deadline_window)
    reference = frozenset(snapshot.reference_client_ids)
    allowed = None if strategy == "A" else reference
    records = _feasible_clients(facts, window, cfg.monitor_budget_upper_seconds, raw_window, deadline_window, allowed)
    excluded = tuple((item.client_id, item.reasons) for item in records if item.reasons)
    available = {item.client_id: item.reserved_bytes for item in records if item.epoch_cap > 0}
    k_bytes = compute_byte_feasible_count(available.values(), remaining, cfg.shared_control_bytes)
    if remaining < cfg.shared_control_bytes:
        reasons.append("insufficient_shared_control_budget")
    required = {"A": n, "B": k_min, "R0": max(k_min, len(reference))}[strategy]
    if k_max < required:
        reasons.append("participant_cap_below_minimum")
    if len(available) < required:
        reasons.append("insufficient_feasible_clients")
    if k_bytes < min(required, len(available)):
        reasons.append("insufficient_communication_budget")
    if strategy != "B":
        required_ids = {item.resource.client_id for item in facts} if strategy == "A" else reference
        reasons.extend(reason for cid, client_reasons in excluded if cid in required_ids for reason in client_reasons)
        reserves = [record.reserved_bytes for record in records if record.client_id in required_ids]
        if None not in reserves and cfg.shared_control_bytes + sum(reserves) > remaining:
            reasons.append("insufficient_communication_budget")
    selected = ()
    if not reasons:
        selected = (
            _select(available, snapshot.clients, cfg, min(len(available), k_max, k_bytes),
                    remaining - cfg.shared_control_bytes)
            if strategy == "B" else tuple(available)
        )
    reserved = cfg.shared_control_bytes + sum(available[cid] for cid in selected) if selected else 0
    return FeasibilityDecision(
        opportunity_id=cfg.opportunity_id, strategy=strategy, status="feasible" if selected else "infeasible",
        monitor_cost_status=cfg.monitor_cost_status, ert_raw=ert.ert_raw if ert else None,
        ert=ert.ert if ert else None, t_min=unmonitored, t_min_with_monitor=monitored,
        ert_feasible=adjusted, deadline=cfg.round_deadline_seconds, available_window=window,
        feasible_client_ids=tuple(available), excluded_client_ids=tuple(cid for cid, _ in excluded),
        excluded_reasons=excluded, selected_client_ids=selected, k_min=k_min, k_max=k_max, k_bytes=k_bytes,
        per_client_epoch_cap=tuple((item.client_id, item.epoch_cap) for item in records),
        per_client_reserved_bytes=tuple((item.client_id, item.reserved_bytes) for item in records),
        total_reserved_bytes=reserved, infeasible_reasons=tuple(dict.fromkeys(reasons)),
    )


def evaluate_strategy_a(snapshot: OpportunitySnapshot) -> FeasibilityDecision:
    """Repair the mean-window budget to admit all registered clients, or fail explicitly."""
    return _evaluate(snapshot, "A")


def evaluate_strategy_b(snapshot: OpportunitySnapshot) -> FeasibilityDecision:
    """Keep the original ERT and select only among affordable, feasible clients."""
    return _evaluate(snapshot, "B")


def evaluate_unrepaired_budget(snapshot: OpportunitySnapshot) -> FeasibilityDecision:
    """R0 ablation: require the predefined cohort under the unchanged FedEff window."""
    return _evaluate(snapshot, "R0")


def _audit_input(value: object) -> object:
    # Invalid measurements remain distinguishable in strict JSON audit records.
    if type(value) is float and not isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _audit_input(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_audit_input(item) for item in value)
    return value


def decision_audit_record(snapshot: OpportunitySnapshot, decision: FeasibilityDecision) -> dict:
    """Return a serializable input and output pair without changing a ledger or writing a file."""
    if decision.opportunity_id != snapshot.config.opportunity_id:
        raise ValueError("Decision and snapshot must belong to the same opportunity")
    return {"schema_version": 1, "input": _audit_input(asdict(snapshot)), "output": decision.to_dict()}
