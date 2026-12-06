"""FedEff's pure epoch decision from Scientific Reports 15:38860, equations 9–14."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import ceil, floor, fsum, isfinite, ulp
from statistics import mean


@dataclass(frozen=True)
class FedEffSettings:
    baseline_epochs: int
    edf: float
    max_local_epochs: int | None = None

    def __post_init__(self) -> None:
        if type(self.baseline_epochs) is not int or self.baseline_epochs < 1:
            raise ValueError("baseline_epochs must be a positive integer")
        if type(self.edf) not in (int, float) or not 0 < self.edf <= 1:
            raise ValueError("EDF must be in (0, 1]")
        cap = self.max_local_epochs
        if cap is not None and (type(cap) is not int or cap < 1):
            raise ValueError("max_local_epochs must be a positive integer or null")


@dataclass(frozen=True)
class ClientEstimate:
    sigma: float
    beta: float
    delta: float

    def __post_init__(self) -> None:
        for value in (self.sigma, self.beta, self.delta):
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError("Client time estimates must be finite and nonnegative")
        if self.sigma == 0:
            raise ValueError("Estimated computation per epoch must be positive")


@dataclass(frozen=True)
class EpochDecision:
    client_id: int
    estimate: ClientEstimate
    ct: float
    raw_epochs: int
    assigned_epochs: int | None


@dataclass(frozen=True)
class FedEffDecision:
    settings: FedEffSettings
    reference_epochs: float
    mean_sigma: float
    mean_beta: float
    mean_delta: float
    ert_raw: float
    ert: int
    t_feasible: float
    clients: tuple[EpochDecision, ...]

    @property
    def infeasible_clients(self) -> tuple[int, ...]:
        return tuple(client.client_id for client in self.clients if client.assigned_epochs is None)


def decide_epochs(estimates: Mapping[int, ClientEstimate], settings: FedEffSettings) -> FedEffDecision:
    """Compute the paper's window and assignments without mutating any runtime state."""
    if not estimates:
        raise ValueError("FedEff requires at least one client estimate")
    if any(type(client_id) is not int or client_id < 0 for client_id in estimates):
        raise ValueError("Client IDs must be nonnegative integers")
    sigma = mean(x.sigma for x in estimates.values())
    beta = mean(x.beta for x in estimates.values())
    delta = mean(x.delta for x in estimates.values())
    reference_epochs = settings.edf * settings.baseline_epochs
    # Eq. (12). Retain the unrounded estimate for audit.
    ert_raw = fsum((reference_epochs * sigma, beta, delta))
    if not isfinite(ert_raw):
        raise ValueError("FedEff estimated round time must be finite")
    nearest = round(ert_raw)
    ert = nearest if nearest > 0 and abs(ert_raw - nearest) <= 4 * ulp(ert_raw) else ceil(ert_raw)
    records = []
    for client_id, estimate in sorted(estimates.items()):
        # Compare in seconds at an integral boundary to tolerate cancellation in CT.
        ct = fsum((ert, -estimate.beta, -estimate.delta))
        quotient = ct / estimate.sigma
        if not isfinite(quotient):
            raise ValueError(f"FedEff epoch quotient for client {client_id} must be finite")
        nearest = round(quotient)
        boundary = nearest * estimate.sigma
        tolerance = 4 * ulp(max(ert, estimate.beta, estimate.delta, abs(boundary)))
        residual = fsum((ert, -estimate.beta, -estimate.delta, -boundary))
        on_boundary = abs(residual) <= min(tolerance, estimate.sigma / 4)
        raw = nearest if on_boundary else floor(quotient)
        assigned = raw if raw >= 1 else None
        if assigned is not None and settings.max_local_epochs is not None:
            assigned = min(assigned, settings.max_local_epochs)
        records.append(EpochDecision(client_id, estimate, ct, raw, assigned))
    feasible_time = max(fsum((x.sigma, x.beta, x.delta)) for x in estimates.values())
    return FedEffDecision(settings, reference_epochs, sigma, beta, delta, ert_raw, ert, feasible_time, tuple(records))
