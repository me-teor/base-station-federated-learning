"""Compute a parallel client's training duration from its actual workload."""

from dataclasses import dataclass
from math import isfinite


def validate_seconds(value: float, field: str) -> None:
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and nonnegative")


@dataclass(frozen=True)
class Workload:
    """Actual optimizer steps for replay or explicit step counts for analytical runs."""

    local_steps: int
    reference_monitoring_seconds: float = 0.0
    real_compute_time: float | None = None

    def __post_init__(self) -> None:
        if type(self.local_steps) is not int or self.local_steps < 0:
            raise ValueError("SGD steps must be a nonnegative integer")
        validate_seconds(self.reference_monitoring_seconds, "Reference monitoring time")
        if self.real_compute_time is not None:
            validate_seconds(self.real_compute_time, "Real client compute time")
            if self.reference_monitoring_seconds > self.real_compute_time:
                raise ValueError("Reference monitoring time is part of real client compute time")


@dataclass(frozen=True)
class ComputeProfile:
    reference_seconds_per_step: float
    speed_multiplier: float = 1.0
    load_factor: float = 1.0

    def __post_init__(self) -> None:
        validate_seconds(self.reference_seconds_per_step, "Reference seconds per step")
        validate_seconds(self.speed_multiplier, "Speed multiplier")
        validate_seconds(self.load_factor, "Load factor")
        if self.reference_seconds_per_step == 0 or self.speed_multiplier == 0 or self.load_factor < 1:
            raise ValueError("Step reference and speed must be positive, and load factor must be at least one")

    def estimate(self, workload: Workload) -> tuple[float, float]:
        """Return simulated SGD and monitoring seconds, with the same capacity scaling."""
        scale = self.load_factor / self.speed_multiplier
        training = self.reference_seconds_per_step * workload.local_steps * scale
        monitoring = workload.reference_monitoring_seconds * scale
        validate_seconds(training, "Simulated SGD time")
        validate_seconds(monitoring, "Simulated monitoring time")
        return training, monitoring
