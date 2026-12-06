"""FedStop online stopping from arXiv:2610.21832v1, §5.5 and Appendix H."""

import math
import sys
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

SHAPE_BOUNDS = {"geometric": (0.05, 0.9995), "power_law": (0.1, 4.0)}
GOLDEN_TOLERANCE = 1e-7


@dataclass(frozen=True)
class FedStopSettings:
    max_epochs: int
    drift_price: float
    profile: str
    shape_prior: float
    shape_prior_std: float
    drift_prior: float
    history_window: int = 4
    min_informative_rounds: int = 3
    shape_prior_strength: float = 2.0
    drift_prior_strength: float = 2.0
    grid_points: int = 200

    def __post_init__(self) -> None:
        counts = (
            ("max_epochs", self.max_epochs, 1),
            ("history_window", self.history_window, 0),
            ("min_informative_rounds", self.min_informative_rounds, 1),
            ("grid_points", self.grid_points, 3),
        )
        for name, value, minimum in counts:
            if type(value) is not int or value < minimum:
                raise ValueError(f"FedStop {name} must be an integer >= {minimum}")
        if self.profile not in SHAPE_BOUNDS:
            raise ValueError("FedStop profile must be geometric or power_law")
        lo, hi = SHAPE_BOUNDS[self.profile]
        if not lo <= self.shape_prior <= hi:
            raise ValueError("FedStop shape prior is outside the profile search range")
        for name, value in (
            ("lambda", self.drift_price), ("shape_prior_std", self.shape_prior_std),
            ("shape_prior_strength", self.shape_prior_strength),
            ("drift_prior_strength", self.drift_prior_strength),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"FedStop {name} must be finite and positive")
        if not math.isfinite(self.drift_prior) or self.drift_prior < 0:
            raise ValueError("FedStop drift prior must be finite and nonnegative")


@dataclass(frozen=True)
class EpochDecision:
    epoch: int
    previous_loss: float
    epoch_loss: float
    delta_loss: float
    drift_norm: float
    delta_squared_drift: float
    net_gain: float
    predicted_next_epoch_loss_decrease: float
    predicted_drift_increment: float
    predicted_next_epoch_gain: float
    shape: float
    used_shape_prior: bool
    informative_rounds: int
    stop_reason: str


@dataclass(frozen=True)
class Participation:
    decreases: tuple[float, ...]
    final_squared_drift: float


def _profile_value(profile: str, shape: float, epoch: int) -> float:
    return shape ** (epoch - 1) if profile == "geometric" else epoch ** -shape


def _fit_scale(decreases: Sequence[float], profile_values: Sequence[float]) -> float:
    """Profile out the round-specific nonnegative loss-reduction scale."""
    numerator = math.fsum(loss * weight for loss, weight in zip(decreases, profile_values))
    denominator = math.fsum(weight * weight for weight in profile_values)
    return max(0.0, numerator / denominator)


def _golden_minimum(score: Callable[[float], float], left: float, right: float) -> float:
    fraction = (math.sqrt(5) - 1) / 2
    x = right - fraction * (right - left)
    y = left + fraction * (right - left)
    sx, sy = score(x), score(y)
    while right - left > GOLDEN_TOLERANCE:
        if sx <= sy:
            right, y, sy = y, x, sx
            x = right - fraction * (right - left)
            sx = score(x)
        else:
            left, x, sx = x, y, sy
            y = left + fraction * (right - left)
            sy = score(y)
    return (left + right) / 2


def _estimate_shape(
    observations: Sequence[Sequence[float]], settings: FedStopSettings,
) -> tuple[float, int]:
    informative = sum(len(series) >= 2 for series in observations)
    if informative < settings.min_informative_rounds:
        return settings.shape_prior, informative

    n_res = sum(map(len, observations))
    longest = max(map(len, observations))

    def score(shape: float) -> float:
        values = [_profile_value(settings.profile, shape, k) for k in range(1, longest + 1)]
        sse = 0.0
        # Each participation has its own scale. Include the current prefix and
        # the retained completed sequences in the Appendix H objective.
        for series in observations:
            profile = values[:len(series)]
            amplitude = _fit_scale(series, profile)
            sse += math.fsum((observed - amplitude * v) ** 2 for observed, v in zip(series, profile))
        variance = max(sse / n_res, sys.float_info.min)
        penalty = settings.shape_prior_strength * (
            (shape - settings.shape_prior) / settings.shape_prior_std
        ) ** 2
        return n_res * math.log(variance) + penalty

    lo, hi = SHAPE_BOUNDS[settings.profile]
    grid = [lo + (hi - lo) * k / (settings.grid_points - 1) for k in range(settings.grid_points)]
    best = min(range(len(grid)), key=lambda k: score(grid[k]))
    refined = _golden_minimum(score, grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)])
    return min((grid[best], refined), key=score), informative


class FedStop:
    """Maintain a single client's past participations and active observed prefix."""

    def __init__(self, settings: FedStopSettings) -> None:
        self.settings = settings
        self._history: deque[Participation] = deque(maxlen=settings.history_window)
        self._loss: float | None = None
        self._round_drift_prior = settings.drift_prior
        self._squared_drift = 0.0
        self._decreases: list[float] = []

    def begin_round(self, initial_loss: float) -> None:
        """Register the pre-training monitor pass before the compulsory first epoch."""
        if self._loss is not None:
            raise RuntimeError("FedStop round is already active")
        self._check_loss(initial_loss)
        if self._history:
            epochs = sum(len(participation.decreases) for participation in self._history)
            self._round_drift_prior = math.fsum(
                participation.final_squared_drift for participation in self._history
            ) / epochs
        else:
            self._round_drift_prior = self.settings.drift_prior
        self._loss = initial_loss
        self._squared_drift = 0.0
        self._decreases = []

    @staticmethod
    def _check_loss(loss: float) -> None:
        if not math.isfinite(loss) or loss < 0:
            raise ValueError("FedStop loss must be finite and nonnegative")

    def observe_epoch(self, loss: float, drift_norm: float) -> EpochDecision:
        """Consume one completed epoch before deciding whether to execute another."""
        if self._loss is None:
            raise RuntimeError("No active FedStop round can accept another observation")
        self._check_loss(loss)
        squared_drift = drift_norm * drift_norm
        if not math.isfinite(squared_drift) or drift_norm < 0:
            raise ValueError("FedStop drift norm and its square must be finite and nonnegative")
        previous_loss = self._loss
        decrease = previous_loss - loss
        marginal_drift = squared_drift - self._squared_drift
        self._decreases.append(decrease)
        k = len(self._decreases)
        settings = self.settings
        self._squared_drift = squared_drift

        observations = [participation.decreases for participation in self._history] + [self._decreases]
        shape, informative = _estimate_shape(observations, settings)
        profile = [_profile_value(settings.profile, shape, j) for j in range(1, k + 1)]
        current_scale = _fit_scale(self._decreases, profile)
        predicted_loss = current_scale * _profile_value(settings.profile, shape, k + 1)

        # The observed delta terms telescope to D(k)^2 because D(0) = 0.
        denominator = settings.drift_prior_strength + k
        drift_rate = (
            self._round_drift_prior * (settings.drift_prior_strength / denominator)
            + squared_drift / denominator
        )
        expected_gain = predicted_loss - settings.drift_price * drift_rate
        net_gain = decrease - settings.drift_price * marginal_drift
        if not all(map(math.isfinite, (expected_gain, net_gain))):
            raise ValueError("FedStop observed and predicted gains must be finite")

        if k == settings.max_epochs:
            reason = "max_epochs"
        elif expected_gain <= 0:
            reason = "nonpositive_expected_gain"
        else:
            reason = "continue"
        if reason == "continue":
            self._loss = loss
        else:
            self._history.append(Participation(tuple(self._decreases), squared_drift))
            self._loss = None

        return EpochDecision(
            k, previous_loss, loss, decrease, drift_norm, marginal_drift, net_gain,
            predicted_loss, drift_rate, expected_gain, shape,
            informative < settings.min_informative_rounds, informative, reason,
        )
