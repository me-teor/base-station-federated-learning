"""Causal local stopping for Proposed Candidate, independent of FedStop and dispatch."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

from .monitoring import GainPrediction, predict_gain


MODES = ("M0", "MF", "MB", "MS")


@dataclass(frozen=True)
class StopDecision:
    epoch: int
    reason: str | None
    prediction: GainPrediction | None = None

    @property
    def should_stop(self) -> bool:
        return self.reason is not None


class StopController:
    """Accept one completed boundary at a time. A stop seals the controller."""

    def __init__(self, mode: str, cap: int, max_epochs: int, settings: dict,
                 predictor: Callable = predict_gain) -> None:
        if mode not in MODES or type(max_epochs) is not int or type(cap) is not int or not 0 <= cap <= max_epochs or max_epochs < 1:
            raise ValueError("Use a known monitoring mode and 0 <= cap <= max_epochs")
        self.mode = mode
        self.cap = cap
        self.max_epochs = max_epochs
        self._settings = dict(settings)
        self._predictor = predictor
        self._losses: dict[int, float] = {}
        self._drifts = {0: 0.0}
        self._decision: StopDecision | None = None
        self._next_epoch = 0

    def start(self, initial_loss: float | None = None) -> StopDecision:
        if self._next_epoch != 0 or self._decision is not None:
            raise ValueError("The controller has already started")
        if self.cap == 0:
            return self._finish(0, "budget_stop")
        if self.mode in ("MF", "MS"):
            if not self._valid(initial_loss):
                return self._finish(0, "invalid_observation")
            self._losses[0] = initial_loss
        self._next_epoch = 1
        return StopDecision(0, None)

    @staticmethod
    def _valid(value: float | None) -> bool:
        return type(value) in (float, int) and isfinite(value) and value >= 0

    def _finish(self, epoch: int, reason: str, prediction: GainPrediction | None = None) -> StopDecision:
        self._decision = StopDecision(epoch, reason, prediction)
        return self._decision

    def observe(self, epoch: int, loss: float | None, squared_drift: float | None,
                *, valid_training: bool = True) -> StopDecision:
        if self._decision is not None or not self._next_epoch or epoch != self._next_epoch:
            raise ValueError("Expected the next boundary of a running controller")
        if not valid_training or (self.mode != "M0" and not (self._valid(loss) and self._valid(squared_drift))):
            return self._finish(epoch, "invalid_observation")
        if self.mode != "M0":
            self._losses[epoch] = loss
            self._drifts[epoch] = squared_drift
        if epoch == self.cap:
            return self._finish(epoch, "budget_stop" if self.cap < self.max_epochs else "max_epoch_stop")
        self._next_epoch += 1
        if self.mode == "M0" or (self.mode == "MB" and epoch == 1):
            return StopDecision(epoch, None)
        try:
            prediction = self._predictor(dict(self._losses), dict(self._drifts), epoch, **self._settings)
            if not isinstance(prediction, GainPrediction) or not all(isfinite(value) for value in (
                prediction.next_loss_decrease, prediction.next_squared_drift_change, prediction.next_net_gain,
            )):
                return self._finish(epoch, "predictor_failure")
        except (ArithmeticError, KeyError, ValueError, RuntimeError):
            return self._finish(epoch, "predictor_failure")
        if prediction.next_net_gain <= 0:
            return self._finish(epoch, "gain_stop", prediction)
        return StopDecision(epoch, None, prediction)
