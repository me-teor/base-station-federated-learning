"""Read-only loss observers and prefix diagnostics for fixed local SGD trajectories."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from math import ceil, fsum, isfinite
from time import perf_counter
from typing import TypeVar

import torch
from torch import nn


T = TypeVar("T")


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(device: torch.device, operation: Callable[[], T]) -> tuple[T, float]:
    """Measure synchronized wall-clock from just before enqueue to completion."""
    synchronize(device)
    started = perf_counter()
    try:
        result = operation()
    finally:
        synchronize(device)
    return result, perf_counter() - started


class PathLoss:
    """Accumulate detached training losses on-device, with one read per epoch."""

    def __init__(self, device: torch.device) -> None:
        self._sum = torch.zeros((), device=device)
        self.samples = 0
        self.batches = 0

    def add(self, loss: torch.Tensor, samples: int) -> None:
        if (type(samples) is not int or samples < 1 or loss.ndim != 0 or
                loss.device != self._sum.device or not loss.is_floating_point()):
            raise ValueError("Expected a scalar mean loss on the accumulator device and a positive batch size")
        self._sum.add_(loss.detach(), alpha=samples)
        self.samples += samples
        self.batches += 1

    def value(self) -> float:
        if not self.samples:
            raise ValueError("Cannot read an empty loss accumulator")
        result = self._sum.item() / self.samples
        if not isfinite(result) or result < 0:
            raise ValueError("Loss must be finite and nonnegative")
        return result


def fixed_subset_indices(population: int, target: int, small_fraction: float, seed: int) -> tuple[int, ...]:
    """Choose the same local indices at every boundary without using the training RNG."""
    if (type(population) is not int or population < 1 or type(target) is not int or target < 1 or
            not 0 < small_fraction <= 1):
        raise ValueError("Require positive sizes and a small-client fraction in (0, 1]")
    size = target if population >= target else ceil(population * small_fraction)
    order = torch.randperm(population, generator=torch.Generator().manual_seed(seed))
    return tuple(sorted(order[:size].tolist()))


class ComponentTimer:
    """Time one CPU region or CUDA stream interval without per-batch synchronization."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._cpu_seconds = 0.0

    def call(self, operation: Callable[[], T]) -> T:
        if self.device.type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            stream = torch.cuda.current_stream(self.device)
            start.record(stream)
            result = operation()
            end.record(stream)
            self._events.append((start, end))
            return result
        started = perf_counter()
        result = operation()
        self._cpu_seconds += perf_counter() - started
        return result

    def elapsed(self) -> float:
        # Call after the enclosing timed operation has synchronized the stream.
        return self._cpu_seconds + fsum(start.elapsed_time(end) / 1_000 for start, end in self._events)


@dataclass(frozen=True)
class BoundaryLoss:
    loss: float
    samples: int
    forward_calls: int
    data_load_seconds: float
    transfer_enqueue_seconds: float
    forward_loss_seconds: float


@torch.no_grad()
def boundary_loss(
    model: nn.Module, batches: Iterable, device: torch.device, *, instrument_components: bool = False,
) -> BoundaryLoss:
    """Evaluate a frozen epoch boundary and restore even mixed train/eval module modes."""
    modes = tuple((module, module.training) for module in model.modules())
    forward = ComponentTimer(device)
    loss_sum = PathLoss(device)
    data_seconds = transfer_seconds = 0.0
    try:
        model.eval()
        start = perf_counter()
        iterator = iter(batches)
        data_seconds += perf_counter() - start
        while True:
            start = perf_counter()
            batch = next(iterator, None)
            data_seconds += perf_counter() - start
            if batch is None:
                break
            inputs, targets = batch
            start = perf_counter()
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            transfer_seconds += perf_counter() - start

            def evaluate() -> torch.Tensor:
                return nn.functional.cross_entropy(model(inputs), targets)

            loss_sum.add(forward.call(evaluate) if instrument_components else evaluate(), targets.numel())
        # A single device readback also completes CUDA forward timing events on this stream.
        loss = loss_sum.value()
    finally:
        for module, training in modes:
            module.training = training
    return BoundaryLoss(loss, loss_sum.samples, loss_sum.batches, data_seconds, transfer_seconds, forward.elapsed())


@torch.no_grad()
def squared_drift(model: nn.Module, initial_parameters: torch.Tensor) -> float:
    current = nn.utils.parameters_to_vector(p.detach() for p in model.parameters() if p.requires_grad)
    difference = current - initial_parameters
    return torch.dot(difference, difference).item()


def marginal_decrease(losses: Mapping[int, float], epoch: int) -> float | None:
    """Use contiguous boundaries only. MB starts at loss index 1 and has no decrease at 1."""
    if epoch < 1 or epoch not in losses or epoch - 1 not in losses:
        return None
    previous, current = losses[epoch - 1], losses[epoch]
    if not all(isfinite(value) and value >= 0 for value in (previous, current)):
        raise ValueError("Boundary or path loss must be finite and nonnegative")
    return previous - current


@dataclass(frozen=True)
class GainPrediction:
    next_loss_decrease: float
    next_squared_drift_change: float
    next_net_gain: float


def predict_gain(
    losses: Mapping[int, float], squared_drifts: Mapping[int, float], epoch: int, *,
    shape: float, drift_prior: float, shrinkage: float, drift_price: float,
) -> GainPrediction | None:
    """Use the fixed stage 3B geometric prior for a first participation only."""
    if (epoch < 0 or not 0 < shape <= 1 or
            not all(isfinite(value) and value >= 0 for value in (drift_prior, shrinkage, drift_price))):
        raise ValueError("Invalid geometric or drift prior settings")
    history = []
    for j in range(1, epoch + 1):
        delta = marginal_decrease(losses, j)
        if delta is not None:
            history.append((shape ** (j - 1), delta))
    if not history:
        return None
    drift = [squared_drifts[j] for j in range(epoch + 1)]
    if not all(isfinite(value) and value >= 0 for value in drift):
        raise ValueError("Squared model drift must be finite and nonnegative")
    scale = max(0.0, fsum(psi * delta for psi, delta in history) / fsum(psi * psi for psi, _ in history))
    loss_next = scale * shape ** epoch
    drift_next = (shrinkage * drift_prior + fsum(b - a for a, b in zip(drift, drift[1:]))) / (shrinkage + epoch)
    return GainPrediction(loss_next, drift_next, loss_next - drift_price * drift_next)
