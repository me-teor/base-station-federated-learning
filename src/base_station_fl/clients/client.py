"""Local SGD for one client in a synchronous round."""

import random
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from ..algorithms.fedstop import EpochDecision, FedStop


@dataclass(frozen=True)
class SgdSettings:
    local_epochs: int
    batch_size: int
    num_workers: int
    learning_rate: float
    momentum: float
    weight_decay: float


@dataclass(frozen=True)
class LocalStats:
    local_epochs: int
    local_steps: int
    num_samples: int
    samples_processed: int
    train_loss: float
    compute_time: float
    actual_monitoring_overhead: float = 0.0


@dataclass(frozen=True)
class LocalEpochRecord:
    decision: EpochDecision
    local_steps: int
    epoch_steps: int
    local_compute_time: float
    actual_monitoring_overhead: float
    monitoring_forward_examples: int
    monitoring_forward_passes: int


@dataclass(frozen=True)
class ClientUpdate:
    state: dict[str, torch.Tensor]
    stats: LocalStats
    epochs: tuple[LocalEpochRecord, ...] = ()


def _seed_worker(worker_id: int) -> None:
    # DataLoader sets the initial torch seed from its own generator and worker ID.
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def model_drift(
    local_state: Mapping[str, torch.Tensor],
    global_state: Mapping[str, torch.Tensor],
    trainable_names: Set[str],
) -> float:
    """Measure the joint Euclidean norm of the trainable parameter deltas."""
    norms = torch.stack([
        torch.linalg.vector_norm(local_state[name] - reference)
        for name, reference in global_state.items() if name in trainable_names
    ])
    return float(torch.linalg.vector_norm(norms).item())


@torch.inference_mode()
def _monitor_loss(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, int]:
    """Evaluate sample-weighted loss with BatchNorm in inference mode."""
    was_training = model.training
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    count = 0
    try:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            loss_sum.add_(criterion(model(images), labels))
            count += labels.size(0)
        return loss_sum.item() / count, count
    finally:
        model.train(was_training)


def train_client(
    model: nn.Module,
    global_state: Mapping[str, torch.Tensor],
    dataset: Dataset,
    indices: Sequence[int],
    settings: SgdSettings,
    device: torch.device,
    *,
    loader_seed: int,
    stop_policy: FedStop | None = None,
) -> ClientUpdate:
    """Reset the reusable model and optimizer, then train on this client's samples."""
    if len(indices) == 0:
        raise ValueError("A training client cannot have an empty dataset")
    if settings.local_epochs < 1:
        raise ValueError("Local epoch count must be positive")
    if stop_policy is not None and settings.local_epochs != stop_policy.settings.max_epochs:
        raise ValueError("FedStop epoch cap must match the local training settings")
    client_data = Subset(dataset, indices)
    loader = DataLoader(
        client_data, batch_size=settings.batch_size, shuffle=True, drop_last=False,
        generator=torch.Generator().manual_seed(loader_seed),
        num_workers=settings.num_workers, worker_init_fn=_seed_worker,
    )
    model.load_state_dict(global_state, strict=True)
    model.train()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=settings.learning_rate, momentum=settings.momentum,
        weight_decay=settings.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    steps = 0
    samples_processed = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = perf_counter()
    records: list[LocalEpochRecord] = []
    initial_monitor_time = 0.0
    initial_examples = 0
    if stop_policy is not None:
        # Use a separate generator so monitoring cannot advance the SGD shuffle.
        monitor = DataLoader(
            client_data, batch_size=settings.batch_size, shuffle=False,
            generator=torch.Generator().manual_seed(loader_seed),
            num_workers=settings.num_workers, worker_init_fn=_seed_worker,
        )
        trainable_names = frozenset(
            name for name, parameter in model.named_parameters(remove_duplicate=False)
            if parameter.requires_grad
        )
        initial_loss, initial_examples = _monitor_loss(model, monitor, device)
        stop_policy.begin_round(initial_loss)
        initial_monitor_time = perf_counter() - started

    for epoch in range(1, settings.local_epochs + 1):
        epoch_started = perf_counter()
        steps_before = steps
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            steps += 1
            samples_processed += labels.size(0)
            loss_sum.add_(loss.detach(), alpha=labels.size(0))

        if stop_policy is not None:
            # Finish the queued optimization before measuring the extra work.
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            monitor_started = perf_counter()
            epoch_loss, examples = _monitor_loss(model, monitor, device)
            drift = model_drift(model.state_dict(), global_state, trainable_names)
            decision = stop_policy.observe_epoch(epoch_loss, drift)
            finished = perf_counter()
            bootstrap_time = initial_monitor_time if epoch == 1 else 0.0
            records.append(LocalEpochRecord(
                decision=decision, local_steps=steps, epoch_steps=steps - steps_before,
                local_compute_time=finished - epoch_started + bootstrap_time,
                actual_monitoring_overhead=finished - monitor_started + bootstrap_time,
                monitoring_forward_examples=examples + (initial_examples if epoch == 1 else 0),
                monitoring_forward_passes=2 if epoch == 1 else 1,
            ))
            if decision.stop_reason != "continue":
                break

    # Reading the scalar synchronizes all preceding CUDA work in the training stream.
    loss_value = loss_sum.item()
    elapsed = perf_counter() - started
    if not np.isfinite(loss_value):
        raise RuntimeError("Local training produced a non-finite loss")
    stats = LocalStats(
        epoch, steps, len(client_data), samples_processed,
        loss_value / samples_processed, elapsed,
        sum(record.actual_monitoring_overhead for record in records),
    )
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    return ClientUpdate(state, stats, tuple(records))
