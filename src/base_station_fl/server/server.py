"""Synchronous federated rounds and independent validation."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..algorithms.fedavg import aggregate_fedavg
from ..algorithms.fednova import NovaUpdate, aggregate_fednova
from ..algorithms.fedstop import FedStop, FedStopSettings
from ..clients.client import ClientUpdate, LocalEpochRecord, LocalStats, SgdSettings, model_drift, train_client
from ..data.dataset import NUM_CLASSES


@dataclass(frozen=True)
class ValidationMetrics:
    accuracy: float
    loss: float
    macro_f1: float
    balanced_accuracy: float


@dataclass(frozen=True)
class ClientAggregationStats:
    sample_weight: float
    normalized_update_coefficient: float
    model_drift: float


@dataclass(frozen=True)
class RoundResult:
    clients: tuple[LocalStats, ...]
    validation: ValidationMetrics
    model_payload_bytes: int
    wall_time: float
    effective_local_steps: float
    aggregation: tuple[ClientAggregationStats, ...]
    epochs: tuple[tuple[LocalEpochRecord, ...], ...] = ()


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> ValidationMetrics:
    """Evaluate a single model with running BatchNorm statistics."""
    model.eval()
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    pairs = []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum.add_(criterion(logits, labels))
        pairs.append(labels * NUM_CLASSES + logits.argmax(dim=1))

    encoded = torch.cat(pairs).cpu().numpy()
    matrix = np.bincount(encoded, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)
    true = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    diagonal = matrix.diagonal()
    f1 = np.divide(
        2 * diagonal, true + predicted,
        out=np.zeros(NUM_CLASSES, dtype=float), where=(true + predicted) > 0,
    )
    present = true > 0
    loss = loss_sum.item() / encoded.size
    if not np.isfinite(loss):
        raise RuntimeError("Validation produced a non-finite loss")
    return ValidationMetrics(
        float(diagonal.sum() / encoded.size), loss,
        float(f1.mean()), float((diagonal[present] / true[present]).mean()),
    )


class FederatedServer:
    """Train clients in order on one reusable model, then aggregate their updates."""

    def __init__(
        self, model: nn.Module, train: Dataset, validation: Dataset,
        partitions: Sequence[Sequence[int]], settings: SgdSettings, device: torch.device,
        *, seed: int, algorithm: str = "fedavg", client_local_epochs: Sequence[int] | None = None,
        fedstop_settings: FedStopSettings | None = None,
    ) -> None:
        if algorithm not in ("fedavg", "fednova", "fedstop"):
            raise ValueError(f"Unsupported federation algorithm: {algorithm}")
        self.normalized_aggregation = algorithm in ("fednova", "fedstop")
        if self.normalized_aggregation and settings.momentum != 0:
            raise ValueError("Step normalization requires fixed-learning-rate SGD without momentum")
        if (algorithm == "fedstop") != (fedstop_settings is not None):
            raise ValueError("FedStop settings are required only for FedStop")
        if fedstop_settings is not None and (
            client_local_epochs is not None or fedstop_settings.max_epochs != settings.local_epochs
        ):
            raise ValueError("FedStop uses a common maximum local epoch count")
        epochs = (
            (settings.local_epochs,) * len(partitions)
            if client_local_epochs is None else tuple(client_local_epochs)
        )
        if len(epochs) != len(partitions) or any(type(value) is not int or value < 1 for value in epochs):
            raise ValueError("Provide one positive integer epoch count per client")
        self.model = model.to(device)
        self.train = train
        self.validation = DataLoader(validation, batch_size=settings.batch_size, shuffle=False)
        self.partitions = partitions
        self.client_settings = tuple(replace(settings, local_epochs=value) for value in epochs)
        self.device = device
        self.seed = seed
        self.algorithm = algorithm
        self.stop_policies = tuple(
            FedStop(fedstop_settings) if fedstop_settings is not None else None
            for _ in partitions
        )
        self.trainable_names = frozenset(
            name for name, parameter in model.named_parameters(remove_duplicate=False)
            if parameter.requires_grad
        )
        # Nonpersistent buffers do not appear in state_dict.
        self.buffer_names = frozenset(
            name for name, _ in model.named_buffers(remove_duplicate=False)
        ).intersection(model.state_dict())

    def run_round(
        self, round_number: int, *, round_epochs: Mapping[int, int] | None = None,
    ) -> RoundResult:
        """Broadcast one immutable snapshot, aggregate updates, and validate."""
        if round_epochs is None:
            schedule = enumerate(self.client_settings)
        else:
            if not round_epochs or any(
                type(cid) is not int or not 0 <= cid < len(self.partitions)
                or type(epochs) is not int or epochs < 1
                for cid, epochs in round_epochs.items()
            ):
                raise ValueError("Dispatch requires a positive epoch count per selected client")
            schedule = (
                (cid, replace(self.client_settings[cid], local_epochs=epochs))
                for cid, epochs in sorted(round_epochs.items())
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = perf_counter()
        global_state = {
            key: value.detach().clone() for key, value in self.model.state_dict().items()
        }
        payload = sum(tensor.numel() * tensor.element_size() for tensor in global_state.values())
        stats: list[LocalStats] = []
        drifts: list[float] = []
        records: list[tuple[LocalEpochRecord, ...]] = []

        def updates() -> Iterator[ClientUpdate]:
            for client_id, settings in schedule:
                indices = self.partitions[client_id]
                loader_seed = int(np.random.SeedSequence(
                    [self.seed, round_number, client_id]
                ).generate_state(1, dtype=np.uint64)[0])
                update = train_client(
                    self.model, global_state, self.train, indices,
                    settings, self.device, loader_seed=loader_seed,
                    stop_policy=self.stop_policies[client_id],
                )
                stats.append(update.stats)
                records.append(update.epochs)
                drift = (
                    update.epochs[-1].decision.drift_norm if update.epochs
                    else model_drift(update.state, global_state, self.trainable_names)
                )
                drifts.append(drift)
                yield update

        stream = updates()
        if self.normalized_aggregation:
            result = aggregate_fednova(
                global_state,
                (NovaUpdate(update.state, update.stats.num_samples, update.stats.local_steps)
                 for update in stream),
                trainable_names=self.trainable_names, buffer_names=self.buffer_names,
            )
            new_state = result.state
            effective_steps = result.effective_steps
        else:
            new_state = aggregate_fedavg(
                (update.state, update.stats.num_samples) for update in stream
            )
            effective_steps = (
                sum(stat.num_samples * stat.local_steps for stat in stats)
                / sum(stat.num_samples for stat in stats)
            )

        total_samples = sum(stat.num_samples for stat in stats)
        aggregation = []
        for stat, drift in zip(stats, drifts):
            weight = stat.num_samples / total_samples
            coefficient = (
                weight * effective_steps / stat.local_steps if self.normalized_aggregation else weight
            )
            aggregation.append(ClientAggregationStats(weight, coefficient, drift))

        self.model.load_state_dict(new_state, strict=True)
        metrics = evaluate(self.model, self.validation, self.device)
        return RoundResult(
            tuple(stats), metrics, payload, perf_counter() - started,
            effective_steps, tuple(aggregation), tuple(records),
        )


# Existing callers retain the FedAvg default.
FedAvgServer = FederatedServer
