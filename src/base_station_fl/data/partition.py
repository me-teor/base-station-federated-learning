"""Deterministic partitions that control label and quantity imbalance."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

Indices = NDArray[np.int64]


@dataclass(frozen=True)
class PartitionAudit:
    """Index checks relative to the eligible training dataset."""

    duplicate_indices: int
    missing_indices: int
    out_of_range_indices: int
    empty_clients: int


@dataclass(frozen=True)
class PartitionSummary:
    """Per-client label statistics and the population variation in client sizes."""

    counts: Indices
    label_entropy_bits: NDArray[np.float64]
    sample_count_cv: float
    audit: PartitionAudit


def audit_partition(partitions: Sequence[Indices], num_samples: int) -> PartitionAudit:
    """Count extra occurrences, omissions, invalid indices and empty clients."""
    if num_samples < 0:
        raise ValueError("Sample count must be nonnegative")
    arrays = [np.asarray(indices) for indices in partitions]
    if any(indices.ndim != 1 or indices.dtype.kind not in "iu" for indices in arrays):
        raise ValueError("Client indices must be one-dimensional integers")

    valid_parts = [indices[(indices >= 0) & (indices < num_samples)] for indices in arrays]
    valid = np.concatenate(valid_parts).astype(np.int64, copy=False) if arrays else np.empty(0, dtype=np.int64)
    counts = np.bincount(valid, minlength=num_samples)
    return PartitionAudit(
        duplicate_indices=int(valid.size - np.count_nonzero(counts)),
        missing_indices=int(np.count_nonzero(counts == 0)),
        out_of_range_indices=sum(indices.size for indices in arrays) - valid.size,
        empty_clients=sum(indices.size == 0 for indices in arrays),
    )


def validate_partition(partitions: Sequence[Indices], num_samples: int) -> PartitionAudit:
    """Require every input index to occur exactly once and every client to have data."""
    audit = audit_partition(partitions, num_samples)
    if not partitions or audit.empty_clients:
        raise ValueError("Every client must receive at least one training sample")
    if audit.duplicate_indices or audit.missing_indices or audit.out_of_range_indices:
        raise ValueError(f"Client indices contain duplicates, omissions, or out-of-range values: {audit}")
    return audit


def summarize_partition(
    labels: ArrayLike, partitions: Sequence[Indices], num_classes: int
) -> PartitionSummary:
    """Calculate true class counts, Shannon entropy in bits, and population CV."""
    labels = np.asarray(labels)
    audit = validate_partition(partitions, labels.size)
    counts = np.stack([class_counts(labels[indices], num_classes) for indices in partitions])
    sizes = counts.sum(axis=1)
    probabilities = counts / sizes[:, None]
    log_probabilities = np.zeros_like(probabilities)
    np.log2(probabilities, out=log_probabilities, where=probabilities > 0)
    return PartitionSummary(
        counts=counts,
        label_entropy_bits=np.sum(-probabilities * log_probabilities, axis=1),
        sample_count_cv=float(sizes.std(ddof=0) / sizes.mean()),
        audit=audit,
    )


def partition_clients(
    labels: ArrayLike, num_clients: int, *, kind: str, seed: int,
    alpha: float | None = None, client_weights: Sequence[float] | None = None,
) -> list[Indices]:
    """Partition the eligible training indices according to the selected skew mode."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.dtype.kind not in "iu":
        raise ValueError("Labels must be one-dimensional integers")
    if not 1 <= num_clients <= labels.size:
        raise ValueError("Number of clients must be between one and the number of samples")
    if kind not in ("iid", "iid_random", "label_skew", "quantity_skew", "joint_skew", "dirichlet"):
        raise ValueError(f"Unknown partition kind: {kind}")
    if client_weights is not None and kind != "quantity_skew":
        raise ValueError("Client weights are supported only for Quantity Skew")
    if kind in ("label_skew", "joint_skew", "dirichlet"):
        if alpha is None or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Dirichlet alpha must be finite and positive")

    rng = np.random.default_rng(seed)
    if kind == "iid_random":
        # Existing Stage 2 IID snapshots use these exact permutations and slices.
        partitions = list(np.array_split(rng.permutation(labels.size), num_clients))
    elif kind in ("joint_skew", "dirichlet"):
        partitions = _dirichlet_partitions(labels, num_clients, alpha, rng)
    else:
        by_class = [np.flatnonzero(labels == label) for label in np.unique(labels)]
        class_sizes = np.array([indices.size for indices in by_class])
        if kind == "iid":
            allocation = _balanced_class_allocation(class_sizes, num_clients, rng)
        elif kind == "label_skew":
            allocation = _label_skew_allocation(class_sizes, num_clients, alpha, rng)
        else:
            sizes = _quantity_targets(labels.size, num_clients, client_weights)
            allocation = _constrained_class_allocation(class_sizes, sizes, rng)
        shards: list[list[Indices]] = [[] for _ in range(num_clients)]
        for indices, counts in zip(by_class, allocation.T):
            for client, shard in zip(shards, np.split(rng.permutation(indices), np.cumsum(counts)[:-1])):
                client.append(shard)
        partitions = [rng.permutation(np.concatenate(client)) for client in shards]

    validate_partition(partitions, labels.size)
    return partitions


def _balanced_class_allocation(
    class_sizes: Indices, num_clients: int, rng: np.random.Generator
) -> Indices:
    """Round-robin class remainders so each class and client size differs by at most one."""
    allocation = np.tile(class_sizes // num_clients, (num_clients, 1))
    client_order = rng.permutation(num_clients)
    cursor = 0
    for label, extra in enumerate(class_sizes % num_clients):
        recipients = client_order[(cursor + np.arange(extra)) % num_clients]
        allocation[recipients, label] += 1
        cursor = (cursor + extra) % num_clients
    return allocation


def _allocate_with_caps(size: int, weights: NDArray, capacity: Indices) -> Indices:
    """Use largest remainders after redistributing quotas from saturated clients."""
    remaining = capacity.copy()
    assigned = np.zeros_like(remaining)
    while size:
        clients = np.flatnonzero(remaining)
        active_weights = weights[clients]
        scale = active_weights.max()
        # All remaining Dirichlet weights may round to zero at extreme concentrations.
        scaled = active_weights / scale if scale > 0 else np.ones(clients.size)
        quotas = size * (scaled / scaled.sum())
        saturated = quotas >= remaining[clients]
        if saturated.any():
            full = clients[saturated]
            assigned[full] = remaining[full]
            size -= int(assigned[full].sum())
            remaining[full] = 0
            continue

        whole = np.floor(quotas).astype(np.int64)
        order = np.argsort(-(quotas - whole), kind="stable")
        whole[order[:size - int(whole.sum())]] += 1
        assigned[clients] = whole
        break
    return assigned


def _constrained_class_allocation(
    class_sizes: Indices, targets: Indices, rng: np.random.Generator, alpha: float | None = None
) -> Indices:
    """Fill fixed client capacities with class-specific or proportional weights."""
    remaining = targets.copy()
    allocation = np.zeros((targets.size, class_sizes.size), dtype=np.int64)
    concentration = np.full(targets.size, alpha) if alpha is not None else None
    # Randomize class order so the same classes do not always see partially filled clients.
    for label in rng.permutation(class_sizes.size):
        weights = remaining if concentration is None else rng.dirichlet(concentration)
        counts = _allocate_with_caps(int(class_sizes[label]), weights, remaining)
        allocation[:, label] = counts
        remaining -= counts
    return allocation


def _label_skew_allocation(
    class_sizes: Indices, num_clients: int, alpha: float, rng: np.random.Generator
) -> Indices:
    total = int(class_sizes.sum())
    if num_clients < 2 or class_sizes.size < 2:
        raise ValueError("Label Skew requires at least two clients and two observed classes")
    if total % num_clients:
        raise ValueError("Label Skew requires the sample count to be divisible by the client count")
    targets = np.full(num_clients, total // num_clients, dtype=np.int64)
    for _ in range(1000):
        allocation = _constrained_class_allocation(class_sizes, targets, rng, alpha)
        if np.any(allocation != allocation[0]):
            return allocation
    raise ValueError("Dirichlet draws did not yield distinct client label profiles")


def _quantity_targets(
    total: int, num_clients: int, client_weights: Sequence[float] | None
) -> Indices:
    weights = np.asarray(
        client_weights if client_weights is not None else np.arange(1, num_clients + 1),
        dtype=float,
    )
    if weights.shape != (num_clients,) or not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("Quantity Skew needs one finite positive weight per client")
    if num_clients < 2 or np.ptp(weights) == 0:
        raise ValueError("Quantity Skew requires at least two unequal client weights")
    # Reserve one example per client before proportionally distributing the remainder.
    extra = total - num_clients
    targets = 1 + _allocate_with_caps(extra, weights, np.full(num_clients, extra, dtype=np.int64))
    if np.ptp(targets) == 0:
        raise ValueError("The available samples and weights yield equal client sizes")
    return targets


def _dirichlet_partitions(
    labels: Indices, num_clients: int, alpha: float, rng: np.random.Generator
) -> list[Indices]:
    by_class = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    concentration = np.full(num_clients, alpha)
    # Reject draws with an empty client while preserving the unequal sizes of accepted draws.
    for _ in range(1000):
        shards: list[list[Indices]] = [[] for _ in range(num_clients)]
        for indices in by_class:
            proportions = rng.dirichlet(concentration)
            counts = rng.multinomial(indices.size, proportions)
            cutoffs = np.cumsum(counts)[:-1]
            for client_id, shard in enumerate(np.split(rng.permutation(indices), cutoffs)):
                shards[client_id].append(shard)
        partitions = [np.concatenate(shard) for shard in shards]
        if all(indices.size > 0 for indices in partitions):
            return partitions
    raise ValueError("No nonempty Dirichlet partition after 1000 draws")


def stratified_sample(labels: ArrayLike, size: int, rng: np.random.Generator) -> Indices:
    """Sample an exact number of indices with proportional class quotas."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or not 1 <= size <= labels.size:
        raise ValueError("Subset size must be between one and the number of labels")
    if size == labels.size:
        return np.arange(labels.size, dtype=np.int64)

    classes, counts = np.unique(labels, return_counts=True)
    quotas = counts * (size / labels.size)
    allocation = np.floor(quotas).astype(np.int64)
    order = np.argsort(-(quotas - allocation), kind="stable")
    allocation[order[: size - int(allocation.sum())]] += 1
    sampled = [
        rng.choice(np.flatnonzero(labels == label), count, replace=False)
        for label, count in zip(classes, allocation)
    ]
    return np.sort(np.concatenate(sampled))


def class_counts(labels: ArrayLike, num_classes: int) -> Indices:
    """Return one count per class, including classes absent from the input."""
    labels = np.asarray(labels)
    if not np.all((0 <= labels) & (labels < num_classes)):
        raise ValueError("A label falls outside the configured classes")
    return np.bincount(labels, minlength=num_classes)
