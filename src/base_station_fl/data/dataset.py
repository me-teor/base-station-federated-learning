"""Official CIFAR-10 splits and an explicit synthetic test dataset."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Subset, TensorDataset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from .partition import Indices, stratified_sample

NUM_CLASSES = 10
CIFAR10_TRAIN_COUNT = 50_000
CIFAR10_VAL_COUNT = 5_000
CIFAR10_TEST_COUNT = 10_000


class DatasetUnavailable(RuntimeError):
    """The official data are missing, corrupted, or could not be downloaded."""


@dataclass(frozen=True)
class DatasetBundle:
    """Per-run train/validation views and their IDs in the source dataset."""

    train: Dataset
    validation: Dataset
    test: Dataset | None
    train_labels: Indices
    train_ids: Indices
    validation_ids: Indices
    train_pool_size: int
    validation_pool_size: int


def _open_official_train(root: Path, download: bool, transform: Any) -> CIFAR10:
    try:
        return CIFAR10(root=root, train=True, download=False, transform=transform)
    except RuntimeError as exc:
        if not download or "Dataset not found or corrupted" not in str(exc):
            raise DatasetUnavailable(f"CIFAR-10 at {root}: {exc}") from exc

    # torchvision verifies the archive checksum and reuses a valid local archive.
    try:
        return CIFAR10(root=root, train=True, download=True, transform=transform)
    except (OSError, RuntimeError, ValueError) as exc:
        raise DatasetUnavailable(f"CIFAR-10 download at {root} failed: {exc}") from exc


def load_cifar10(
    root: Path, *, seed: int, download: bool = False,
    train_subset: int | None = None, validation_subset: int | None = None, include_test: bool = True,
) -> DatasetBundle:
    """Split the official training set by class and optionally load the official test set."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    official_train = _open_official_train(root, download, transform)
    official_test = CIFAR10(root=root, train=False, download=False, transform=transform) if include_test else None
    if len(official_train) != CIFAR10_TRAIN_COUNT or (
        official_test is not None and len(official_test) != CIFAR10_TEST_COUNT
    ):
        raise ValueError("Unexpected official CIFAR-10 split sizes")

    labels = np.asarray(official_train.targets, dtype=np.int64)
    validation_pool = stratified_sample(labels, CIFAR10_VAL_COUNT, np.random.default_rng(seed))
    train_mask = np.ones(labels.size, dtype=bool)
    train_mask[validation_pool] = False
    train_pool = np.flatnonzero(train_mask)
    subset_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    train_ids = train_pool
    if train_subset is not None:
        train_ids = train_pool[stratified_sample(labels[train_pool], train_subset, subset_rng)]
    validation_ids = validation_pool
    if validation_subset is not None:
        chosen = stratified_sample(labels[validation_pool], validation_subset, subset_rng)
        validation_ids = validation_pool[chosen]

    return DatasetBundle(
        train=Subset(official_train, train_ids.tolist()),
        validation=Subset(official_train, validation_ids.tolist()),
        test=official_test,
        train_labels=labels[train_ids],
        train_ids=train_ids,
        validation_ids=validation_ids,
        train_pool_size=train_pool.size,
        validation_pool_size=validation_pool.size,
    )


def make_synthetic(seed: int, train_size: int, validation_size: int) -> DatasetBundle:
    """Make independent random images for software checks, separate from CIFAR-10."""
    total = train_size + validation_size
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(total, 3, 32, 32, generator=generator)
    labels = torch.arange(total) % NUM_CLASSES
    return DatasetBundle(
        train=TensorDataset(images[:train_size], labels[:train_size]),
        validation=TensorDataset(images[train_size:], labels[train_size:]),
        test=None,
        train_labels=labels[:train_size].numpy(),
        train_ids=np.arange(train_size),
        validation_ids=np.arange(train_size, total),
        train_pool_size=train_size,
        validation_pool_size=validation_size,
    )
