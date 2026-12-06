"""Shared seed setup for Python and optional machine learning libraries."""

import random


def seed_everything(
    seed: int,
    *,
    seed_numpy: bool = False,
    seed_torch: bool = False,
    deterministic_torch: bool = False,
) -> None:
    """Seed global RNGs without importing optional dependencies unless requested.

    Set CUDA deterministic environment variables before starting the process
    when using deterministic mode with CUDA. Data-loader workers need their own
    seeded generator and initialization when enabled in later stages.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if deterministic_torch and not seed_torch:
        raise ValueError("deterministic_torch requires seed_torch")

    random.seed(seed)
    if seed_numpy:
        import numpy as np

        np.random.seed(seed)
    if seed_torch:
        import torch

        torch.manual_seed(seed)
        # Deterministic mode raises for operations without deterministic kernels.
        torch.use_deterministic_algorithms(deterministic_torch)
        torch.backends.cudnn.benchmark = False
