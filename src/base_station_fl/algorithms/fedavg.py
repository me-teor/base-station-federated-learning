"""Sample-weighted FedAvg on model parameters and buffers."""

from collections.abc import Iterable, Mapping

import torch


def aggregate_fedavg(
    updates: Iterable[tuple[Mapping[str, torch.Tensor], int]],
) -> dict[str, torch.Tensor]:
    """Compute sum_i(n_i * w_i) / sum_i(n_i) while streaming client updates.

    Floating parameters and buffers use at least float32 for accumulation.
    BatchNorm counters retain the elementwise maximum. Any other nonfloating
    buffer must agree across clients until an explicit aggregation policy exists.
    """
    averaged: dict[str, torch.Tensor] = {}
    dtypes: dict[str, torch.dtype] = {}
    total_samples = 0
    for state, num_samples in updates:
        if type(num_samples) is not int or num_samples < 1 or not state:
            raise ValueError("Each FedAvg update needs a nonempty state and positive sample count")
        if total_samples == 0:
            dtypes = {key: value.dtype for key, value in state.items()}
            for key, value in state.items():
                if value.is_floating_point():
                    dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
                    averaged[key] = torch.zeros_like(value, dtype=dtype)
                else:
                    averaged[key] = value.detach().clone()
        if state.keys() != averaged.keys():
            raise ValueError("FedAvg state keys differ between clients")

        for key, value in state.items():
            acc = averaged[key]
            if value.shape != acc.shape or value.dtype != dtypes[key] or value.device != acc.device:
                raise ValueError(f"Incompatible FedAvg tensors for {key}")
            if value.is_floating_point():
                acc.add_(value.detach().to(dtype=acc.dtype), alpha=num_samples)
            elif key.rsplit(".", 1)[-1] == "num_batches_tracked":
                torch.maximum(acc, value, out=acc)
            elif not torch.equal(acc, value):
                raise ValueError(f"Nonfloating FedAvg buffer has no merge policy: {key}")
        total_samples += num_samples

    if total_samples == 0:
        raise ValueError("FedAvg requires at least one client update")
    for key, value in averaged.items():
        if value.is_floating_point():
            averaged[key] = value.div_(total_samples).to(dtypes[key])
    return averaged
