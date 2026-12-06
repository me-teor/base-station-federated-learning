"""FedNova for fixed-learning-rate SGD without momentum.

Wang et al. (NeurIPS 2020), Section 5, the vanilla SGD specialization of Eq. (12).
"""

from collections.abc import Iterable, Iterator, Mapping, Set
from dataclasses import dataclass

import torch

from .fedavg import aggregate_fedavg


@dataclass(frozen=True)
class NovaUpdate:
    state: Mapping[str, torch.Tensor]
    num_samples: int
    local_steps: int


@dataclass(frozen=True)
class NovaAggregation:
    state: dict[str, torch.Tensor]
    effective_steps: float


def _check_finite(state: Mapping[str, torch.Tensor], context: str) -> None:
    """Validate floating tensors with one synchronization per device."""
    checks: dict[torch.device, list[tuple[str, torch.Tensor]]] = {}
    for key, value in state.items():
        if value.is_floating_point() or value.is_complex():
            checks.setdefault(value.device, []).append((key, torch.isfinite(value).all()))
    for flags in checks.values():
        valid = torch.stack([flag for _, flag in flags]).tolist()
        for (key, _), finite in zip(flags, valid):
            if not finite:
                raise ValueError(f"{context} has non-finite values in {key}")


def aggregate_fednova(
    global_state: Mapping[str, torch.Tensor],
    updates: Iterable[NovaUpdate],
    *,
    trainable_names: Set[str],
    buffer_names: Set[str],
) -> NovaAggregation:
    """Apply sample-weighted normalized deltas and preserve state_dict semantics.

    Trainable tensors use the FedNova step factor. Buffers use the existing
    FedAvg policy. Remaining entries are frozen parameters and must stay fixed.
    """
    keys = global_state.keys()
    if not trainable_names or trainable_names & buffer_names or (trainable_names | buffer_names) - keys:
        raise ValueError("FedNova requires distinct known trainable parameter and buffer names")
    for key, tensor in global_state.items():
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"FedNova global entry {key} must be a tensor")
        if key in trainable_names and not tensor.is_floating_point():
            raise ValueError(f"FedNova trainable parameter {key} must be floating point")
    _check_finite(global_state, "FedNova global state")
    total_samples = 0
    weighted_steps = 0

    def normalized_updates() -> Iterator[tuple[Mapping[str, torch.Tensor], int]]:
        nonlocal total_samples, weighted_steps
        for client_id, update in enumerate(updates):
            if not isinstance(update, NovaUpdate):
                raise ValueError(f"FedNova client {client_id} update must be a NovaUpdate")
            if type(update.num_samples) is not int or update.num_samples <= 0:
                raise ValueError(f"FedNova client {client_id} must have a positive sample count")
            if type(update.local_steps) is not int or update.local_steps <= 0:
                raise ValueError(f"FedNova client {client_id} must have positive actual SGD steps")
            if not isinstance(update.state, Mapping):
                raise ValueError(f"FedNova client {client_id} state must be a mapping")
            if update.state.keys() != keys:
                missing = sorted(keys - update.state.keys())
                extra = sorted(update.state.keys() - keys)
                raise ValueError(f"FedNova client {client_id} state keys differ: missing={missing}, extra={extra}")

            values = {}
            for key, reference in global_state.items():
                local = update.state[key]
                if not isinstance(local, torch.Tensor):
                    raise ValueError(f"FedNova client {client_id} entry {key} must be a tensor")
                if local.shape != reference.shape:
                    raise ValueError(f"FedNova client {client_id} shape mismatch for {key}")
                if local.dtype != reference.dtype or local.device != reference.device:
                    raise ValueError(f"FedNova client {client_id} dtype or device mismatch for {key}")
                if key in trainable_names:
                    dtype = torch.float64 if reference.dtype == torch.float64 else torch.float32
                    # A shared fixed learning rate is already contained in the local model delta.
                    delta = local.detach().to(dtype) - reference.detach().to(dtype)
                    values[key] = delta.div_(update.local_steps)
                elif key in buffer_names:
                    values[key] = local
                elif not torch.equal(local, reference):
                    raise ValueError(f"FedNova client {client_id} changed frozen parameter {key}")

            _check_finite(values, f"FedNova client {client_id} update")
            total_samples += update.num_samples
            weighted_steps += update.num_samples * update.local_steps
            yield values, update.num_samples

        if total_samples == 0:
            raise ValueError("FedNova requires at least one client update")

    # Streaming sample weighting is shared with FedAvg. Trainable entries in
    # this stream have already been converted from model values to step-normalized deltas.
    averaged = aggregate_fedavg(normalized_updates())
    effective_steps = weighted_steps / total_samples
    state = {}
    for key, reference in global_state.items():
        if key in trainable_names:
            mean_delta = averaged[key]
            state[key] = (
                reference.detach().to(mean_delta.dtype) + effective_steps * mean_delta
            ).to(reference.dtype)
        elif key in buffer_names:
            state[key] = averaged[key]
        else:
            state[key] = reference.detach().clone()

    _check_finite(state, "FedNova aggregated state")
    return NovaAggregation(state, effective_steps)
