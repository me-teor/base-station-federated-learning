"""Full-model payload measurement and independent directional links."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True)
class ModelPayload:
    parameter_bytes: int
    floating_buffer_bytes: int
    integer_buffer_bytes: int
    total_bytes: int


def measure_model_payload(model: "nn.Module") -> ModelPayload:
    """Measure dense state_dict tensors using their actual shapes and dtypes."""
    import torch

    parameters = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    parameter_bytes = floating_buffer_bytes = integer_buffer_bytes = 0
    for name, tensor in model.state_dict().items():
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.is_quantized:
            raise ValueError(f"Full dense model transfer cannot encode state entry {name!r}")
        size = tensor.numel() * tensor.element_size()
        if name in parameters:
            parameter_bytes += size
        elif name in buffers and tensor.is_floating_point():
            floating_buffer_bytes += size
        elif name in buffers and not tensor.is_complex():
            # Integer and boolean persistent buffers are transmitted in their native dtype.
            integer_buffer_bytes += size
        else:
            raise ValueError(f"Cannot classify state entry {name!r} for model transfer")
    total = parameter_bytes + floating_buffer_bytes + integer_buffer_bytes
    validate_payload_bytes(total)
    return ModelPayload(parameter_bytes, floating_buffer_bytes, integer_buffer_bytes, total)


def validate_payload_bytes(payload_bytes: int) -> None:
    if type(payload_bytes) is not int or payload_bytes <= 0:
        raise ValueError("Model payload must be a positive integer byte count")


def _validate_rate(rate_mbps: float) -> None:
    if type(rate_mbps) not in (int, float) or not isfinite(rate_mbps) or rate_mbps <= 0:
        raise ValueError("Link rate must be a finite, positive Mbps value")


def transfer_seconds(payload_bytes: int, rate_mbps: float) -> float:
    """Compute 8M/R in seconds using the decimal Mbps definition."""
    validate_payload_bytes(payload_bytes)
    _validate_rate(rate_mbps)
    seconds = (payload_bytes * 8 / 1_000_000) / rate_mbps
    if not isfinite(seconds):
        raise ValueError("Transfer duration must be finite")
    return seconds


@dataclass(frozen=True)
class Transfer:
    success: bool
    seconds: float
    payload_bytes: int


@dataclass(frozen=True)
class Link:
    """A client's independent bidirectional link, fixed within one round."""

    uplink_mbps: float
    downlink_mbps: float
    fixed_latency_seconds: float = 0.0
    failure_timeout_seconds: float = 0.0
    uplink_available: bool = True
    downlink_available: bool = True

    def __post_init__(self) -> None:
        _validate_rate(self.uplink_mbps)
        _validate_rate(self.downlink_mbps)
        for value in (self.fixed_latency_seconds, self.failure_timeout_seconds):
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError("Link latency and failure timeout must be finite and nonnegative")
        if type(self.uplink_available) is not bool or type(self.downlink_available) is not bool:
            raise ValueError("Link availability must be boolean")

    def download(self, payload_bytes: int) -> Transfer:
        return self._transfer(payload_bytes, self.downlink_mbps, self.downlink_available)

    def upload(self, payload_bytes: int) -> Transfer:
        return self._transfer(payload_bytes, self.uplink_mbps, self.uplink_available)

    def _transfer(self, payload_bytes: int, rate_mbps: float, available: bool) -> Transfer:
        validate_payload_bytes(payload_bytes)
        if not available:
            return Transfer(False, self.failure_timeout_seconds, 0)
        seconds = self.fixed_latency_seconds + transfer_seconds(payload_bytes, rate_mbps)
        if not isfinite(seconds):
            raise ValueError("Latency-adjusted transfer duration must be finite")
        return Transfer(True, seconds, payload_bytes)
