"""Capture RNG sources for quiescent opportunity boundaries."""

from collections.abc import Mapping
from copy import deepcopy
import os
import random

import numpy as np
import torch


def _runtime(include_cuda: bool) -> dict:
    devices = []
    if include_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA RNG capture requested with no CUDA device")
        for index in range(torch.cuda.device_count()):
            torch.cuda.synchronize(index)
            devices.append((torch.cuda.get_device_name(index), torch.cuda.get_device_capability(index)))
    return {
        "devices": devices, "torch": str(torch.__version__), "numpy": np.__version__,
        "cuda_build": torch.version.cuda, "num_threads": torch.get_num_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "environment": {key: os.environ.get(key) for key in
                        ("CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "PYTHONHASHSEED")},
    }


def capture_rng(
    *, include_cuda: bool, stream_manifest: Mapping,
    python_streams: Mapping[str, random.Random], numpy_streams: Mapping[str, np.random.Generator],
    torch_streams: Mapping[str, torch.Generator],
) -> dict:
    """Capture default streams and all explicitly supplied generator owners.

    The run adapter declares the next opportunity and its sampler recipe in
    stream_manifest. Do not snapshot live iterators, worker queues or mid-batch
    CUDA kernels. Keep the RNG envelope beside model and scheduler state.
    """
    runtime = _runtime(include_cuda)
    return {
        "runtime": runtime, "include_cuda": include_cuda, "stream_manifest": deepcopy(dict(stream_manifest)),
        "python": random.getstate(), "numpy_legacy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "cuda_all": [state.cpu().clone() for state in torch.cuda.get_rng_state_all()] if include_cuda else [],
        "python_streams": {name: gen.getstate() for name, gen in python_streams.items()},
        "numpy_streams": {name: deepcopy(gen.bit_generator.state) for name, gen in numpy_streams.items()},
        "torch_streams": {name: (str(gen.device), gen.get_state().cpu().clone()) for name, gen in torch_streams.items()},
    }


def restore_rng(
    snapshot: Mapping, *, stream_manifest: Mapping, python_streams: Mapping[str, random.Random],
    numpy_streams: Mapping[str, np.random.Generator], torch_streams: Mapping[str, torch.Generator],
) -> None:
    """Restore trusted checkpoint RNGs after constructing the run objects."""
    if snapshot["stream_manifest"] != dict(stream_manifest):
        raise ValueError("RNG sampler manifest differs")
    current_runtime = _runtime(snapshot["include_cuda"])
    mismatches = sorted(key for key, value in current_runtime.items() if snapshot["runtime"].get(key) != value)
    if mismatches:
        raise ValueError("RNG runtime differs: " + ", ".join(mismatches))
    named = (("python_streams", python_streams), ("numpy_streams", numpy_streams), ("torch_streams", torch_streams))
    if any(snapshot[key].keys() != streams.keys() for key, streams in named):
        raise ValueError("RNG generator registry differs")
    if (any(snapshot["numpy_streams"][name]["bit_generator"] != gen.bit_generator.__class__.__name__
            for name, gen in numpy_streams.items())
            or any(snapshot["torch_streams"][name][0] != str(gen.device) for name, gen in torch_streams.items())):
        raise ValueError("RNG generator type or device differs")
    if len(snapshot["cuda_all"]) != len(snapshot["runtime"]["devices"]):
        raise ValueError("CUDA RNG state count differs")
    random.setstate(snapshot["python"])
    np.random.set_state(snapshot["numpy_legacy"])
    torch.set_rng_state(snapshot["torch_cpu"])
    if snapshot["include_cuda"]:
        torch.cuda.set_rng_state_all(snapshot["cuda_all"])
    for name, gen in python_streams.items():
        gen.setstate(snapshot["python_streams"][name])
    for name, gen in numpy_streams.items():
        gen.bit_generator.state = deepcopy(snapshot["numpy_streams"][name])
    for name, gen in torch_streams.items():
        gen.set_state(snapshot["torch_streams"][name][1])
