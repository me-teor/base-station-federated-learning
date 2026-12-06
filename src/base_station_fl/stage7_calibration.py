"""Stage 7A data manifests and synchronized local cost measurements."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import math
import os
from pathlib import Path
import platform
from statistics import mean
from time import perf_counter

import numpy as np
import torch
import torchvision
import yaml
from torch import nn
from torch.utils.data import Subset

from .candidate_experiment import _json, _read_csv, _tensor_data, _write_tables
from .clients.monitoring import ComponentTimer, PathLoss, boundary_loss, fixed_subset_indices, synchronize, timed
from .data.dataset import _open_official_train
from .data.partition import partition_clients, stratified_sample
from .experiment import _git_metadata, _hash_state
from .models.resnet18 import cifar_resnet18
from .monitoring_diagnostic import _loader, _shared_epoch_orders
from .simulator.computation import ComputeProfile, Workload
from .utils.reproducibility import seed_everything


def _dataset(path):
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    return _open_official_train(Path(path), False, transform)


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _archive(path, arrays):
    with path.open("xb") as out:
        np.savez_compressed(out, **arrays)
    return _digest(path)


def _plan(root, dataset, config):
    seeds, spec = config["seeds"], config["data"]
    development = seeds["calibration_development"]
    audit, pilot, formal = seeds["calibration_audit"], seeds["pilot"], seeds["reserved_formal"]
    roles = [*development, *audit, pilot, *formal]
    if len(roles) != len(set(roles)):
        raise ValueError("Calibration, audit, pilot and formal seed roles must be disjoint")
    labels = np.asarray(dataset.targets)
    n, per = spec["client_count"], spec["samples_per_client"]
    take = n * per
    rng = np.random.default_rng(spec["partition_seed"])
    available = np.arange(len(labels))

    def draw(size):
        nonlocal available
        selected = available[stratified_sample(labels[available], size, rng)]
        available = np.setdiff1d(available, selected)
        return selected

    calibration = {f"seed_{seed}": draw(per) for seed in [*development, *audit]}
    pilot_train, pilot_val = draw(take), draw(spec["validation_samples"])
    validation_pool = draw(spec["formal_validation_pool"])
    train_pool = available
    records = []
    split = root / "indices"
    split.mkdir()
    for role, file, arrays in (
        ("calibration", "calibration.npz", calibration),
        ("reserved_formal_pools", "formal_pools.npz", {"train_pool": train_pool, "validation_pool": validation_pool}),
    ):
        path = split / file
        records.append({"role": role, "file": path.name, "sha256": _archive(path, arrays)})
    for seed in [pilot, *formal]:
        local_rng = np.random.default_rng(seed)
        train = pilot_train if seed == pilot else train_pool[stratified_sample(labels[train_pool], take, local_rng)]
        val = pilot_val if seed == pilot else validation_pool[stratified_sample(labels[validation_pool], spec["validation_samples"], local_rng)]
        for partition in (("iid",) if seed == pilot else ("iid", "label_skew")):
            alpha = spec["label_skew_alpha"] if partition == "label_skew" else None
            shards = partition_clients(labels[train], n, kind=partition, seed=seed, alpha=alpha)
            val_shards = partition_clients(labels[val], n, kind=partition, seed=seed + 1, alpha=alpha)
            arrays = {"train": train, "validation": val,
                      **{f"train_{i}": train[part] for i, part in enumerate(shards)},
                      **{f"validation_{i}": val[part] for i, part in enumerate(val_shards)}}
            if any(len(arrays[f"train_{i}"]) != per for i in range(n)):
                raise ValueError("Both partition schemes require equal per-client training counts")
            path = split / f"seed-{seed}-{partition}.npz"
            records.append({"role": "pilot" if seed == pilot else "formal_indices_only", "seed": seed,
                            "partition": partition, "file": path.name, "sha256": _archive(path, arrays)})
    _json(split / "manifest.json", {"train_source": "CIFAR-10 official train", "roles": seeds, "files": records})
    return calibration


def _training_epoch(model, optimizer, loader, device, observe):
    model.train()
    forward, sgd, accumulation = (ComponentTimer(device) for _ in range(3))
    track = PathLoss(device) if observe else None
    batches = examples = 0
    load_seconds = enqueue_seconds = 0.0
    synchronize(device)
    start = perf_counter()
    load_start = perf_counter()
    iterator = iter(loader)
    load_seconds += perf_counter() - load_start
    valid = torch.ones((), dtype=torch.bool, device=device)
    while True:
        load_start = perf_counter()
        sample = next(iterator, None)
        load_seconds += perf_counter() - load_start
        if sample is None:
            break
        images, targets = (x.to(device, non_blocking=True) for x in sample)

        def step():
            optimizer.zero_grad(set_to_none=True)
            loss = forward.call(lambda: nn.functional.cross_entropy(model(images), targets))
            valid.logical_and_(loss.detach().isfinite())
            loss.backward()
            optimizer.step()
            return loss

        loss = sgd.call(step)
        if track is not None:
            tic = perf_counter()
            accumulation.call(lambda: track.add(loss, targets.numel()))
            enqueue_seconds += perf_counter() - tic
        examples += targets.numel()
        batches += 1
    synchronize(device)
    epoch_wall = perf_counter() - start
    if not bool(valid.item()):
        raise ValueError("Nonfinite training loss in the local calibration")
    read_seconds = 0.0
    if track is not None:
        _, read_seconds = timed(device, track.value)
    return {"sgd_steps": batches, "examples": examples, "sgd_device_seconds": sgd.elapsed(),
            "training_epoch_wall_seconds": epoch_wall, "training_data_load_seconds": load_seconds,
            "training_forward_loss_device_seconds": forward.elapsed(), "monitor_wall_seconds": read_seconds,
            "monitor_data_load_seconds": 0.0, "monitor_forward_loss_device_seconds": 0.0,
            "monitor_forward_calls": 0, "monitor_cpu_enqueue_seconds": enqueue_seconds,
            "monitor_accumulation_device_seconds": accumulation.elapsed()}


def _boundary(model, loader, device):
    observed, elapsed = timed(device, lambda: boundary_loss(model, loader, device, instrument_components=True))
    return {"monitor_wall_seconds": elapsed, "monitor_data_load_seconds": observed.data_load_seconds,
            "monitor_forward_loss_device_seconds": observed.forward_loss_seconds,
            "monitor_forward_calls": observed.forward_calls}


def _retime(model, initial, training, base_loader, monitors, mode, device):
    model.load_state_dict(initial)
    synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    local_start = perf_counter()
    optimizer = torch.optim.SGD(model.parameters(), lr=training["learning_rate"],
                                momentum=training["momentum"], weight_decay=training["weight_decay"])
    initial_cost = _boundary(model, monitors[mode], device) if mode in monitors else {}
    initial_wall = perf_counter() - local_start
    marks = [{"epoch": 0, "elapsed_local_wall_seconds": initial_wall, **initial_cost}]
    del initial_cost
    for k, loader in enumerate(base_loader, 1):
        epoch = _training_epoch(model, optimizer, loader, device, mode == "MB")
        if mode in monitors:
            epoch.update(_boundary(model, monitors[mode], device))
        marks.append({"epoch": k, "elapsed_local_wall_seconds": perf_counter() - local_start, **epoch})
    peak = torch.cuda.max_memory_allocated(device)
    return marks, _hash_state(model.state_dict()), peak


def _bench_role(root, dataset, ids, seed, role, config, device):
    spec, training = config["calibration"], config["training"]
    seed_everything(seed, seed_torch=True, deterministic_torch=True)
    shard = _tensor_data(Subset(dataset, ids.tolist()))
    model = cifar_resnet18().to(device)
    initial = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    init_digest = _hash_state(initial)
    subset = fixed_subset_indices(len(shard), spec["subset_samples"], 1.0, seed)
    with (root / f"monitor-subset-s{seed}.npy").open("xb") as output:
        np.save(output, ids[list(subset)])
    monitor = {"MF": _loader(shard, training["batch_size"], device),
               "MS": _loader(Subset(shard, subset), training["batch_size"], device)}
    raw, prefixes = [], []
    modes = tuple(spec["modes"])
    for rep in range(-spec["warmup_repeats"], spec["measured_repeats"]):
        batch_orders = _shared_epoch_orders(len(shard), training["max_epochs"], seed)
        loaders = [_loader(Subset(shard, order), training["batch_size"], device) for order in batch_orders]
        order_digest = sha256(np.asarray(batch_orders, dtype="<i8").tobytes()).hexdigest()
        order = rep % len(modes)
        final_digests = set()
        for mode in modes[order:] + modes[:order]:
            marks, final_digest, peak = _retime(model, initial, training, loaders, monitor, mode, device)
            final_digests.add(final_digest)
            if rep < 0:
                continue
            scope = {"role": role, "seed": seed, "repeat": rep, "mode": mode,
                     "initial_sha256": init_digest, "order_sha256": order_digest, "final_sha256": final_digest,
                     "peak_gpu_allocated_bytes": peak}
            for mark in marks:
                raw.append({**scope, **mark})
                k = mark["epoch"]
                if k:
                    point = marks[:k + 1]
                    total = lambda key: math.fsum(r.get(key, 0.0) for r in point)
                    exclusive = total("monitor_wall_seconds")
                    gpu = total("monitor_accumulation_device_seconds")
                    prefixes.append({**scope, "epoch": k, "requested_endpoint": k in spec["epoch_endpoints"],
                                     "sgd_steps": int(total("sgd_steps")), "examples": int(total("examples")),
                                     "sgd_device_seconds": total("sgd_device_seconds"),
                                     "training_epoch_wall_seconds": total("training_epoch_wall_seconds"),
                                     "training_data_load_seconds": total("training_data_load_seconds"),
                                     "training_forward_loss_device_seconds": total("training_forward_loss_device_seconds"),
                                     "monitor_exclusive_wall_seconds": exclusive, "monitor_data_load_seconds": total("monitor_data_load_seconds"),
                                     "monitor_forward_loss_device_seconds": total("monitor_forward_loss_device_seconds"),
                                     "monitor_forward_calls": int(total("monitor_forward_calls")),
                                     "monitor_cpu_enqueue_seconds": total("monitor_cpu_enqueue_seconds"),
                                     "monitor_accumulation_device_seconds": gpu, "monitor_reference_service_seconds": exclusive + gpu,
                                     "local_total_wall_seconds": mark["elapsed_local_wall_seconds"]})
        if len(final_digests) != 1:
            raise RuntimeError(f"Monitors changed the paired trajectory at seed {seed}, repeat {rep}")
        print(f"calibration {role} seed={seed} repeat={rep} paired models matched", flush=True)
    _write_tables(root, {f"epoch_timing_s{seed}": raw, f"prefix_timing_s{seed}": prefixes})
    return prefixes

def summarize_costs(root, measurements, config):
    """Fit a monotone development envelope and score held-out audit repeats."""
    settings = config["calibration"]
    development = [r for r in measurements if r["role"] == "development"]
    audit = [r for r in measurements if r["role"] == "audit"]
    old = {(r["mode"], r["tier"], int(r["epoch"])): float(r["monitor_budget_upper_seconds"])
           for r in _read_csv(settings["old_curve"])}
    curves, outcomes, rates = [], [], []
    for mode in settings["modes"]:
        for tier, speed in settings["speed_multipliers"].items():
            profile = ComputeProfile(1.0, speed)
            upper = 0.0
            for k in range(1, config["training"]["max_epochs"] + 1):
                fit = [r["monitor_reference_service_seconds"] for r in development if (r["mode"], r["epoch"]) == (mode, k)]
                physical = float(np.quantile(fit, settings["tail_quantile"], method="higher")) * settings["safety_multiplier"]
                upper = max(upper, profile.estimate(Workload(0, physical))[1])
                previous = old.get((mode, tier, k))
                curves.append({"mode": mode, "tier": tier, "speed_multiplier": speed, "epoch": k,
                               "monitor_budget_upper_seconds": upper, "previous_320_sample_upper_seconds": previous,
                               "development_repeats": len(fit), "monitor_cost_status": "preliminary"})
                for budget, limit in [("previous_320", previous),
                                      *((f"new_{scale:g}x", upper * scale) for scale in settings["budget_scales"])]:
                    if limit is None:
                        continue
                    sample = [r for r in audit if (r["mode"], r["epoch"]) == (mode, k)]
                    underestimated = 0
                    for r in sample:
                        actual = profile.estimate(Workload(0, r["monitor_reference_service_seconds"]))[1]
                        under = actual > limit
                        underestimated += under
                        outcomes.append({"mode": mode, "tier": tier, "epoch": k, "budget": budget, "seed": r["seed"],
                                         "repeat": r["repeat"], "bound_seconds": limit, "modeled_service_seconds": actual,
                                         "physical_exclusive_wall_seconds": r["monitor_exclusive_wall_seconds"],
                                         "physical_accumulation_cuda_seconds": r["monitor_accumulation_device_seconds"],
                                         "underestimated": under, "excess_seconds": max(0, actual - limit),
                                         "monitor_cost_status": "preliminary"})
                    rates.append({"mode": mode, "tier": tier, "epoch": k, "budget": budget,
                                  "audited_prefixes": len(sample), "independent_audit_seeds": len({r["seed"] for r in sample}),
                                  "underestimated_prefixes": underestimated, "underestimation_rate": underestimated / len(sample),
                                  "monitor_cost_status": "preliminary"})
    _write_tables(root, {"monitor_cost_calibration": curves, "monitor_audit": outcomes, "monitor_audit_rates": rates})
    return curves


def run(config_path, root):
    config = yaml.safe_load(config_path.read_bytes())
    training = config["training"]
    if training["device"] != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Stage 7A calibration requires the registered CUDA device")
    if "RTX 4060 Laptop GPU" not in torch.cuda.get_device_name():
        raise RuntimeError("Unexpected calibration device")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(training["cpu_threads"])
    root.mkdir(parents=True, exist_ok=False)
    (root / "calibration.yaml").write_bytes(config_path.read_bytes())
    metadata = {**_git_metadata(), "platform": platform.platform(), "python": platform.python_version(),
                "torch": str(torch.__version__), "torchvision": torchvision.__version__,
                "gpu": torch.cuda.get_device_name(), "calibration_config_sha256": _digest(config_path),
                "official_test_used": False, "formal_training_started": False,
                "monitor_cost_status": "preliminary"}
    began = perf_counter()
    try:
        data = _dataset(config["data"]["root"])
        calibration_indices = _plan(root, data, config)
        active = []
        for role, option in (("development", "calibration_development"), ("audit", "calibration_audit")):
            for seed in config["seeds"][option]:
                active.extend(_bench_role(root, data, calibration_indices[f"seed_{seed}"], seed, role, config, torch.device("cuda")))
        summarize_costs(root, active, config)
        reference = [r for r in active if r["mode"] == "M0" and r["epoch"] == 1 and r["role"] == "development"]
        _json(root / "compute_reference.json",
              {"reference_seconds_per_step": mean(r["training_epoch_wall_seconds"] / r["sgd_steps"] for r in reference),
               "mean_single_epoch_wall_seconds": mean(r["training_epoch_wall_seconds"] for r in reference),
               "development_epoch_repeats": len(reference), "actual_device": metadata["gpu"],
               "compute_tier_status": "scaled_simulation", "source": "synchronized M0 training epoch wall divided by actual steps"})
    except Exception as exc:
        _json(root / "calibration_metadata.json", {**metadata, "status": "failed", "error": str(exc), "wall_seconds": perf_counter() - began})
        raise
    _json(root / "calibration_metadata.json", {**metadata, "status": "completed", "wall_seconds": perf_counter() - began,
                                               "monitor_curve_sha256": _digest(root / "monitor_cost_calibration.csv"),
                                               "index_manifest_sha256": _digest(root / "indices" / "manifest.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
