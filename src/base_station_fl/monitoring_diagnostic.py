"""Collect fixed CIFAR-10 trajectories and offline monitoring benchmarks."""

import argparse
import json
import os
import platform
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torchvision
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import transforms

from .clients.monitoring import (
    ComponentTimer, PathLoss, boundary_loss, fixed_subset_indices, marginal_decrease, predict_gain,
    squared_drift, synchronize, timed,
)
from .data.dataset import CIFAR10_VAL_COUNT, _open_official_train
from .data.partition import partition_clients, stratified_sample
from .experiment import _git_metadata, _hash_state
from .models.resnet18 import cifar_resnet18
from .monitoring_analysis import calibrate, calibration_summaries, error_rows, error_summaries
from .simulator.computation import ComputeProfile, Workload
from .utils.config import load_config
from .utils.records import CsvRecordWriter
from .utils.reproducibility import seed_everything


MODES = ("M0", "MF", "MB", "MS")


def _loader(dataset, batch_size: int, device: torch.device) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                      pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(0))


def _data(config: dict, roles: list[tuple[str, int]]):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    dataset = _open_official_train(Path(config["cifar10_root"]), False, transform)
    labels = np.asarray(dataset.targets, dtype=np.int64)
    blocked = np.unique(np.concatenate([
        stratified_sample(labels, CIFAR10_VAL_COUNT, np.random.default_rng(seed))
        for seed in config["excluded_server_validation_seeds"]
    ]))
    available = np.setdiff1d(np.arange(labels.size), blocked)
    size = config["clients"] * config["samples_per_client"]
    rng = np.random.default_rng(config["split_seed"])
    shards = {}
    for _, seed in roles:
        selected = available[stratified_sample(labels[available], size, rng)]
        available = np.setdiff1d(available, selected)
        clients = partition_clients(labels[selected], config["clients"], kind="iid", seed=seed)
        shards[seed] = [selected[indices] for indices in clients]
        if any(len(indices) != config["samples_per_client"] for indices in shards[seed]):
            raise RuntimeError("The diagnostic must start from equal-size local shards")
    return dataset, shards, blocked


def _train_epoch(model: nn.Module, optimizer: torch.optim.Optimizer, batches: DataLoader,
                 device: torch.device, *, observe: bool):
    model.train()
    tracker = PathLoss(device) if observe else None
    existing_losses = []
    tracking_cpu = 0.0
    steps = 0
    start = perf_counter()
    for images, targets in batches:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(images), targets)
        loss.backward()
        optimizer.step()
        steps += 1
        if tracker is not None:
            before = perf_counter()
            tracker.add(loss, targets.numel())
            existing_losses.append((loss.detach(), targets.numel()))
            tracking_cpu += perf_counter() - before
    before_read = perf_counter()
    value = tracker.value() if tracker is not None else None
    path_read_seconds = perf_counter() - before_read if tracker is not None else None
    synchronize(device)
    return steps, value, existing_losses, tracking_cpu, path_read_seconds, perf_counter() - start


def _measure(
    mode: str, epoch: int, model: nn.Module, initial_parameters: torch.Tensor,
    device: torch.device, loader: DataLoader | None, path_losses: list,
    losses: dict, drifts: dict, predictor: dict, *, instrument: bool,
) -> dict:
    def observe():
        result = {
            "loss": None, "samples": 0, "additional_forward_calls": 0,
            "data_load_seconds": 0.0, "transfer_enqueue_seconds": 0.0, "forward_loss_device_seconds": 0.0,
            "path_enqueue_cpu_seconds": 0.0, "path_accumulation_device_seconds": 0.0,
            "path_readback_wall_seconds": 0.0, "drift_wall_seconds": 0.0, "predictor_wall_seconds": 0.0,
        }
        if mode == "M0" or (mode == "MB" and epoch == 0):
            return result
        if mode == "MB":
            timer = ComponentTimer(device)

            def accumulate():
                acc = PathLoss(device)
                for value, batch_size in path_losses:
                    acc.add(value, batch_size)
                return acc

            start = perf_counter()
            accumulator = timer.call(accumulate) if instrument else accumulate()
            result["path_enqueue_cpu_seconds"] = perf_counter() - start
            start = perf_counter()
            result["loss"] = accumulator.value()
            result["path_readback_wall_seconds"] = perf_counter() - start
            result["path_accumulation_device_seconds"] = timer.elapsed()
            result["samples"] = accumulator.samples
        else:
            measured = boundary_loss(model, loader, device, instrument_components=instrument)
            result.update(
                loss=measured.loss, samples=measured.samples, additional_forward_calls=measured.forward_calls,
                data_load_seconds=measured.data_load_seconds, transfer_enqueue_seconds=measured.transfer_enqueue_seconds,
                forward_loss_device_seconds=measured.forward_loss_seconds,
            )
        if epoch:
            start = perf_counter()
            drift = squared_drift(model, initial_parameters)
            result["drift_wall_seconds"] = perf_counter() - start
            start = perf_counter()
            predict_gain({**losses, epoch: result["loss"]}, {**drifts, epoch: drift}, epoch, **predictor)
            result["predictor_wall_seconds"] = perf_counter() - start
        return result

    if device.type == "cuda":
        synchronize(device)
        allocated = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    observed, wall = timed(device, observe)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    observed.update(
        operation_wall_seconds=wall, monitor_wall_seconds=wall if mode != "M0" and observed["loss"] is not None else 0.0,
        peak_gpu_allocated_bytes=peak, incremental_peak_gpu_bytes=peak - allocated if peak is not None else None,
    )
    return observed


def _save_state(output: Path, relative: Path, model: nn.Module) -> str:
    # Capture one CPU snapshot at a time, including BN running buffers and integer counters.
    state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    digest = _hash_state(state)
    if relative is not None:
        with (output / relative).open("xb") as stream:
            torch.save(state, stream)
    return digest


def _shared_epoch_orders(size: int, epochs: int, seed: int) -> list[list[int]]:
    generator = torch.Generator().manual_seed(seed)
    return [torch.randperm(size, generator=generator).tolist() for _ in range(epochs)]

def _collect_client(
    *, output: Path, config: dict, model: nn.Module, image_set: TensorDataset,
    role: str, seed: int, client_id: int, profile: ComputeProfile, tier: str,
    device: torch.device, initial_state: dict, initial_digest: str, subset: tuple[int, ...],
) -> tuple[list[dict], list[dict]]:
    train = config["training"]
    monitor = config["monitoring"]
    predictor = monitor["predictor"]
    model.load_state_dict(initial_state)
    optimizer = torch.optim.SGD(model.parameters(), lr=train["learning_rate"], momentum=0, weight_decay=0)
    init_optimizer = deepcopy(optimizer.state_dict())
    initial_parameters = nn.utils.parameters_to_vector(p.detach() for p in model.parameters())
    loaders = {
        "MF": _loader(image_set, monitor["batch_size"], device),
        "MS": _loader(Subset(image_set, subset), monitor["batch_size"], device),
    }
    order = _shared_epoch_orders(len(image_set), train["max_epochs"], seed * 11 + client_id)
    train_loaders = [_loader(Subset(image_set, indices), train["batch_size"], device) for indices in order]
    losses = {mode: {} for mode in MODES}
    drifts = {0: 0.0}
    traces, costs, digests = [], [], []
    steps = 0
    scope = {"role": role, "seed": seed, "client_id": client_id, "tier": tier}

    for k in range(train["max_epochs"] + 1):
        path_loss = path_read = train_wall = order_hash = None
        path_losses = []
        path_cpu = epoch_steps = 0
        state_path = Path("states") / (f"seed-{seed}-initial.pt" if k == 0 else f"seed-{seed}-client-{client_id}-epoch-{k}.pt")
        if k:
            epoch_steps, path_loss, path_losses, path_cpu, path_read, train_wall = _train_epoch(
                model, optimizer, train_loaders[k - 1], device, observe=True,
            )
            steps += epoch_steps
            order_hash = sha256(np.asarray(order[k - 1], dtype="<i8").tobytes()).hexdigest()
            drifts[k] = squared_drift(model, initial_parameters)
        digest = _save_state(output, state_path if k else None, model)
        if k == 0 and digest != initial_digest:
            raise RuntimeError("Shared initial model digest differs")
        digests.append(digest)

        measures = {mode: [] for mode in MODES}
        for rep in range(-monitor["warmup"], monitor["repeats"]):
            # Rotate method order within each repeat rather than always timing one mode first.
            offset = (rep + k) % len(MODES)
            for mode in MODES[offset:] + MODES[:offset]:
                row = _measure(mode, k, model, initial_parameters, device, loaders.get(mode),
                               path_losses, losses[mode], drifts, predictor, instrument=True)
                if rep >= 0:
                    monitored = row["monitor_wall_seconds"]
                    measures[mode].append(row)
                    costs.append({
                        **scope, "epoch": k, "mode": mode, "repeat": rep, **row,
                        "modeled_monitor_seconds": profile.estimate(Workload(0, monitored))[1],
                        "monitor_cost_status": "preliminary",
                    })
        if _hash_state(model.state_dict()) != digest or optimizer.state_dict() != init_optimizer or not model.training:
            raise RuntimeError("Monitoring changed the model, optimizer, or training mode")
        for mode, observations in measures.items():
            first = observations[0]
            value = path_loss if mode == "MB" else first["loss"]
            if value is not None:
                if mode == "MB" and abs(value - first["loss"]) > 1e-6:
                    raise RuntimeError("Live and replayed path statistics differ")
                losses[mode][k] = value
            estimate = predict_gain(losses[mode], drifts, k, **predictor)
            traces.append({
                **scope, "epoch": k, "mode": mode, "loss": value,
                "loss_kind": {"M0": "none", "MF": "full_eval_boundary",
                              "MB": "training_path", "MS": "fixed_subset_eval_boundary"}[mode],
                "marginal_loss_decrease": marginal_decrease(losses[mode], k), "squared_drift": drifts[k],
                "predicted_next_loss_decrease": estimate.next_loss_decrease if estimate else None,
                "predicted_next_squared_drift_change": estimate.next_squared_drift_change if estimate else None,
                "predicted_next_net_gain": estimate.next_net_gain if estimate else None,
                "observed_samples": first["samples"], "additional_forward_calls": first["additional_forward_calls"],
                "monitor_wall_seconds_median": median(row["monitor_wall_seconds"] for row in observations),
                "live_path_enqueue_cpu_seconds": path_cpu if mode == "MB" and k else None,
                "live_path_read_wall_seconds": path_read if mode == "MB" else None,
                "observed_training_epoch_wall_seconds": train_wall, "epoch_steps": epoch_steps, "local_steps": steps,
                "train_order_sha256": order_hash, "model_state_file": state_path.as_posix(), "model_state_sha256": digest,
            })
        print(f"{role} seed={seed} client={client_id} epoch={k} steps={steps}", flush=True)

    # Shadow M0 replay checks every boundary, including parameters and BatchNorm buffers.
    model.load_state_dict(initial_state)
    optimizer = torch.optim.SGD(model.parameters(), lr=train["learning_rate"], momentum=0, weight_decay=0)
    shadow_steps = 0
    for k, batches in enumerate(train_loaders, 1):
        shadow_steps += _train_epoch(model, optimizer, batches, device, observe=False)[0]
        if _hash_state(model.state_dict()) != digests[k]:
            raise RuntimeError(f"Independent unmonitored replay changed trajectory at seed={seed}, client={client_id}, epoch={k}")
    if shadow_steps != steps or optimizer.state_dict() != init_optimizer:
        raise RuntimeError("Unmonitored replay step count or optimizer state differs")
    return traces, costs


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No observations for {path.name}")
    with CsvRecordWriter(path, tuple(rows[0])) as table:
        for row in rows:
            table.write(row)


def run(config_path: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    raw = config_path.read_bytes()
    config = yaml.safe_load(raw)
    train, monitor, calibration_config = (config[key] for key in ("training", "monitoring", "calibration"))
    role_seeds = config["seeds"]
    roles = [(role, seed) for role in ("fit", "calibration", "audit") for seed in role_seeds[role]]
    if len(role_seeds["fit"]) != 1 or len(role_seeds["calibration"]) != 2 or len(role_seeds["audit"]) != 1:
        raise ValueError("Use one fitted, two calibration and one separate audit seed")
    if len({seed for _, seed in roles}) != len(roles):
        raise ValueError("Training roles must use distinct seeds")
    if train["momentum"] != 0 or train["weight_decay"] != 0 or train["model"] != "cifar_resnet18":
        raise ValueError("The replay requires ResNet18 and plain fixed-rate SGD")
    if monitor["warmup"] < 5 or monitor["repeats"] < 30:
        raise ValueError("Use at least five warmups and thirty measured repeats")
    device = torch.device(train["device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("The CUDA calibration device is unavailable")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(train["cpu_threads"])
    resources = load_config(Path(calibration_config["resources_config"]))["simulation"]["resources"]
    tiers = calibration_config["tiers_by_client"]
    if len(tiers) != config["data"]["clients"]:
        raise ValueError("Specify a simulated profile for each client")
    profiles = [
        ComputeProfile(resources["reference_seconds_per_step"], resources["compute_multipliers"][tier])
        for tier in tiers
    ]
    dataset, shards, excluded = _data(config["data"], roles)
    output.mkdir(parents=True, exist_ok=False)
    (output / "states").mkdir()
    with (output / "config.yaml").open("xb") as stream:
        stream.write(raw)
    meta = {
        **_git_metadata(), "python_version": platform.python_version(), "torch_version": str(torch.__version__),
        "torchvision_version": torchvision.__version__, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "seed_roles": role_seeds, "scope": "official_train_development_only", "test_dataset_loaded": False,
        "development_partition_kind": "iid", "config_sha256": sha256(raw).hexdigest(),
        "compute_profiles": [{"tier": tier, "speed_multiplier": profile.speed_multiplier,
                              "load_factor": profile.load_factor} for tier, profile in zip(tiers, profiles)],
        "timing_repeats_on_same_trajectory": True, "monitor_cost_status": "preliminary",
    }
    split_arrays = {"excluded_server_validation_ids": excluded}
    traces, timings = [], []
    wall_start = perf_counter()
    for role, seed in roles:
        seed_everything(seed, seed_torch=True, deterministic_torch=True)
        model = cifar_resnet18().to(device)
        initial = {name: value.detach().clone() for name, value in model.state_dict().items()}
        initial_digest = _save_state(output, Path("states") / f"seed-{seed}-initial.pt", model)
        for cid, ids in enumerate(shards[seed]):
            items = [dataset[int(i)] for i in ids]
            images, labels = zip(*items)
            data = TensorDataset(torch.stack(images), torch.tensor(labels, dtype=torch.long))
            del items, images, labels
            subset = fixed_subset_indices(len(data), monitor["subset_size"], monitor["small_client_fraction"],
                                          monitor["subset_seed"] + seed * 11 + cid)
            split_arrays[f"s{seed}_c{cid}_train_ids"] = ids
            split_arrays[f"s{seed}_c{cid}_subset_ids"] = ids[list(subset)]
            tr, times = _collect_client(
                output=output, config=config, model=model, image_set=data, role=role, seed=seed,
                client_id=cid, profile=profiles[cid], tier=tiers[cid], device=device,
                initial_state=initial, initial_digest=initial_digest, subset=subset,
            )
            traces.extend(tr)
            timings.extend(times)
        del initial, model
    with (output / "development_indices.npz").open("xb") as stream:
        np.savez_compressed(stream, **split_arrays)
    errors = error_rows(traces, monitor["predictor"]["drift_price"])
    audited = calibrate(timings, epochs=train["max_epochs"], **{
        key: calibration_config[key] for key in ("alpha", "margin_fraction", "margin_seconds", "minimum_blocks")
    })
    for filename, rows in (
        ("monitoring_traces.csv", traces), ("monitoring_costs.csv", timings), ("estimator_errors.csv", errors),
        ("estimator_error_summary.csv", error_summaries(errors)), ("monitor_cost_calibration.csv", audited),
        ("monitor_cost_audit_summary.csv", calibration_summaries(audited)),
    ):
        _write_csv(output / filename, rows)
    meta.update(
        unmonitored_replay_verified=True, run_wall_seconds=perf_counter() - wall_start,
        trajectory_rows=len(traces), measured_operation_rows=len(timings),
        audited_decision_points=len(audited),
        split_sha256=sha256((output / "development_indices.npz").read_bytes()).hexdigest(),
    )
    with (output / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(meta, stream, indent=2, allow_nan=False)
    from .monitoring_plots import plot_diagnostic

    plot_diagnostic(output, traces, timings, errors, audited)
    print(json.dumps(meta, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
