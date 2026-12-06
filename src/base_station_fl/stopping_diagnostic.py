"""One fixed global trajectory and paired real local stopping diagnostics."""

import argparse
import json
import os
import pickle
import platform
from csv import DictWriter
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
import yaml
from torch import nn
from torch.utils.data import Subset, TensorDataset
from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import check_integrity

from .algorithms.fedavg import aggregate_fedavg
from .clients.monitoring import ComponentTimer, PathLoss, boundary_loss, fixed_subset_indices, predict_gain, squared_drift, synchronize, timed
from .clients.stopping import MODES, StopController
from .data.dataset import CIFAR10_VAL_COUNT
from .data.partition import partition_clients, stratified_sample
from .experiment import _git_metadata, _hash_state
from .models.resnet18 import cifar_resnet18
from .monitoring_diagnostic import _loader, _shared_epoch_orders
from .stopping_metrics import prediction_rows, summarize_predictions
from .utils.reproducibility import seed_everything


def _copy_state(model):
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def _store_state(model, path: Path) -> dict:
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    parameter_names = set(dict(model.named_parameters()))
    bn = set()
    for module_name, module in model.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            bn.update(f"{module_name}.{name}" for name, _ in module.named_buffers(recurse=False))
    with path.open("xb") as stream:
        torch.save(state, stream)
    return {
        "state_sha256": _hash_state(state),
        "parameters_sha256": _hash_state({name: value for name, value in state.items() if name in parameter_names}),
        "bn_buffers_sha256": _hash_state({name: value for name, value in state.items() if name in bn}),
    }


def _cifar_pools(settings: dict, seed: int):
    """Read verified official training batches one at a time for a low-memory host."""
    root = Path(settings["cifar10_root"]) / CIFAR10.base_folder
    files = [root / name for name, _ in CIFAR10.train_list]
    for path, (_, digest) in zip(files, CIFAR10.train_list):
        if not check_integrity(str(path), digest):
            raise RuntimeError(f"Missing or invalid cached training batch {path.name}; no download attempted")
    labels_by_file = []
    for path in files:
        with path.open("rb") as stream:
            labels_by_file.append(np.asarray(pickle.load(stream, encoding="latin1")["labels"], dtype=np.int64))
    labels = np.concatenate(labels_by_file)
    excluded = stratified_sample(labels, CIFAR10_VAL_COUNT, np.random.default_rng(settings["excluded_server_validation_seed"]))
    with np.load(settings["exclude_monitoring_indices"], allow_pickle=False) as archive:
        prior = np.concatenate([archive[key] for key in archive.files if key.endswith("_train_ids")])
    available = np.setdiff1d(np.arange(labels.size), np.union1d(excluded, prior))
    count = settings["clients"] * settings["samples_per_client"]
    rng = np.random.default_rng(settings["split_seed"])
    global_ids = available[stratified_sample(labels[available], count, rng)]
    available = np.setdiff1d(available, global_ids)
    local_ids = available[stratified_sample(labels[available], count, rng)]
    selected = np.concatenate((global_ids, local_ids))
    pixels = np.empty((selected.size, 3072), dtype=np.uint8)
    offset = 0
    for path, batch_labels in zip(files, labels_by_file):
        with path.open("rb") as stream:
            batch = pickle.load(stream, encoding="latin1")["data"]
        positions = np.flatnonzero((selected >= offset) & (selected < offset + batch_labels.size))
        pixels[positions] = batch[selected[positions] - offset]
        offset += batch_labels.size
        del batch
    images = torch.from_numpy(pixels).view(-1, 3, 32, 32).float().div_(255)
    images.sub_(images.new_tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1))
    images.div_(images.new_tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1))
    splits = {
        "global_iid": partition_clients(labels[global_ids], settings["clients"], kind="iid", seed=seed),
        "iid": partition_clients(labels[local_ids], settings["clients"], kind="iid", seed=seed),
        "label_skew": partition_clients(labels[local_ids], settings["clients"], kind="label_skew", seed=seed,
                                        alpha=settings["alpha"]),
    }
    data, ids = {}, {}
    for name, shards in splits.items():
        source = global_ids if name == "global_iid" else local_ids
        start = 0 if name == "global_iid" else count
        data[name] = [TensorDataset(images[indices + start], torch.from_numpy(labels[source[indices]]))
                      for indices in shards]
        ids[name] = [source[indices] for indices in shards]
    return data, ids


def _epoch(model, optimizer, batches, device, *, path_monitor: bool):
    tracker = PathLoss(device) if path_monitor else None
    timer = ComponentTimer(device) if path_monitor else None
    submit = 0.0
    finite = torch.ones((), device=device, dtype=torch.bool)
    steps = 0
    synchronize(device)
    start = perf_counter()
    for images, targets in batches:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(images), targets)
        finite.logical_and_(loss.detach().isfinite())
        loss.backward()
        optimizer.step()
        steps += 1
        if tracker is not None:
            tic = perf_counter()
            timer.call(lambda: tracker.add(loss, targets.numel()))
            submit += perf_counter() - tic
    synchronize(device)  # Separate SGD/accumulation from the boundary readback.
    elapsed = perf_counter() - start
    valid = bool(finite.item())
    observed = None
    readback = 0.0
    if tracker is not None:
        tic = perf_counter()
        try:
            observed = tracker.value()
        except ValueError:
            valid = False
        readback = perf_counter() - tic
    return {
        "epoch_steps": steps, "path_loss": observed, "training_valid": valid,
        "epoch_training_wall_seconds": elapsed, "mb_accumulate_cpu_seconds": submit,
        "mb_accumulate_device_seconds": timer.elapsed() if timer else 0.0, "mb_readback_wall_seconds": readback,
    }


def _optimizer(model, config):
    return torch.optim.SGD(model.parameters(), lr=config["training"]["learning_rate"], momentum=0, weight_decay=0)


def _training_loaders(data, config, device, seed, n):
    orders = _shared_epoch_orders(len(data), n, seed)
    return [_loader(Subset(data, order), config["training"]["batch_size"], device) for order in orders]


def _build_global(model, data, config, device, output):
    requested = {number: stage for stage, number in config["training"]["checkpoint_rounds"].items()}
    inventory = []
    for number in range(1, max(requested) + 1):
        global_state = _copy_state(model)
        def updates():
            for cid, shard in enumerate(data):
                model.load_state_dict(global_state)
                model.train()
                optimizer = _optimizer(model, config)
                loaders = _training_loaders(shard, config, device, config["seed"] + 131 * number + cid,
                                            config["training"]["global_local_epochs"])
                for batch_loader in loaders:
                    if not _epoch(model, optimizer, batch_loader, device, path_monitor=False)["training_valid"]:
                        raise RuntimeError("Nonfinite loss in fixed global reference")
                yield model.state_dict(), len(shard)
        model.load_state_dict(aggregate_fedavg(updates()))
        if number in requested:
            stage = requested[number]
            filename = f"global-{stage}-r{number}.pt"
            fingerprints = _store_state(model, output / "states" / filename)
            inventory.append({"stage": stage, "global_round": number, "file": filename, **fingerprints})
            print(f"global {stage} round={number}", flush=True)
    return inventory

def _full_reference(model, initial, loaders, monitors, config, device):
    """Full-length offline trajectory. The real controller is never passed these rows."""
    model.load_state_dict(initial)
    model.train()
    optimizer = _optimizer(model, config)
    initial_params = nn.utils.parameters_to_vector(p.detach() for p in model.parameters())
    rows = []
    losses = {mode: {} for mode in MODES[1:]}
    drifts = {0: 0.0}
    for k in range(len(loaders) + 1):
        epoch = _epoch(model, optimizer, loaders[k - 1], device, path_monitor=True) if k else None
        if epoch and not epoch["training_valid"]:
            raise RuntimeError("Nonfinite reference training observations")
        drifts[k] = squared_drift(model, initial_params) if k else 0.0
        for mode in MODES[1:]:
            loss = (epoch["path_loss"] if epoch else None) if mode == "MB" else (
                boundary_loss(model, monitors[mode], device).loss)
            if loss is not None:
                losses[mode][k] = loss
        estimates = {
            mode: predict_gain(losses[mode], drifts, k, **config["monitoring"]["predictor"])
            for mode in MODES[1:]
        }
        rows.append({
            "epoch": k, "full_loss": losses["MF"][k], "subset_loss": losses["MS"][k],
            "path_loss": losses["MB"].get(k), "drift_squared": drifts[k],
            "state_sha256": _hash_state(model.state_dict()),
            **{f"{mode}_predicted_next_gain": value.next_net_gain if value else None for mode, value in estimates.items()},
        })
    return rows


def _safe_boundary(model, batches, device):
    try:
        return boundary_loss(model, batches, device)
    except ValueError:
        return None


def _online(model, initial, loaders, monitors, config, device, mode, cap, *, observe_only=False):
    max_epochs = config["training"]["max_epochs"]
    if observe_only and mode != "MB":
        raise ValueError("Observe-only mode applies to the MB path monitor")
    decision_mode = "M0" if observe_only else mode
    control = StopController(decision_mode, cap, max_epochs, config["monitoring"]["predictor"])
    if cap == 0:
        decision = control.start()
        return {"stop_reason": decision.reason, "executed_epochs": 0, "local_steps": 0,
                "returned_epoch": None, "update_eligible": False, "local_wall_seconds": 0.0,
                "monitor_wall_seconds": 0.0, "monitor_share": None, "additional_forward_calls": 0,
                "monitor_init_seconds": 0.0}, []
    model.load_state_dict(initial)
    model.train()
    synchronize(device)
    begin = perf_counter()
    optimizer = _optimizer(model, config)
    init_loss = None
    init_time = 0.0
    init_calls = 0
    initial_params = None
    if decision_mode != "M0":
        initial_params, init_time = timed(device, lambda: nn.utils.parameters_to_vector(p.detach() for p in model.parameters()))
    if mode in monitors:
        observation, elapsed = timed(device, lambda: _safe_boundary(model, monitors[mode], device))
        init_time += elapsed
        if observation is not None:
            init_loss, init_calls = observation.loss, observation.forward_calls
    decision = control.start(init_loss)
    rows = []
    steps = returned = 0
    saved = None
    monitor_time = init_time
    forward_calls = init_calls
    while not decision.should_stop:
        k = len(rows) + 1
        event = _epoch(model, optimizer, loaders[k - 1], device, path_monitor=mode == "MB")
        steps += event["epoch_steps"]
        loss = event["path_loss"]
        eval_time = drift_time = prediction_time = restore_time = 0.0
        calls = 0
        drift = None
        if event["training_valid"] and mode in monitors:
            estimate, eval_time = timed(device, lambda: _safe_boundary(model, monitors[mode], device))
            if estimate is not None:
                loss, calls = estimate.loss, estimate.forward_calls
        if event["training_valid"] and decision_mode != "M0" and loss is not None:
            drift, drift_time = timed(device, lambda: squared_drift(model, initial_params))
        start = perf_counter()
        decision = control.observe(k, loss, drift, valid_training=event["training_valid"])
        if decision_mode != "M0":
            prediction_time = perf_counter() - start
        if decision.reason != "invalid_observation":
            returned = k
            if not decision.should_stop:
                # Retain the last valid boundary for deterministic rollback if a later observation fails.
                saved, restore_time = timed(device, lambda: _copy_state(model))
        elif saved is not None:
            _, restore_time = timed(device, lambda: model.load_state_dict(saved))
        forward_calls += calls
        exclusive = eval_time + drift_time + prediction_time + event["mb_readback_wall_seconds"]
        monitor_time += exclusive
        rows.append({
            "epoch": k, "observed_loss": loss, "squared_drift": drift,
            "predicted_next_gain": decision.prediction.next_net_gain if decision.prediction else None,
            "reason": decision.reason, "additional_forward_calls": calls,
            "boundary_eval_wall_seconds": eval_time, "drift_wall_seconds": drift_time,
            "predictor_and_control_wall_seconds": prediction_time, "snapshot_or_rollback_wall_seconds": restore_time,
            "exclusive_monitor_wall_seconds": exclusive, **event,
        })
    synchronize(device)
    elapsed = perf_counter() - begin
    return {
        "stop_reason": decision.reason, "executed_epochs": len(rows), "local_steps": steps,
        "returned_epoch": returned or None, "update_eligible": bool(returned), "local_wall_seconds": elapsed,
        "monitor_wall_seconds": monitor_time, "monitor_share": monitor_time / elapsed,
        "additional_forward_calls": forward_calls, "monitor_init_seconds": init_time,
    }, rows


def _csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def _run_pair(model, initial, shard, config, device, output, scope, seed, keep_caps):
    n = config["training"]["max_epochs"]
    monitor = config["monitoring"]
    loaders = _training_loaders(shard, config, device, seed, n)
    subset = fixed_subset_indices(len(shard), monitor["subset_size"], monitor["small_client_fraction"], seed)
    monitors = {
        "MF": _loader(shard, monitor["batch_size"], device),
        "MS": _loader(Subset(shard, subset), monitor["batch_size"], device),
    }
    arm_rows, boundaries = [], []
    mode_order = MODES[seed % len(MODES):] + MODES[:seed % len(MODES)]
    for mode, cap in [(mode, n) for mode in mode_order] + ([("MB", 0), ("MB", 1), ("MB", 2)] if keep_caps else []):
        record, rows = _online(model, initial, loaders, monitors, config, device, mode, cap)
        identity = {**scope, "mode": mode, "cap": cap, "control_only": cap != n}
        record.update(identity, final_state_file=None, final_state_sha256=None, final_bn_sha256=None)
        if record["update_eligible"]:
            filename = f"local-{scope['stage']}-{scope['split']}-c{scope['client_id']}-{mode}-K{cap}.pt"
            stamps = _store_state(model, output / "states" / filename)
            record.update(final_state_file=filename, final_state_sha256=stamps["state_sha256"],
                          final_bn_sha256=stamps["bn_buffers_sha256"])
        arm_rows.append(record)
        boundaries.extend({**identity, **row} for row in rows)
    trace = _full_reference(model, initial, loaders, monitors, config, device)
    m0 = next(record for record in arm_rows if record["mode"] == "M0")
    for record in arm_rows:
        k = record["returned_epoch"]
        ref = trace[k] if k is not None else None
        if ref and record["final_state_sha256"] != ref["state_sha256"]:
            raise RuntimeError(f"Final state does not match the paired SGD boundary: {record}")
        record.update(
            final_full_local_loss=ref["full_loss"] if ref else None,
            final_squared_drift=ref["drift_squared"] if ref else None,
            excess_local_loss_vs_M0=ref["full_loss"] - trace[m0["returned_epoch"]]["full_loss"] if ref else None,
        )
    return arm_rows, boundaries, [{**scope, **row} for row in trace], subset

def run(config_path: Path, output: Path) -> None:
    config = yaml.safe_load(config_path.read_bytes())
    data_cfg, train = config["data"], config["training"]
    checkpoint_rounds = train["checkpoint_rounds"]
    rounds = list(checkpoint_rounds.values())
    if (set(checkpoint_rounds) != {"early", "middle", "later"} or not 0 < rounds[0] < rounds[1] < rounds[2]
            or train["max_epochs"] < 3):
        raise ValueError("Specify three increasing checkpoints and at least three local epochs")
    device = torch.device(config["device"])
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("Configured CUDA device is unavailable")
    torch.set_num_threads(config["cpu_threads"])
    seed_everything(config["seed"], seed_torch=True, deterministic_torch=True)
    data, ids = _cifar_pools(data_cfg, config["seed"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "states").mkdir()
    with (output / "config.yaml").open("xb") as stream:
        stream.write(config_path.read_bytes())
    model = cifar_resnet18().to(device)
    start = perf_counter()
    checkpoints = _build_global(model, data["global_iid"], config, device, output)
    _csv(output / "global_checkpoints.csv", checkpoints)
    snapshot = {f"{split}_client_{cid}": array for split, group in ids.items() for cid, array in enumerate(group)}
    arms, boundaries, reference, partitions = [], [], [], []
    for split, shards in data.items():
        for cid, shard in enumerate(shards):
            counts = torch.bincount(shard.tensors[1], minlength=10)
            partitions.append({"split": split, "client_id": cid, "sample_count": len(shard),
                               **{f"class_{label}": int(value) for label, value in enumerate(counts)}})
    for checkpoint in checkpoints:
        with (output / "states" / checkpoint["file"]).open("rb") as stream:
            initial = torch.load(stream, map_location=device, weights_only=True)
        if _hash_state(initial) != checkpoint["state_sha256"]:
            raise RuntimeError("Global checkpoint fingerprint mismatch")
        for split_number, split in enumerate(("iid", "label_skew")):
            for cid, shard in enumerate(data[split]):
                scope = {"stage": checkpoint["stage"], "global_round": checkpoint["global_round"], "split": split,
                         "client_id": cid, "sample_count": len(shard), "initial_sha256": checkpoint["state_sha256"],
                         "initial_bn_sha256": checkpoint["bn_buffers_sha256"]}
                keep_caps = checkpoint["stage"] == "early" and split == "iid" and cid == 0
                a, b, r, subset = _run_pair(model, initial, shard, config, device, output, scope,
                                              config["seed"] + 127 * split_number + cid, keep_caps)
                arms.extend(a)
                boundaries.extend(b)
                reference.extend(r)
                snapshot[f"{split}_client_{cid}_subset"] = ids[split][cid][list(subset)]
                print(f"paired {checkpoint['stage']} {split} client={cid}", flush=True)
        del initial
    fixed = {(row["stage"], row["split"], row["client_id"], row["epoch"]): row for row in reference}
    for boundary in boundaries:
        gain = boundary["predicted_next_gain"]
        if gain is not None:
            row = fixed[(boundary["stage"], boundary["split"], boundary["client_id"], boundary["epoch"])]
            expected = row[f"{boundary['mode']}_predicted_next_gain"]
            if not isfinite(expected) or abs(gain - expected) > 1e-6:
                raise RuntimeError("Online prefix prediction diverged from its isolated paired reference")
    evaluation = prediction_rows(reference, boundaries, drift_price=config["monitoring"]["predictor"]["drift_price"],
                                 epsilon=config["monitoring"]["near_zero_epsilon"])
    for name, rows in (
        ("partitions", partitions), ("reference_trajectories", reference), ("online_boundaries", boundaries),
        ("local_stopping_runs", arms), ("gain_prediction_points", evaluation), ("gain_prediction_summary", summarize_predictions(evaluation)),
    ):
        _csv(output / f"{name}.csv", rows)
    with (output / "split_indices.npz").open("xb") as stream:
        np.savez_compressed(stream, **snapshot)
    metadata = {
        **_git_metadata(), "python_version": platform.python_version(),
        "torch_version": str(torch.__version__), "torchvision_version": torchvision.__version__,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "seed": config["seed"], "wall_seconds": perf_counter() - start,
        "monitor_cost_status": "preliminary", "local_arms": len(arms), "prediction_rows": len(evaluation),
        "official_test_used": False, "reference_separate_from_online": True,
        "config_sha256": sha256(config_path.read_bytes()).hexdigest(),
        "partition_archive_sha256": sha256((output / "split_indices.npz").read_bytes()).hexdigest(),
    }
    with (output / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    print(json.dumps(metadata, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
