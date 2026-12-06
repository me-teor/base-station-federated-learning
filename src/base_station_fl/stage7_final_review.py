"""Audit frozen index overlap and run one development-only equal-step numerical sentinel."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from torch.utils.data import Subset

from .algorithms.fedavg import aggregate_fedavg
from .algorithms.fednova import NovaUpdate, aggregate_fednova
from .candidate_experiment import _json, _tensor_data, _write_tables
from .experiment import _git_metadata, _hash_state
from .models.resnet18 import cifar_resnet18
from .monitoring_diagnostic import _loader, _shared_epoch_orders
from .stage7_calibration import _dataset, _digest
from .stopping_diagnostic import _copy_state, _online
from .utils.reproducibility import seed_everything


def _inventory(config):
    manifest = Path(config["data"]["split_indices_manifest"])
    if _digest(manifest) != config["data"]["split_indices_manifest_sha256"]:
        raise ValueError("Frozen index manifest SHA-256 differs")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if record["roles"]["reserved_formal"] != config["formal_seeds"]:
        raise ValueError("Formal seeds differ from the index manifest")
    before = {manifest: _digest(manifest)}
    files = {}
    for row in record["files"]:
        path = manifest.parent / row["file"]
        before[path] = _digest(path)
        if before[path] != row["sha256"]:
            raise ValueError(f"Frozen index SHA-256 differs for {path}")
        if row["role"] == "formal_indices_only":
            files[row["seed"], row["partition"]] = path
    if set(files) != set(product(config["formal_seeds"], ("iid", "label_skew"))):
        raise ValueError("Both frozen partitions must exist for every formal seed")
    return manifest, record, before, files


def _index_sets(path, config):
    data = config["data"]
    with np.load(path, allow_pickle=False) as archive:
        for name, n in (("train", data["training_samples"]), ("validation", data["validation_samples"])):
            indices = archive[name]
            if len(indices) != n or np.unique(indices).size != n:
                raise ValueError(f"Wrong source count or duplicate IDs in {path} {name}")
        return {name: set(map(int, archive[name])) for name in ("train", "validation")}


def overlap_rows(files, config):
    """Return pairwise intersections and source images exclusive to each seed."""
    seeds = config["formal_seeds"]
    groups = {}
    for seed in seeds:
        groups[seed] = _index_sets(files[seed, "iid"], config)
        label = _index_sets(files[seed, "label_skew"], config)
        if groups[seed] != label:
            raise ValueError(f"The two partition modes differ in source indices for seed {seed}")
        if label["train"] & label["validation"]:
            raise ValueError(f"Train/validation leakage within seed {seed}")

    def row(scope, left_seed, left_role, right_seed, right_role):
        left, right = groups[left_seed][left_role], groups[right_seed][right_role]
        shared = len(left & right)
        return {"scope": scope, "left_seed": left_seed, "left_role": left_role,
                "right_seed": right_seed, "right_role": right_role, "left_count": len(left), "right_count": len(right),
                "intersection_count": shared, "intersection_over_left": shared / len(left),
                "intersection_over_right": shared / len(right), "jaccard": shared / len(left | right)}

    pairs = [row(f"{role}_vs_{role}", a, role, b, role)
             for a, b in combinations(seeds, 2) for role in ("train", "validation")]
    pairs.extend(row("cross_seed_train_vs_validation" if a != b else "within_seed_train_vs_validation",
                     a, "train", b, "validation") for a, b in product(seeds, repeat=2))
    frequencies = {role: Counter(idx for seed in seeds for idx in groups[seed][role])
                   for role in ("train", "validation")}
    per_seed = []
    for seed in seeds:
        for role, frequency in frequencies.items():
            sample = groups[seed][role]
            exclusive = sum(frequency[idx] == 1 for idx in sample)
            per_seed.append({"seed": seed, "role": role, "unique_within_seed": len(sample),
                             "exclusive_across_seeds": exclusive,
                             "shared_with_at_least_one_other_seed": len(sample) - exclusive,
                             "exclusive_fraction": exclusive / len(sample)})
    return pairs, per_seed


def _integer_or_float_row(key, avg, nova, trainable, atol, rtol):
    exact = torch.equal(avg, nova)
    if key in trainable:
        # Float64 comparison avoids losing precision while measuring the FP32 result difference.
        difference = (nova.to(torch.float64) - avg.to(torch.float64)).abs()
        tolerance = atol + rtol * avg.to(torch.float64).abs()
        finite = torch.isfinite(avg).all() & torch.isfinite(nova).all()
        limit_ratio = float((difference / tolerance).max().item())
        passed = bool(finite.item()) and limit_ratio <= 1
        changed = int(torch.count_nonzero(difference).item())
        return {"tensor": key, "kind": "trainable", "dtype": str(avg.dtype), "elements": avg.numel(),
                "exact": exact, "changed_elements": changed, "maximum_absolute_error": float(difference.max().item()),
                "maximum_error_over_tolerance": limit_ratio, "passed": passed}
    return {"tensor": key, "kind": "floating_buffer" if avg.is_floating_point() else "integer_buffer",
            "dtype": str(avg.dtype), "elements": avg.numel(), "exact": exact,
            "changed_elements": int(torch.count_nonzero(avg != nova).item()), "passed": exact}


def _sentinel(output, config, path, original):
    training, sentinel = config["training"], config["numerical_sentinel"]
    seed = sentinel["source_seed"]
    if seed in config["formal_seeds"] or training["optimizer"] != "SGD":
        raise ValueError("Use an independent development seed and ordinary SGD")
    if training["momentum"] != 0 or training["weight_decay"] != 0 or not sentinel["exact_buffers"]:
        raise ValueError("Sentinel is defined for plain SGD and exact buffers")
    if not torch.cuda.is_available() or training["device"] != "cuda":
        raise ValueError("Sentinel must use the declared CUDA environment")
    cuda = torch.device("cuda")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(training["cpu_threads"])
    seed_everything(seed, seed_torch=True, deterministic_torch=training["deterministic"])
    dataset = _dataset(config["data"]["root"])
    clients = config["data"]["registered_clients"]
    size, epochs = config["data"]["training_samples_per_client"], sentinel["fixed_epochs"]
    settings = {"training": {**training, "max_epochs": epochs},
                "monitoring": {"predictor": config["monitoring"]["predictor"]}}
    model = cifar_resnet18().to(cuda)
    initial = _copy_state(model)
    initial_sha = _hash_state(initial)
    if initial_sha != original["initial_state_sha256"] or _digest(path) != original["partition_sha256"]:
        raise ValueError("Sentinel initial state or indices differ from the independent pilot identity")
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    buffers = set(dict(model.named_buffers())) & initial.keys()
    if trainable | buffers != initial.keys():
        raise ValueError("Record a comparison policy for every state entry")
    steps, updates, rows = sentinel["expected_steps_per_client"], [], []
    started = perf_counter()
    with np.load(path, allow_pickle=False) as archive:
        for cid in range(clients):
            ids = archive[f"train_{cid}"]
            if len(ids) != size:
                raise ValueError("Sentinel clients must have the frozen number of samples")
            shard = _tensor_data(Subset(dataset, ids.tolist()))
            order_seed = seed + 131 * sentinel["opportunity_id"] + cid
            orders = _shared_epoch_orders(size, epochs, order_seed)
            loaders = [_loader(Subset(shard, order), training["batch_size"], cuda) for order in orders]
            report, trace = _online(model, initial, loaders, {}, settings, cuda, "M0", epochs)
            if (report["local_steps"] != steps or report["executed_epochs"] != epochs or
                    report["returned_epoch"] != epochs or sum(r["epoch_steps"] for r in trace) != steps):
                raise RuntimeError("The sentinel must execute the prescribed homogeneous number of steps")
            state = _copy_state(model)
            updates.append(NovaUpdate(state, size, steps))
            rows.append({"client_id": cid, "num_samples": size, "local_epochs": epochs, "local_steps": steps,
                         "initial_state_sha256": initial_sha, "client_update_sha256": _hash_state(state),
                         "source_indices_sha256": sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest(),
                         "batch_order_sha256": sha256(np.asarray(ids[orders], dtype="<i8").tobytes()).hexdigest(),
                         "batch_order_seed": order_seed, "shared_unchanged_input_for_avg_and_nova": True,
                         "real_local_seconds": report["local_wall_seconds"]})
    avg = aggregate_fedavg((update.state, update.num_samples) for update in updates)
    nova = aggregate_fednova(initial, updates, trainable_names=trainable, buffer_names=buffers)
    if (_hash_state(initial) != initial_sha or
            any(_hash_state(u.state) != row["client_update_sha256"] for u, row in zip(updates, rows, strict=True))):
        raise RuntimeError("Aggregation modified a paired input")
    atol, rtol = sentinel["floating_trainable_atol"], sentinel["floating_trainable_rtol"]
    comparison = [_integer_or_float_row(key, avg[key], nova.state[key], trainable, atol, rtol) for key in avg]
    _write_tables(output, {"sentinel_clients": rows, "sentinel_tensor_comparison": comparison})
    parameters = [r for r in comparison if r["kind"] == "trainable"]
    result = {"source_seed": seed, "source_index_sha256": _digest(path), "same_initial_model_sha256": initial_sha,
              "fedavg_sha256": _hash_state(avg), "fednova_sha256": _hash_state(nova.state),
              "client_count": clients, "local_steps_per_client": steps, "total_real_sgd_steps": clients * steps,
              "effective_fednova_steps": nova.effective_steps, "rtol": rtol, "atol": atol,
              "exact_buffer_count": sum(r["exact"] for r in comparison if r["kind"] != "trainable"),
              "compared_tensors": len(comparison), "compared_trainable_tensors": len(parameters),
              "trainable_tensors_with_nonzero_error": sum(not r["exact"] for r in parameters),
              "maximum_absolute_trainable_error": max(r["maximum_absolute_error"] for r in parameters),
              "maximum_error_over_tolerance": max(r["maximum_error_over_tolerance"] for r in parameters),
              "gpu": torch.cuda.get_device_name(cuda), "torch": str(torch.__version__),
              "wall_seconds": perf_counter() - started,
              "passed": nova.effective_steps == steps and all(r["passed"] for r in comparison)}
    _json(output / "sentinel_summary.json", result)
    if not result["passed"]:
        raise RuntimeError("Numerical sentinel did not satisfy the preregistered tolerance")
    return result

def run(path, output):
    config = yaml.safe_load(path.read_bytes())
    if config["formal_training_authorized"] is not False:
        raise ValueError("Final review does not launch formal training")
    output.mkdir(parents=True, exist_ok=False)
    (output / "formal_review_config.yaml").write_bytes(path.read_bytes())
    manifest, record, before, files = _inventory(config)
    try:
        pairs, per_seed = overlap_rows(files, config)
        _write_tables(output, {"index_overlap_pairs": pairs, "index_overlap_per_seed": per_seed})
        spec = config["numerical_sentinel"]
        pilot = next(entry for entry in record["files"] if entry["role"] == "pilot" and
                     entry["seed"] == spec["source_seed"] and entry["partition"] == spec["source_partition"])
        pilot_meta = json.loads((manifest.parent.parent / "pilot" / "metadata.json").read_text(encoding="utf-8"))
        if pilot_meta["status"] != "completed":
            raise RuntimeError("The independent pilot is incomplete")
        sentinel = _sentinel(output, config, manifest.parent / pilot["file"], pilot_meta)
    finally:
        checks = [{"file": p.as_posix(), "sha256_before": value,
                   "sha256_after": _digest(p)} for p, value in before.items()]
        _write_tables(output, {"index_sha256": checks})
        if any(r["sha256_before"] != r["sha256_after"] for r in checks):
            raise RuntimeError("An existing index artifact changed")
    _json(output / "metadata.json", {**_git_metadata(), "status": "completed", "formal_seed_training_runs": 0,
                                     "formal_config_sha256": _digest(path), "index_files_verified": len(before),
                                     "overlap_pair_rows": len(pairs), "sentinel_total_steps": sentinel["total_real_sgd_steps"]})
    print(f"Verified {len(pairs)} overlap comparisons and {len(before)} SHA-256 pairs")
    print(f"Sentinel passed; maximum FP32 absolute error {sentinel['maximum_absolute_trainable_error']:.9g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
