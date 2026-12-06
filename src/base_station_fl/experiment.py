"""Run and record one reproducible synchronous federated experiment."""

import hashlib
import json
import logging
import math
import re
import subprocess
import sys
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from time import perf_counter, perf_counter_ns
from typing import Any
from uuid import uuid4

import numpy as np
import torch
import yaml

from .algorithms.fedeff import FedEffSettings
from .algorithms.fedstop import FedStopSettings
from .clients.client import SgdSettings
from .data.dataset import NUM_CLASSES, DatasetBundle, load_cifar10, make_synthetic
from .data.partition import Indices, partition_clients, summarize_partition
from .models.resnet18 import cifar_resnet18
from .resource_training import (
    CLIENT_RESOURCE_FIELDS, DECISION_FIELDS, ROUND_RESOURCE_FIELDS, ResourceTraining,
)
from .server.server import FederatedServer
from .simulator.network import measure_model_payload
from .simulator.resources import ResourceProvider
from .utils.config import ConfigError, configured_partition_kind
from .utils.records import CsvRecordWriter
from .utils.reproducibility import seed_everything

ROUND_FIELDS = (
    "round", "algorithm", "seed", "participating_clients", "total_local_steps",
    "num_samples", "samples_processed", "train_loss", "compute_time", "round_wall_time",
    "global_val_accuracy", "global_val_loss", "global_val_macro_f1",
    "global_val_balanced_accuracy", "model_payload_bytes",
    "logical_download_count", "logical_upload_count", "logical_payload_bytes",
    "effective_local_steps", "mean_model_drift", "actual_monitoring_overhead",
)
CLIENT_FIELDS = (
    "round", "client_id", "algorithm", "seed", "local_epochs", "local_steps",
    "num_samples", "samples_processed", "train_loss", "compute_time",
    "global_val_accuracy", "global_val_loss", "model_payload_bytes",
    "sample_weight", "normalized_update_coefficient", "model_drift",
    "local_epochs_executed", "local_compute_time", "actual_monitoring_overhead", "stop_reason",
)
EPOCH_FIELDS = (
    "round", "client_id", "algorithm", "seed", "epoch", "local_epochs_executed",
    "local_steps", "epoch_steps", "previous_loss", "epoch_loss", "delta_loss",
    "drift_norm", "delta_squared_drift", "net_gain", "predicted_next_epoch_loss_decrease",
    "predicted_drift_increment", "predicted_next_epoch_gain", "lambda", "shape",
    "used_shape_prior", "informative_rounds", "stop_reason", "local_compute_time",
    "actual_monitoring_overhead", "monitoring_forward_examples", "monitoring_forward_passes",
)


def _hash_state(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in state.items():
        host = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(host.dtype).encode("ascii"))
        digest.update(str(tuple(host.shape)).encode("ascii"))
        digest.update(memoryview(host.numpy().reshape(-1)).cast("B"))
    return digest.hexdigest()


def _git_metadata() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], text=True, encoding="utf-8"
        ).strip()

    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain"))}


def _write_metadata(run_dir: Path, values: dict[str, Any]) -> None:
    temporary = run_dir / "metadata.json.tmp"
    temporary.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(run_dir / "metadata.json")


def _data(config: dict[str, Any], seed: int) -> DatasetBundle:
    if config["name"] == "synthetic":
        return make_synthetic(seed, config["train_subset"], config["validation_subset"])
    return load_cifar10(
        Path(config["root"]), seed=seed, download=config["download"],
        train_subset=config.get("train_subset"),
        validation_subset=config.get("validation_subset"),
    )


def _save_partition(
    run_dir: Path, data: DatasetBundle, partitions: list[Indices], *, mode: str
) -> str:
    summary = summarize_partition(data.train_labels, partitions, NUM_CLASSES)
    client_ids = {
        f"client_{client_id}": data.train_ids[indices].astype("<i8", copy=False)
        for client_id, indices in enumerate(partitions)
    }
    index_arrays = {
        "train_ids": data.train_ids.astype("<i8", copy=False),
        "validation_ids": data.validation_ids.astype("<i8", copy=False),
        **client_ids,
    }
    digest = hashlib.sha256()
    for name, indices in index_arrays.items():
        digest.update(f"{name}:{indices.size}:".encode("ascii"))
        digest.update(indices.tobytes())
    with (run_dir / "split_indices.npz").open("xb") as stream:
        np.savez_compressed(stream, **index_arrays)

    classes = tuple(f"class_{label}" for label in range(NUM_CLASSES))
    fields = ("client_id", "num_samples", *classes, "num_classes_present", "label_entropy_bits")
    with CsvRecordWriter(run_dir / "partition.csv", fields) as writer:
        for client_id, counts in enumerate(summary.counts):
            writer.write({
                "client_id": client_id, "num_samples": int(counts.sum()),
                **dict(zip(classes, counts)),
                "num_classes_present": int(np.count_nonzero(counts)),
                "label_entropy_bits": float(summary.label_entropy_bits[client_id]),
            })

    with (run_dir / "partition_summary.json").open("x", encoding="utf-8") as stream:
        json.dump({
            "mode": mode,
            "num_clients": len(partitions),
            "num_samples": data.train_labels.size,
            "sample_count_cv": summary.sample_count_cv,
            "audit": asdict(summary.audit),
        }, stream, indent=2)
        stream.write("\n")
    return digest.hexdigest()


def _training_settings(config: dict[str, Any]) -> tuple[SgdSettings, torch.device]:
    training = config["training"]
    experiment = config["experiment"]
    data = config["data"]
    if experiment["algorithm"] not in ("fedavg", "fednova", "fedstop", "fedeff") or config["model"].get("name") != "cifar_resnet18":
        raise ConfigError("Supported algorithms are fedavg, fednova, fedstop, and fedeff with cifar_resnet18")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", experiment["name"]):
        raise ConfigError("experiment.name must be a filesystem-safe name")
    if data.get("name") not in {"cifar10", "synthetic"} or type(data.get("download")) is not bool:
        raise ConfigError("Set data.name to cifar10 or synthetic and data.download to a boolean")
    for key in ("train_subset", "validation_subset"):
        value = data.get(key)
        if value is None and data["name"] == "cifar10":
            continue
        if type(value) is not int or value < 1:
            raise ConfigError(f"data.{key} must be a positive integer")
    if training.get("device") not in {"cpu", "cuda"}:
        raise ConfigError("training.device must be cpu or cuda")
    for key, minimum in (("num_workers", 0), ("cpu_threads", 1)):
        value = training.get(key)
        if type(value) is not int or value < minimum:
            raise ConfigError(f"training.{key} must be an integer >= {minimum}")
    optimizer = training.get("optimizer")
    if not isinstance(optimizer, dict) or optimizer.get("name") != "sgd":
        raise ConfigError("The experiment requires an SGD optimizer")
    for key in ("learning_rate", "momentum", "weight_decay"):
        value = optimizer.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ConfigError(f"training.optimizer.{key} must be finite and nonnegative")
    if optimizer["learning_rate"] == 0:
        raise ConfigError("training.optimizer.learning_rate must be positive")
    if experiment["algorithm"] in ("fednova", "fedstop") and optimizer["momentum"] != 0:
        raise ConfigError("FedNova and FedStop require fixed-learning-rate SGD without momentum")

    device = torch.device(training["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ConfigError("Configured device cuda is not available")
    settings = SgdSettings(
        training["local_epochs"], training["batch_size"], training["num_workers"],
        optimizer["learning_rate"], optimizer["momentum"], optimizer["weight_decay"],
    )
    return settings, device


def _fedstop_settings(config: dict[str, Any], max_epochs: int) -> FedStopSettings | None:
    if config["experiment"]["algorithm"] != "fedstop":
        return None
    if "client_local_epochs" in config["training"]:
        raise ConfigError("FedStop uses training.local_epochs as a common maximum")
    try:
        parameters = dict(config["fedstop"])
        drift_price = parameters.pop("lambda")
        return FedStopSettings(max_epochs=max_epochs, drift_price=drift_price, **parameters)
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid FedStop configuration: {exc}") from exc


def _resource_settings(config: dict) -> tuple[ResourceProvider | None, FedEffSettings | None, str]:
    simulation, training = config["simulation"], config["training"]
    algorithm = config["experiment"]["algorithm"]
    if not simulation.get("training_resource_model", False):
        if algorithm == "fedeff":
            raise ConfigError("FedEff requires simulation.training_resource_model")
        return None, None, "static"
    if algorithm not in ("fedavg", "fedeff"):
        raise ConfigError("Closed-loop resources currently support FedAvg and FedEff")
    try:
        provider = ResourceProvider(simulation, training["clients"], training["rounds"], require_online=True)
        if algorithm == "fedavg":
            return provider, None, "static"
        if "client_local_epochs" in training or training["rounds"] < 2:
            raise ValueError("FedEff requires initialization and at least one planned round without fixed per-client epochs")
        options = dict(config["fedeff"])
        mode = options.pop("mode")
        if mode not in ("static", "dynamic"):
            raise ValueError("FedEff mode must be static or dynamic")
        return provider, FedEffSettings(**options), mode
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid closed-loop resource configuration: {exc}") from exc


def run_experiment(config: dict[str, Any], logger: logging.Logger) -> Path:
    """Execute a YAML-configured run and return its uniquely named output directory."""
    settings, device = _training_settings(config)
    fedstop = _fedstop_settings(config, settings.local_epochs)
    provider, fedeff, mode = _resource_settings(config)
    started = perf_counter()
    experiment = config["experiment"]
    data_config = config["data"]
    training = config["training"]
    seed = experiment["seed"]
    algorithm_key = experiment["algorithm"]
    epoch_schedule = training.get("client_local_epochs")
    algorithm_name = {"fedavg": "FedAvg", "fednova": "FedNova", "fedstop": "FedStop", "fedeff": "FedEff"}[algorithm_key]
    if fedeff is not None:
        algorithm = ("FedEff-Dynamic" if mode == "dynamic" else
                     "FedEff-Capped Static" if fedeff.max_local_epochs is not None else "FedEff Static")
    elif fedstop is not None:
        algorithm = f"FedStop-Emax{fedstop.max_epochs}"
    else:
        algorithm = algorithm_name if epoch_schedule is not None else f"{algorithm_name}-E{settings.local_epochs}"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = f"{experiment['name']}-s{seed}-{timestamp}-{uuid4().hex[:8]}"
    run_dir = Path(config["logging"]["output_root"]).resolve() / "logs" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    values = {
        "status": "running", "started_utc": timestamp, "dataset": data_config["name"],
        "experiment": experiment["name"], "group": experiment.get("group", experiment["name"]),
        "algorithm": algorithm, "local_epochs": settings.local_epochs,
        "client_local_epochs": (
            [settings.local_epochs] * training["clients"] if epoch_schedule is None else epoch_schedule
        ),
        "seed": seed, **_git_metadata(),
        "python": sys.version.split()[0],
        "packages": {
            name: metadata.version(name) for name in ("torch", "torchvision", "numpy", "PyYAML")
        },
        "device": str(device),
    }
    _write_metadata(run_dir, values)
    logger.info("Started %s in %s", algorithm, run_dir)
    try:
        torch.set_num_threads(training["cpu_threads"])
        seed_everything(
            seed, seed_numpy=True, seed_torch=True,
            deterministic_torch=experiment["deterministic"],
        )
        data = _data(data_config, seed)
        partition_config = data_config["partition"]
        partition_mode = configured_partition_kind(partition_config)
        partitions = partition_clients(
            data.train_labels, training["clients"], kind=partition_mode, seed=seed,
            alpha=partition_config.get("alpha"), client_weights=partition_config.get("client_weights"),
        )
        values.update(
            partition_mode=partition_mode,
            split_sha256=_save_partition(run_dir, data, partitions, mode=partition_mode),
            train_pool_size=data.train_pool_size, validation_pool_size=data.validation_pool_size,
            train_size=len(data.train), validation_size=len(data.validation),
            official_test_size=len(data.test) if data.test is not None else 0,
            smallest_client=min(map(len, partitions)), largest_client=max(map(len, partitions)),
        )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        model = cifar_resnet18()
        resource = None
        if provider is not None:
            payload = measure_model_payload(model)
            values["model_payload"] = asdict(payload)
            values["resource_mode"] = mode if fedeff is not None else "fixed"
            resource = ResourceTraining(
                provider, payload.total_bytes, config["simulation"]["aggregation_time_seconds"],
                [len(indices) for indices in partitions], settings.batch_size,
                epoch_schedule or [settings.local_epochs] * len(partitions), settings=fedeff, mode=mode,
            )
        values["parameters"] = sum(parameter.numel() for parameter in model.parameters())
        values["initial_model_sha256"] = _hash_state(model.state_dict())
        values["initial_parameters_sha256"] = _hash_state(dict(model.named_parameters()))
        if fedeff is not None:
            values["w_seed_sha256"] = values["initial_model_sha256"]
            values["aggregation"] = "fedavg"
        server = FederatedServer(
            model, data.train, data.validation, [indices.tolist() for indices in partitions],
            settings, device, seed=seed, algorithm="fedavg" if fedeff is not None else algorithm_key,
            client_local_epochs=epoch_schedule, fedstop_settings=fedstop,
        )

        training_started = perf_counter()
        epoch_context = (
            CsvRecordWriter(run_dir / "fedstop_epochs.csv", EPOCH_FIELDS)
            if fedstop is not None else nullcontext()
        )
        decisions_context = (
            CsvRecordWriter(run_dir / "scheduler_decisions.csv", DECISION_FIELDS)
            if resource is not None else nullcontext()
        )
        round_fields = ROUND_FIELDS + (ROUND_RESOURCE_FIELDS if resource is not None else ())
        client_fields = CLIENT_FIELDS + (CLIENT_RESOURCE_FIELDS if resource is not None else ())
        with (
            CsvRecordWriter(run_dir / "rounds.csv", round_fields) as rounds,
            CsvRecordWriter(run_dir / "clients.csv", client_fields) as clients,
            epoch_context as epoch_log,
            decisions_context as decisions_log,
        ):
            for round_number in range(1, training["rounds"] + 1):
                resource_round, resource_clients = {}, {}
                decision_error = None
                if resource is None:
                    result = server.run_round(round_number)
                    client_ids = range(len(result.clients))
                else:
                    began = perf_counter_ns()
                    dispatch = resource.prepare(round_number)
                    for row in resource.decision_rows(dispatch, "dispatch"):
                        decisions_log.write(row)
                    sgd_started = perf_counter_ns()
                    result = server.run_round(round_number, round_epochs=dict(dispatch.assignments))
                    sgd_finished = perf_counter_ns()
                    if result.model_payload_bytes != resource.payload:
                        raise ValueError("Model payload changed during the resource-accounted run")
                    client_ids = tuple(cid for cid, _ in dispatch.assignments)
                    completed = dict(zip(client_ids, result.clients, strict=True))
                    summary, timings = resource.account(
                        dispatch, completed, real_round_wall_time=(sgd_finished - began) / 1e9,
                    )
                    next_plan = None
                    if round_number == 1:
                        values["first_round_model_sha256"] = _hash_state(model.state_dict())
                        if fedeff is not None:
                            values["gw0_sha256"] = values["first_round_model_sha256"]
                            try:
                                next_plan = resource.initialize_next(dispatch, completed)
                            except ValueError as exc:
                                decision_error = exc
                    for row in resource.decision_rows(dispatch, "execution", completed, sgd_started, sgd_finished):
                        decisions_log.write(row)
                    if next_plan is not None:
                        for row in resource.initial_plan_rows(next_plan, dispatch):
                            decisions_log.write(row)
                    resource_round = resource.round_fields(dispatch, summary, sgd_started, sgd_finished, next_plan)
                    for timing in timings:
                        row = asdict(timing)
                        resource_clients[timing.client_id] = {
                            **{field: row[field] for field in CLIENT_RESOURCE_FIELDS if field in row},
                            **dispatch.timestamps(sgd_started, sgd_finished),
                            **resource.client_plan_fields(dispatch, timing.client_id),
                            "executed_epochs": completed[timing.client_id].local_epochs,
                        }
                common = {
                    "round": round_number, "algorithm": algorithm, "seed": seed,
                    "global_val_accuracy": result.validation.accuracy,
                    "global_val_loss": result.validation.loss,
                    "model_payload_bytes": result.model_payload_bytes,
                }
                processed = sum(client.samples_processed for client in result.clients)
                for client_id, stats, diagnostic, trace in zip(
                    client_ids, result.clients, result.aggregation, result.epochs, strict=True,
                ):
                    clients.write({
                        **common, **resource_clients.get(client_id, {}), "client_id": client_id, "local_epochs": stats.local_epochs,
                        "local_steps": stats.local_steps, "num_samples": stats.num_samples,
                        "samples_processed": stats.samples_processed, "train_loss": stats.train_loss,
                        "compute_time": stats.compute_time,
                        "sample_weight": diagnostic.sample_weight,
                        "normalized_update_coefficient": diagnostic.normalized_update_coefficient,
                        "model_drift": diagnostic.model_drift,
                        "local_epochs_executed": stats.local_epochs,
                        "local_compute_time": stats.compute_time,
                        "actual_monitoring_overhead": stats.actual_monitoring_overhead,
                        "stop_reason": trace[-1].decision.stop_reason if trace else "fixed_epochs",
                    })
                    if epoch_log is not None and fedstop is not None:
                        for record in trace:
                            decision = record.decision
                            epoch_log.write({
                                "round": round_number, "client_id": client_id, "algorithm": algorithm,
                                "seed": seed, **asdict(decision), "local_epochs_executed": decision.epoch,
                                "local_steps": record.local_steps, "epoch_steps": record.epoch_steps,
                                "lambda": fedstop.drift_price, "local_compute_time": record.local_compute_time,
                                "actual_monitoring_overhead": record.actual_monitoring_overhead,
                                "monitoring_forward_examples": record.monitoring_forward_examples,
                                "monitoring_forward_passes": record.monitoring_forward_passes,
                            })
                rounds.write({
                    **common, **resource_round, "participating_clients": len(result.clients),
                    "total_local_steps": sum(stats.local_steps for stats in result.clients),
                    "num_samples": sum(stats.num_samples for stats in result.clients),
                    "samples_processed": processed,
                    "train_loss": sum(
                        stats.train_loss * stats.samples_processed for stats in result.clients
                    ) / processed,
                    "compute_time": sum(stats.compute_time for stats in result.clients),
                    "round_wall_time": result.wall_time,
                    "global_val_macro_f1": result.validation.macro_f1,
                    "global_val_balanced_accuracy": result.validation.balanced_accuracy,
                    "logical_download_count": len(result.clients),
                    "logical_upload_count": len(result.clients),
                    "logical_payload_bytes": 2 * len(result.clients) * result.model_payload_bytes,
                    "effective_local_steps": result.effective_local_steps,
                    "mean_model_drift": sum(row.model_drift for row in result.aggregation) / len(result.clients),
                    "actual_monitoring_overhead": sum(stat.actual_monitoring_overhead for stat in result.clients),
                })
                if decision_error is not None:
                    raise decision_error
                logger.info(
                    "Round %d/%d | val accuracy %.4f | val loss %.4f | %.2f s",
                    round_number, training["rounds"], result.validation.accuracy,
                    result.validation.loss, result.wall_time,
                )
        values["training_wall_seconds"] = perf_counter() - training_started
        values["final_parameters_sha256"] = _hash_state(dict(model.named_parameters()))
        if values["initial_parameters_sha256"] == values["final_parameters_sha256"]:
            raise RuntimeError("The experiment did not change any trainable model parameters")
        if device.type == "cuda":
            values.update(
                gpu_name=torch.cuda.get_device_name(device),
                gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            )
        torch.save({key: tensor.cpu() for key, tensor in model.state_dict().items()},
                   run_dir / "final_model.pt")
    except BaseException as exc:
        values.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                      wall_seconds=perf_counter() - started)
        _write_metadata(run_dir, values)
        raise

    values.update(status="completed", rounds=training["rounds"], wall_seconds=perf_counter() - started)
    _write_metadata(run_dir, values)
    return run_dir


# Compatibility with direct callers of the original experiment entry point.
run_fedavg = run_experiment
