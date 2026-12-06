"""Run repeatable analytical scenarios or replay historical SGD-step traces."""

import csv
import json
import platform
import re
import subprocess
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import yaml

from ..utils.config import load_config
from ..utils.records import CsvRecordWriter
from .computation import Workload, validate_seconds
from .network import ModelPayload, measure_model_payload
from .resources import ResourceProvider, _client_id, _round_number
from .simulator import ClientResources, ClientTiming, RoundTiming, SynchronousSimulator


@dataclass
class Scenario:
    config: dict
    payload: ModelPayload
    snapshots: dict[int, dict[int, ClientResources]]
    workloads: dict[int, dict[int, Workload]]
    real_rounds: dict[int, float]
    provenance: dict

    @property
    def name(self) -> str:
        return self.config["experiment"]["name"]


def _replay_trace(path: Path, count: int, rounds: int, payload: int) -> tuple[dict, dict, dict]:
    workloads = {number: {} for number in range(1, rounds + 1)}
    real_rounds = {}
    provenance = {"kind": "historical_steps", "source_run": path.name}
    for name in ("clients.csv", "rounds.csv", "metadata.json"):
        provenance[f"{name}_sha256"] = sha256((path / name).read_bytes()).hexdigest()
    with (path / "metadata.json").open(encoding="utf-8") as stream:
        info = json.load(stream)
    if info["status"] != "completed" or info["rounds"] != rounds:
        raise ValueError("Replay requires a completed run with the configured number of rounds")
    for field in ("algorithm", "git_commit", "git_dirty", "seed", "split_sha256", "initial_model_sha256"):
        provenance[field] = info.get(field)
    with (path / "clients.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            number = _round_number(int(row["round"]), rounds)
            client_id = _client_id(int(row["client_id"]), count)
            if client_id in workloads[number] or int(row["model_payload_bytes"]) != payload:
                raise ValueError("Replay client row has a duplicate ID or a different model payload")
            workloads[number][client_id] = Workload(
                local_steps=int(row["local_steps"]),
                reference_monitoring_seconds=float(row.get("actual_monitoring_overhead") or 0),
                real_compute_time=float(row.get("local_compute_time") or row["compute_time"]),
            )
    with (path / "rounds.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            number = _round_number(int(row["round"]), rounds)
            if number in real_rounds or int(row["model_payload_bytes"]) != payload:
                raise ValueError("Replay round has a duplicate ID or a different model payload")
            if int(row["participating_clients"]) != len(workloads[number]):
                raise ValueError(f"Replay round {number} has incomplete client records")
            measured = float(row["round_wall_time"])
            validate_seconds(measured, "Historical round wall time")
            real_rounds[number] = measured
    if real_rounds.keys() != workloads.keys():
        raise ValueError("Replay trace does not match the configured rounds")
    return workloads, real_rounds, provenance


def load_scenario(path: Path) -> Scenario:
    """Resolve YAML, measure an untrained CPU state, and build workload/resource schedules."""
    from ..models.resnet18 import cifar_resnet18

    config = load_config(path)
    name = config["experiment"]["name"]
    if not re.fullmatch("[a-z0-9][a-z0-9-]*", name):
        raise ValueError("Simulation experiment name must use lowercase letters, digits and hyphens")
    model, training, simulation = config["model"], config["training"], config["simulation"]
    if simulation["round_mode"] != "synchronous" or training.get("enabled") is not False:
        raise ValueError("Resource simulation requires synchronous rounds and training.enabled: false")
    if model["name"] != "cifar_resnet18" or model.get("dtype", "float32") != "float32":
        raise ValueError("The simulation CLI currently supports full FP32 CIFAR-ResNet18")
    validate_seconds(simulation["aggregation_time_seconds"], "Aggregation time")
    rounds, count = training["rounds"], training["clients"]
    _round_number(simulation.get("representative_round", 1), rounds)
    for number, label in simulation.get("plot_round_labels", {}).items():
        _round_number(number, rounds)
        if not isinstance(label, str) or not label.strip():
            raise ValueError("A plot round label must be a nonempty string")
    provider = ResourceProvider(simulation, count, rounds)
    workload = simulation["workload"]
    steps, source = workload.get("synthetic_steps"), workload.get("replay_dir")
    if (steps is None) == (source is None):
        raise ValueError("Choose exactly one of workload.synthetic_steps and workload.replay_dir")
    payload = measure_model_payload(cifar_resnet18().float())
    if source is not None:
        if simulation.get("participation"):
            raise ValueError("Replay participation is read from the historical client rows")
        workloads, real_rounds, provenance = _replay_trace(Path(source), count, rounds, payload.total_bytes)
        if provenance["seed"] != config["experiment"]["seed"]:
            raise ValueError("The replay scenario seed must match the source run")
    else:
        job = Workload(steps)
        workloads = {
            number: dict.fromkeys((cid for cid, _ in provider.for_round(number).clients), job)
            for number in range(1, rounds + 1)
        }
        real_rounds, provenance = {}, {"kind": "synthetic_steps"}
    return Scenario(config, payload, provider.snapshots, workloads, real_rounds, provenance)


def _git_state() -> dict:
    values = {}
    for field, args in (("git_commit", ("rev-parse", "HEAD")), ("git_dirty", ("status", "--porcelain"))):
        try:
            result = subprocess.run(
                ["git", "--no-optional-locks", *args], capture_output=True, text=True, check=False,
            )
            value = result.stdout.strip()
            values[field] = None if result.returncode else bool(value) if field == "git_dirty" else value
        except OSError:
            values[field] = None
    return values


def _write_scenario(scenario: Scenario, suite: Path, git_state: dict) -> Path:
    destination = suite / scenario.name
    destination.mkdir(exist_ok=False)
    config = scenario.config
    simulation = config["simulation"]
    simulator = SynchronousSimulator(scenario.payload.total_bytes, simulation["aggregation_time_seconds"])
    with (destination / "config.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)
    profiles = {}
    with (
        CsvRecordWriter(destination / "rounds.csv", (field.name for field in fields(RoundTiming))) as rounds,
        CsvRecordWriter(destination / "clients.csv", (field.name for field in fields(ClientTiming))) as clients,
    ):
        for number, workload in scenario.workloads.items():
            profiles = scenario.snapshots.get(number, profiles)
            participants = {i: (profiles[i], job) for i, job in workload.items()}
            summary, records = simulator.run_round(
                number, participants, real_round_wall_time=scenario.real_rounds.get(number),
            )
            rounds.write(asdict(summary))
            for client in records:
                clients.write(asdict(client))
    metadata = {
        "status": "completed", "scenario": scenario.name,
        "label": simulation.get("label", scenario.name), "seed": config["experiment"]["seed"],
        "python": platform.python_version(), "payload": asdict(scenario.payload),
        "workload": scenario.provenance, "real_training_performed": False,
        "representative_round": simulation.get("representative_round", 1),
        "plot_round_labels": simulation.get("plot_round_labels", {}),
        "event_clients": sorted({event["client_id"] for event in simulation.get("events", [])}),
        **git_state,
    }
    with (destination / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    return destination


def run_simulations(paths: list[Path], *, make_figures: bool = False) -> Path:
    """Write new scenario logs to a unique suite directory."""
    scenarios = [load_scenario(path) for path in paths]
    if not scenarios or len({scenario.name for scenario in scenarios}) != len(scenarios):
        raise ValueError("Provide at least one simulation with a unique experiment name")
    roots = {Path(scenario.config["logging"]["output_root"]).resolve() for scenario in scenarios}
    if len(roots) != 1:
        raise ValueError("Simulation suite configurations must share an output root")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = roots.pop() / "simulations" / f"stage4-{timestamp}-{uuid4().hex[:8]}"
    git_state = _git_state()
    destination.mkdir(parents=True, exist_ok=False)
    runs = [_write_scenario(scenario, destination, git_state) for scenario in scenarios]
    if make_figures:
        from .plotting import plot_simulations

        plot_simulations(runs, destination / "figures")
    return destination
