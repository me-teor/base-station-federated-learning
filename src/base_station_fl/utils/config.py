"""Read and validate version-controlled experiment configurations."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """An experiment configuration could not be loaded or validated."""


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge mappings recursively; a child value replaces an inherited list or scalar."""
    merged = base.copy()
    for key, value in override.items():
        inherited = merged.get(key)
        if isinstance(inherited, dict) and isinstance(value, dict):
            value = _merge(inherited, value)
        merged[key] = value
    return merged


def _read_config(path: Path, parents: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in parents:
        chain = " -> ".join(str(parent) for parent in (*parents, path))
        raise ConfigError(f"Configuration inheritance cycle: {chain}")
    try:
        with path.open(encoding="utf-8-sig") as stream:
            config = yaml.safe_load(stream)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(config, dict) or any(not isinstance(key, str) for key in config):
        raise ConfigError(f"{path} must contain a mapping with string keys")
    if "extends" not in config:
        return config
    parent = config.pop("extends")
    if not isinstance(parent, str) or not parent.strip() or Path(parent).is_absolute():
        raise ConfigError(f"{path}: extends must be a relative YAML path")
    return _merge(_read_config(path.parent / parent, (*parents, path)), config)


def _section(config: Mapping[str, Any], *keys: str) -> dict[str, Any]:
    section: Any = config
    for key in keys:
        section = section.get(key)
        if not isinstance(section, dict):
            raise ConfigError(f"{'.'.join(keys)} must be a mapping")
    return section


def configured_partition_kind(partition: Mapping[str, Any]) -> str:
    """Resolve old saved partition recipes without changing their allocations."""
    kind = partition["kind"]
    if kind == "dirichlet":
        return "joint_skew"
    if kind == "iid" and partition.get("version", 1) == 1:
        return "iid_random"
    return kind


def _validate(config: dict[str, Any]) -> None:
    experiment = _section(config, "experiment")
    for key in ("name", "algorithm"):
        value = experiment.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"experiment.{key} must be a nonempty string")
    seed = experiment.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ConfigError("experiment.seed must be an integer in [0, 2**32)")
    if type(experiment.get("deterministic")) is not bool:
        raise ConfigError("experiment.deterministic must be a YAML boolean")

    partition = _section(config, "data", "partition")
    kind = partition.get("kind")
    if kind not in ("iid", "label_skew", "quantity_skew", "joint_skew", "dirichlet"):
        raise ConfigError("data.partition.kind must be iid, label_skew, quantity_skew, or joint_skew")
    version = partition.get("version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ConfigError("data.partition.version must be 1 or 2")
    alpha = partition.get("alpha")
    if kind in ("label_skew", "joint_skew", "dirichlet"):
        if type(alpha) not in (int, float) or not 0 < alpha < float("inf"):
            raise ConfigError("A Dirichlet partition requires a finite, positive alpha")
    elif alpha is not None:
        raise ConfigError(f"{kind} requires alpha: null")

    for section in ("model", "evaluation", "simulation", "logging"):
        _section(config, section)
    training = _section(config, "training")
    for key in ("clients", "rounds", "local_epochs", "batch_size"):
        value = training.get(key)
        if type(value) is not int or value < 1:
            raise ConfigError(f"training.{key} must be a positive integer")

    if "client_local_epochs" in training:
        epochs = training["client_local_epochs"]
        if (not isinstance(epochs, list) or len(epochs) != training["clients"]
                or not all(type(value) is int and value > 0 for value in epochs)):
            raise ConfigError("training.client_local_epochs must contain one positive integer per client")

    if "client_weights" in partition:
        weights = partition["client_weights"]
        if kind != "quantity_skew":
            raise ConfigError("data.partition.client_weights is only valid for quantity_skew")
        if (not isinstance(weights, list) or len(weights) != training["clients"]
                or not all(type(weight) in (int, float) and 0 < weight < float("inf") for weight in weights)):
            raise ConfigError("Quantity Skew needs one finite positive weight per client")
        if min(weights) == max(weights):
            raise ConfigError("Quantity Skew requires unequal client weights")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML file, resolve relative inheritance, and validate stage-one fields."""
    config = _read_config(Path(path))
    _validate(config)
    return config
