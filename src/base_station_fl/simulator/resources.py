"""Resolve one immutable effective resource snapshot per communication round."""

from dataclasses import dataclass

from .computation import ComputeProfile
from .network import Link
from .simulator import ClientResources


@dataclass(frozen=True)
class ResourceSnapshot:
    version: int
    clients: tuple[tuple[int, ClientResources], ...]


def _client_id(client_id: int, count: int) -> int:
    if type(client_id) is not int or not 0 <= client_id < count:
        raise ValueError(f"Client ID must be an integer in [0, {count})")
    return client_id


def _round_number(number: int, rounds: int) -> int:
    if type(number) is not int or not 1 <= number <= rounds:
        raise ValueError(f"Event or workload round must be an integer in [1, {rounds}]")
    return number


def _profile(spec: dict, resources: dict) -> ClientResources:
    allowed = {
        "uplink", "downlink", "compute", "fixed_latency_seconds", "failure_timeout_seconds",
        "uplink_available", "downlink_available", "load_factor",
    }
    unknown = spec.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown client resource fields: {sorted(unknown)}")
    return ClientResources(
        Link(
            resources["uplink_mbps"][spec["uplink"]], resources["downlink_mbps"][spec["downlink"]],
            spec.get("fixed_latency_seconds", resources.get("fixed_latency_seconds", 0.0)),
            spec.get("failure_timeout_seconds", resources.get("failure_timeout_seconds", 0.0)),
            spec.get("uplink_available", True), spec.get("downlink_available", True),
        ),
        ComputeProfile(
            resources["reference_seconds_per_step"], resources["compute_multipliers"][spec["compute"]],
            spec.get("load_factor", 1.0),
        ),
    )


def _resource_schedule(simulation: dict, count: int, rounds: int) -> dict[int, dict[int, ClientResources]]:
    resources = simulation["resources"]
    specs = resources["clients"]
    if not isinstance(specs, list) or len(specs) != count or not all(isinstance(spec, dict) for spec in specs):
        raise ValueError("simulation.resources.clients must specify one resource mapping per client")
    initial = {client_id: spec.copy() for client_id, spec in enumerate(specs)}
    profiles = {client_id: _profile(spec, resources) for client_id, spec in initial.items()}
    snapshots = {1: profiles}
    seen = set()
    for event in sorted(simulation.get("events", []), key=lambda event: event["round"]):
        number = _round_number(event["round"], rounds)
        client_id = _client_id(event["client_id"], count)
        changes = {key: value for key, value in event.items() if key not in ("round", "client_id")}
        if not changes or (number, client_id) in seen:
            raise ValueError("Each resource event must change fields and be unique per round/client")
        seen.add((number, client_id))
        initial[client_id].update(changes)
        profiles = {**profiles, client_id: _profile(initial[client_id], resources)}
        snapshots[number] = profiles
    return snapshots


def _select_clients(simulation: dict, count: int, rounds: int) -> dict[int, tuple[int, ...]]:
    default = tuple(range(count))
    selected = dict.fromkeys(range(1, rounds + 1), default)
    seen = set()
    for selection in simulation.get("participation", []):
        number = _round_number(selection["round"], rounds)
        clients = tuple(_client_id(client_id, count) for client_id in selection["clients"])
        if number in seen or len(clients) != len(set(clients)):
            raise ValueError("Participation overrides must have unique rounds and client IDs")
        seen.add(number)
        selected[number] = clients
    return selected


class ResourceProvider:
    """Share YAML resource events and participation between training and analytical runs."""

    def __init__(self, simulation: dict, count: int, rounds: int, *, require_online: bool = False):
        if simulation.get("round_mode") != "synchronous":
            raise ValueError("Resource snapshots require synchronous rounds")
        self.snapshots = _resource_schedule(simulation, count, rounds)
        selected = _select_clients(simulation, count, rounds)
        if require_online and any(
            not client.link.uplink_available or not client.link.downlink_available
            for state in self.snapshots.values() for client in state.values()
        ):
            raise ValueError("Closed-loop training in this stage only supports online links")
        if require_online and any(not clients for clients in selected.values()):
            raise ValueError("Closed-loop training requires at least one participant per round")
        self._rounds = rounds
        self._effective: dict[int, ResourceSnapshot] = {}
        profiles = self.snapshots[1]
        previous = None
        for number, ids in selected.items():
            profiles = self.snapshots.get(number, profiles)
            clients = tuple((cid, profiles[cid]) for cid in sorted(ids))
            if previous is None or clients != previous.clients:
                previous = ResourceSnapshot(1 if previous is None else previous.version + 1, clients)
            self._effective[number] = previous

    def for_round(self, round_number: int) -> ResourceSnapshot:
        """Read effective resources without advancing the simulation clock."""
        return self._effective[_round_number(round_number, self._rounds)]
