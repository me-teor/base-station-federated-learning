"""Account for independent client paths and a synchronous round barrier."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from statistics import mean

from .computation import ComputeProfile, Workload, validate_seconds
from .network import Link, Transfer, validate_payload_bytes


@dataclass(frozen=True)
class ClientResources:
    link: Link
    compute: ComputeProfile


@dataclass(frozen=True)
class ClientTiming:
    round: int
    client_id: int
    downlink_rate_mbps: float
    uplink_rate_mbps: float
    downlink_available: bool
    uplink_available: bool
    speed_multiplier: float
    load_factor: float
    requested_local_steps: int
    local_steps: int
    download_time: float
    sgd_time: float
    monitoring_time: float
    computation_time: float
    upload_time: float
    completion_time: float
    waiting_time: float
    upload_bytes: int
    download_bytes: int
    download_status: str
    upload_status: str
    success: bool
    real_compute_time: float | None


@dataclass(frozen=True)
class RoundTiming:
    round: int
    selected_clients: int
    simulated_round_time: float
    cumulative_simulated_time: float
    aggregation_time: float
    total_upload_bytes: int
    total_download_bytes: int
    total_communication_bytes: int
    cumulative_upload_bytes: int
    cumulative_download_bytes: int
    cumulative_communication_bytes: int
    successful_uploads: int
    failed_uploads: int
    successful_downloads: int
    failed_downloads: int
    average_waiting_time: float
    maximum_waiting_time: float
    straggler_client_id: int | None
    real_round_wall_time: float | None


class SynchronousSimulator:
    """Keep per-run timing and byte counters, with resource snapshots supplied per round."""

    def __init__(self, model_payload_bytes: int, aggregation_time_seconds: float) -> None:
        validate_payload_bytes(model_payload_bytes)
        validate_seconds(aggregation_time_seconds, "Aggregation time")
        self.model_payload_bytes = model_payload_bytes
        self.aggregation_time_seconds = aggregation_time_seconds
        self._round = 0
        self._time = 0.0
        self._uploaded = 0
        self._downloaded = 0

    def run_round(
        self,
        round_number: int,
        participants: Mapping[int, tuple[ClientResources, Workload]],
        *,
        real_round_wall_time: float | None = None,
    ) -> tuple[RoundTiming, tuple[ClientTiming, ...]]:
        """Simulate the selected clients in parallel, including direction-specific timeouts."""
        if type(round_number) is not int or round_number != self._round + 1:
            raise ValueError("Simulation rounds must start at one and be consecutive")
        if any(type(client_id) is not int or client_id < 0 for client_id in participants):
            raise ValueError("Client IDs must be nonnegative integers")
        if real_round_wall_time is not None:
            validate_seconds(real_round_wall_time, "Real round wall time")

        clients = tuple(
            self._client_timing(round_number, client_id, resources, workload)
            for client_id, (resources, workload) in sorted(participants.items())
        )
        # With independent links, paths overlap. The longest path controls the barrier.
        slowest = max(clients, key=lambda client: client.completion_time, default=None)
        barrier = slowest.completion_time if slowest is not None else 0.0
        clients = tuple(replace(client, waiting_time=barrier - client.completion_time) for client in clients)
        successful_uploads = sum(client.success for client in clients)
        aggregation = self.aggregation_time_seconds if successful_uploads else 0.0
        elapsed = barrier + aggregation
        cumulative_time = self._time + elapsed
        validate_seconds(cumulative_time, "Cumulative simulated time")
        uploaded = sum(client.upload_bytes for client in clients)
        downloaded = sum(client.download_bytes for client in clients)
        failed_downloads = sum(client.download_status == "failed" for client in clients)
        waiting = [client.waiting_time for client in clients]

        result = RoundTiming(
            round=round_number, selected_clients=len(clients), simulated_round_time=elapsed,
            cumulative_simulated_time=cumulative_time, aggregation_time=aggregation,
            total_upload_bytes=uploaded, total_download_bytes=downloaded,
            total_communication_bytes=uploaded + downloaded,
            cumulative_upload_bytes=self._uploaded + uploaded,
            cumulative_download_bytes=self._downloaded + downloaded,
            cumulative_communication_bytes=self._uploaded + self._downloaded + uploaded + downloaded,
            successful_uploads=successful_uploads,
            failed_uploads=sum(client.upload_status == "failed" for client in clients),
            successful_downloads=len(clients) - failed_downloads, failed_downloads=failed_downloads,
            average_waiting_time=mean(waiting) if waiting else 0.0,
            maximum_waiting_time=max(waiting, default=0.0),
            straggler_client_id=slowest.client_id if slowest is not None else None,
            real_round_wall_time=real_round_wall_time,
        )
        self._round = round_number
        self._time = cumulative_time
        self._uploaded += uploaded
        self._downloaded += downloaded
        return result, clients

    def _client_timing(
        self, round_number: int, client_id: int, resources: ClientResources, workload: Workload,
    ) -> ClientTiming:
        link, compute = resources.link, resources.compute
        download = link.download(self.model_payload_bytes)
        if download.success:
            sgd, monitoring = compute.estimate(workload)
            upload = link.upload(self.model_payload_bytes)
            upload_status = "success" if upload.success else "failed"
        else:
            sgd = monitoring = 0.0
            upload = Transfer(False, 0.0, 0)
            upload_status = "not_attempted"
        completion = download.seconds + sgd + monitoring + upload.seconds
        validate_seconds(completion, "Client completion time")
        return ClientTiming(
            round=round_number, client_id=client_id,
            downlink_rate_mbps=link.downlink_mbps, uplink_rate_mbps=link.uplink_mbps,
            downlink_available=link.downlink_available, uplink_available=link.uplink_available,
            speed_multiplier=compute.speed_multiplier, load_factor=compute.load_factor,
            requested_local_steps=workload.local_steps,
            local_steps=workload.local_steps if download.success else 0,
            download_time=download.seconds, sgd_time=sgd, monitoring_time=monitoring,
            computation_time=sgd + monitoring, upload_time=upload.seconds,
            completion_time=completion, waiting_time=0.0, upload_bytes=upload.payload_bytes,
            download_bytes=download.payload_bytes, download_status="success" if download.success else "failed",
            upload_status=upload_status, success=upload.success, real_compute_time=workload.real_compute_time,
        )
