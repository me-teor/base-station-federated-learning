"""Window statistics over finalized Proposed Candidate opportunities."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, fsum
from statistics import mean

from ..clients.participation import ClientRegistration
from ..data.partition import PartitionSummary
from ..simulator.opportunity_ledger import OpportunityLedger


def partition_label_counts(summary: PartitionSummary, client_ids: Iterable[int]) -> dict[int, tuple[int, ...]]:
    """Associate the existing partition summary rows with their ordered client IDs."""
    ids = tuple(client_ids)
    if len(ids) != len(summary.counts) or len(set(ids)) != len(ids):
        raise ValueError("Partition summary rows must correspond to unique client IDs")
    return {cid: tuple(map(int, counts)) for cid, counts in zip(ids, summary.counts)}


@dataclass(frozen=True)
class ClientFairness:
    client_id: int
    registered_opportunities: int
    eligible_opportunities: int
    selected_opportunities: int
    successful_uploads: int
    aggregation_inclusions: int
    eligibility_rate: float
    selected_rate: float
    eligible_selected_rate: float | None
    successful_upload_rate: float
    eligible_successful_upload_rate: float | None
    participation_rate: float
    eligible_participation_rate: float | None
    longest_consecutive_exclusion: int
    longest_consecutive_eligible_exclusion: int
    longest_consecutive_ineligible: int
    mean_participation_deficit: float
    final_participation_deficit: float
    aggregation_contribution_weight: float | None
    processed_samples: int
    processed_sample_epochs: int
    processed_sample_contribution: float | None
    successful_upload_times: tuple[float, ...]
    successful_upload_intervals_seconds: tuple[float, ...]
    mean_upload_interval_seconds: float | None
    target_inclusions: int | None
    eligible_coverage_gap: int | None
    realized_participation_gap: int | None


@dataclass(frozen=True)
class FairnessWindow:
    start_opportunity: int
    end_opportunity: int
    observed_opportunities: int
    complete: bool
    communication_rounds: int
    successful_aggregations: int
    dispatch_slots: int
    target_slot_gap: int | None
    structural_target_infeasible: bool | None
    observed_target_met: bool | None
    label_shift_status: str
    global_label_distribution: tuple[float, ...] | None
    selected_label_distribution: tuple[float, ...] | None
    label_total_variation: float | None
    clients: tuple[ClientFairness, ...]


def aggregation_weights(
    registrations: tuple[ClientRegistration, ...], included_ids: tuple[int, ...],
) -> dict[int, float]:
    """Use registered shard sizes for the clients actually included in one aggregation."""
    included = set(included_ids)
    sizes = {item.client_id: item.num_training_samples for item in registrations if item.client_id in included}
    if sizes.keys() != included:
        raise ValueError("Aggregation weights require registered client IDs")
    total = sum(sizes.values())
    return {cid: count / total for cid, count in sizes.items()}


def _longest_run(values: Iterable[bool]) -> int:
    longest = current = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _label_shift(
    registrations: tuple[ClientRegistration, ...], clients: tuple[ClientFairness, ...],
    label_counts: Mapping[int, tuple[int, ...]] | None,
) -> tuple[str, tuple[float, ...] | None, tuple[float, ...] | None, float | None]:
    if label_counts is None or not {item.client_id for item in registrations} <= label_counts.keys():
        return "missing_label_counts", None, None, None
    counts = [tuple(label_counts[item.client_id]) for item in registrations]
    width = len(counts[0])
    if label_counts.keys() != {item.client_id for item in registrations} or not width or any(
        len(row) != width or any(type(value) is not int or value < 0 for value in row) or
        sum(row) != item.num_training_samples for row, item in zip(counts, registrations)
    ):
        raise ValueError("Label counts must match registered shard sizes and a common class order")
    columns = tuple(zip(*counts))
    n = sum(item.num_training_samples for item in registrations)
    global_dist = tuple(sum(column) / n for column in columns)
    if clients[0].aggregation_contribution_weight is None:
        return "no_successful_aggregation", global_dist, None, None
    selected_dist = tuple(fsum(
        client.aggregation_contribution_weight * count / item.num_training_samples
        for client, count, item in zip(clients, column, registrations)
    ) for column in columns)
    tv = 0.5 * fsum(abs(q - p) for q, p in zip(selected_dist, global_dist))
    return "available", global_dist, selected_dist, tv


def summarize_fairness(
    ledger: OpportunityLedger, start_opportunity: int, end_opportunity: int, *,
    label_counts: Mapping[int, tuple[int, ...]] | None = None,
) -> FairnessWindow:
    """Summarize an inclusive registered window or its observed prefix."""
    if (type(start_opportunity) is not int or type(end_opportunity) is not int or
            not 1 <= start_opportunity <= end_opportunity <= ledger.max_opportunities):
        raise ValueError("Use an inclusive fairness window within the pre-registered schedule")
    records = ledger.records[start_opportunity - 1:end_opportunity]
    n = len(records)
    window_size = end_opportunity - start_opportunity + 1
    if not n:
        raise ValueError("The fairness window has no finalized opportunities")
    complete = n == window_size
    complete_weights = [
        aggregation_weights(ledger.registrations, record.included_client_ids)
        for record in records if record.included_client_ids
    ]
    total_processed = sum(event.processed_sample_epochs for record in records for _, event in record.events)
    histories = [dict(record.events) for record in records]
    clients = []
    for index, registration in enumerate(ledger.registrations):
        cid = registration.client_id
        events = [history[cid] for history in histories]
        states = [record.after[index] for record in records]
        eligible = sum(item.eligible for item in events)
        selected = sum(item.selected for item in events)
        included = sum(item.included for item in events)
        times = tuple(item.successful_upload_time for item in events if item.successful_upload_time is not None)
        intervals = tuple(right - left for left, right in zip(times, times[1:]))
        processed = sum(item.processed_sample_epochs for item in events)
        target = ceil(Fraction(str(registration.minimum_participation)) * window_size) if complete else None
        clients.append(ClientFairness(
            client_id=cid, registered_opportunities=n, eligible_opportunities=eligible,
            selected_opportunities=selected, successful_uploads=len(times), aggregation_inclusions=included,
            eligibility_rate=eligible / n, selected_rate=selected / n,
            eligible_selected_rate=_ratio(selected, eligible), successful_upload_rate=len(times) / n,
            eligible_successful_upload_rate=_ratio(len(times), eligible), participation_rate=included / n,
            eligible_participation_rate=_ratio(included, eligible),
            longest_consecutive_exclusion=_longest_run(not item.included for item in events),
            longest_consecutive_eligible_exclusion=_longest_run(item.eligible and not item.included for item in events),
            longest_consecutive_ineligible=_longest_run(not item.eligible for item in events),
            mean_participation_deficit=mean(state.participation_deficit for state in states),
            final_participation_deficit=states[-1].participation_deficit,
            aggregation_contribution_weight=(mean(weights.get(cid, 0.0) for weights in complete_weights)
                                             if complete_weights else None),
            processed_samples=sum(item.processed_samples for item in events), processed_sample_epochs=processed,
            processed_sample_contribution=_ratio(processed, total_processed), successful_upload_times=times,
            successful_upload_intervals_seconds=intervals, mean_upload_interval_seconds=mean(intervals) if intervals else None,
            target_inclusions=target, eligible_coverage_gap=max(0, target - eligible) if complete else None,
            realized_participation_gap=max(0, target - included) if complete else None,
        ))
    clients = tuple(clients)
    dispatch_slots = sum(len(record.selected_client_ids) for record in records)
    slot_gap = max(0, sum(item.target_inclusions for item in clients) - dispatch_slots) if complete else None
    label_status, global_dist, selected_dist, tv = _label_shift(ledger.registrations, clients, label_counts)
    return FairnessWindow(
        start_opportunity, end_opportunity, n, complete,
        sum(record.communication_round is not None for record in records), len(complete_weights), dispatch_slots,
        slot_gap, bool(slot_gap or any(item.eligible_coverage_gap for item in clients)) if complete else None,
        not any(item.realized_participation_gap for item in clients) if complete else None,
        label_status, global_dist, selected_dist, tv, clients,
    )
