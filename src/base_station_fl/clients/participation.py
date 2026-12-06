"""Participation counters and debt across pre-registered opportunities."""

from dataclasses import dataclass, replace
from fractions import Fraction
from math import isfinite


@dataclass(frozen=True)
class ClientRegistration:
    client_id: int
    num_training_samples: int
    minimum_participation: float

    def __post_init__(self) -> None:
        if type(self.client_id) is not int or self.client_id < 0:
            raise ValueError("client_id must be a nonnegative integer")
        if type(self.num_training_samples) is not int or self.num_training_samples <= 0:
            raise ValueError("num_training_samples must be a positive integer")
        target = self.minimum_participation
        if type(target) not in (int, float) or not 0 <= target <= 1:
            raise ValueError("minimum_participation must be in [0, 1]")


@dataclass(frozen=True)
class ClientParticipation:
    client_id: int
    participation_deficit: float = 0.0
    eligible_opportunity_count: int = 0
    selected_opportunity_count: int = 0
    successful_upload_count: int = 0
    aggregation_inclusion_count: int = 0
    last_successful_upload_time: float | None = None
    last_successful_upload_opportunity: int | None = None
    consecutive_exclusion_count: int = 0
    longest_consecutive_exclusion: int = 0
    consecutive_ineligible_count: int = 0
    total_processed_samples: int = 0
    total_processed_sample_epochs: int = 0


@dataclass(frozen=True)
class ParticipationEvent:
    eligible: bool
    selected: bool
    included: bool
    successful_upload_time: float | None = None
    processed_samples: int = 0
    processed_sample_epochs: int = 0

    def __post_init__(self) -> None:
        if not all(type(flag) is bool for flag in (self.eligible, self.selected, self.included)):
            raise ValueError("Participation flags must be boolean")
        if self.selected and not self.eligible:
            raise ValueError("Only eligible clients can be selected")
        if self.successful_upload_time is not None:
            if not self.selected or not isfinite(self.successful_upload_time) or self.successful_upload_time < 0:
                raise ValueError("A successful upload requires selection and a finite nonnegative time")
        if self.included and (self.successful_upload_time is None or self.processed_samples == 0):
            raise ValueError("Inclusion requires a successful upload and processed samples")
        counts = (self.processed_samples, self.processed_sample_epochs)
        if any(type(value) is not int or value < 0 for value in counts):
            raise ValueError("Processed sample counts must be nonnegative integers")
        if self.processed_sample_epochs < self.processed_samples or (any(counts) and not self.selected):
            raise ValueError("Processed occurrences require selection and cover at least the distinct samples")


def apply_participation_event(
    state: ClientParticipation, registration: ClientRegistration, opportunity_id: int, event: ParticipationEvent,
) -> ClientParticipation:
    """Apply one finalized event. The opportunity ledger enforces exactly-once sequencing."""
    if state.client_id != registration.client_id:
        raise ValueError("Client state and registration differ")
    uploaded = event.successful_upload_time is not None
    if uploaded and state.last_successful_upload_opportunity is not None:
        if (opportunity_id <= state.last_successful_upload_opportunity or
                event.successful_upload_time < state.last_successful_upload_time):
            raise ValueError("Successful upload events must be chronological")
    # Use decimal rational inputs so ordinary configured rates do not break rotation ties by drift.
    debt = max(0, Fraction(str(state.participation_deficit)) +
               Fraction(str(registration.minimum_participation)) - int(event.included))
    excluded = 0 if event.included else state.consecutive_exclusion_count + 1
    return replace(
        state,
        participation_deficit=float(debt),
        eligible_opportunity_count=state.eligible_opportunity_count + event.eligible,
        selected_opportunity_count=state.selected_opportunity_count + event.selected,
        successful_upload_count=state.successful_upload_count + uploaded,
        aggregation_inclusion_count=state.aggregation_inclusion_count + event.included,
        last_successful_upload_time=event.successful_upload_time if uploaded else state.last_successful_upload_time,
        last_successful_upload_opportunity=opportunity_id if uploaded else state.last_successful_upload_opportunity,
        consecutive_exclusion_count=excluded,
        longest_consecutive_exclusion=max(state.longest_consecutive_exclusion, excluded),
        consecutive_ineligible_count=0 if event.eligible else state.consecutive_ineligible_count + 1,
        total_processed_samples=state.total_processed_samples + event.processed_samples,
        total_processed_sample_epochs=state.total_processed_sample_epochs + event.processed_sample_epochs,
    )
