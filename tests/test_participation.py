import unittest

from base_station_fl.clients.participation import (
    ClientParticipation, ClientRegistration, ParticipationEvent, apply_participation_event,
)


class ParticipationTests(unittest.TestCase):
    def setUp(self):
        self.registration = ClientRegistration(7, 10, 0.3)
        self.state = ClientParticipation(7)

    def test_continuous_debt_update_and_zero_floor(self):
        for oid in range(1, 4):
            self.state = apply_participation_event(
                self.state, self.registration, oid, ParticipationEvent(True, False, False)
            )
        self.assertEqual(self.state.participation_deficit, 0.9)
        self.state = apply_participation_event(
            self.state, self.registration, 4, ParticipationEvent(True, True, True, 4, 10, 20)
        )
        self.assertEqual(self.state.participation_deficit, 0.2)
        self.state = apply_participation_event(
            self.state, self.registration, 5, ParticipationEvent(True, True, True, 5, 10, 10)
        )
        self.assertEqual(self.state.participation_deficit, 0)

    def test_upload_and_aggregation_counters_are_separate(self):
        state = apply_participation_event(
            self.state, self.registration, 1, ParticipationEvent(True, True, False, 0.8, 10, 20)
        )
        self.assertEqual((state.successful_upload_count, state.aggregation_inclusion_count), (1, 0))
        self.assertEqual((state.last_successful_upload_time, state.last_successful_upload_opportunity), (0.8, 1))
        self.assertEqual(state.participation_deficit, 0.3)
        self.assertEqual((state.total_processed_samples, state.total_processed_sample_epochs), (10, 20))

    def test_missed_updates_advance_distinct_exclusion_streaks(self):
        eligible = ParticipationEvent(True, False, False)
        ineligible = ParticipationEvent(False, False, False)
        included = ParticipationEvent(True, True, True, 4, 10, 10)
        for oid, event in enumerate((eligible, ineligible, ineligible, included, eligible), 1):
            self.state = apply_participation_event(self.state, self.registration, oid, event)
        self.assertEqual(self.state.longest_consecutive_exclusion, 3)
        self.assertEqual((self.state.consecutive_exclusion_count, self.state.consecutive_ineligible_count), (1, 0))

    def test_participation_cannot_include_unselected_or_missing_upload(self):
        with self.assertRaises(ValueError):
            ParticipationEvent(False, True, False)
        with self.assertRaises(ValueError):
            ParticipationEvent(True, True, True)
