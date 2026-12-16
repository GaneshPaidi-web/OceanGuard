"""Tests for the shore-camera track-summary filter."""

from __future__ import annotations

import unittest

from video_processor import (
    SHORE_NORMAL_MIN_OBSERVATIONS,
    filter_shore_track_summary,
)


class TrackSummaryFilterTests(unittest.TestCase):
    @staticmethod
    def _summary(track_id: int, risk: str, observations: int) -> dict:
        return {
            "track_id": track_id,
            "max_risk": risk,
            "observations": observations,
        }

    def test_shore_always_keeps_drowning_and_distress(self):
        data = {
            1: self._summary(1, "DROWNING", 1),
            2: self._summary(2, "DISTRESS", 1),
        }

        kept = filter_shore_track_summary(data, "shore")

        self.assertEqual(set(kept), {1, 2})

    def test_shore_drops_short_normal_tracks(self):
        data = {
            1: self._summary(1, "NORMAL", 1),
            2: self._summary(2, "NORMAL", 2),
            3: self._summary(3, "NORMAL", 3),
            4: self._summary(4, "NORMAL", 4),
        }

        kept = filter_shore_track_summary(data, "shore")

        self.assertEqual(set(kept), {3, 4})

    def test_shore_threshold_is_three_observations(self):
        self.assertEqual(SHORE_NORMAL_MIN_OBSERVATIONS, 3)

        data = {1: self._summary(1, "NORMAL", 3)}
        self.assertIn(1, filter_shore_track_summary(data, "shore"))
        self.assertNotIn(
            1,
            filter_shore_track_summary(
                {1: self._summary(1, "NORMAL", 3)},
                "shore",
                min_normal_observations=4,
            ),
        )

    def test_pole_summary_is_not_filtered(self):
        data = {1: self._summary(1, "NORMAL", 1)}

        kept = filter_shore_track_summary(data, "pole")

        self.assertEqual(set(kept), {1})

    def test_input_summary_is_not_mutated(self):
        data = {
            1: self._summary(1, "NORMAL", 1),
            2: self._summary(2, "DROWNING", 1),
        }

        filter_shore_track_summary(data, "shore")

        self.assertEqual(set(data), {1, 2})


if __name__ == "__main__":
    unittest.main()
