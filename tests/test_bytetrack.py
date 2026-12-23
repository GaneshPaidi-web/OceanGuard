"""Tests for the integrated ByteTrack person tracker."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as config_module  # noqa: E402
from detection_pipeline import (  # noqa: E402
    FALLBACK_TRACK_ID_BASE,
    ByteTrackPersonTracker,
    PersonTracker,
    PipelineConfig,
    create_person_tracker,
)


def _det(x=100.0, y=100.0, w=40.0, h=120.0, confidence=0.3):
    return {
        "box": [x, y, x + w, y + h],
        "confidence": confidence,
        "class_id": 0,
        "source": "yolo",
    }


class ByteTrackPersonTrackerTests(unittest.TestCase):
    def test_assigns_first_frame_id_confirms_and_keeps_id_across_gap(self):
        tracker = ByteTrackPersonTracker(
            max_age=3,
            high_thresh=0.10,
            low_thresh=0.05,
            new_track_thresh=0.10,
            track_buffer=3,
            fuse_score=False,
        )

        first = tracker.update([_det(x=100.0)], 0.0)[0]
        self.assertEqual(first["track_id"], 1)
        self.assertFalse(first["confirmed"])
        self.assertEqual(first["consecutive_hits"], 1)

        second = tracker.update([_det(x=102.0)], 0.5)[0]
        self.assertEqual(second["track_id"], 1)
        self.assertEqual(second["consecutive_hits"], 2)
        self.assertFalse(second["confirmed"])

        third = tracker.update([_det(x=104.0)], 1.0)[0]
        self.assertEqual(third["track_id"], 1)
        self.assertEqual(third["consecutive_hits"], 3)
        self.assertTrue(third["confirmed"])
        self.assertEqual(tracker.confirmed_count(), 1)

        # One missing sampled frame at 2 FPS must not break the ID.
        self.assertEqual(tracker.update([], 1.5), {})
        self.assertIn(1, tracker.tracks)
        reacquired = tracker.update([_det(x=106.0)], 2.0)[0]
        self.assertEqual(reacquired["track_id"], 1)
        self.assertTrue(reacquired["confirmed"])
        self.assertEqual(reacquired["consecutive_hits"], 1)

        # After the 3-frame buffer expires the lost track is forgotten.
        for step in range(4):
            tracker.update([], 2.5 + 0.5 * step)
        self.assertEqual(tracker.tracks, {})

        # Reset starts IDs from 1 again.
        tracker.reset()
        reset_first = tracker.update([_det(x=300.0)], 10.0)[0]
        self.assertEqual(reset_first["track_id"], 1)
        self.assertEqual(reset_first["consecutive_hits"], 1)
        self.assertFalse(reset_first["confirmed"])

    def test_two_people_keep_distinct_stable_ids(self):
        tracker = ByteTrackPersonTracker(
            max_age=3,
            high_thresh=0.10,
            low_thresh=0.05,
            new_track_thresh=0.10,
            track_buffer=3,
            fuse_score=False,
        )
        first = tracker.update(
            [_det(x=40.0), _det(x=400.0)], 0.0
        )
        ids_first = [first[0]["track_id"], first[1]["track_id"]]
        self.assertNotEqual(ids_first[0], ids_first[1])

        second = tracker.update(
            [_det(x=44.0), _det(x=404.0)], 0.5
        )
        ids_second = [second[0]["track_id"], second[1]["track_id"]]
        self.assertEqual(ids_first, ids_second)

    def test_uncovered_low_confidence_detection_uses_stable_fallback_id(self):
        tracker = ByteTrackPersonTracker(
            max_age=3,
            high_thresh=0.50,
            low_thresh=0.40,
            new_track_thresh=0.50,
            track_buffer=3,
            fuse_score=False,
        )
        first = tracker.update([_det(x=80.0, confidence=0.20)], 0.0)[0]
        self.assertGreaterEqual(first["track_id"], FALLBACK_TRACK_ID_BASE)
        second = tracker.update([_det(x=82.0, confidence=0.20)], 0.5)[0]
        self.assertEqual(second["track_id"], first["track_id"])


class ByteTrackConfigTests(unittest.TestCase):
    def test_defaults_and_profiles_enable_adapted_bytetrack(self):
        cfg = PipelineConfig()
        self.assertEqual(cfg.tracker, "bytetrack")
        self.assertAlmostEqual(cfg.bytetrack_high_thresh, 0.10)
        self.assertAlmostEqual(cfg.bytetrack_low_thresh, 0.05)
        self.assertAlmostEqual(cfg.bytetrack_new_track_thresh, 0.10)
        self.assertAlmostEqual(cfg.bytetrack_match_thresh, 0.8)
        self.assertEqual(cfg.bytetrack_track_buffer, 3)
        self.assertFalse(cfg.bytetrack_fuse_score)
        self.assertIsInstance(
            create_person_tracker(cfg), ByteTrackPersonTracker
        )
        self.assertIsInstance(
            create_person_tracker(PipelineConfig(tracker="custom")),
            PersonTracker,
        )
        self.assertNotIsInstance(
            create_person_tracker(PipelineConfig(tracker="custom")),
            ByteTrackPersonTracker,
        )

        with mock.patch.dict(os.environ, {}, clear=True):
            kwargs = config_module.pipeline_kwargs(config_module.load_config())
            profile_kwargs = {
                role: config_module.pipeline_kwargs(
                    config_module.load_camera_profile(role)
                )
                for role in ("shore", "pole")
            }
        self.assertEqual(kwargs["tracker"], "bytetrack")
        self.assertAlmostEqual(kwargs["bytetrack_high_thresh"], 0.10)
        self.assertAlmostEqual(kwargs["bytetrack_low_thresh"], 0.05)
        self.assertAlmostEqual(kwargs["bytetrack_new_track_thresh"], 0.10)
        self.assertAlmostEqual(kwargs["bytetrack_match_thresh"], 0.8)
        self.assertEqual(kwargs["bytetrack_track_buffer"], 3)
        self.assertFalse(kwargs["bytetrack_fuse_score"])
        for role, prof in profile_kwargs.items():
            self.assertEqual(prof["tracker"], "bytetrack", role)

    def test_environment_can_select_custom_tracker_and_tune_bytetrack(self):
        env = {
            "TRACKER": "custom",
            "BYTETRACK_HIGH_THRESH": "0.12",
            "BYTETRACK_LOW_THRESH": "0.04",
            "BYTETRACK_NEW_TRACK_THRESH": "0.11",
            "BYTETRACK_MATCH_THRESH": "0.7",
            "BYTETRACK_TRACK_BUFFER": "7",
            "BYTETRACK_FUSE_SCORE": "true",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            kwargs = config_module.pipeline_kwargs(config_module.load_config())
        self.assertEqual(kwargs["tracker"], "custom")
        self.assertAlmostEqual(kwargs["bytetrack_high_thresh"], 0.12)
        self.assertAlmostEqual(kwargs["bytetrack_low_thresh"], 0.04)
        self.assertAlmostEqual(kwargs["bytetrack_new_track_thresh"], 0.11)
        self.assertAlmostEqual(kwargs["bytetrack_match_thresh"], 0.7)
        self.assertEqual(kwargs["bytetrack_track_buffer"], 7)
        self.assertTrue(kwargs["bytetrack_fuse_score"])


if __name__ == "__main__":
    unittest.main()
