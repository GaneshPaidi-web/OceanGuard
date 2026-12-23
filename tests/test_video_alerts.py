"""VideoProcessor alert/snapshot regression tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from video_processor import VideoProcessor


def _entry(
    frame_index: int, level: str, confirmed: bool, alert_hits=None
) -> dict:
    entry = {
        "track_id": 7,
        "frame_index": frame_index,
        "timestamp": frame_index / 10.0,
        "risk_level": level,
        "score": 0.7,
        "confidence": 0.8,
        "detection_confidence": 0.4,
        "confirmed": confirmed,
        "consecutive_hits": 3 if confirmed else 2,
        "camera_role": "shore",
        "movement_status": "SUDDEN_MOVEMENT",
        "speed": 10.0,
        "stationary_duration": 0.0,
        "in_water": True,
        "water_ratio": 0.9,
        "body_angle_deg": 10.0,
        "pose_visibility": 0.8,
        "source": "yolo",
        "box": [10.0, 10.0, 60.0, 80.0],
        "reasons": ["confirmed drowning risk"],
        "features": {},
        "cues": {},
    }
    if alert_hits is not None:
        entry["alert_hits"] = alert_hits
    return entry


class _FakePipeline:
    """Returns DROWNING on an unconfirmed hit, then confirmed DROWNING."""

    def __init__(self) -> None:
        self.config = SimpleNamespace(
            camera_role="shore",
            crossing_confirm_hits=3,
        )
        self.scene_type = "underwater"
        self.confidence_threshold = 0.15
        self.far_confidence_threshold = 0.10
        self.distance_adaptive = True
        self._frame = 0

    def reset(self) -> None:
        self._frame = 0

    def process_frame(self, frame, **kwargs):
        frame_index = int(kwargs.get("frame_index", self._frame))
        self._frame += 1
        # The unconfirmed observation already reaches DROWNING. The alert and
        # snapshot must still be produced on the first CONFIRMED DROWNING hit.
        return [_entry(frame_index, "DROWNING", confirmed=frame_index >= 2)]

    def annotate_frame(self, frame, results):
        return frame


class _SequencePipeline:
    """Replays a fixed list of detection entries with alert_confirm_hits=2."""

    def __init__(self, entries) -> None:
        self.config = SimpleNamespace(
            camera_role="shore",
            crossing_confirm_hits=3,
            alert_confirm_hits=2,
        )
        self._entries = list(entries)
        self.scene_type = "underwater"
        self.confidence_threshold = 0.15
        self.far_confidence_threshold = 0.10
        self.distance_adaptive = True
        self._frame = 0

    def reset(self) -> None:
        self._frame = 0

    def process_frame(self, frame, **kwargs):
        frame_index = int(kwargs.get("frame_index", self._frame))
        self._frame += 1
        entry = dict(self._entries[frame_index])
        entry["frame_index"] = frame_index
        entry["timestamp"] = frame_index / 10.0
        entry["track_id"] = 7
        return [entry]

    def annotate_frame(self, frame, results):
        return frame


class VideoAlertSnapshotTests(unittest.TestCase):
    def _make_video(self, directory: Path, frame_count: int) -> Path:
        video_path = directory / "frames.avi"
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            10.0,
            (80, 80),
        )
        for _ in range(frame_count):
            writer.write(np.zeros((80, 80, 3), dtype=np.uint8))
        writer.release()
        return video_path

    def _process(self, tmp_path: Path, pipeline, frame_count: int):
        video_path = self._make_video(tmp_path, frame_count)
        processor = VideoProcessor(pipeline)
        original_encode = processor._encode_h264
        processor._encode_h264 = lambda src, dst: False
        try:
            return processor.process(
                str(video_path),
                str(tmp_path / "out"),
                sample_fps=10.0,
            )
        finally:
            processor._encode_h264 = original_encode

    def test_confirmed_drowning_after_unconfirmed_hit_gets_snapshot_and_alert(self):
        entries = [
            _entry(0, "DROWNING", confirmed=False),
            _entry(1, "DROWNING", confirmed=False),
            _entry(2, "DROWNING", confirmed=True),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result = self._process(
                tmp_path, _FakePipeline(), frame_count=len(entries)
            )

            self.assertTrue(result.success, result.error)
            self.assertEqual(len(result.alerts), 1)
            self.assertEqual(result.alerts[0]["risk_level"], "DROWNING")
            self.assertTrue(result.alerts[0]["snapshot_name"])
            snapshot = (
                tmp_path / "out" / result.alerts[0]["snapshot_name"]
            )
            self.assertTrue(snapshot.is_file())
            self.assertEqual(len(result.risk_people), 1)
            self.assertTrue(result.risk_people[0]["snapshot_name"])

    def test_single_confirmed_hit_does_not_alert_without_required_hits(self):
        entries = [
            _entry(0, "DROWNING", confirmed=False, alert_hits=0),
            _entry(1, "DROWNING", confirmed=True, alert_hits=1),
            _entry(2, "NORMAL", confirmed=True, alert_hits=0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result = self._process(
                tmp_path, _SequencePipeline(entries), frame_count=len(entries)
            )
            self.assertTrue(result.success, result.error)
            self.assertEqual(result.alerts, [])
            self.assertEqual(result.risk_people, [])

    def test_alert_and_snapshot_wait_for_second_confirmed_hit(self):
        entries = [
            _entry(0, "DROWNING", confirmed=False, alert_hits=0),
            _entry(1, "DROWNING", confirmed=True, alert_hits=1),
            _entry(2, "DROWNING", confirmed=True, alert_hits=2),
            _entry(3, "DROWNING", confirmed=True, alert_hits=3),
            _entry(4, "NORMAL", confirmed=True, alert_hits=0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result = self._process(
                tmp_path, _SequencePipeline(entries), frame_count=len(entries)
            )
            self.assertTrue(result.success, result.error)
            self.assertEqual(len(result.alerts), 1)
            self.assertEqual(result.alerts[0]["frame"], 2)
            self.assertEqual(result.alerts[0]["alert_type"], "RISK")
            self.assertTrue(
                (tmp_path / "out" / result.alerts[0]["snapshot_name"]).is_file()
            )
            self.assertEqual(len(result.risk_people), 1)
            self.assertEqual(result.risk_people[0]["track_id"], 7)


    def test_track_swimming_override_reconciles_earlier_drowning_alert(self):
        entries = [
            _entry(0, "DROWNING", confirmed=True, alert_hits=1),
            dict(
                _entry(1, "DROWNING", confirmed=True, alert_hits=2),
                activity_label="drowning",
                swimming_override=False,
            ),
            dict(
                _entry(2, "DROWNING", confirmed=True, alert_hits=3),
                activity_label="swimming",
                swimming_override=True,
                swimming_track=True,
            ),
            dict(
                _entry(3, "NORMAL", confirmed=True, alert_hits=0),
                activity_label="swimming",
                swimming_override=True,
                swimming_track=True,
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result = self._process(
                tmp_path, _SequencePipeline(entries), frame_count=len(entries)
            )

            self.assertTrue(result.success, result.error)
            self.assertEqual(result.alerts, [])
            self.assertEqual(result.risk_people, [])
            self.assertEqual(result.stats["drowning_count"], 0)
            self.assertEqual(result.stats["swimming_override_count"], 1)
            self.assertEqual(len(result.tracks), 1)
            self.assertEqual(result.tracks[0]["max_risk"], "NORMAL")
            self.assertEqual(result.tracks[0]["activity_label"], "swimming")
            self.assertTrue(result.tracks[0]["swimming_override"])
            alerts_csv = (
                tmp_path / "out" / result.alerts_csv_name
            ).read_text(encoding="utf-8")
            self.assertNotIn("DROWNING", alerts_csv)

    def test_later_acute_distress_after_swimming_keeps_drowning_alert(self):
        entries = [
            dict(
                _entry(0, "NORMAL", confirmed=True, alert_hits=0),
                activity_label="swimming",
                swimming_override=True,
                swimming_track=True,
            ),
            dict(
                _entry(1, "DROWNING", confirmed=True, alert_hits=2),
                activity_label="drowning",
                swimming_override=False,
                swimming_track=True,
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result = self._process(
                tmp_path, _SequencePipeline(entries), frame_count=len(entries)
            )

            self.assertTrue(result.success, result.error)
            self.assertEqual(len(result.alerts), 1)
            self.assertEqual(result.alerts[0]["risk_level"], "DROWNING")
            self.assertEqual(result.stats["drowning_count"], 1)
            self.assertEqual(result.stats["swimming_override_count"], 0)


    def test_pending_observation_that_moves_becomes_swimmer_without_alert(self):
        entries = [
            dict(
                _entry(0, "DROWNING", confirmed=False, alert_hits=0),
                alert_pending=True,
                movement_verdict="observing",
                activity_label="drowning",
            ),
            dict(
                _entry(1, "DROWNING", confirmed=True, alert_hits=2),
                alert_pending=True,
                movement_verdict="observing",
                activity_label="drowning",
            ),
            dict(
                _entry(2, "NORMAL", confirmed=True, alert_hits=0),
                alert_pending=False,
                location_moved=True,
                movement_verdict="moving",
                swimming_track=True,
                swimming_override=True,
                activity_label="swimming",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result = self._process(
                tmp_path, _SequencePipeline(entries), frame_count=len(entries)
            )

            self.assertTrue(result.success, result.error)
            self.assertEqual(result.alerts, [])
            self.assertEqual(result.risk_people, [])
            self.assertEqual(result.stats["alert_count"], 0)
            self.assertEqual(result.stats["drowning_count"], 0)
            self.assertEqual(result.stats["swimming_override_count"], 1)
            self.assertEqual(result.tracks[0]["max_risk"], "NORMAL")
            self.assertEqual(result.tracks[0]["activity_label"], "swimming")
            self.assertTrue(result.tracks[0]["swimming_override"])

    def test_pending_observation_without_movement_alerts_at_video_end(self):
        entries = [
            dict(
                _entry(0, "DROWNING", confirmed=False, alert_hits=0),
                alert_pending=True,
                movement_verdict="observing",
                activity_label="drowning",
            ),
            dict(
                _entry(1, "DROWNING", confirmed=True, alert_hits=2),
                alert_pending=True,
                movement_verdict="observing",
                activity_label="drowning",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result = self._process(
                tmp_path, _SequencePipeline(entries), frame_count=len(entries)
            )

            self.assertTrue(result.success, result.error)
            self.assertEqual(len(result.alerts), 1)
            self.assertEqual(result.alerts[0]["risk_level"], "DROWNING")
            self.assertEqual(result.alerts[0]["frame"], 1)
            self.assertIn("no location change", result.alerts[0]["reasons"])
            self.assertTrue(
                (tmp_path / "out" / result.alerts[0]["snapshot_name"]).is_file()
            )
            self.assertEqual(len(result.risk_people), 1)
            self.assertEqual(result.stats["drowning_count"], 1)
            self.assertEqual(result.stats["swimming_override_count"], 0)
            self.assertEqual(result.stats["alert_count"], 1)

    def test_pending_observation_alerts_when_window_ends_stationary(self):
        entries = [
            dict(
                _entry(0, "DROWNING", confirmed=True, alert_hits=2),
                alert_pending=True,
                movement_verdict="observing",
                activity_label="drowning",
            ),
            dict(
                _entry(1, "DROWNING", confirmed=True, alert_hits=3),
                alert_pending=False,
                movement_verdict="stationary",
                activity_label="drowning",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result = self._process(
                tmp_path, _SequencePipeline(entries), frame_count=len(entries)
            )

            self.assertTrue(result.success, result.error)
            self.assertEqual(len(result.alerts), 1)
            self.assertEqual(result.alerts[0]["frame"], 1)
            self.assertEqual(result.alerts[0]["risk_level"], "DROWNING")
            self.assertEqual(result.stats["alert_count"], 1)
            self.assertEqual(result.stats["drowning_count"], 1)


if __name__ == "__main__":
    unittest.main()
