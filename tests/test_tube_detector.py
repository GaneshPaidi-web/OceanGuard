"""Tests for the optional separate tube/flotation detector support."""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

import config as config_module
from config import load_config, load_camera_profile, pipeline_kwargs
from detection_pipeline import (
    DetectionPipeline,
    PipelineConfig,
    _is_tube_label,
    _has_active_distress_cue,
    _is_calm_on_tube,
)
from drowning_classifier import ClassificationResult
from video_processor import VideoProcessor


PERSON_BOX = [20.0, 20.0, 60.0, 90.0]
TUBE_BOX = [10.0, 45.0, 75.0, 115.0]


def _tube_det(box=None, label="flotation_device", conf=0.6):
    return {
        "class_id": 0,
        "confidence": conf,
        "box": list(TUBE_BOX if box is None else box),
        "source": "tube",
        "tube_label": label,
    }


def _make_pipeline(
    *,
    risk_level="DISTRESS",
    risk_score=0.70,
    body_angle=90.0,
    visibility=0.80,
    cues=None,
    features=None,
    head_below_hip=False,
    tube_sequence=None,
    tube_confirm_hits=2,
    tube_overlap_hits=2,
    platform_boxes=None,
):
    """Build a pipeline without weights and stub its detector/classifier."""
    config = PipelineConfig(
        onnx_path="unused.onnx",
        pose_model_path="unused.task",
        enable_pose=False,
        enable_sonar=False,
        enable_water_mask=False,
        use_drowning_package=False,
        use_behavior_model=False,
        superres=False,
        use_learned_risk_model=False,
        use_dfine=False,
        use_yolo=False,
        classify_risk=True,
        drowning_alerts=True,
        alert_confirm_hits=2,
        tube_confirm_hits=tube_confirm_hits,
        tube_overlap_hits=tube_overlap_hits,
        tube_min_overlap=0.20,
        geofence={
            "enabled": False,
            "platform_confirm_hits": 1,
            "platform_box_confirm_hits": 1,
        },
    )
    with mock.patch.object(DetectionPipeline, "_load_model", lambda s, p: None), \
            mock.patch.object(
                DetectionPipeline, "_load_yolo_model", lambda s, p: None
            ):
        pipeline = DetectionPipeline(config=config)

    pipeline._estimate_camera_motion = lambda *a, **k: [0.0, 0.0]
    pipeline._preprocessor.process_detailed = (
        lambda frame, force_underwater=False: SimpleNamespace(
            frame=frame, scene_type="underwater", confidence_threshold=0.30
        )
    )
    pipeline._classifier.begin_frame = lambda *a, **k: None

    result = ClassificationResult(
        risk_level=risk_level,
        confidence=0.80,
        score=risk_score,
        reasons=["temporal risk model escalated"],
        cues=dict(cues or {}),
        features=dict(features or {}),
        body_angle_deg=body_angle,
        pose_visibility_fraction=visibility,
        head_below_hip=head_below_hip,
        in_water=True,
        water_ratio=0.80,
    )
    pipeline._classifier.classify = lambda **kwargs: ClassificationResult(
        risk_level=result.risk_level,
        confidence=result.confidence,
        score=result.score,
        reasons=list(result.reasons),
        cues=dict(result.cues),
        features=dict(result.features),
        body_angle_deg=result.body_angle_deg,
        pose_visibility_fraction=result.pose_visibility_fraction,
        head_below_hip=result.head_below_hip,
        in_water=result.in_water,
        water_ratio=result.water_ratio,
    )

    det = {
        "class_id": 0,
        "confidence": 0.55,
        "box": list(PERSON_BOX),
        "source": "yolo",
        "fused_sources": "yolo",
        "yolo_label": "swimming",
        "drowning_score": 0.0,
    }
    boxes = list(platform_boxes or [])

    def detect(*args, **kwargs):
        return [dict(det)], list(boxes), []

    pipeline._detect_all = detect

    if tube_sequence is not None:
        state = {"index": 0}

        def detect_tubes(frame):
            index = state["index"]
            state["index"] += 1
            item = tube_sequence[min(index, len(tube_sequence) - 1)]
            return [dict(box) if isinstance(box, dict) else _tube_det(box)
                    for box in item]

        pipeline._detect_tube_boxes = detect_tubes
    return pipeline


def _run_frames(pipeline, count, start=0):
    return [
        pipeline.process_frame(
            np.zeros((120, 160, 3), dtype=np.uint8),
            index, 2.0, force_underwater=True,
        )
        for index in range(start, start + count)
    ]


class TubeLabelAndConfigTests(unittest.TestCase):
    def test_tube_label_aliases(self):
        for name in (
            "flotation_device", "flotation device", "floatie", "floaty",
            "swim_tube", "swim tube", "float tube", "floating tube",
            "inner tube", "swim ring", "lifebuoy", "life saving",
            "pool float", "tube",
        ):
            self.assertTrue(_is_tube_label(name), name)
        for name in ("person", "swimmer", "boat", "ship", "drowning", "car"):
            self.assertFalse(_is_tube_label(name), name)

    def test_defaults_disable_tube_detector(self):
        cfg = PipelineConfig()
        self.assertEqual(cfg.tube_model_path, "")
        self.assertAlmostEqual(cfg.tube_conf, 0.25)
        self.assertEqual(cfg.tube_imgsz, 640)
        self.assertIsNone(cfg.tube_device)
        self.assertEqual(cfg.tube_confirm_hits, 2)
        self.assertEqual(cfg.tube_overlap_hits, 2)
        self.assertAlmostEqual(cfg.tube_min_overlap, 0.20)
        with mock.patch.dict(os.environ, {}, clear=True):
            loaded = load_config()
            kwargs = pipeline_kwargs(loaded)
        self.assertEqual(loaded["detector"]["tube_model_path"], "")
        self.assertAlmostEqual(loaded["detector"]["tube_conf"], 0.25)
        self.assertEqual(loaded["detector"]["tube_confirm_hits"], 2)
        self.assertEqual(kwargs["tube_model_path"], "")
        self.assertAlmostEqual(kwargs["tube_conf"], 0.25)
        self.assertEqual(kwargs["tube_imgsz"], 640)
        self.assertIsNone(kwargs["tube_device"])
        self.assertEqual(kwargs["tube_confirm_hits"], 2)
        self.assertEqual(kwargs["tube_overlap_hits"], 2)
        self.assertAlmostEqual(kwargs["tube_min_overlap"], 0.20)

    def test_camera_profiles_leave_tube_detector_disabled(self):
        for role in ("shore", "pole"):
            cfg = load_camera_profile(role)
            kwargs = pipeline_kwargs(cfg)
            self.assertEqual(kwargs["tube_model_path"], "")
            self.assertAlmostEqual(kwargs["tube_conf"], 0.25)
            self.assertEqual(kwargs["tube_confirm_hits"], 2)
            self.assertEqual(kwargs["tube_overlap_hits"], 2)
            self.assertAlmostEqual(kwargs["tube_min_overlap"], 0.20)

    def test_environment_overrides_tube_settings(self):
        env = {
            "TUBE_MODEL_PATH": "models/tube_best.pt",
            "TUBE_CONF": "0.40",
            "TUBE_IMGSZ": "960",
            "TUBE_DEVICE": "cpu",
            "TUBE_CONFIRM_HITS": "3",
            "TUBE_OVERLAP_HITS": "4",
            "TUBE_MIN_OVERLAP": "0.30",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = load_config()
            kwargs = pipeline_kwargs(cfg)
        self.assertEqual(cfg["detector"]["tube_model_path"], "models/tube_best.pt")
        self.assertAlmostEqual(cfg["detector"]["tube_conf"], 0.40)
        self.assertEqual(kwargs["tube_model_path"], "models/tube_best.pt")
        self.assertAlmostEqual(kwargs["tube_conf"], 0.40)
        self.assertEqual(kwargs["tube_imgsz"], 960)
        self.assertEqual(kwargs["tube_device"], "cpu")
        self.assertEqual(kwargs["tube_confirm_hits"], 3)
        self.assertEqual(kwargs["tube_overlap_hits"], 4)
        self.assertAlmostEqual(kwargs["tube_min_overlap"], 0.30)

        with mock.patch.dict(
            os.environ, {"TUBE_MODEL": "models/tube_alias.pt"}, clear=True
        ):
            cfg = load_config()
        self.assertEqual(cfg["detector"]["tube_model_path"], "models/tube_alias.pt")


class TubeHelperTests(unittest.TestCase):
    @staticmethod
    def _clf(**overrides):
        values = dict(
            risk_level="DISTRESS",
            confidence=0.8,
            score=0.7,
            reasons=[],
            body_angle_deg=90.0,
            pose_visibility_fraction=0.8,
            head_below_hip=False,
            cues={},
            features={},
        )
        values.update(overrides)
        return ClassificationResult(**values)

    def test_calm_posture_accepts_upright_and_horizontal_visible_poses(self):
        self.assertTrue(_is_calm_on_tube(self._clf(body_angle_deg=90.0)))
        self.assertTrue(_is_calm_on_tube(self._clf(body_angle_deg=10.0)))
        self.assertTrue(
            _is_calm_on_tube(self._clf(body_angle_deg=0.0, pose_visibility_fraction=0.5))
        )

    def test_calm_posture_rejects_diagonal_low_visibility_face_down_and_head_below(self):
        self.assertFalse(_is_calm_on_tube(self._clf(body_angle_deg=50.0)))
        self.assertFalse(
            _is_calm_on_tube(self._clf(pose_visibility_fraction=0.19))
        )
        self.assertFalse(
            _is_calm_on_tube(self._clf(features={"face_down": 1.0}))
        )
        self.assertFalse(
            _is_calm_on_tube(self._clf(head_below_hip=True))
        )

    def test_active_distress_cues_block_but_calm_cues_do_not(self):
        calm = self._clf(
            cues={
                "inactivity": 0.9,
                "bobbing": 0.7,
                "horizontal_no_progress": 0.34,
                "learned_model": 0.8,
                "drowning_package": 0.9,
            }
        )
        self.assertFalse(_has_active_distress_cue(calm))
        for name, value in (
            ("struggle", 0.30),
            ("sinking", 0.35),
            ("head_submerged", 0.45),
            ("mouth_at_water", 0.15),
            ("face_down", 0.20),
            ("arm_flail", 0.25),
            ("balance_loss", 0.25),
            ("pose_lost", 0.40),
        ):
            self.assertTrue(
                _has_active_distress_cue(self._clf(cues={name: value})),
                name,
            )
        self.assertTrue(
            _has_active_distress_cue(self._clf(features={"face_down": 1.0}))
        )


class FakeYOLOModel:
    def __init__(self, boxes=None, names=None):
        self.boxes = boxes or []
        self.names = names or {}
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [SimpleNamespace(boxes=self.boxes)]


def _fake_box(cls_id, conf, xyxy):
    return SimpleNamespace(
        cls=np.array([cls_id]),
        conf=np.array([conf]),
        xyxy=np.array([xyxy], dtype=float),
    )


def _bare_pipeline(**config_overrides):
    pipeline = object.__new__(DetectionPipeline)
    pipeline.config = PipelineConfig(**config_overrides)
    pipeline._tube_model = None
    pipeline._tube_names = {}
    pipeline._tube_ids = set()
    pipeline._tube_lock = threading.Lock()
    pipeline._tube_history = []
    pipeline._tube_person_hits = {}
    return pipeline


class TubeModelLoadingTests(unittest.TestCase):
    def test_load_tube_model_maps_tube_aliases_only(self):
        pipeline = _bare_pipeline(tube_model_path="unused.pt")
        fake_model = FakeYOLOModel(names={
            0: "flotation_device",
            1: "person",
            2: "swim_tube",
            3: "floatie",
            4: "boat",
        })
        module = types.ModuleType("ultralytics")
        module.YOLO = lambda path: fake_model
        with tempfile.NamedTemporaryFile(suffix=".pt") as handle:
            with mock.patch.dict(sys.modules, {"ultralytics": module}):
                pipeline._load_tube_model(handle.name)
        self.assertIs(pipeline._tube_model, fake_model)
        self.assertEqual(pipeline._tube_ids, {0, 2, 3})
        self.assertEqual(pipeline._tube_names[0], "flotation_device")

    def test_load_tube_model_rejects_checkpoint_without_tube_classes(self):
        pipeline = _bare_pipeline(tube_model_path="unused.pt")
        fake_model = FakeYOLOModel(names={0: "person", 1: "boat"})
        module = types.ModuleType("ultralytics")
        module.YOLO = lambda path: fake_model
        with tempfile.NamedTemporaryFile(suffix=".pt") as handle:
            with mock.patch.dict(sys.modules, {"ultralytics": module}):
                with self.assertRaises(ValueError):
                    pipeline._load_tube_model(handle.name)
        self.assertIsNone(pipeline._tube_model)

    def test_load_tube_model_missing_file_is_an_error(self):
        pipeline = _bare_pipeline(tube_model_path="does_not_exist_tube.pt")
        module = types.ModuleType("ultralytics")
        module.YOLO = lambda path: FakeYOLOModel()
        with mock.patch.dict(sys.modules, {"ultralytics": module}):
            with self.assertRaises(FileNotFoundError):
                pipeline._load_tube_model("does_not_exist_tube.pt")

    def test_detect_tube_boxes_filters_and_clamps(self):
        pipeline = _bare_pipeline(tube_device="cpu", tube_conf=0.30, tube_imgsz=960)
        fake_model = FakeYOLOModel(boxes=[
            _fake_box(0, 0.80, [-5, 5, 45, 40]),  # clamped x1=0
            _fake_box(1, 0.90, [10, 10, 50, 40]),  # wrong class
            _fake_box(0, 0.50, [10, 10, 10.5, 12]),  # too small
            _fake_box(0, 0.40, [50, 20, 90, 80]),  # kept
        ])
        pipeline._tube_model = fake_model
        pipeline._tube_names = {0: "flotation_device", 1: "boat"}
        pipeline._tube_ids = {0}
        detections = pipeline._detect_tube_boxes(
            np.zeros((80, 100, 3), dtype=np.uint8)
        )
        self.assertEqual(len(detections), 2)
        self.assertEqual(detections[0]["box"], [0.0, 5.0, 45.0, 40.0])
        self.assertEqual(detections[0]["source"], "tube")
        self.assertEqual(detections[0]["tube_label"], "flotation_device")
        self.assertAlmostEqual(detections[0]["confidence"], 0.80)
        self.assertEqual(detections[1]["box"], [50.0, 20.0, 90.0, 80.0])
        call = fake_model.calls[0]
        self.assertEqual(call["classes"], [0])
        self.assertAlmostEqual(call["conf"], 0.30)
        self.assertEqual(call["imgsz"], 960)
        self.assertEqual(call["device"], "cpu")

    def test_tube_overlap_requires_consecutive_confirmed_observations(self):
        pipeline = _bare_pipeline(
            tube_confirm_hits=2,
            tube_overlap_hits=2,
            tube_min_overlap=0.20,
        )
        pipeline._tube_person_hits = {}
        first = pipeline._update_tube_state(
            1, PERSON_BOX, True, [_tube_det()]
        )
        self.assertGreater(first[0], 0.20)
        self.assertEqual(first[1], 1)
        self.assertFalse(first[2])

        second = pipeline._update_tube_state(
            1, PERSON_BOX, True, [_tube_det()]
        )
        self.assertEqual(second[1], 2)
        self.assertTrue(second[2])

        # A gap / unconfirmed observation resets persistence.
        third = pipeline._update_tube_state(
            1, PERSON_BOX, False, [_tube_det()]
        )
        self.assertEqual(third[1], 0)
        self.assertFalse(third[2])

        # Too little overlap also resets.
        far = pipeline._update_tube_state(
            1, PERSON_BOX, True, [_tube_det([120, 10, 150, 40])]
        )
        self.assertEqual(far[0], 0.0)
        self.assertEqual(far[1], 0)
        self.assertFalse(far[2])


class TubePipelineTests(unittest.TestCase):
    def test_no_tube_model_is_inert_and_preserves_risk(self):
        pipeline = _make_pipeline(
            risk_level="DROWNING", risk_score=0.80, body_angle=90.0
        )
        try:
            self.assertIsNone(pipeline._tube_model)
            self.assertEqual(
                pipeline._detect_tube_boxes(
                    np.zeros((120, 160, 3), dtype=np.uint8)
                ),
                [],
            )
            frames = _run_frames(pipeline, 4)
        finally:
            pipeline.close()
        for frame in frames:
            entry = frame[0]
            self.assertFalse(entry["on_tube"])
            self.assertEqual(entry["tube_overlap"], 0.0)
            self.assertFalse(entry["tube_suppressed"])
        self.assertEqual(frames[-1][0]["risk_level"], "DROWNING")
        self.assertTrue(any(
            a.get("risk_level") == "DROWNING" for a in pipeline.alerts
        ))

    def test_persistent_tube_and_calm_posture_suppresses_after_confirmation(self):
        pipeline = _make_pipeline(
            risk_level="DISTRESS",
            risk_score=0.70,
            body_angle=90.0,
            visibility=0.80,
            cues={
                "inactivity": 0.85,
                "horizontal_no_progress": 0.34,
                "bobbing": 0.40,
                "drowning_package": 0.90,
            },
            tube_sequence=[[_tube_det()]],
        )
        try:
            frames = _run_frames(pipeline, 4)
        finally:
            pipeline.close()

        # Frame 0: tube not yet confirmed. Frame 1: person not yet confirmed.
        # Frame 2: first confirmed overlap. Frame 3: second overlap -> calm
        # suppression is allowed.
        self.assertFalse(frames[0][0]["on_tube"])
        self.assertFalse(frames[1][0]["on_tube"])
        self.assertFalse(frames[2][0]["on_tube"])
        self.assertEqual(frames[2][0]["risk_level"], "DISTRESS")
        self.assertTrue(frames[3][0]["on_tube"])
        self.assertGreaterEqual(frames[3][0]["tube_overlap"], 0.20)
        self.assertTrue(frames[3][0]["tube_suppressed"])
        self.assertEqual(frames[3][0]["risk_level"], "NORMAL")
        self.assertEqual(frames[3][0]["score"], 0.0)
        self.assertTrue(any(
            "calm posture on detected flotation tube" in r
            for r in frames[3][0]["reasons"]
        ))
        self.assertFalse(any(
            a.get("risk_level") in ("DROWNING", "DISTRESS")
            for a in pipeline.alerts
        ))

    def test_calm_horizontal_resting_posture_is_suppressed(self):
        pipeline = _make_pipeline(
            risk_level="DISTRESS",
            risk_score=0.70,
            body_angle=12.0,
            visibility=0.60,
            cues={"inactivity": 0.70, "horizontal_no_progress": 0.34},
            features={"face_down": 0.0},
            tube_sequence=[[_tube_det()]],
        )
        try:
            entry = _run_frames(pipeline, 4)[-1][0]
        finally:
            pipeline.close()
        self.assertTrue(entry["on_tube"])
        self.assertTrue(entry["tube_suppressed"])
        self.assertEqual(entry["risk_level"], "NORMAL")

    def test_tube_does_not_suppress_active_distress_cue(self):
        pipeline = _make_pipeline(
            risk_level="DROWNING",
            risk_score=0.85,
            body_angle=90.0,
            visibility=0.80,
            cues={"struggle": 0.50},
            tube_sequence=[[_tube_det()]],
        )
        try:
            frames = _run_frames(pipeline, 4)
        finally:
            pipeline.close()
        entry = frames[-1][0]
        self.assertTrue(entry["on_tube"])
        self.assertFalse(entry["tube_suppressed"])
        self.assertEqual(entry["risk_level"], "DROWNING")
        self.assertTrue(any(
            "Tube suppression skipped: active distress cue" in r
            for r in entry["reasons"]
        ))
        self.assertTrue(any(
            a.get("risk_level") == "DROWNING" for a in pipeline.alerts
        ))

    def test_tube_does_not_suppress_face_down_posture(self):
        pipeline = _make_pipeline(
            risk_level="DISTRESS",
            risk_score=0.75,
            body_angle=10.0,
            visibility=0.70,
            cues={},
            features={"face_down": 1.0},
            tube_sequence=[[_tube_det()]],
        )
        try:
            entry = _run_frames(pipeline, 4)[-1][0]
        finally:
            pipeline.close()
        self.assertTrue(entry["on_tube"])
        self.assertFalse(entry["tube_suppressed"])
        self.assertEqual(entry["risk_level"], "DISTRESS")
        self.assertTrue(any(
            "Tube suppression skipped: active distress cue" in r
            for r in entry["reasons"]
        ))

    def test_tube_does_not_suppress_diagonal_or_low_visibility_posture(self):
        for angle, visibility in ((50.0, 0.80), (90.0, 0.10)):
            pipeline = _make_pipeline(
                risk_level="DISTRESS",
                risk_score=0.70,
                body_angle=angle,
                visibility=visibility,
                tube_sequence=[[_tube_det()]],
            )
            try:
                entry = _run_frames(pipeline, 4)[-1][0]
            finally:
                pipeline.close()
            self.assertTrue(entry["on_tube"])
            self.assertFalse(entry["tube_suppressed"])
            self.assertEqual(entry["risk_level"], "DISTRESS")
            self.assertTrue(any(
                "Tube suppression skipped: posture not confirmed calm" in r
                for r in entry["reasons"]
            ))

    def test_transient_tube_box_never_suppresses(self):
        tube = _tube_det()
        pipeline = _make_pipeline(
            risk_level="DISTRESS",
            risk_score=0.70,
            tube_sequence=[[tube], [], [tube], [], [tube], []],
        )
        try:
            frames = _run_frames(pipeline, 6)
        finally:
            pipeline.close()
        for frame in frames:
            entry = frame[0]
            self.assertFalse(entry["on_tube"])
            self.assertFalse(entry["tube_suppressed"])
            self.assertEqual(entry["risk_level"], "DISTRESS")

    def test_persistent_tube_without_person_overlap_does_not_suppress(self):
        far = _tube_det([120.0, 10.0, 150.0, 40.0])
        pipeline = _make_pipeline(
            risk_level="DISTRESS",
            risk_score=0.70,
            tube_sequence=[[far]],
        )
        try:
            frames = _run_frames(pipeline, 4)
        finally:
            pipeline.close()
        entry = frames[-1][0]
        self.assertFalse(entry["on_tube"])
        self.assertEqual(entry["tube_overlap"], 0.0)
        self.assertFalse(entry["tube_suppressed"])
        self.assertEqual(entry["risk_level"], "DISTRESS")

    def test_tube_suppression_is_not_platform_suppression(self):
        pipeline = _make_pipeline(
            risk_level="DISTRESS",
            risk_score=0.70,
            tube_sequence=[[_tube_det()]],
        )
        try:
            entry = _run_frames(pipeline, 4)[-1][0]
        finally:
            pipeline.close()
        self.assertTrue(entry["tube_suppressed"])
        self.assertFalse(entry["on_platform"])
        self.assertFalse(entry["platform_suppressed"])


class _CsvPipeline:
    """Minimal pipeline exposing tube fields for CSV regression testing."""

    def __init__(self):
        self.config = SimpleNamespace(
            camera_role="shore",
            crossing_confirm_hits=3,
            alert_confirm_hits=2,
        )
        self.scene_type = "surface"
        self.confidence_threshold = 0.15
        self.far_confidence_threshold = 0.10
        self.distance_adaptive = True

    def reset(self):
        pass

    def process_frame(self, frame, **kwargs):
        frame_index = int(kwargs.get("frame_index", 0))
        return [{
            "track_id": 7,
            "frame_index": frame_index,
            "timestamp": frame_index / 10.0,
            "risk_level": "NORMAL",
            "score": 0.0,
            "confidence": 0.80,
            "detection_confidence": 0.50,
            "confirmed": True,
            "consecutive_hits": 4,
            "camera_role": "shore",
            "movement_status": "MOVING",
            "speed": 1.0,
            "stationary_duration": 0.0,
            "in_water": True,
            "water_ratio": 0.9,
            "body_angle_deg": 90.0,
            "pose_visibility": 0.8,
            "source": "yolo",
            "box": [10.0, 10.0, 60.0, 80.0],
            "reasons": ["calm posture on tube"],
            "features": {},
            "cues": {},
            "alert_hits": 0,
            "geofence_breach": False,
            "geofence_event": False,
            "geofence_zone": None,
            "on_platform": False,
            "on_tube": True,
            "tube_overlap": 0.425,
            "tube_suppressed": True,
        }]

    def annotate_frame(self, frame, results):
        return frame


class TubeCsvTests(unittest.TestCase):
    def test_detection_csv_includes_tube_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video_path = tmp_path / "tube.avi"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                10.0,
                (80, 80),
            )
            writer.write(np.zeros((80, 80, 3), dtype=np.uint8))
            writer.release()
            out_dir = tmp_path / "out"
            processor = VideoProcessor(_CsvPipeline())
            processor._encode_h264 = lambda src, dst: False
            result = processor.process(
                str(video_path), str(out_dir), sample_fps=10.0
            )
            self.assertTrue(result.success, result.error)
            csv_path = out_dir / result.csv_name
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["on_tube"], "True")
            self.assertAlmostEqual(float(row["tube_overlap"]), 0.425)
            self.assertEqual(row["tube_suppressed"], "True")
            fieldnames = list(row.keys())
            self.assertLess(
                fieldnames.index("on_platform"), fieldnames.index("on_tube")
            )
            self.assertLess(
                fieldnames.index("on_tube"), fieldnames.index("x1")
            )


if __name__ == "__main__":
    unittest.main()
