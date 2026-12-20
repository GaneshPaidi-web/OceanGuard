"""Tests for the required D-FINE + YOLO ensemble and YOLO drowning mapping."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import config as config_module
from detection_pipeline import (
    DetectionPipeline,
    PipelineConfig,
    _is_drowning_label,
    _is_person_label,
    _is_platform_label,
)
from drowning_classifier import ClassificationResult


def _stub_pipeline(config: PipelineConfig) -> DetectionPipeline:
    """Create a pipeline without loading detector weights."""
    pipeline = object.__new__(DetectionPipeline)
    pipeline.config = config
    pipeline._conf_threshold = float(
        config.det_conf if config.det_conf is not None else 0.45
    )
    pipeline._conf_far = float(config.conf_far)
    pipeline._person_class_ids = {0}
    pipeline._yolo_model = None
    pipeline._yolo_names = {}
    pipeline._yolo_person_ids = set()
    pipeline._yolo_drowning_ids = set()
    pipeline._yolo_platform_ids = set()
    pipeline._yolo_lock = threading.Lock()
    pipeline._geofence = SimpleNamespace(
        platform_class_ids=(8, 37), exclude_platforms=True, active=False
    )
    return pipeline


class LabelMappingTests(unittest.TestCase):
    def test_drowning_labels_are_not_plain_person_labels(self):
        for name in ("drowning", "Drowning", "struggling", "distress"):
            self.assertTrue(_is_drowning_label(name), name)
            self.assertFalse(_is_person_label(name), name)
        self.assertTrue(_is_person_label("swimming"))
        self.assertTrue(_is_person_label("person"))
        self.assertTrue(_is_person_label("swimmer"))

    def test_platform_labels_cover_ships_and_platforms(self):
        for name in ("boat", "ship", "surfboard", "jetski", "kayak",
                     "vessel", "platform", "paddle board"):
            self.assertTrue(_is_platform_label(name), name)
        self.assertFalse(_is_platform_label("person"))
        self.assertFalse(_is_platform_label("swimming"))


class ConfigEnsembleTests(unittest.TestCase):
    def test_ensemble_is_enabled_by_default(self):
        cfg = PipelineConfig()
        self.assertTrue(cfg.use_yolo)
        self.assertEqual(cfg.yolo_model_path, "yolo11s.pt")
        self.assertAlmostEqual(cfg.yolo_conf, 0.05)
        self.assertEqual(cfg.yolo_imgsz, 640)

    def test_config_defaults_and_pipeline_kwargs_include_yolo(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            cfg = config_module.load_config()
            kwargs = config_module.pipeline_kwargs(cfg)
        self.assertEqual(cfg["detector"]["yolo_model"], "yolo11s.pt")
        self.assertEqual(kwargs["yolo_model_path"], "yolo11s.pt")
        self.assertAlmostEqual(kwargs["yolo_conf"], 0.05)
        self.assertEqual(kwargs["yolo_imgsz"], 640)
        self.assertIsNone(kwargs["yolo_device"])
        self.assertAlmostEqual(kwargs["yolo_drowning_alert_conf"], 0.60)

    def test_environment_overrides_yolo_settings(self):
        env = {
            "YOLO_MODEL": "models/yolo_drowning.pt",
            "YOLO_CONF": "0.11",
            "YOLO_IMGSZ": "960",
            "YOLO_DEVICE": "cpu",
            "YOLO_DROWNING_ALERT_CONF": "0.55",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = config_module.load_config()
            kwargs = config_module.pipeline_kwargs(cfg)
        self.assertEqual(kwargs["yolo_model_path"], "models/yolo_drowning.pt")
        self.assertAlmostEqual(kwargs["yolo_conf"], 0.11)
        self.assertEqual(kwargs["yolo_imgsz"], 960)
        self.assertEqual(kwargs["yolo_device"], "cpu")
        self.assertAlmostEqual(kwargs["yolo_drowning_alert_conf"], 0.55)


class EnsembleMergeTests(unittest.TestCase):
    def test_matched_pair_uses_agreement_probability_and_weighted_box(self):
        cfg = PipelineConfig(
            distance_adaptive=False, det_conf=0.30, use_yolo=True
        )
        pipeline = _stub_pipeline(cfg)
        dfine = [{
            "class_id": 0, "confidence": 0.3,
            "box": [0.0, 0.0, 10.0, 10.0],
            "source": "dfine", "full_frame": False,
        }]
        yolo = [{
            "class_id": 0, "confidence": 0.3,
            "box": [2.0, 0.0, 12.0, 10.0],
            "source": "yolo", "yolo_label": "person",
            "drowning_score": 0.0,
        }]
        merged = pipeline._merge_person_detections(dfine, yolo, 100)
        self.assertEqual(len(merged), 1)
        item = merged[0]
        self.assertAlmostEqual(item["confidence"], 0.51, places=6)
        self.assertEqual(item["box"], [1.0, 0.0, 11.0, 10.0])
        self.assertEqual(item["source"], "dfine")
        self.assertEqual(item["fused_sources"], "dfine+yolo")
        self.assertEqual(item["yolo_label"], "person")

    def test_unmatched_yolo_person_is_downweighted_by_point_eight(self):
        cfg = PipelineConfig(
            distance_adaptive=False, det_conf=0.30, use_yolo=True
        )
        pipeline = _stub_pipeline(cfg)
        yolo = [
            {"class_id": 0, "confidence": 0.50, "box": [50, 50, 70, 90],
             "source": "yolo", "yolo_label": "person", "drowning_score": 0.0},
            {"class_id": 0, "confidence": 0.35, "box": [80, 50, 100, 90],
             "source": "yolo", "yolo_label": "person", "drowning_score": 0.0},
        ]
        merged = pipeline._merge_person_detections([], yolo, 100)
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0]["confidence"], 0.40, places=6)
        self.assertEqual(merged[0]["source"], "yolo")
        self.assertEqual(merged[0]["fused_sources"], "yolo")

    def test_yolo_drowning_class_keeps_score_and_full_confidence(self):
        cfg = PipelineConfig(
            distance_adaptive=False, det_conf=0.30, use_yolo=True
        )
        pipeline = _stub_pipeline(cfg)
        yolo = [{
            "class_id": 1, "confidence": 0.30,
            "box": [10, 10, 40, 60], "source": "yolo",
            "yolo_label": "drowning", "drowning_score": 0.30,
        }]
        merged = pipeline._merge_person_detections([], yolo, 100)
        self.assertEqual(len(merged), 1)
        item = merged[0]
        self.assertAlmostEqual(item["confidence"], 0.30, places=6)
        self.assertEqual(item["class_id"], 0)
        self.assertEqual(item["drowning_score"], 0.30)
        self.assertEqual(item["yolo_label"], "drowning")

    def test_merge_nms_suppresses_duplicate_yolo_boxes(self):
        cfg = PipelineConfig(
            distance_adaptive=False, det_conf=0.20, use_yolo=True
        )
        pipeline = _stub_pipeline(cfg)
        yolo = [
            {"class_id": 0, "confidence": 0.60, "box": [0, 0, 20, 20],
             "source": "yolo", "yolo_label": "person", "drowning_score": 0.0},
            {"class_id": 0, "confidence": 0.55, "box": [1, 0, 21, 20],
             "source": "yolo", "yolo_label": "person", "drowning_score": 0.0},
        ]
        merged = pipeline._merge_person_detections([], yolo, 100)
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0]["confidence"], 0.48, places=6)

    def test_adaptive_threshold_applies_to_fused_confidence(self):
        cfg = PipelineConfig(
            distance_adaptive=True, det_conf=0.45, conf_far=0.20,
            far_box_ratio=0.12, near_box_ratio=0.28, use_yolo=True,
        )
        pipeline = _stub_pipeline(cfg)
        # Small/far boxes: height 50/1000 = 5% -> far threshold 0.20.
        dfine = [{"class_id": 0, "confidence": 0.10,
                  "box": [0, 0, 20, 50], "source": "dfine"}]
        yolo_keep = [{"class_id": 0, "confidence": 0.12,
                      "box": [0, 0, 20, 50], "source": "yolo",
                      "yolo_label": "person", "drowning_score": 0.0}]
        # 1 - (1 - 0.10)*(1 - 0.12) = 0.208 >= 0.20 -> kept.
        merged = pipeline._merge_person_detections(dfine, yolo_keep, 1000)
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0]["confidence"], 0.208, places=6)

        # 1 - (1 - 0.05)*(1 - 0.05) = 0.0975 < 0.20 -> dropped.
        dfine_low = [{"class_id": 0, "confidence": 0.05,
                      "box": [0, 0, 20, 50], "source": "dfine"}]
        yolo_low = [{"class_id": 0, "confidence": 0.05,
                     "box": [0, 0, 20, 50], "source": "yolo",
                     "yolo_label": "person", "drowning_score": 0.0}]
        merged = pipeline._merge_person_detections(dfine_low, yolo_low, 1000)
        self.assertEqual(merged, [])

    def test_platform_boxes_are_unioned_with_nms(self):
        cfg = PipelineConfig(use_yolo=True)
        pipeline = _stub_pipeline(cfg)
        dfine_boxes = [[0, 0, 100, 50]]
        yolo_platforms = [
            {"box": [0, 0, 100, 50], "confidence": 0.90, "yolo_label": "boat"},
            {"box": [200, 200, 260, 250], "confidence": 0.40, "yolo_label": "ship"},
            {"box": [300, 300, 330, 330], "confidence": 0.05, "yolo_label": "boat"},
        ]
        merged = pipeline._merge_platform_boxes(dfine_boxes, yolo_platforms, 0.20)
        self.assertEqual(merged, [[0.0, 0.0, 100.0, 50.0], [200.0, 200.0, 260.0, 250.0]])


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


class YOLOIntegrationUnitTests(unittest.TestCase):
    def test_load_yolo_maps_custom_classes_by_name(self):
        pipeline = _stub_pipeline(PipelineConfig(use_yolo=True))
        fake_model = FakeYOLOModel(names={
            0: "person", 1: "drowning", 2: "swimming",
            3: "boat", 4: "ship", 5: "platform", 6: "car",
        })
        module = types.ModuleType("ultralytics")
        module.YOLO = lambda path: fake_model
        with tempfile.NamedTemporaryFile(suffix=".pt") as handle:
            with mock.patch.dict(sys.modules, {"ultralytics": module}):
                pipeline._load_yolo_model(handle.name)
        self.assertIs(pipeline._yolo_model, fake_model)
        self.assertEqual(pipeline._yolo_person_ids, {0, 1, 2})
        self.assertEqual(pipeline._yolo_drowning_ids, {1})
        self.assertEqual(pipeline._yolo_platform_ids, {3, 4, 5})

    def test_coco_surfboard_platform_is_not_used_when_geofence_excludes_it(self):
        pipeline = _stub_pipeline(PipelineConfig(use_yolo=True))
        pipeline._geofence = SimpleNamespace(
            platform_class_ids=(8,), exclude_platforms=True, active=True
        )
        fake_model = FakeYOLOModel(names={
            0: "person", 8: "boat", 37: "surfboard", 1: "ship",
        })
        module = types.ModuleType("ultralytics")
        module.YOLO = lambda path: fake_model
        with tempfile.NamedTemporaryFile(suffix=".pt") as handle:
            with mock.patch.dict(sys.modules, {"ultralytics": module}):
                pipeline._load_yolo_model(handle.name)
        self.assertEqual(pipeline._yolo_platform_ids, {8, 1})

    def test_detect_yolo_maps_person_drowning_and_platform_boxes(self):
        cfg = PipelineConfig(use_yolo=True, yolo_device="cpu", yolo_conf=0.05)
        pipeline = _stub_pipeline(cfg)
        fake_model = FakeYOLOModel(boxes=[
            _fake_box(0, 0.70, [-5, 10, 30, 50]),   # person (clamped x1=0)
            _fake_box(1, 0.66, [40, 10, 70, 60]),   # drowning
            _fake_box(3, 0.80, [10, 20, 50, 40]),   # boat
            _fake_box(0, 0.50, [5, 5, 5.5, 9]),     # too small -> skipped
        ], names={0: "person", 1: "drowning", 2: "swimming", 3: "boat"})
        pipeline._yolo_model = fake_model
        pipeline._yolo_names = {0: "person", 1: "drowning", 2: "swimming", 3: "boat"}
        pipeline._yolo_person_ids = {0, 1, 2}
        pipeline._yolo_drowning_ids = {1}
        pipeline._yolo_platform_ids = {3}

        persons, platforms = pipeline._detect_yolo(
            np.zeros((80, 100, 3), dtype=np.uint8), 0.05
        )
        self.assertEqual(len(persons), 2)
        self.assertEqual(len(platforms), 1)
        self.assertEqual(persons[0]["box"], [0.0, 10.0, 30.0, 50.0])
        self.assertEqual(persons[0]["drowning_score"], 0.0)
        self.assertEqual(persons[1]["yolo_label"], "drowning")
        self.assertAlmostEqual(persons[1]["drowning_score"], 0.66)
        self.assertEqual(platforms[0]["yolo_label"], "boat")
        self.assertEqual(platforms[0]["box"], [10.0, 20.0, 50.0, 40.0])

        call = fake_model.calls[0]
        self.assertEqual(call["classes"], [0, 1, 2, 3])
        self.assertAlmostEqual(call["conf"], 0.05)
        self.assertEqual(call["imgsz"], 640)
        self.assertEqual(call["device"], "cpu")


class DrowningEscalationTests(unittest.TestCase):
    def _make_pipeline(self, drowning_alert_conf: float):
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
            use_yolo=False,
            yolo_drowning_alert_conf=drowning_alert_conf,
            geofence={"enabled": False},
        )
        with mock.patch.object(DetectionPipeline, "_load_model", lambda s, p: None), \
                mock.patch.object(DetectionPipeline, "_load_yolo_model", lambda s, p: None):
            pipeline = DetectionPipeline(config=config)
        pipeline._estimate_camera_motion = lambda *a, **k: [0.0, 0.0]
        pipeline._preprocessor.process_detailed = lambda frame, force_underwater=False: (
            SimpleNamespace(
                frame=frame, scene_type="underwater", confidence_threshold=0.30
            )
        )
        pipeline._classifier.begin_frame = lambda *a, **k: None
        pipeline._classifier.classify = lambda **kwargs: ClassificationResult(
            risk_level="NORMAL", confidence=0.20, score=0.10,
            reasons=[], cues={}, in_water=True,
        )

        def detect(*args, **kwargs):
            det = {
                "class_id": 0, "confidence": 0.70,
                "box": [20.0, 20.0, 60.0, 90.0],
                "source": "yolo", "fused_sources": "yolo",
                "yolo_label": "drowning", "drowning_score": 0.70,
            }
            return [det], [], []

        pipeline._detect_all = detect
        return pipeline

    def test_confident_yolo_drowning_escalates_risk_level(self):
        pipeline = self._make_pipeline(drowning_alert_conf=0.60)
        try:
            results = pipeline.process_frame(
                np.zeros((120, 160, 3), dtype=np.uint8), 0, 2.0,
                force_underwater=True,
            )
        finally:
            pipeline.close()
        self.assertEqual(len(results), 1)
        entry = results[0]
        self.assertEqual(entry["risk_level"], "DROWNING")
        self.assertEqual(entry["yolo_label"], "drowning")
        self.assertAlmostEqual(entry["yolo_drowning_score"], 0.70)
        self.assertAlmostEqual(entry["cues"]["yolo_drowning"], 0.70)
        self.assertTrue(any("drowning" in r for r in entry["reasons"]))
        self.assertEqual(entry["detection_models"], "yolo")

    def test_low_confidence_yolo_drowning_stays_normal_but_logs_cue(self):
        pipeline = self._make_pipeline(drowning_alert_conf=0.90)
        try:
            results = pipeline.process_frame(
                np.zeros((120, 160, 3), dtype=np.uint8), 0, 2.0,
                force_underwater=True,
            )
        finally:
            pipeline.close()
        self.assertEqual(len(results), 1)
        entry = results[0]
        self.assertEqual(entry["risk_level"], "NORMAL")
        self.assertAlmostEqual(entry["cues"]["yolo_drowning"], 0.70)
        self.assertTrue(any("drowning" in r for r in entry["reasons"]))


if __name__ == "__main__":
    unittest.main()
