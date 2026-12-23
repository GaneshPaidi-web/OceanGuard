"""Tests for the required D-FINE + YOLO ensemble and YOLO drowning mapping."""

from __future__ import annotations

import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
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

    def test_platform_labels_cover_ships_and_floating_objects(self):
        for name in ("boat", "ship", "surfboard", "jetski", "kayak",
                     "vessel", "platform", "paddle board", "buoy",
                     "life_saving_appliances", "lifebuoy", "floating tube",
                     "inner tube", "swim ring", "inflatable"):
            self.assertTrue(_is_platform_label(name), name)
        self.assertFalse(_is_platform_label("person"))
        self.assertFalse(_is_platform_label("swimming"))


class ConfigEnsembleTests(unittest.TestCase):
    def test_hybrid_best_pt_and_platform_dfine_are_enabled_by_default(self):
        cfg = PipelineConfig()
        self.assertTrue(cfg.use_yolo)
        self.assertTrue(cfg.use_dfine)
        self.assertTrue(cfg.dfine_platform_only)
        self.assertAlmostEqual(cfg.dfine_platform_conf, 0.40)
        self.assertEqual(cfg.platform_box_confirm_hits, 2)
        self.assertEqual(cfg.yolo_model_path, "best.pt")
        self.assertTrue(cfg.onnx_path.endswith("dfine_s_coco.onnx"))
        self.assertAlmostEqual(cfg.yolo_conf, 0.02)
        self.assertAlmostEqual(cfg.yolo_drowning_alert_conf, 0.30)
        self.assertEqual(cfg.yolo_drowning_confirm_hits, 2)
        self.assertAlmostEqual(cfg.yolo_drowning_min_risk_score, 0.20)
        self.assertAlmostEqual(cfg.yolo_drowning_min_water_ratio, 0.20)
        self.assertAlmostEqual(cfg.yolo_drowning_ema_alpha, 0.50)
        self.assertAlmostEqual(cfg.yolo_drowning_exit_conf, 0.20)
        self.assertAlmostEqual(cfg.drowning_package_weight, 0.35)
        self.assertEqual(cfg.alert_confirm_hits, 2)
        self.assertEqual(cfg.yolo_imgsz, 640)

    def test_config_defaults_and_pipeline_kwargs_include_yolo_and_platform_dfine(
        self,
    ):
        with mock.patch.dict(os.environ, {}, clear=True):
            cfg = config_module.load_config()
            kwargs = config_module.pipeline_kwargs(cfg)
        self.assertEqual(cfg["detector"]["yolo_model"], "best.pt")
        self.assertTrue(cfg["detector"]["use_dfine"])
        self.assertTrue(cfg["detector"]["use_yolo"])
        self.assertTrue(cfg["detector"]["dfine_platform_only"])
        self.assertAlmostEqual(cfg["detector"]["dfine_platform_conf"], 0.40)
        self.assertEqual(Path(cfg["detector"]["onnx"]).name, "dfine_s_coco.onnx")
        self.assertEqual(kwargs["yolo_model_path"], "best.pt")
        self.assertTrue(kwargs["use_dfine"])
        self.assertTrue(kwargs["use_yolo"])
        self.assertTrue(kwargs["dfine_platform_only"])
        self.assertAlmostEqual(kwargs["dfine_platform_conf"], 0.40)
        self.assertEqual(Path(kwargs["onnx_path"]).name, "dfine_s_coco.onnx")
        self.assertAlmostEqual(kwargs["yolo_conf"], 0.02)
        self.assertEqual(kwargs["yolo_imgsz"], 640)
        self.assertIsNone(kwargs["yolo_device"])
        self.assertAlmostEqual(kwargs["yolo_drowning_alert_conf"], 0.30)
        self.assertEqual(kwargs["yolo_drowning_confirm_hits"], 2)
        self.assertAlmostEqual(kwargs["yolo_drowning_min_risk_score"], 0.20)
        self.assertAlmostEqual(kwargs["yolo_drowning_min_water_ratio"], 0.20)
        self.assertAlmostEqual(kwargs["yolo_drowning_ema_alpha"], 0.50)
        self.assertAlmostEqual(kwargs["yolo_drowning_exit_conf"], 0.20)
        self.assertEqual(kwargs["platform_box_confirm_hits"], 2)
        self.assertAlmostEqual(kwargs["drowning_package_weight"], 0.35)
        self.assertEqual(kwargs["alert_confirm_hits"], 2)
        self.assertEqual(cfg["geofence"]["platform_confirm_hits"], 2)
        self.assertAlmostEqual(kwargs["det_conf"], 0.15)
        self.assertAlmostEqual(kwargs["conf_far"], 0.10)

    def test_environment_can_restore_legacy_dfine_yolo_ensemble(self):
        env = {
            "USE_DFINE": "true",
            "DFINE_PLATFORM_ONLY": "false",
            "YOLO_MODEL": "models/yolo_drowning.pt",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = config_module.load_config()
            kwargs = config_module.pipeline_kwargs(cfg)
        self.assertTrue(cfg["detector"]["use_dfine"])
        self.assertFalse(cfg["detector"]["dfine_platform_only"])
        self.assertTrue(kwargs["use_dfine"])
        self.assertFalse(kwargs["dfine_platform_only"])
        self.assertEqual(kwargs["yolo_model_path"], "models/yolo_drowning.pt")

    def test_environment_can_switch_to_yolo_only_and_tune_platform_conf(self):
        env = {
            "USE_DFINE": "false",
            "USE_YOLO": "true",
            "DFINE_PLATFORM_CONF": "0.33",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = config_module.load_config()
            kwargs = config_module.pipeline_kwargs(cfg)
        self.assertFalse(cfg["detector"]["use_dfine"])
        self.assertFalse(kwargs["use_dfine"])
        self.assertAlmostEqual(kwargs["dfine_platform_conf"], 0.33)

    def test_environment_overrides_yolo_settings(self):
        env = {
            "YOLO_MODEL": "models/yolo_drowning.pt",
            "YOLO_CONF": "0.11",
            "YOLO_IMGSZ": "960",
            "YOLO_DEVICE": "cpu",
            "YOLO_DROWNING_ALERT_CONF": "0.55",
            "YOLO_DROWNING_CONFIRM_HITS": "3",
            "YOLO_DROWNING_MIN_RISK_SCORE": "0.35",
            "YOLO_DROWNING_MIN_WATER_RATIO": "0.30",
            "YOLO_DROWNING_EMA_ALPHA": "0.40",
            "YOLO_DROWNING_EXIT_CONF": "0.18",
            "PLATFORM_BOX_CONFIRM_HITS": "3",
            "DROWNING_PACKAGE_WEIGHT": "0.25",
            "ALERT_CONFIRM_HITS": "3",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            cfg = config_module.load_config()
            kwargs = config_module.pipeline_kwargs(cfg)
        self.assertEqual(kwargs["yolo_model_path"], "models/yolo_drowning.pt")
        self.assertAlmostEqual(kwargs["yolo_conf"], 0.11)
        self.assertEqual(kwargs["yolo_imgsz"], 960)
        self.assertEqual(kwargs["yolo_device"], "cpu")
        self.assertAlmostEqual(kwargs["yolo_drowning_alert_conf"], 0.55)
        self.assertEqual(kwargs["yolo_drowning_confirm_hits"], 3)
        self.assertAlmostEqual(kwargs["yolo_drowning_min_risk_score"], 0.35)
        self.assertAlmostEqual(kwargs["yolo_drowning_min_water_ratio"], 0.30)
        self.assertAlmostEqual(kwargs["yolo_drowning_ema_alpha"], 0.40)
        self.assertAlmostEqual(kwargs["yolo_drowning_exit_conf"], 0.18)
        self.assertEqual(kwargs["platform_box_confirm_hits"], 3)
        self.assertAlmostEqual(kwargs["drowning_package_weight"], 0.25)
        self.assertEqual(kwargs["alert_confirm_hits"], 3)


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

    def test_low_confidence_platform_boxes_are_not_used_for_suppression(self):
        cfg = PipelineConfig(use_yolo=True)
        pipeline = _stub_pipeline(cfg)
        yolo_platforms = [
            {"box": [0, 0, 100, 50], "confidence": 0.39, "yolo_label": "boat"},
            {"box": [200, 200, 260, 250], "confidence": 0.40, "yolo_label": "surfboard"},
        ]
        merged = pipeline._merge_platform_boxes([], yolo_platforms, 0.40)
        self.assertEqual(merged, [[200.0, 200.0, 260.0, 250.0]])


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


class StandaloneYOLOModeTests(unittest.TestCase):
    def test_standalone_yolo_maps_drowning_and_swimming_to_persons(self):
        cfg = PipelineConfig(
            distance_adaptive=False, det_conf=0.30,
            use_dfine=False, use_yolo=True, yolo_conf=0.05, yolo_device="cpu",
        )
        pipeline = _stub_pipeline(cfg)
        pipeline._classifier = SimpleNamespace(drowning_package=None)
        fake_model = FakeYOLOModel(boxes=[
            _fake_box(0, 0.70, [10, 10, 60, 90]),    # drowning
            _fake_box(1, 0.50, [100, 10, 150, 90]),  # swimming
            _fake_box(1, 0.20, [200, 10, 250, 90]),  # below 0.30 person floor
        ], names={0: "drowning", 1: "swimming"})
        pipeline._yolo_model = fake_model
        pipeline._yolo_names = {0: "drowning", 1: "swimming"}
        pipeline._yolo_person_ids = {0, 1}
        pipeline._yolo_drowning_ids = {0}
        pipeline._yolo_platform_ids = set()

        persons, platforms, others = pipeline._detect_all(
            np.zeros((120, 320, 3), dtype=np.uint8), 0.05
        )
        self.assertEqual(len(persons), 2)
        self.assertEqual({p["class_id"] for p in persons}, {0})
        self.assertEqual(persons[0]["yolo_label"], "drowning")
        self.assertAlmostEqual(persons[0]["confidence"], 0.70)
        self.assertAlmostEqual(persons[0]["drowning_score"], 0.70)
        self.assertEqual(persons[0]["fused_sources"], "yolo")
        self.assertEqual(persons[1]["yolo_label"], "swimming")
        self.assertAlmostEqual(persons[1]["confidence"], 0.50)
        self.assertEqual(persons[1]["drowning_score"], 0.0)
        self.assertEqual(platforms, [])
        self.assertEqual(others, [])


class HybridPlatformModeTests(unittest.TestCase):
    def test_hybrid_uses_yolo_persons_and_dfine_platform_boxes(self):
        cfg = PipelineConfig(
            distance_adaptive=False, det_conf=0.30,
            use_dfine=True, use_yolo=True, dfine_platform_only=True,
            dfine_platform_conf=0.40, yolo_conf=0.05, yolo_device="cpu",
        )
        pipeline = _stub_pipeline(cfg)
        pipeline._backend = "hf"
        pipeline._yolo_model = object()
        pipeline._classifier = SimpleNamespace(drowning_package=object())
        pipeline._detect_pool = ThreadPoolExecutor(max_workers=2)
        calls = {}

        def fake_detect_yolo(frame, threshold):
            calls["yolo"] = (frame, threshold)
            return (
                [
                    {
                        "class_id": 0, "confidence": 0.70,
                        "box": [10, 10, 60, 90], "source": "yolo",
                        "yolo_label": "drowning", "drowning_score": 0.70,
                    },
                    {
                        "class_id": 1, "confidence": 0.50,
                        "box": [100, 10, 150, 90], "source": "yolo",
                        "yolo_label": "swimming", "drowning_score": 0.0,
                    },
                ],
                [{
                    "box": [450, 20, 530, 80], "confidence": 0.55,
                    "yolo_label": "boat", "source": "yolo",
                }],
            )

        def fake_run_dfine(frame, threshold):
            calls["dfine"] = (frame, threshold)
            return (
                # D-FINE's own person boxes must be ignored in platform-only
                # mode.
                [{
                    "class_id": 1, "confidence": 0.80,
                    "box": [300, 10, 350, 90], "source": "dfine_swimmer",
                }],
                [[260, 10, 420, 80]],
                [[500, 500, 520, 520]],
            )

        pipeline._detect_yolo = fake_detect_yolo
        pipeline._run_dfine = fake_run_dfine
        raw_frame = np.zeros((120, 640, 3), dtype=np.uint8)
        preprocessed = np.ones((120, 640, 3), dtype=np.uint8)
        try:
            persons, platforms, others = pipeline._detect_all(
                preprocessed, 0.05, yolo_frame=raw_frame
            )
        finally:
            pipeline._detect_pool.shutdown(wait=True)

        self.assertEqual(len(persons), 2)
        self.assertTrue(all(p["source"] == "yolo" for p in persons))
        self.assertEqual(
            [p["yolo_label"] for p in persons], ["drowning", "swimming"]
        )
        self.assertIs(calls["yolo"][0], raw_frame)
        self.assertIs(calls["dfine"][0], preprocessed)
        self.assertAlmostEqual(calls["yolo"][1], 0.05)
        self.assertAlmostEqual(calls["dfine"][1], 0.40)
        self.assertEqual(
            platforms, [[260.0, 10.0, 420.0, 80.0], [450.0, 20.0, 530.0, 80.0]]
        )
        # Platform boxes are also passed as near-object context to the
        # temporal drowning package.
        self.assertIn([500.0, 500.0, 520.0, 520.0], others)
        self.assertIn([260.0, 10.0, 420.0, 80.0], others)
        self.assertIn([450.0, 20.0, 530.0, 80.0], others)


class DrowningEscalationTests(unittest.TestCase):
    def _make_pipeline(
        self,
        drowning_alert_conf: float,
        platform_boxes=None,
        *,
        scene_type: str = "underwater",
        water_ratio=None,
        confirm_hits: int = 2,
        risk_score: float = 0.10,
        risk_level: str = "NORMAL",
        yolo_score: float = 0.70,
        yolo_scores=None,
        platform_sequence=None,
        platform_box_confirm_hits: int = 2,
        platform_confirm_hits: int = 2,
        alert_confirm_hits: int = 2,
        yolo_ema_alpha: float = 0.50,
        yolo_exit_conf: float = 0.20,
    ):
        config = PipelineConfig(
            onnx_path="unused.onnx",
            pose_model_path="unused.task",
            enable_pose=False,
            enable_sonar=False,
            enable_water_mask=water_ratio is not None,
            use_drowning_package=False,
            use_behavior_model=False,
            superres=False,
            use_learned_risk_model=False,
            use_yolo=False,
            yolo_drowning_alert_conf=drowning_alert_conf,
            yolo_drowning_confirm_hits=confirm_hits,
            yolo_drowning_ema_alpha=yolo_ema_alpha,
            yolo_drowning_exit_conf=yolo_exit_conf,
            alert_confirm_hits=alert_confirm_hits,
            platform_box_confirm_hits=platform_box_confirm_hits,
            geofence={
                "enabled": False,
                "platform_confirm_hits": platform_confirm_hits,
            },
        )
        with mock.patch.object(DetectionPipeline, "_load_model", lambda s, p: None), \
                mock.patch.object(DetectionPipeline, "_load_yolo_model", lambda s, p: None):
            pipeline = DetectionPipeline(config=config)
        pipeline._estimate_camera_motion = lambda *a, **k: [0.0, 0.0]
        pipeline._preprocessor.process_detailed = lambda frame, force_underwater=False: (
            SimpleNamespace(
                frame=frame, scene_type=scene_type, confidence_threshold=0.30
            )
        )
        if water_ratio is not None:
            pipeline._water = SimpleNamespace(
                analyse=lambda frame, scene: SimpleNamespace(
                    in_water_ratio=lambda box: water_ratio
                )
            )
        pipeline._classifier.begin_frame = lambda *a, **k: None
        in_water = scene_type in ("underwater", "sonar") or (
            water_ratio is not None and water_ratio >= 0.20
        )
        pipeline._classifier.classify = lambda **kwargs: ClassificationResult(
            risk_level=risk_level, confidence=0.20, score=risk_score,
            reasons=[], cues={}, in_water=in_water,
        )

        calls = {"index": 0}

        def detect(*args, **kwargs):
            index = calls["index"]
            calls["index"] += 1
            score = (
                float(yolo_scores[min(index, len(yolo_scores) - 1)])
                if yolo_scores else yolo_score
            )
            if platform_sequence is not None:
                boxes = list(
                    platform_sequence[min(index, len(platform_sequence) - 1)]
                )
            else:
                boxes = list(platform_boxes or [])
            det = {
                "class_id": 0, "confidence": max(score, 0.10),
                "box": [20.0, 20.0, 60.0, 90.0],
                "source": "yolo", "fused_sources": "yolo",
                "yolo_label": "drowning" if score > 0.0 else "swimming",
                "drowning_score": score,
            }
            return [det], boxes, []

        pipeline._detect_all = detect
        return pipeline

    @staticmethod
    def _run_frames(
        pipeline, count: int, scene_type: str = "underwater", start: int = 0
    ):
        return [
            pipeline.process_frame(
                np.zeros((120, 160, 3), dtype=np.uint8),
                index, 2.0,
                force_underwater=scene_type in ("underwater", "sonar"),
            )
            for index in range(start, start + count)
        ]

    def test_confident_yolo_drowning_escalates_after_confirmed_hits(self):
        pipeline = self._make_pipeline(
            drowning_alert_conf=0.60, confirm_hits=2,
        )
        try:
            frames = self._run_frames(pipeline, 4)
            # Track confirms on the third hit; YOLO needs two confirmed hits.
            self.assertNotEqual(frames[2][0]["risk_level"], "DROWNING")
            entry = frames[3][0]
            self.assertTrue(entry["confirmed"])
            self.assertEqual(entry["risk_level"], "DROWNING")
            self.assertEqual(entry["yolo_label"], "drowning")
            self.assertAlmostEqual(entry["yolo_drowning_score"], 0.70)
            self.assertAlmostEqual(entry["cues"]["yolo_drowning"], 0.70)
            self.assertTrue(any("drowning" in r for r in entry["reasons"]))
            self.assertEqual(entry["detection_models"], "yolo")
        finally:
            pipeline.close()

    def test_single_frame_yolo_drowning_spike_does_not_alert(self):
        pipeline = self._make_pipeline(
            drowning_alert_conf=0.30,
            yolo_scores=[0.70, 0.05, 0.05, 0.70, 0.05, 0.05],
            confirm_hits=2,
            alert_confirm_hits=2,
        )
        try:
            frames = self._run_frames(pipeline, 6)
        finally:
            pipeline.close()
        self.assertTrue(
            all(frame[0]["risk_level"] == "NORMAL" for frame in frames)
        )
        self.assertFalse(pipeline.alerts)
        self.assertLess(frames[3][0]["yolo_drowning_smoothed"], 0.60)
        self.assertEqual(frames[3][0]["alert_hits"], 0)

    def test_sustained_yolo_drowning_alerts_after_two_confirmed_hits(self):
        pipeline = self._make_pipeline(
            drowning_alert_conf=0.60,
            confirm_hits=1,
            alert_confirm_hits=2,
        )
        try:
            frames = self._run_frames(pipeline, 3)
            first = frames[2][0]
            self.assertEqual(first["risk_level"], "DROWNING")
            self.assertEqual(first["alert_hits"], 1)
            self.assertFalse(
                any(
                    a.get("risk_level") == "DROWNING"
                    for a in pipeline.alerts
                )
            )
            more = self._run_frames(pipeline, 2, start=3)
            second = more[0][0]
            self.assertEqual(second["risk_level"], "DROWNING")
            self.assertEqual(second["alert_hits"], 2)
            drowning_alerts = [
                a for a in pipeline.alerts
                if a.get("risk_level") == "DROWNING"
            ]
            self.assertEqual(len(drowning_alerts), 1)
            self.assertEqual(
                drowning_alerts[0]["timestamp"], second["timestamp"]
            )
        finally:
            pipeline.close()

    def test_yolo_escalation_hysteresis_holds_until_exit_conf(self):
        pipeline = self._make_pipeline(
            drowning_alert_conf=0.60,
            yolo_exit_conf=0.20,
            yolo_scores=[0.70, 0.70, 0.70, 0.25, 0.05, 0.0, 0.0],
            confirm_hits=1,
            alert_confirm_hits=1,
        )
        try:
            frames = self._run_frames(pipeline, 7)
        finally:
            pipeline.close()
        self.assertEqual(frames[2][0]["risk_level"], "DROWNING")
        self.assertLess(frames[3][0]["yolo_drowning_smoothed"], 0.60)
        self.assertGreaterEqual(
            frames[3][0]["yolo_drowning_smoothed"], 0.20
        )
        self.assertEqual(frames[3][0]["risk_level"], "DROWNING")
        self.assertEqual(frames[4][0]["risk_level"], "DROWNING")
        self.assertLess(frames[5][0]["yolo_drowning_smoothed"], 0.20)
        self.assertEqual(frames[5][0]["risk_level"], "NORMAL")

    def test_unknown_water_mask_on_surface_still_escalates(self):
        pipeline = self._make_pipeline(
            drowning_alert_conf=0.60,
            scene_type="surface",
            water_ratio=None,
            risk_score=0.30,
            confirm_hits=1,
        )
        try:
            frames = self._run_frames(pipeline, 4, scene_type="surface")
        finally:
            pipeline.close()
        entry = frames[-1][0]
        self.assertTrue(entry["confirmed"])
        self.assertIsNone(entry["water_ratio"])
        self.assertEqual(entry["risk_level"], "DROWNING")

    def test_transient_platform_box_does_not_suppress_swimmer(self):
        boat = [[10.0, 10.0, 80.0, 100.0]]
        pipeline = self._make_pipeline(
            drowning_alert_conf=0.90,
            platform_sequence=[boat, [], boat, []],
            risk_level="DISTRESS",
            risk_score=0.70,
            platform_box_confirm_hits=2,
            platform_confirm_hits=1,
        )
        try:
            frames = self._run_frames(pipeline, 4)
        finally:
            pipeline.close()
        for frame in frames:
            entry = frame[0]
            self.assertFalse(entry["on_platform"])
            self.assertFalse(entry["platform_suppressed"])
            self.assertEqual(entry["risk_level"], "DISTRESS")

    def test_persistent_platform_box_suppresses_after_confirmation(self):
        boat = [[10.0, 10.0, 80.0, 100.0]]
        pipeline = self._make_pipeline(
            drowning_alert_conf=0.90,
            platform_sequence=[boat, boat, boat, boat],
            risk_level="DISTRESS",
            risk_score=0.70,
            platform_box_confirm_hits=2,
            platform_confirm_hits=2,
        )
        try:
            frames = self._run_frames(pipeline, 4)
        finally:
            pipeline.close()
        self.assertFalse(frames[0][0]["on_platform"])
        self.assertEqual(frames[0][0]["risk_level"], "DISTRESS")
        entry = frames[-1][0]
        self.assertTrue(entry["on_platform"])
        self.assertTrue(entry["platform_suppressed"])
        self.assertEqual(entry["risk_level"], "NORMAL")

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

    def test_yolo_drowning_on_land_does_not_escalate(self):
        pipeline = self._make_pipeline(
            drowning_alert_conf=0.60,
            scene_type="surface",
            water_ratio=0.0,
            risk_score=0.70,
            confirm_hits=1,
        )
        try:
            frames = self._run_frames(pipeline, 4, scene_type="surface")
        finally:
            pipeline.close()
        entry = frames[-1][0]
        self.assertTrue(entry["confirmed"])
        self.assertEqual(entry["risk_level"], "NORMAL")
        self.assertFalse(entry["in_water"])
        self.assertAlmostEqual(entry["cues"]["yolo_drowning"], 0.70)
        self.assertTrue(
            any("insufficient water context" in r for r in entry["reasons"])
        )

    def test_yolo_drowning_on_surface_requires_risk_corroboration(self):
        pipeline = self._make_pipeline(
            drowning_alert_conf=0.60,
            scene_type="surface",
            water_ratio=0.80,
            risk_score=0.05,
            confirm_hits=1,
        )
        try:
            frames = self._run_frames(pipeline, 4, scene_type="surface")
            weak = frames[-1][0]
            self.assertTrue(weak["confirmed"])
            self.assertEqual(weak["risk_level"], "NORMAL")
            self.assertTrue(
                any("risk-model corroboration" in r for r in weak["reasons"])
            )
        finally:
            pipeline.close()

        pipeline = self._make_pipeline(
            drowning_alert_conf=0.60,
            scene_type="surface",
            water_ratio=0.80,
            risk_score=0.30,
            confirm_hits=1,
        )
        try:
            frames = self._run_frames(pipeline, 4, scene_type="surface")
            strong = frames[-1][0]
            self.assertTrue(strong["confirmed"])
            self.assertEqual(strong["risk_level"], "DROWNING")
        finally:
            pipeline.close()

    def test_yolo_drowning_is_suppressed_for_person_on_platform(self):
        # geofence.enabled is False here: platform risk suppression must still
        # work (shore profiles keep the geofence disabled).
        pipeline = self._make_pipeline(
            drowning_alert_conf=0.60,
            platform_boxes=[[10.0, 10.0, 80.0, 100.0]],
            confirm_hits=1,
            platform_box_confirm_hits=1,
            platform_confirm_hits=1,
        )
        try:
            frames = self._run_frames(pipeline, 4)
        finally:
            pipeline.close()
        entry = frames[-1][0]
        self.assertEqual(entry["risk_level"], "NORMAL")
        self.assertTrue(entry["on_platform"])
        self.assertTrue(entry["platform_suppressed"])
        self.assertEqual(
            entry["platform_reason"], "person is on a boat/floating object"
        )
        self.assertEqual(entry["score"], 0.0)
        self.assertNotIn(entry["risk_level"], ("DROWNING", "DISTRESS"))
        self.assertTrue(
            any("Risk suppressed" in r for r in entry["reasons"])
        )
        self.assertFalse(
            any(
                a.get("risk_level") in ("DROWNING", "DISTRESS")
                for a in pipeline.alerts
            )
        )

    def test_distress_is_suppressed_for_person_on_platform(self):
        pipeline = self._make_pipeline(
            drowning_alert_conf=0.90,
            platform_boxes=[[10.0, 10.0, 80.0, 100.0]],
            risk_level="DISTRESS",
            risk_score=0.70,
            platform_box_confirm_hits=1,
            platform_confirm_hits=1,
        )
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
        self.assertTrue(entry["on_platform"])
        self.assertTrue(entry["platform_suppressed"])
        self.assertEqual(entry["score"], 0.0)
        self.assertFalse(
            any(
                a.get("risk_level") in ("DROWNING", "DISTRESS")
                for a in pipeline.alerts
            )
        )

    def test_single_frame_platform_box_does_not_suppress_person(self):
        pipeline = self._make_pipeline(
            drowning_alert_conf=0.90,
            platform_boxes=[[10.0, 10.0, 80.0, 100.0]],
            risk_level="DISTRESS",
            risk_score=0.70,
            platform_box_confirm_hits=2,
            platform_confirm_hits=1,
        )
        try:
            first = self._run_frames(pipeline, 1)[0][0]
            second = self._run_frames_for_frame(pipeline, 1)[0][0]
        finally:
            pipeline.close()
        self.assertFalse(first["on_platform"])
        self.assertEqual(first["risk_level"], "DISTRESS")
        # The same platform box on the next frame is now confirmed.
        self.assertTrue(second["on_platform"])
        self.assertEqual(second["risk_level"], "NORMAL")

    @staticmethod
    def _run_frames_for_frame(pipeline, frame_index):
        return [pipeline.process_frame(
            np.zeros((120, 160, 3), dtype=np.uint8),
            frame_index, 2.0, force_underwater=True,
        )]


if __name__ == "__main__":
    unittest.main()
