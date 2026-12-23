"""Tests for track-level observe-then-decide swimming confirmation."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from detection_pipeline import DetectionPipeline, PipelineConfig
from drowning_classifier import ClassificationResult
from swimming_tracker import SwimmingTrackConfirmer


class SwimmingTrackConfirmerTests(unittest.TestCase):
    def test_stationary_track_stays_unconfirmed_and_turns_stationary(self):
        confirmer = SwimmingTrackConfirmer()
        observing = confirmer.update(
            1, 0.0, [100.0, 100.0, 140.0, 170.0]
        )
        self.assertFalse(observing.swimming)
        self.assertFalse(observing.location_moved)
        self.assertEqual(observing.movement_verdict, "observing")

        result = None
        for i in range(1, 5):
            result = confirmer.update(
                1, i * 0.5, [100.0, 100.0, 140.0, 170.0]
            )
        self.assertIsNotNone(result)
        self.assertFalse(result.swimming)
        self.assertFalse(result.location_moved)
        self.assertEqual(result.movement_verdict, "stationary")
        self.assertIn("stayed at one location", result.reason)

    def test_location_change_confirms_and_latches_swimmer_track(self):
        confirmer = SwimmingTrackConfirmer()
        result = None
        for i in range(3):
            t = i * 0.5
            x = 40.0 + i * 50.0
            result = confirmer.update(
                7, t, [x, 100.0, x + 40.0, 170.0]
            )
        self.assertIsNotNone(result)
        self.assertTrue(result.location_moved)
        self.assertTrue(result.swimming)
        self.assertTrue(result.latched)
        self.assertEqual(result.movement_verdict, "moving")
        self.assertGreaterEqual(result.move_body_lengths, 1.0)
        self.assertIn("moved location", result.reason)

        # Once latched, returning to the same place does not flip the verdict.
        later = confirmer.update(
            7, 8.0, [40.0, 100.0, 80.0, 170.0]
        )
        self.assertTrue(later.swimming)
        self.assertEqual(later.movement_verdict, "moving")

    def test_camera_pan_does_not_create_location_change(self):
        confirmer = SwimmingTrackConfirmer()
        result = None
        camera_vx = -30.0  # background shifts left 15 px per 0.5 s
        for i in range(6):
            t = i * 0.5
            x = 150.0 - i * 15.0  # static person shifts with background
            result = confirmer.update(
                3,
                t,
                [x, 100.0, x + 40.0, 170.0],
                camera_motion=[camera_vx, 0.0],
            )
        self.assertIsNotNone(result)
        self.assertFalse(result.location_moved)
        self.assertFalse(result.swimming)
        self.assertEqual(result.movement_verdict, "stationary")

    def test_horizontal_pose_without_location_change_does_not_confirm(self):
        confirmer = SwimmingTrackConfirmer()
        result = None
        for i in range(4):
            result = confirmer.update(
                5,
                i * 0.5,
                [100.0, 100.0, 140.0, 170.0],
                body_angle_deg=20.0,
                pose_visibility=0.8,
                limb_motion=0.2,
            )
        self.assertIsNotNone(result)
        self.assertTrue(result.horizontal_pose)
        self.assertTrue(result.horizontal_posture)
        self.assertFalse(result.location_moved)
        self.assertFalse(result.swimming)
        self.assertEqual(result.movement_verdict, "stationary")
    def test_horizontal_pose_with_location_change_confirms_swimmer(self):
        confirmer = SwimmingTrackConfirmer()
        result = None
        for i in range(3):
            x = 40.0 + i * 50.0
            result = confirmer.update(
                5,
                i * 0.5,
                [x, 100.0, x + 40.0, 170.0],
                body_angle_deg=20.0,
                pose_visibility=0.8,
                limb_motion=0.2,
            )
        self.assertIsNotNone(result)
        self.assertTrue(result.horizontal_pose)
        self.assertTrue(result.location_moved)
        self.assertTrue(result.swimming)
        self.assertEqual(result.movement_verdict, "moving")

    def test_wide_box_aspect_is_diagnostic_only_without_movement(self):
        confirmer = SwimmingTrackConfirmer()
        result = None
        for i in range(4):
            result = confirmer.update(
                8,
                i * 0.5,
                [100.0, 100.0, 220.0, 160.0],
                limb_motion=0.2,
            )
        self.assertIsNotNone(result)
        self.assertTrue(result.horizontal_aspect)
        self.assertFalse(result.swimming)

    def test_upright_pose_is_not_horizontal(self):
        confirmer = SwimmingTrackConfirmer()
        result = None
        for i in range(4):
            result = confirmer.update(
                9,
                i * 0.5,
                [100.0, 100.0, 140.0, 170.0],
                body_angle_deg=85.0,
                pose_visibility=0.8,
                limb_motion=0.2,
            )
        self.assertIsNotNone(result)
        self.assertFalse(result.horizontal_posture)
        self.assertFalse(result.swimming)
        self.assertEqual(result.movement_verdict, "stationary")

    def test_observation_window_controls_stationary_verdict(self):
        confirmer = SwimmingTrackConfirmer(
            observe_seconds=2.0, observe_min_observations=3
        )
        for i in range(3):
            result = confirmer.update(
                4, i * 0.5, [100.0, 100.0, 140.0, 170.0]
            )
            self.assertEqual(result.movement_verdict, "observing")
        later = confirmer.update(
            4, 2.0, [100.0, 100.0, 140.0, 170.0]
        )
        self.assertEqual(later.movement_verdict, "stationary")

    def test_disabled_confirmer_returns_no_evidence(self):
        confirmer = SwimmingTrackConfirmer(enabled=False)
        result = confirmer.update(
            1, 0.0, [0.0, 0.0, 10.0, 10.0]
        )
        self.assertFalse(result.swimming)
        self.assertEqual(result.observations, 0)
        self.assertEqual(result.movement_verdict, "disabled")


class SwimmingOverridePipelineTests(unittest.TestCase):
    def _make_pipeline(
        self,
        *,
        boxes=None,
        risk_level="DROWNING",
        risk_score=0.60,
        cues=None,
        pose_factory=None,
        enable_pose=False,
        observe_seconds=1.5,
    ):
        config = PipelineConfig(
            onnx_path="unused.onnx",
            pose_model_path="unused.task",
            enable_pose=enable_pose,
            enable_sonar=False,
            enable_water_mask=False,
            use_drowning_package=False,
            use_behavior_model=False,
            superres=False,
            use_learned_risk_model=False,
            use_yolo=False,
            yolo_drowning_alert_conf=0.60,
            yolo_drowning_confirm_hits=2,
            alert_confirm_hits=2,
            swimming_observe_seconds=observe_seconds,
            tracker="custom",
            geofence={"enabled": False},
        )
        with mock.patch.object(
            DetectionPipeline, "_load_model", lambda s, p: None
        ), mock.patch.object(
            DetectionPipeline, "_load_yolo_model", lambda s, p: None
        ):
            pipeline = DetectionPipeline(config=config)
        pipeline._estimate_camera_motion = lambda *a, **k: [0.0, 0.0]
        pipeline._preprocessor.process_detailed = lambda frame, force_underwater=False: (
            SimpleNamespace(
                frame=frame, scene_type="underwater", confidence_threshold=0.30
            )
        )
        pipeline._classifier.begin_frame = lambda *a, **k: None
        pipeline._classifier.classify = lambda **kwargs: ClassificationResult(
            risk_level=risk_level,
            confidence=0.80,
            score=risk_score,
            reasons=[],
            cues=dict(cues or {}),
            in_water=True,
        )
        if pose_factory is not None:
            pipeline._classifier.pose = SimpleNamespace(
                available=True,
                _landmarker=None,
                analyze=lambda *a, **k: pose_factory(),
            )
        sequence = list(boxes or [[20.0, 20.0, 60.0, 90.0]] * 8)
        calls = {"index": 0}

        def detect(*args, **kwargs):
            index = calls["index"]
            calls["index"] += 1
            box = sequence[min(index, len(sequence) - 1)]
            det = {
                "class_id": 0,
                "confidence": 0.70,
                "box": list(box),
                "source": "yolo",
                "fused_sources": "yolo",
                "yolo_label": "drowning",
                "drowning_score": 0.70,
            }
            return [det], [], []

        pipeline._detect_all = detect
        return pipeline

    @staticmethod
    def _run(pipeline, count):
        return [
            pipeline.process_frame(
                np.zeros((140, 220, 3), dtype=np.uint8),
                index,
                2.0,
                force_underwater=True,
            )
            for index in range(count)
        ]

    def test_moving_drowning_track_is_observed_then_becomes_swimmer(self):
        boxes = [
            [20.0 + i * 25.0, 20.0, 60.0 + i * 25.0, 90.0]
            for i in range(6)
        ]
        pipeline = self._make_pipeline(boxes=boxes)
        try:
            frames = self._run(pipeline, 5)
        finally:
            pipeline.close()
        early = frames[1][0]
        # While observing, keep the model's DROWNING judgement but defer alert.
        self.assertEqual(early["risk_level"], "DROWNING")
        self.assertTrue(early["alert_pending"])
        self.assertEqual(early["movement_verdict"], "observing")
        self.assertFalse(early["swimming_override"])
        self.assertEqual(early["activity_label"], "drowning")
        self.assertFalse(pipeline.alerts)

        final = frames[-1][0]
        self.assertTrue(final["location_moved"])
        self.assertTrue(final["swimming_track"])
        self.assertTrue(final["swimming_override"])
        self.assertEqual(final["movement_verdict"], "moving")
        self.assertEqual(final["risk_level"], "NORMAL")
        self.assertEqual(final["activity_label"], "swimming")
        self.assertFalse(final["alert_pending"])
        self.assertTrue(final["swimming_suppressed"])
        self.assertFalse(
            any(
                alert.get("risk_level") in ("DROWNING", "DISTRESS")
                for alert in pipeline.alerts
            )
        )

    def test_static_drowning_track_defers_then_alerts_after_observation(self):
        pipeline = self._make_pipeline(observe_seconds=1.5)
        try:
            frames = []
            alerts_per_frame = []
            for index in range(5):
                frames.append(
                    pipeline.process_frame(
                        np.zeros((140, 220, 3), dtype=np.uint8),
                        index,
                        2.0,
                        force_underwater=True,
                    )
                )
                alerts_per_frame.append(len(pipeline.alerts))
        finally:
            pipeline.close()

        early = frames[1][0]
        self.assertEqual(early["risk_level"], "DROWNING")
        self.assertTrue(early["alert_pending"])
        self.assertFalse(early["swimming_override"])
        self.assertEqual(early["activity_label"], "drowning")
        self.assertEqual(alerts_per_frame[1], 0)

        # At t=1.5s the observation window ends with no location change.
        final = frames[-1][0]
        self.assertEqual(final["movement_verdict"], "stationary")
        self.assertFalse(final["alert_pending"])
        self.assertFalse(final["swimming_track"])
        self.assertFalse(final["swimming_override"])
        self.assertEqual(final["risk_level"], "DROWNING")
        self.assertTrue(
            any(
                alert.get("risk_level") == "DROWNING"
                for alert in pipeline.alerts
            )
        )

    def test_acute_distress_cue_blocks_swimming_override(self):
        boxes = [
            [20.0 + i * 25.0, 20.0, 60.0 + i * 25.0, 90.0]
            for i in range(6)
        ]
        pipeline = self._make_pipeline(
            boxes=boxes, cues={"sinking": 0.60}
        )
        try:
            frames = self._run(pipeline, 6)
        finally:
            pipeline.close()
        final = frames[-1][0]
        self.assertTrue(final["location_moved"])
        self.assertFalse(final["swimming_override"])
        self.assertEqual(final["risk_level"], "DROWNING")
        self.assertTrue(
            any(
                alert.get("risk_level") == "DROWNING"
                for alert in pipeline.alerts
            )
        )

    def test_horizontal_pose_without_location_change_stays_drowning(self):
        pose = SimpleNamespace(
            body_angle_deg=20.0,
            visibility_fraction=0.80,
            arm_motion=0.20,
            leg_motion=0.0,
            head_below_hip=False,
            arm_asymmetry=0.0,
        )
        pipeline = self._make_pipeline(
            risk_level="DROWNING",
            risk_score=0.60,
            pose_factory=lambda: pose,
            enable_pose=True,
        )
        try:
            frames = self._run(pipeline, 4)
        finally:
            pipeline.close()
        final = frames[-1][0]
        self.assertTrue(final["swimming_evidence"]["horizontal_pose"])
        self.assertFalse(final["location_moved"])
        self.assertFalse(final["swimming_override"])
        self.assertEqual(final["risk_level"], "DROWNING")
        self.assertTrue(
            any(
                alert.get("risk_level") == "DROWNING"
                for alert in pipeline.alerts
            )
        )

    def test_horizontal_pose_with_location_change_becomes_swimmer(self):
        pose = SimpleNamespace(
            body_angle_deg=20.0,
            visibility_fraction=0.80,
            arm_motion=0.20,
            leg_motion=0.0,
            head_below_hip=False,
            arm_asymmetry=0.0,
        )
        boxes = [
            [20.0 + i * 25.0, 20.0, 60.0 + i * 25.0, 90.0]
            for i in range(6)
        ]
        pipeline = self._make_pipeline(
            boxes=boxes,
            risk_level="DROWNING",
            risk_score=0.60,
            pose_factory=lambda: pose,
            enable_pose=True,
        )
        try:
            frames = self._run(pipeline, 4)
        finally:
            pipeline.close()
        final = frames[-1][0]
        self.assertTrue(final["swimming_override"])
        self.assertTrue(final["swimming_evidence"]["horizontal_pose"])
        self.assertEqual(final["risk_level"], "NORMAL")
        self.assertEqual(final["activity_label"], "swimming")


class SwimmingConfigEnvTests(unittest.TestCase):
    def test_environment_overrides_observe_then_decide_knobs(self):
        import config as config_module

        env = {
            "SWIMMING_TRACK_OVERRIDE": "0",
            "SWIMMING_MOVE_MIN_BODY_LENGTHS": "0.6",
            "SWIMMING_MOVE_MIN_OBSERVATIONS": "4",
            "SWIMMING_OBSERVE_SECONDS": "2.5",
            "SWIMMING_OBSERVE_MIN_OBSERVATIONS": "5",
        }
        with mock.patch.dict("os.environ", env, clear=True):
            kwargs = config_module.pipeline_kwargs(
                config_module.load_config()
            )
        self.assertFalse(kwargs["swimming_track_override"])
        self.assertAlmostEqual(kwargs["swimming_move_min_body_lengths"], 0.6)
        self.assertEqual(kwargs["swimming_move_min_observations"], 4)
        self.assertAlmostEqual(kwargs["swimming_observe_seconds"], 2.5)
        self.assertEqual(kwargs["swimming_observe_min_observations"], 5)

    def test_disabled_override_keeps_immediate_risk_and_alert(self):
        pipeline = SwimmingOverridePipelineTests()._make_pipeline()
        pipeline.config.swimming_track_override = False
        try:
            frames = SwimmingOverridePipelineTests._run(pipeline, 4)
        finally:
            pipeline.close()
        final = frames[-1][0]
        self.assertFalse(final["swimming_track"])
        self.assertFalse(final["swimming_override"])
        self.assertFalse(final["alert_pending"])
        self.assertEqual(final["risk_level"], "DROWNING")
        self.assertTrue(
            any(
                alert.get("risk_level") == "DROWNING"
                for alert in pipeline.alerts
            )
        )


if __name__ == "__main__":
    unittest.main()
