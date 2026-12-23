"""Integration tests for dfine_swimmer and drowningpackage connections."""

import unittest
from pathlib import Path

import cv2

from config import load_config, pipeline_kwargs
from detection_pipeline import DetectionPipeline, PipelineConfig
from drowning_classifier import DrowningClassifier
from drowning_package import DrowningPackageClassifier
from risk_engine import RiskEngine


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DFINE_SWIMMER_DIR = PROJECT_ROOT / "models" / "dfine_swimmer"
DROWNING_PKG_DIR = PROJECT_ROOT / "models" / "drowningpackage"
SAMPLE_VIDEO = PROJECT_ROOT / "test_images" / "beach.mp4"


class DrowningPackageTests(unittest.TestCase):
    def setUp(self):
        self.pkg = DrowningPackageClassifier(
            package_dir=str(DROWNING_PKG_DIR),
            mode="fused",
        )

    def test_loads_gru_and_config(self):
        self.assertTrue(self.pkg.available)
        self.assertTrue(self.pkg.gru_available)
        self.assertEqual(self.pkg.win, 30)
        self.assertIn("distress_drowning", self.pkg.classes)

    def test_swimmer_at_2fps_interpolates_without_false_gaps(self):
        # 6 seconds sampled at 2 FPS (0.5s steps): moving steadily across frame.
        res = None
        for i in range(13):
            t = i * 0.5
            self.pkg.begin_frame(t)
            x = 100.0 + i * 30.0
            res = self.pkg.update(
                track_id=1,
                timestamp=t,
                box=[x, 200.0, x + 50.0, 240.0],
                motion=0.05,
                near_object=False,
            )
        self.assertIsNotNone(res)
        self.assertTrue(res.ready)
        self.assertEqual(res.predicted_class, "normal_swimming")
        self.assertLess(res.score, 0.25)

    def test_stationary_thrashing_with_missed_frames_raises_risk(self):
        # Processed frames at 5 FPS, but track drops out twice (submersion).
        res = None
        missed = {8, 9, 10, 18, 19, 20}
        for i in range(30):
            t = i * 0.2
            self.pkg.begin_frame(t)
            if i in missed:
                continue
            dx = float(i % 2)
            dy = float(i % 3)
            res = self.pkg.update(
                track_id=2,
                timestamp=t,
                box=[100.0 + dx, 200.0 + dy, 145.0 + dx, 255.0 + dy],
                motion=0.10,
                near_object=False,
            )
        self.assertIsNotNone(res)
        self.assertTrue(res.ready)
        self.assertGreater(res.rule_score, 0.8)
        self.assertGreater(res.score, 0.5)

    def test_near_object_suppresses_score(self):
        res = None
        for i in range(30):
            t = i * 0.2
            self.pkg.begin_frame(t)
            res = self.pkg.update(
                track_id=3,
                timestamp=t,
                box=[100.0, 200.0, 150.0, 260.0],
                motion=0.01,
                near_object=True,
            )
        self.assertIsNotNone(res)
        self.assertTrue(res.ready)
        self.assertTrue(res.near_object)
        self.assertEqual(res.score, 0.0)


class RiskIntegrationTests(unittest.TestCase):
    def test_temporal_prob_escalates_distant_track_without_pose(self):
        engine = RiskEngine(use_learned_model=False)
        res = None
        for i in range(12):
            t = i * 0.5
            res = engine.update(
                track_id=10,
                timestamp=t,
                box=[100.0, 100.0, 125.0, 125.0],
                speed_px_s=0.0,
                stationary_duration=0.0,
                confirmed=True,
                in_water_ratio=0.9,
                scene_type="surface",
                pose=None,
                temporal_prob=0.85,
                temporal_weight=0.75,
                temporal_label="distress_drowning",
            )
        self.assertIsNotNone(res)
        self.assertEqual(res.level, "DROWNING")
        self.assertIn("drowning_package", res.cues)

    def test_classifier_attaches_drowning_package(self):
        clf = DrowningClassifier(
            use_learned_risk_model=False,
            drowning_package_dir=str(DROWNING_PKG_DIR),
            drowning_package_mode="fused",
        )
        self.assertIsNotNone(clf.drowning_package)
        clf.close()


class ConfigAndPipelineTests(unittest.TestCase):
    def test_config_points_to_hybrid_detectors_and_drowningpackage(self):
        cfg = load_config()
        kwargs = pipeline_kwargs(cfg)
        self.assertTrue(Path(kwargs["onnx_path"]).exists())
        self.assertEqual(Path(kwargs["onnx_path"]).name, "dfine_s_coco.onnx")
        self.assertTrue(kwargs["use_dfine"])
        self.assertTrue(kwargs["dfine_platform_only"])
        self.assertAlmostEqual(kwargs["dfine_platform_conf"], 0.40)
        self.assertTrue(kwargs["use_yolo"])
        self.assertEqual(kwargs["yolo_model_path"], "best.pt")
        self.assertTrue(kwargs["use_drowning_package"])
        self.assertEqual(Path(kwargs["drowning_package_dir"]).name, "drowningpackage")

    def test_pipeline_runs_with_dfine_swimmer_and_drowningpackage(self):
        if not DFINE_SWIMMER_DIR.is_dir() or not SAMPLE_VIDEO.is_file():
            self.skipTest("dfine_swimmer or beach.mp4 unavailable")

        cfg = load_config()
        kwargs = pipeline_kwargs(cfg)
        # Explicitly exercise the HF swimmer model, independent of the
        # production default (hybrid: YOLO persons + D-FINE platforms). Its
        # scores are much lower, so pin a permissive threshold for this
        # smoke test and disable YOLO so D-FINE is the sole detector.
        kwargs["onnx_path"] = str(DFINE_SWIMMER_DIR)
        kwargs["use_dfine"] = True
        kwargs["use_yolo"] = False
        kwargs["det_conf"] = 0.25
        pipeline = DetectionPipeline(config=PipelineConfig(**kwargs))
        try:
            self.assertEqual(pipeline._backend, "hf")
            self.assertEqual(pipeline._person_class_ids, {1})
            self.assertEqual(pipeline._platform_class_ids, {0, 2, 3, 4})

            cap = cv2.VideoCapture(str(SAMPLE_VIDEO))
            self.assertTrue(cap.isOpened())
            ok, frame = cap.read()
            cap.release()
            self.assertTrue(ok)

            results = pipeline.process_frame(frame, frame_index=0, source_fps=30.0)
            self.assertGreater(len(results), 0)
            first = results[0]
            self.assertEqual(first["source"], "dfine_swimmer")
            self.assertIn("behavior_label", first)
            self.assertIn("temporal_score", first)
            self.assertIn("near_object", first)
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
