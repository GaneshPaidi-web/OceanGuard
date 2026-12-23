"""Tests for the optional box-focused super-resolution helper."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from super_resolution import SuperResolver


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SR_MODEL = PROJECT_ROOT / "models" / "superres" / "ESPCN_x2.pb"


def _crop(height: int = 48, width: int = 80) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.random((height, width, 3)) * 255).astype(np.uint8)


class SuperResolverTests(unittest.TestCase):
    def test_should_apply_only_for_small_medium_boxes(self):
        sr = SuperResolver(
            model_path=str(PROJECT_ROOT / "missing.pb"),
            scale=2,
            min_box=24,
            max_box=160,
        )
        self.assertTrue(sr.should_apply(80, 48))
        self.assertFalse(sr.should_apply(10, 10))
        self.assertFalse(sr.should_apply(400, 300))

    def test_lanczos_fallback_upscales(self):
        sr = SuperResolver(
            model_path=str(PROJECT_ROOT / "missing.pb"),
            scale=2,
            min_box=24,
            max_box=160,
            sharpen=False,
            clahe=False,
        )
        crop = _crop()
        out = sr.enhance(crop, box_w=80, box_h=48)
        self.assertEqual(out.shape, (96, 160, 3))
        self.assertEqual(out.dtype, np.uint8)

    def test_large_box_is_left_untouched(self):
        sr = SuperResolver(
            model_path=str(PROJECT_ROOT / "missing.pb"),
            scale=2,
            min_box=24,
            max_box=160,
        )
        crop = _crop(300, 400)
        out = sr.enhance(crop, box_w=400, box_h=300)
        self.assertEqual(out.shape, crop.shape)

    def test_max_side_is_clamped(self):
        sr = SuperResolver(
            model_path=str(PROJECT_ROOT / "missing.pb"),
            scale=2,
            min_box=24,
            max_box=160,
            max_side=100,
            sharpen=False,
            clahe=False,
        )
        out = sr.enhance(_crop(), box_w=80, box_h=48)
        self.assertLessEqual(max(out.shape[:2]), 100)

    @unittest.skipUnless(
        SR_MODEL.is_file() and hasattr(cv2, "dnn_superres"),
        "ESPCN model / cv2.dnn_superres unavailable",
    )
    def test_learned_model_upscales(self):
        sr = SuperResolver(model_path=str(SR_MODEL), scale=2)
        self.assertTrue(sr.using_model)
        crop = _crop()
        out = sr.enhance(crop, box_w=80, box_h=48)
        self.assertEqual(out.shape, (96, 160, 3))


class SuperResPoseSelectionTests(unittest.TestCase):
    def _pipeline(self, min_box: float = 24.0):
        from detection_pipeline import DetectionPipeline, PipelineConfig

        pipeline = object.__new__(DetectionPipeline)
        pipeline.config = PipelineConfig(
            enable_pose=True,
            max_pose_tracks=8,
            superres=True,
            superres_min_box=min_box,
        )
        pose = SimpleNamespace(available=True)
        sr = SimpleNamespace(available=True, min_box=min_box)
        pipeline._classifier = SimpleNamespace(pose=pose, superres=sr)
        return pipeline, pose, sr

    def test_superres_allows_smaller_pose_targets(self):
        pipeline, pose, _ = self._pipeline()
        dets = [
            {"box": [10, 10, 30, 42]},   # 20 x 32: below old h>=44 gate
            {"box": [50, 10, 70, 70]},   # 20 x 60: qualifies either way
        ]
        # Only the 60 px box is selected when superres is off.
        pipeline._classifier.superres = None
        self.assertEqual(
            pipeline._select_pose_targets(dets, {}, None, "surface"),
            {1},
        )
        # With SR enabled the 32 px box is eligible and selected too.
        pipeline._classifier.superres = SimpleNamespace(
            available=True, min_box=24.0
        )
        self.assertEqual(
            pipeline._select_pose_targets(dets, {}, None, "surface"),
            {0, 1},
        )

    def test_unavailable_superres_keeps_default_pose_gate(self):
        pipeline, _, _ = self._pipeline()
        pipeline._classifier.superres = SimpleNamespace(
            available=False, min_box=24.0
        )
        dets = [{"box": [10, 10, 30, 42]}]
        self.assertEqual(
            pipeline._select_pose_targets(dets, {}, None, "surface"),
            set(),
        )
        self.assertTrue(pipeline._classifier.pose.available)


if __name__ == "__main__":
    unittest.main()
