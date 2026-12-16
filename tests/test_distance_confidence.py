"""Unit tests for distance-adaptive detector confidence."""

from __future__ import annotations

import unittest

from detection_pipeline import (
    PipelineConfig,
    distance_confidence_threshold,
)


class DistanceConfidenceTests(unittest.TestCase):
    def test_far_box_uses_far_threshold(self):
        # 5% of frame height is clearly a long-distance person.
        self.assertAlmostEqual(
            distance_confidence_threshold(
                box_height=50,
                frame_height=1000,
                near_conf=0.45,
                far_conf=0.30,
            ),
            0.30,
        )

    def test_near_box_uses_near_threshold(self):
        # 40% of frame height is a short-distance person.
        self.assertAlmostEqual(
            distance_confidence_threshold(
                box_height=400,
                frame_height=1000,
                near_conf=0.45,
                far_conf=0.30,
            ),
            0.45,
        )

    def test_mid_sized_box_is_blended(self):
        # 20% is halfway between 12% and 28% -> halfway between 0.30 and 0.45.
        self.assertAlmostEqual(
            distance_confidence_threshold(
                box_height=200,
                frame_height=1000,
                near_conf=0.45,
                far_conf=0.30,
            ),
            0.375,
        )

    def test_far_never_exceeds_near(self):
        # A low-scoring fine-tuned model may set near_conf=0.25. The far
        # threshold must not become higher than the near threshold.
        self.assertAlmostEqual(
            distance_confidence_threshold(
                box_height=10,
                frame_height=1000,
                near_conf=0.25,
                far_conf=0.30,
            ),
            0.25,
        )

    def test_invalid_frame_height_falls_back_to_near(self):
        self.assertAlmostEqual(
            distance_confidence_threshold(
                box_height=50,
                frame_height=0,
                near_conf=0.45,
                far_conf=0.30,
            ),
            0.45,
        )

    def test_zero_height_box_uses_far_threshold(self):
        self.assertAlmostEqual(
            distance_confidence_threshold(
                box_height=0,
                frame_height=1000,
                near_conf=0.45,
                far_conf=0.30,
            ),
            0.30,
        )

    def test_pipeline_config_adaptive_is_opt_in(self):
        # Direct PipelineConfig() users keep the old fixed-threshold default;
        # configs/pipeline.yaml enables distance_adaptive explicitly.
        self.assertFalse(PipelineConfig().distance_adaptive)
        adaptive = PipelineConfig(
            distance_adaptive=True, det_conf=0.45, conf_far=0.30
        )
        self.assertTrue(adaptive.distance_adaptive)
        self.assertAlmostEqual(adaptive.conf_far, 0.30)


if __name__ == "__main__":
    unittest.main()
