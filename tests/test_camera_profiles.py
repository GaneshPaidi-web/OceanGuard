"""Tests for the pole/shore camera profiles."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from config import (
    PROJECT_ROOT,
    load_camera_profile,
    load_config,
    normalize_camera_role,
    pipeline_kwargs,
)
from detection_pipeline import PipelineConfig
from geofence import Geofence


class CameraProfileTests(unittest.TestCase):
    @staticmethod
    def _kwargs(name: str) -> dict:
        path = PROJECT_ROOT / "configs" / "cameras" / f"{name}.yaml"
        return pipeline_kwargs(load_config(str(path)))

    def test_pole_profile_disables_heavy_stages(self):
        kw = self._kwargs("pole")
        self.assertEqual(kw["camera_role"], "pole")
        self.assertFalse(kw["enable_pose"])
        self.assertFalse(kw["classify_risk"])
        self.assertFalse(kw["drowning_alerts"])
        self.assertFalse(kw["superres"])
        self.assertFalse(kw["use_behavior_model"])
        self.assertFalse(kw["use_drowning_package"])
        self.assertLessEqual(kw["det_conf"], 0.30)
        self.assertGreaterEqual(kw["crossing_confirm_hits"], 5)
        self.assertGreaterEqual(kw["tile_w"], 1280)
        self.assertGreaterEqual(kw["tile_h"], 1280)

    def test_shore_profile_enables_full_pipeline(self):
        kw = self._kwargs("shore")
        self.assertEqual(kw["camera_role"], "shore")
        self.assertTrue(kw["enable_pose"])
        self.assertTrue(kw["classify_risk"])
        self.assertTrue(kw["drowning_alerts"])
        self.assertTrue(kw["superres"])
        # The exact confidence is tunable; the profile only has to expose a
        # positive near threshold and keep the far threshold at/below it.
        self.assertGreater(kw["det_conf"], 0.0)
        self.assertLessEqual(kw["conf_far"], kw["det_conf"])
        self.assertLessEqual(kw["crossing_confirm_hits"], 3)

    def test_shore_profile_disables_geofence(self):
        kw = self._kwargs("shore")
        self.assertFalse(kw["geofence"].get("enabled", True))
        self.assertEqual(kw["geofence"].get("platform_confirm_hits"), 2)
        fence = Geofence.from_config(kw["geofence"], base_dir=PROJECT_ROOT)
        self.assertFalse(fence.active)
        self.assertEqual(fence.platform_confirm_hits, 2)
        self.assertAlmostEqual(kw["drowning_package_weight"], 0.35)
        self.assertAlmostEqual(kw["yolo_drowning_min_risk_score"], 0.20)
        self.assertAlmostEqual(kw["yolo_drowning_min_water_ratio"], 0.20)
        self.assertAlmostEqual(kw["yolo_drowning_ema_alpha"], 0.50)
        self.assertAlmostEqual(kw["yolo_drowning_exit_conf"], 0.20)
        self.assertEqual(kw["yolo_drowning_confirm_hits"], 2)
        self.assertEqual(kw["platform_box_confirm_hits"], 2)
        self.assertEqual(kw["alert_confirm_hits"], 2)
        # Observe-then-decide defaults: keep DROWNING while observing, then
        # confirm swimming only after a camera-compensated location change.
        self.assertAlmostEqual(kw["swimming_move_min_body_lengths"], 1.0)
        self.assertEqual(kw["swimming_move_min_observations"], 2)
        self.assertAlmostEqual(kw["swimming_observe_seconds"], 1.5)
        self.assertEqual(kw["swimming_observe_min_observations"], 3)

    def test_default_pipeline_config_disables_geofence(self):
        cfg = load_config(str(PROJECT_ROOT / "configs" / "pipeline.yaml"))
        self.assertFalse(cfg["geofence"].get("enabled", True))
        fence = Geofence.from_config(
            cfg["geofence"], base_dir=PROJECT_ROOT
        )
        self.assertFalse(fence.active)

    def test_default_pipeline_uses_shore_confidence(self):
        cfg = load_config(str(PROJECT_ROOT / "configs" / "pipeline.yaml"))
        shore = self._kwargs("shore")
        self.assertAlmostEqual(
            float(cfg["detector"]["conf"]), float(shore["det_conf"])
        )
        self.assertAlmostEqual(
            float(cfg["detector"]["conf_far"]), float(shore["conf_far"])
        )

    def test_pole_geofence_is_dynamic_water_only(self):
        kw = self._kwargs("pole")
        self.assertTrue(kw["enable_water_mask"])
        fence = Geofence.from_config(kw["geofence"], base_dir=PROJECT_ROOT)
        self.assertTrue(fence.active)
        self.assertTrue(fence.dynamic_water_mode)
        self.assertEqual(fence.zones, [])
        self.assertFalse(fence.require_in_water)
        self.assertEqual(fence.hold_seconds, 0.0)
        # Boats still suppress crossings, but a surfboard/bodyboard must not:
        # it is a flotation aid, and the swimmer is still exposed to the
        # current.  This was hiding real crossings in the pole clips.
        self.assertEqual(fence.platform_class_ids, (8,))

        # Synthetic horizontal shoreline: water on top, land on the bottom.
        # The fence sits just inside the water, so a person in the water
        # breaches it while a person on the sand does not.
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[:50, :] = 255
        water = SimpleNamespace(
            mask=mask,
            layout="horizontal",
            land_side="bottom",
        )

        # A person in the water is ignored until the track is confirmed;
        # the pipeline additionally requires 5 consecutive hits.
        in_water_box = [450, 200, 550, 300]  # feet anchor y=0.30
        before = fence.update(
            track_id=1,
            timestamp=0.0,
            box=in_water_box,
            frame_width=1000,
            frame_height=1000,
            confirmed=False,
            track_age=1.0,
            in_water_ratio=0.9,
            scene_type="surface",
            water_mask=water,
        )
        self.assertFalse(before.event)

        after = fence.update(
            track_id=1,
            timestamp=1.0,
            box=in_water_box,
            frame_width=1000,
            frame_height=1000,
            confirmed=True,
            track_age=1.0,
            in_water_ratio=0.9,
            scene_type="surface",
            water_mask=water,
        )
        self.assertTrue(after.breached)
        self.assertTrue(after.event)
        self.assertEqual(after.zone, "water-boundary")

        # Feet on the sand are on the land side of the same fence.
        on_sand = fence.update(
            track_id=2,
            timestamp=1.0,
            box=[450, 700, 550, 800],
            frame_width=1000,
            frame_height=1000,
            confirmed=True,
            track_age=1.0,
            in_water_ratio=0.9,
            scene_type="surface",
            water_mask=water,
        )
        self.assertFalse(on_sand.breached)
        self.assertFalse(on_sand.event)

    def test_profile_loader_forces_selected_role(self):
        for role in ("shore", "pole"):
            cfg = load_camera_profile(role)
            self.assertEqual(cfg["detector"]["camera_role"], role)

        self.assertEqual(normalize_camera_role("POLE"), "pole")
        self.assertEqual(normalize_camera_role("unknown"), "shore")
        self.assertEqual(
            load_camera_profile("pole")["geofence"]["config_file"],
            "configs/geofence_pole.json",
        )
        self.assertEqual(
            load_camera_profile("shore")["geofence"]["config_file"],
            "configs/geofence.json",
        )

    def test_pipeline_config_defaults_to_shore(self):
        cfg = PipelineConfig()
        self.assertEqual(cfg.camera_role, "shore")
        self.assertTrue(cfg.enable_pose)
        self.assertTrue(cfg.classify_risk)
        self.assertTrue(cfg.drowning_alerts)


if __name__ == "__main__":
    unittest.main()
