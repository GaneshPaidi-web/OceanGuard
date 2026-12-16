"""Behavioural tests for the temporal risk engine."""

import unittest

from risk_engine import RiskEngine


def simulate(
    engine: RiskEngine,
    track_id: int,
    *,
    start: float = 0.0,
    seconds: float = 20.0,
    step: float = 0.5,
    speed: float = 0.0,
    stationary: float = 0.0,
    water_ratio=0.9,
    scene="surface",
    body_angle=90.0,
    visibility=0.8,
    head_visible=True,
    head_below=False,
    asymmetry=1.0,
):
    result = None
    timestamp = start
    while timestamp < start + seconds:
        # Move the box so centroid-derived speed and straightness are
        # consistent with ``speed`` (a swimmer actually progresses).
        offset = speed * (timestamp - start)
        result = engine.update(
            track_id=track_id,
            timestamp=timestamp,
            box=[100 + offset, 100, 180 + offset, 160],
            speed_px_s=speed,
            stationary_duration=stationary,
            in_water_ratio=water_ratio,
            scene_type=scene,
            pose={
                "body_angle_deg": body_angle,
                "visibility_fraction": visibility,
                "head_visible": head_visible,
                "head_below_hip": head_below,
                "arm_asymmetry": asymmetry,
            },
        )
        timestamp += step
    return result


class RiskEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = RiskEngine(use_learned_model=False)

    def test_swimmer_stays_normal(self):
        result = simulate(
            self.engine, 1, speed=55.0, body_angle=5.0, water_ratio=0.9
        )
        self.assertEqual(result.level, "NORMAL")
        self.assertTrue(result.in_water)

    def test_drowning_escalates(self):
        result = simulate(
            self.engine, 2, speed=1.0, stationary=15.0, body_angle=10.0,
            visibility=0.25, head_visible=False, head_below=True,
            water_ratio=0.85,
        )
        self.assertEqual(result.level, "DROWNING")
        self.assertGreater(result.confidence, 0.5)

    def test_person_on_sand_is_not_drowning(self):
        result = simulate(
            self.engine, 3, speed=2.0, stationary=15.0, body_angle=5.0,
            water_ratio=0.02,
        )
        self.assertEqual(result.level, "NORMAL")
        self.assertFalse(result.in_water)
        self.assertLess(result.score, 0.3)

    def test_underwater_scene_forces_water(self):
        result = simulate(
            self.engine, 4, speed=1.0, stationary=15.0, body_angle=10.0,
            visibility=0.2, head_visible=False, head_below=True,
            water_ratio=None, scene="underwater",
        )
        self.assertTrue(result.in_water)
        self.assertEqual(result.level, "DROWNING")

    def test_new_track_is_unknown(self):
        result = self.engine.update(
            track_id=5, timestamp=0.0, box=[0, 0, 50, 50],
            speed_px_s=0.0, stationary_duration=0.0,
            in_water_ratio=0.9, confirmed=False,
        )
        self.assertEqual(result.level, "UNKNOWN")

    def test_drowning_event_fires_once(self):
        events = 0
        for i in range(40):
            result = self.engine.update(
                track_id=6, timestamp=i * 0.5, box=[100, 100, 130, 130],
                speed_px_s=1.0, stationary_duration=15.0,
                in_water_ratio=0.9, scene_type="surface",
                pose={"body_angle_deg": 10.0, "visibility_fraction": 0.2,
                      "head_visible": False, "head_below_hip": True},
            )
            events += int(result.event)
        self.assertEqual(events, 1)

    def test_reset_clears_history(self):
        simulate(self.engine, 7, speed=55.0)
        self.engine.reset()
        result = self.engine.update(
            track_id=7, timestamp=100.0, box=[0, 0, 50, 50],
            speed_px_s=0.0, in_water_ratio=0.9, confirmed=True,
        )
        self.assertEqual(result.level, "UNKNOWN")

    def test_rapid_submersion_escalates_to_drowning(self):
        # Person waves in place above water, then rapidly sinks underwater
        # (top edge drops, height shrinks, head drops below hip line).
        result = None
        for i in range(6):
            result = self.engine.update(
                track_id=8, timestamp=i * 0.5, box=[300, 180, 600, 640],
                speed_px_s=40.0, in_water_ratio=1.0, scene_type="surface",
                pose={"body_angle_deg": 75.0, "visibility_fraction": 0.85,
                      "head_visible": True, "head_below_hip": False,
                      "arm_raised": True},
            )
        submerge_boxes = [
            (3.0, [300, 240, 600, 630], 70.0, 0.8, False),
            (3.5, [300, 330, 600, 620], 95.0, 0.0, False),
            (4.0, [300, 390, 590, 590], 85.0, 0.0, False),
            (4.5, [320, 460, 560, 575], 70.0, 0.8, True),
        ]
        for ts, box, spd, vis, h_below in submerge_boxes:
            result = self.engine.update(
                track_id=8, timestamp=ts, box=box,
                speed_px_s=spd, in_water_ratio=1.0, scene_type="surface",
                pose={"body_angle_deg": 10.0, "visibility_fraction": vis,
                      "head_visible": vis > 0.3, "head_below_hip": h_below},
            )
        self.assertEqual(result.level, "DROWNING")
        self.assertGreaterEqual(result.score, 0.55)

    def test_raised_arm_while_swimming_stays_normal(self):
        result = None
        for i in range(25):
            ts = i * 0.5
            x = 100.0 + 70.0 * ts
            result = self.engine.update(
                track_id=9, timestamp=ts, box=[x, 100, x + 80, 160],
                speed_px_s=70.0, in_water_ratio=0.9, scene_type="surface",
                pose={"body_angle_deg": 8.0, "visibility_fraction": 0.85,
                      "head_visible": True, "head_below_hip": False,
                      "arm_raised": True},
            )
        self.assertEqual(result.level, "NORMAL")
        self.assertNotIn("arm_raised", result.cues)

    def test_vertical_posture_cue(self):
        result = self.engine.update(
            track_id=10, timestamp=0.0, box=[100, 100, 200, 260],
            speed_px_s=1.0, stationary_duration=2.0,
            in_water_ratio=0.9, scene_type="surface",
            pose={"body_angle_deg": 85.0, "visibility_fraction": 0.8,
                  "head_visible": True, "head_below_hip": False},
        )
        self.assertIn("vertical_posture", result.cues)
        self.assertGreater(result.cues["vertical_posture"], 0.0)

    def test_head_and_mouth_water_cues(self):
        result = self.engine.update(
            track_id=11, timestamp=0.0, box=[100, 100, 200, 260],
            speed_px_s=1.0, stationary_duration=1.5,
            in_water_ratio=0.9, scene_type="surface",
            pose={"body_angle_deg": 75.0, "visibility_fraction": 0.55,
                  "head_visible": True, "head_below_hip": False,
                  "head_pitch_deg": 22.0, "head_tilt_back": True,
                  "mouth_at_water": True},
        )
        self.assertIn("head_tilt_back", result.cues)
        self.assertIn("mouth_at_water", result.cues)

    def test_face_down_cue_requires_low_progress(self):
        result = self.engine.update(
            track_id=12, timestamp=0.0, box=[100, 100, 200, 260],
            speed_px_s=1.0, stationary_duration=2.0,
            in_water_ratio=0.9, scene_type="surface",
            pose={"body_angle_deg": 5.0, "visibility_fraction": 0.35,
                  "head_visible": True, "head_below_hip": False,
                  "face_down": True},
        )
        self.assertIn("face_down", result.cues)

    def test_arm_and_leg_coordination_cues(self):
        result = self.engine.update(
            track_id=13, timestamp=0.0, box=[100, 100, 220, 300],
            speed_px_s=1.0, stationary_duration=1.0,
            in_water_ratio=0.9, scene_type="surface",
            pose={"body_angle_deg": 80.0, "visibility_fraction": 0.75,
                  "head_visible": True, "head_below_hip": False,
                  "arm_motion": 0.55, "arm_push_down": 0.50,
                  "arm_flail": 0.60, "leg_motion": 0.45,
                  "leg_asymmetry": 3.2, "leg_coordination": 0.20},
        )
        for name in (
            "weak_strokes", "arm_push_down", "arm_flail",
            "leg_uncoordinated",
        ):
            self.assertIn(name, result.cues)
            self.assertGreater(result.cues[name], 0.0)

    def test_movement_stop_cue(self):
        for i in range(5):
            ts = i * 0.5
            self.engine.update(
                track_id=14, timestamp=ts,
                box=[100.0 + 80.0 * ts, 100, 180.0 + 80.0 * ts, 260],
                speed_px_s=80.0, stationary_duration=0.0,
                in_water_ratio=0.9, scene_type="surface",
                pose={"body_angle_deg": 10.0, "visibility_fraction": 0.8,
                      "head_visible": True, "head_below_hip": False},
            )
        result = self.engine.update(
            track_id=14, timestamp=2.5, box=[500, 100, 580, 260],
            speed_px_s=1.0, stationary_duration=1.0,
            in_water_ratio=0.9, scene_type="surface",
            pose={"body_angle_deg": 10.0, "visibility_fraction": 0.8,
                  "head_visible": True, "head_below_hip": False},
        )
        self.assertIn("movement_stop", result.cues)

    def test_submerge_resurface_and_balance_cues(self):
        result = None
        for i in range(9):
            ts = i * 0.5
            y = 100 if i % 2 == 0 else 190
            result = self.engine.update(
                track_id=15, timestamp=ts, box=[100, y, 200, y + 120],
                speed_px_s=1.0, stationary_duration=0.5,
                in_water_ratio=0.95, scene_type="surface",
                pose={
                    "body_angle_deg": 70.0 if i % 2 == 0 else 20.0,
                    "visibility_fraction": 0.8,
                    "head_visible": bool(i % 2 == 0),
                    "head_below_hip": not bool(i % 2 == 0),
                },
            )
        self.assertIn("submerge_resurface", result.cues)
        self.assertIn("balance_loss", result.cues)


if __name__ == "__main__":
    unittest.main()
