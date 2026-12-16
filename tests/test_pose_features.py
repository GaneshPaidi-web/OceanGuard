"""Unit tests for the extended pose features used by the risk engine."""

import unittest
from collections import deque

from drowning_classifier import (
    LM_LEFT_ANKLE,
    LM_LEFT_EAR,
    LM_LEFT_EYE,
    LM_LEFT_HIP,
    LM_LEFT_KNEE,
    LM_LEFT_SHOULDER,
    LM_NOSE,
    LM_RIGHT_ANKLE,
    LM_RIGHT_EAR,
    LM_RIGHT_EYE,
    LM_RIGHT_HIP,
    LM_RIGHT_KNEE,
    LM_RIGHT_SHOULDER,
    PoseAnalyzer,
)


def make_landmarks():
    return [
        {"x": 0.0, "y": 0.0, "visibility": 0.0}
        for _ in range(33)
    ]


def set_point(landmarks, idx, x, y, vis=0.9):
    landmarks[idx] = {"x": float(x), "y": float(y), "visibility": float(vis)}


class PoseFeatureTests(unittest.TestCase):
    def setUp(self):
        self.analyzer = PoseAnalyzer(enabled=False)

    def test_head_tilt_back_and_mouth_at_water_proxy(self):
        lm = make_landmarks()
        set_point(lm, LM_NOSE, 100, 50)
        set_point(lm, LM_LEFT_EYE, 94, 68)
        set_point(lm, LM_RIGHT_EYE, 106, 68)
        set_point(lm, LM_LEFT_EAR, 88, 80)
        set_point(lm, LM_RIGHT_EAR, 112, 80)
        set_point(lm, LM_LEFT_SHOULDER, 80, 105)
        set_point(lm, LM_RIGHT_SHOULDER, 120, 105)

        face = PoseAnalyzer._face_features(lm, body_angle=70.0)
        self.assertTrue(face["nose_visible"])
        self.assertTrue(face["eyes_visible"])
        self.assertGreater(face["head_pitch_deg"], 10.0)
        self.assertTrue(face["head_tilt_back"])
        self.assertFalse(face["mouth_at_water"])

        # Eyes/ears disappear while the nose remains visible: the best
        # 2-D proxy for "only the mouth/nose is above water".
        lm[LM_LEFT_EYE]["visibility"] = 0.0
        lm[LM_RIGHT_EYE]["visibility"] = 0.0
        lm[LM_LEFT_EAR]["visibility"] = 0.0
        lm[LM_RIGHT_EAR]["visibility"] = 0.0
        face = PoseAnalyzer._face_features(lm, body_angle=70.0)
        self.assertTrue(face["mouth_at_water"])
        self.assertLess(face["face_visibility"], 0.5)

    def test_face_down_geometry(self):
        lm = make_landmarks()
        set_point(lm, LM_NOSE, 100, 130)
        set_point(lm, LM_LEFT_SHOULDER, 80, 100)
        set_point(lm, LM_RIGHT_SHOULDER, 120, 100)
        face = PoseAnalyzer._face_features(lm, body_angle=10.0)
        self.assertTrue(face["face_down"])

    def test_wrist_motion_push_and_flail(self):
        history = deque(maxlen=15)
        history.append((0.0, (100.0, 100.0), (200.0, 100.0)))
        history.append((0.5, (100.0, 130.0), (200.0, 130.0)))
        history.append((1.0, (100.0, 110.0), (200.0, 110.0)))
        history.append((1.5, (100.0, 140.0), (200.0, 140.0)))
        self.analyzer._wrist_history[1] = history

        motion, push_down, flail = self.analyzer._wrist_motion_features(
            1, shoulder_width=50.0
        )
        self.assertGreater(motion, 0.0)
        self.assertGreater(push_down, 0.0)
        self.assertGreater(flail, 0.0)

    def test_leg_motion_asymmetry_and_coordination(self):
        history = deque(maxlen=15)
        history.append((
            0.0,
            (100.0, 150.0), (200.0, 150.0),
            (100.0, 200.0), (200.0, 200.0),
        ))
        history.append((
            0.5,
            (100.0, 155.0), (200.0, 151.0),
            (130.0, 210.0), (202.0, 201.0),
        ))
        history.append((
            1.0,
            (100.0, 150.0), (200.0, 150.0),
            (160.0, 200.0), (204.0, 202.0),
        ))
        self.analyzer._leg_history[1] = history

        motion, asymmetry, coordination = self.analyzer._leg_motion_features(
            1, shoulder_width=50.0
        )
        self.assertGreater(motion, 0.0)
        self.assertGreater(asymmetry, 1.0)
        self.assertGreaterEqual(coordination, 0.0)
        self.assertLessEqual(coordination, 1.0)


if __name__ == "__main__":
    unittest.main()
