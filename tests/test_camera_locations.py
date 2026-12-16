"""Tests for persistent camera locations and approximate event mapping."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app


class CameraLocationStoreTests(unittest.TestCase):
    def test_defaults_are_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "camera_locations.json"
            with patch.object(app, "CAMERA_LOCATIONS_PATH", path):
                locations = app.load_camera_locations()

        self.assertIn("shore", locations)
        self.assertIn("pole", locations)
        self.assertIsNone(locations["shore"]["lat"])
        self.assertIsNone(locations["pole"]["lng"])
        self.assertEqual(locations["shore"]["fov"], 70.0)

    def test_save_and_reload_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "camera_locations.json"
            with patch.object(app, "CAMERA_LOCATIONS_PATH", path):
                locations = app.load_camera_locations()
                locations["shore"].update({
                    "label": "Test shore",
                    "lat": 15.2993,
                    "lng": 74.1240,
                    "heading": 180.0,
                    "fov": 65.0,
                    "zoom": 17,
                })
                app.save_camera_locations(locations)
                loaded = app.load_camera_locations()

        self.assertEqual(loaded["shore"]["label"], "Test shore")
        self.assertEqual(loaded["shore"]["lat"], 15.2993)
        self.assertEqual(loaded["shore"]["lng"], 74.1240)
        self.assertEqual(loaded["shore"]["heading"], 180.0)
        self.assertEqual(loaded["shore"]["fov"], 65.0)
        self.assertEqual(loaded["shore"]["zoom"], 17)


class CameraLocationApiTests(unittest.TestCase):
    def test_invalid_role_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "camera_locations.json"
            with patch.object(app, "CAMERA_LOCATIONS_PATH", path):
                client = app.app.test_client()
                response = client.post(
                    "/api/camera-locations",
                    json={"role": "bad", "lat": 1, "lng": 2},
                )

        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.get_json()["ok"])

    def test_valid_location_is_saved_and_reloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "camera_locations.json"
            with patch.object(app, "CAMERA_LOCATIONS_PATH", path):
                client = app.app.test_client()
                response = client.post(
                    "/api/camera-locations",
                    json={
                        "role": "pole",
                        "label": "Test pole",
                        "lat": 9.5,
                        "lng": 76.2,
                        "heading": 90,
                        "fov": 65,
                        "zoom": 17,
                    },
                )
                loaded = app.load_camera_locations()

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["ok"])
        self.assertEqual(loaded["pole"]["label"], "Test pole")
        self.assertEqual(loaded["pole"]["lat"], 9.5)
        self.assertEqual(loaded["pole"]["lng"], 76.2)
        self.assertEqual(loaded["pole"]["heading"], 90.0)
        self.assertEqual(loaded["pole"]["fov"], 65.0)
        self.assertEqual(loaded["pole"]["zoom"], 17)


class EventPositionTests(unittest.TestCase):
    def test_frame_position_labels(self):
        self.assertEqual(app._frame_position_label(None), "Frame position unknown")
        self.assertEqual(app._frame_position_label(0.1), "Left of frame")
        self.assertEqual(app._frame_position_label(0.5), "Centre of frame")
        self.assertEqual(app._frame_position_label(0.9), "Right of frame")

    def test_missing_heading_keeps_pin_on_camera(self):
        camera = {
            "lat": 10.0,
            "lng": 20.0,
            "heading": None,
            "fov": 70.0,
        }
        position = app._approx_person_position(
            camera,
            {"frame_x": 0.5, "bbox_height_ratio": 0.25},
        )

        self.assertIsNotNone(position)
        self.assertEqual(position["lat"], 10.0)
        self.assertEqual(position["lng"], 20.0)
        self.assertFalse(position["approximate"])
        self.assertIn("heading", position["note"].lower())

    def test_heading_and_frame_position_shift_pin(self):
        camera = {
            "lat": 10.0,
            "lng": 20.0,
            "heading": 0.0,
            "fov": 70.0,
        }
        position = app._approx_person_position(
            camera,
            {
                "frame_x": 0.75,
                "frame_width": 1280,
                "frame_height": 720,
                "bbox_height_ratio": 0.25,
            },
        )

        self.assertIsNotNone(position)
        self.assertTrue(position["approximate"])
        self.assertGreater(position["lat"], 10.0)
        self.assertGreater(position["lng"], 20.0)
        self.assertGreater(position["distance_m"], 3.0)
        self.assertLess(position["distance_m"], 30.0)

    def test_map_events_only_include_alert_levels(self):
        camera = {
            "lat": 10.0,
            "lng": 20.0,
            "heading": 90.0,
            "fov": 70.0,
        }
        alerts = [
            {
                "timestamp": 1.0,
                "track_id": 1,
                "risk_level": "DROWNING",
                "alert_type": "RISK",
                "confidence": 0.9,
                "reasons": "face down",
                "snapshot_name": "person.jpg",
                "frame_x": 0.5,
                "bbox_height_ratio": 0.2,
                "frame_width": 1280,
                "frame_height": 720,
            },
            {
                "timestamp": 2.0,
                "track_id": 2,
                "risk_level": "NORMAL",
                "alert_type": "RISK",
                "confidence": 0.9,
                "reasons": "swimming",
            },
        ]

        with app.app.test_request_context():
            events = app.build_map_events(alerts, camera)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["risk_level"], "DROWNING")
        self.assertEqual(events[0]["frame_position"], "Centre of frame")
        self.assertEqual(events[0]["snapshot_url"], "/outputs/person.jpg")


if __name__ == "__main__":
    unittest.main()
