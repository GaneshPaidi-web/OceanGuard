"""Unit tests for containment-aware cross-tile NMS."""

import unittest

from detection_pipeline import (
    calculate_iomin,
    consolidate_tile_fragments,
    nms,
)


class NmsTests(unittest.TestCase):
    def test_suppresses_nested_tile_fragment(self):
        full = {"class_id": 0, "confidence": 0.90, "box": [250.0, 240.0, 690.0, 640.0], "source": "dfine"}
        half = {"class_id": 0, "confidence": 0.76, "box": [480.0, 240.0, 688.0, 571.0], "source": "dfine"}
        head = {"class_id": 0, "confidence": 0.44, "box": [480.0, 329.0, 520.0, 496.0], "source": "dfine"}

        kept = nms([full, half, head])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["box"], full["box"])

    def test_promotes_enclosing_box_over_higher_conf_fragment(self):
        fragment = {"class_id": 0, "confidence": 0.59, "box": [340.0, 379.0, 583.0, 572.0], "source": "dfine"}
        tiny = {"class_id": 0, "confidence": 0.55, "box": [480.0, 381.0, 551.0, 569.0], "source": "dfine"}
        full = {"class_id": 0, "confidence": 0.51, "box": [282.0, 379.0, 611.0, 664.0], "source": "dfine"}

        kept = nms([fragment, tiny, full])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["box"], full["box"])

    def test_keeps_distinct_nearby_people(self):
        person_a = {"class_id": 0, "confidence": 0.85, "box": [100.0, 200.0, 180.0, 360.0], "source": "dfine"}
        person_b = {"class_id": 0, "confidence": 0.80, "box": [165.0, 205.0, 245.0, 365.0], "source": "dfine"}

        self.assertLess(calculate_iomin(person_a["box"], person_b["box"]), 0.30)
        kept = nms([person_a, person_b])
        self.assertEqual(len(kept), 2)

    def test_full_frame_box_replaces_side_by_side_tile_fragments(self):
        left = {
            "class_id": 0, "confidence": 0.95,
            "box": [0.0, 101.0, 800.0, 717.0], "source": "dfine",
        }
        right = {
            "class_id": 0, "confidence": 0.94,
            "box": [480.0, 99.0, 1278.0, 635.0], "source": "dfine",
        }
        full = {
            "class_id": 0, "confidence": 0.86,
            "box": [0.0, 100.0, 1280.0, 719.0], "source": "dfine_full",
            "full_frame": True,
        }

        merged = consolidate_tile_fragments([left, right, full], 720)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["box"], full["box"])
        self.assertAlmostEqual(merged[0]["confidence"], 0.95)

        kept = nms(merged)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["box"], full["box"])

    def test_full_frame_consolidation_keeps_small_people(self):
        person_a = {
            "class_id": 0, "confidence": 0.85,
            "box": [100.0, 500.0, 180.0, 620.0], "source": "dfine",
        }
        person_b = {
            "class_id": 0, "confidence": 0.80,
            "box": [180.0, 500.0, 260.0, 620.0], "source": "dfine",
        }
        full = {
            "class_id": 0, "confidence": 0.70,
            "box": [0.0, 0.0, 1280.0, 720.0], "source": "dfine_full",
            "full_frame": True,
        }

        merged = consolidate_tile_fragments([person_a, person_b, full], 720)
        self.assertEqual(len(merged), 3)


if __name__ == "__main__":
    unittest.main()
