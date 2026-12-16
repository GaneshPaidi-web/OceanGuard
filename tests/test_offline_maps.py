"""Tests for the self-contained offline map fallback."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import app


ROOT = Path(__file__).resolve().parents[1]
MAPS = ROOT / "static" / "maps"
STYLE_PATH = MAPS / "offline-style.json"


class OfflineMapAssetTests(unittest.TestCase):
    def test_offline_style_is_valid_and_uses_local_geojson(self):
        style = json.loads(STYLE_PATH.read_text(encoding="utf-8"))

        self.assertEqual(style["version"], 8)
        self.assertTrue(style["metadata"]["oceanguard:offline"])
        self.assertTrue(style["sources"])
        self.assertTrue(style["layers"])

        source_ids = set(style["sources"])
        for source in style["sources"].values():
            self.assertEqual(source["type"], "geojson")
            data_url = source["data"]
            self.assertTrue(data_url.startswith("/static/maps/"))
            asset = ROOT / data_url.lstrip("/")
            self.assertTrue(asset.exists(), f"missing offline asset: {asset}")
            payload = json.loads(asset.read_text(encoding="utf-8"))
            self.assertEqual(payload.get("type"), "FeatureCollection")
            self.assertIn("features", payload)

        for layer in style["layers"]:
            source = layer.get("source")
            if source:
                self.assertIn(source, source_ids)

    def test_offline_style_has_no_remote_resources(self):
        style_text = STYLE_PATH.read_text(encoding="utf-8")
        self.assertNotIn("http://", style_text)
        self.assertNotIn("https://", style_text)

    def test_offline_style_is_served_by_flask(self):
        with app.app.test_client() as client:
            response = client.get("/static/maps/offline-style.json")
            self.assertEqual(response.status_code, 200)
            payload = json.loads(response.data.decode("utf-8"))
            response.close()

        self.assertEqual(payload["name"], "OceanGuard Offline")

    def test_templates_expose_offline_badge_and_maplibre(self):
        for template in ("locations.html", "results.html"):
            text = (ROOT / "templates" / template).read_text(encoding="utf-8")
            self.assertIn("data-map-offline-badge", text)
            self.assertIn("maplibre-gl", text)
            self.assertNotIn("leaflet", text.lower())

    def test_maplibre_is_bundled_locally(self):
        vendor = ROOT / "static" / "vendor" / "maplibre"
        for asset in ("maplibre-gl.js", "maplibre-gl.css"):
            path = vendor / asset
            self.assertTrue(path.exists(), f"missing bundled asset: {path}")
            self.assertGreater(path.stat().st_size, 10_000)

        for template in ("locations.html", "results.html"):
            text = (ROOT / "templates" / template).read_text(encoding="utf-8")
            self.assertIn("vendor/maplibre/maplibre-gl.js", text)
            self.assertIn("vendor/maplibre/maplibre-gl.css", text)
            self.assertNotIn("unpkg.com", text)
            self.assertNotIn("cdn.jsdelivr.net", text)

    def test_app_js_contains_offline_fallback_hooks(self):
        text = (ROOT / "static" / "js" / "app.js").read_text(encoding="utf-8")
        for marker in (
            "MAP_OFFLINE_STYLE",
            "applyOfflineFallback",
            "setOfflineChrome",
            "addEventListener('offline'",
            "addEventListener('online'",
            "data-map-offline-badge",
        ):
            self.assertIn(marker, text)


if __name__ == "__main__":
    unittest.main()
