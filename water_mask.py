"""
water_mask.py
=============
Water / land segmentation used to decide whether a detected person is
actually in the water.

Why this matters
----------------
The previous classifier flagged anyone whose body was horizontal as
"drowning".  On a beach camera most horizontal people are swimmers, and
half of the detections are people walking on sand.  Gating every aquatic
risk cue on an *in-water* measurement removes most of those false alarms.

The estimator is deliberately lightweight (runs on a 320 px wide copy of
the frame) and works on ordinary RGB CCTV / drone / underwater footage.
Sonar and underwater frames are handled by scene type instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np


# --------------------------------------------------
# TUNABLES
# --------------------------------------------------

# HSV ranges (OpenCV: H 0-179, S 0-255, V 0-255)
# "Seed" water: saturated blue/cyan water.  This is reliable enough to act
# as the anchor for region growing below.
WATER_HUE_LOW = 74      # green-cyan
WATER_HUE_HIGH = 138    # deep blue
WATER_SAT_MIN = 25      # seed water; must be reasonably saturated
WATER_VAL_MIN = 22

# Ocean water in real CCTV / AI-generated clips is often grey-green and
# desaturated (S ~ 6-20), especially in the lower foreground.  These pale
# pixels are only accepted when they belong to a water region connected to
# a seed blob, so grey roads or green vegetation elsewhere are not water.
PALE_WATER_HUE_LOW = 60
PALE_WATER_HUE_HIGH = 140
PALE_WATER_SAT_MIN = 6
PALE_WATER_VAL_MIN = 40

# White foam, spray and haze are water too, but they are nearly unsaturated
# and would otherwise punch large holes in the mask around a swimmer.  Add
# only low-saturation/high-value pixels that are close to a seed water blob.
FOAM_SAT_MAX = 30
FOAM_VAL_MIN = 140
FOAM_DILATE_PX = 15

# A tight person box is mostly body, so the lower-body probe can read as
# "dry" even when the person is surrounded by water.  Also measure a ring
# immediately around the lower body and use whichever probe reads wetter.
SURROUND_MARGIN = 0.50       # side margin as a fraction of box width
SURROUND_BOTTOM_MARGIN = 0.10  # extra strip below the box, fraction of height

# Fraction of the frame that must look like water before the scene is
# considered aquatic at all.
SCENE_WATER_FRACTION = 0.10

# Portion of a person's box (measured from the bottom) used for the
# "is this person in the water" probe.  Legs are the best indicator.
LOWER_BODY_FRACTION = 0.60

# Temporal smoothing of the mask (0 = no smoothing, 0.9 = very smooth).
DEFAULT_MASK_SMOOTHING = 0.55

# --------------------------------------------------
# WATER / LAND LAYOUT
# --------------------------------------------------
# The dynamic geofence must live *inside the water*, on the side of the
# water that faces the shore.  Which side that is depends on the camera:
# water can be at the top, bottom, left or right of the frame.  We detect
# that layout from the water mask plus a coarse land/sky mask.

# Outer band (fraction of image width/height) used to score each side.
SIDE_BAND_RATIO = 0.15
# Minimum fraction of land-like pixels on a side before it is called land.
LAND_SIDE_MIN_FRACTION = 0.30
# Below this much water we do not attempt a layout at all.
MIN_WATER_FRACTION_LAYOUT = 0.03
# Sky is only looked for in the upper part of the frame so bright sand at
# the bottom is never mistaken for sky.
SKY_TOP_RATIO = 0.60


@dataclass
class WaterAnalysis:
    mask: Optional[np.ndarray]     # uint8 0/255 at reduced resolution
    fraction: float                # water fraction of the whole frame
    is_water_scene: bool
    reliable: bool                 # False for unknown / grayscale scenes
    scene_type: str = "surface"
    # Coarse land mask (0/255) at the same resolution as ``mask``.
    land_mask: Optional[np.ndarray] = None
    # "horizontal" (land above/below), "vertical" (land left/right) or "none".
    layout: str = "none"
    # Which side of the frame contains the land: top/bottom/left/right/none.
    land_side: str = "none"

    def in_water_ratio(self, box: Sequence[float]) -> Optional[float]:
        """
        Fraction of water pixels inside the lower part of a person box.

        Returns ``None`` when the scene gives us no colour information
        (plain grayscale footage that is not flagged as underwater/sonar).
        """
        # Underwater / sonar: the camera is inside the water, so every
        # person in view is in water by definition.
        if self.scene_type in ("underwater", "sonar"):
            return 1.0

        if not self.reliable or self.mask is None:
            return None

        mask_h, mask_w = self.mask.shape[:2]
        if mask_w == 0 or mask_h == 0:
            return None

        x1, y1, x2, y2 = [float(v) for v in box]
        # Convert frame coordinates to mask coordinates.
        fx = mask_w / max(1, self._frame_width)
        fy = mask_h / max(1, self._frame_height)

        x1 = max(0, int(x1 * fx))
        x2 = min(mask_w, int(np.ceil(x2 * fx)))
        y1 = max(0, int(y1 * fy))
        y2 = min(mask_h, int(np.ceil(y2 * fy)))

        if x2 <= x1 or y2 <= y1:
            return None

        body_h = y2 - y1
        lower_y1 = y2 - max(1, int(body_h * LOWER_BODY_FRACTION))
        lower = self.mask[lower_y1:y2, x1:x2]

        if lower.size == 0:
            return None

        interior = float(np.count_nonzero(lower)) / float(lower.size)

        # A tight box around a swimmer contains mostly body/foam, not water.
        # Measure a ring to the left, right and just below the lower body as
        # well.  Only do this when the frame is predominantly water; on a
        # beach with a visible shoreline the ring can catch the sea next to
        # somebody standing on wet sand, which would defeat the land gate.
        if self.fraction < 0.70:
            return interior

        box_w = x2 - x1
        margin_x = max(1, int(box_w * SURROUND_MARGIN))
        margin_y = max(1, int(body_h * SURROUND_BOTTOM_MARGIN))
        ring_boxes = (
            (x1 - margin_x, lower_y1, x1, y2 + margin_y),
            (x2, lower_y1, x2 + margin_x, y2 + margin_y),
            (x1 - margin_x, y2, x2 + margin_x, y2 + margin_y),
        )

        ring_total = 0
        ring_water = 0
        for rx1, ry1, rx2, ry2 in ring_boxes:
            rx1 = max(0, int(rx1))
            rx2 = min(mask_w, int(np.ceil(rx2)))
            ry1 = max(0, int(ry1))
            ry2 = min(mask_h, int(np.ceil(ry2)))
            if rx2 <= rx1 or ry2 <= ry1:
                continue
            patch = self.mask[ry1:ry2, rx1:rx2]
            ring_total += int(patch.size)
            ring_water += int(np.count_nonzero(patch))

        ring = (
            float(ring_water) / float(ring_total)
            if ring_total > 0
            else 0.0
        )
        return max(interior, ring)

    # The mask is stored at reduced resolution; remember the original size
    # so boxes can be mapped back correctly.
    _frame_width: int = 1
    _frame_height: int = 1


class WaterMaskEstimator:
    """Segment water in RGB footage and answer per-person water ratios."""

    def __init__(
        self,
        mask_smoothing: float = DEFAULT_MASK_SMOOTHING,
        scene_water_fraction: float = SCENE_WATER_FRACTION,
        working_width: int = 320,
    ):
        self.mask_smoothing = float(np.clip(mask_smoothing, 0.0, 0.95))
        self.scene_water_fraction = scene_water_fraction
        self.working_width = working_width
        self._smoothed_mask: Optional[np.ndarray] = None
        self._last_scene: Optional[str] = None
        self._last_land_mask: Optional[np.ndarray] = None
        self._last_layout: str = "none"
        self._last_land_side: str = "none"

    # --------------------------------------------------
    # PUBLIC API
    # --------------------------------------------------

    def reset(self):
        self._smoothed_mask = None
        self._last_scene = None
        self._last_land_mask = None
        self._last_layout = "none"
        self._last_land_side = "none"

    def analyse(
        self,
        frame_bgr: np.ndarray,
        scene_type: str = "surface",
    ) -> WaterAnalysis:
        scene_type = (scene_type or "surface").lower()
        frame_h, frame_w = frame_bgr.shape[:2]

        # Underwater / sonar cameras are *inside* the water: every person
        # in view is treated as being in water.
        if scene_type in ("underwater", "sonar"):
            self._last_scene = scene_type
            self._last_land_mask = None
            self._last_layout = "none"
            self._last_land_side = "none"
            return WaterAnalysis(
                mask=None,
                fraction=1.0,
                is_water_scene=True,
                reliable=True,
                scene_type=scene_type,
                layout="none",
                land_side="none",
            )

        # A plain grayscale frame could be sonar, night vision or a grey
        # documentary clip.  Colour cues are unavailable -> unreliable.
        if scene_type == "grayscale":
            self._last_scene = scene_type
            self._last_land_mask = None
            self._last_layout = "none"
            self._last_land_side = "none"
            blank = np.zeros((frame_h, frame_w), dtype=np.uint8)
            return WaterAnalysis(
                mask=blank,
                fraction=0.0,
                is_water_scene=False,
                reliable=False,
                scene_type=scene_type,
                layout="none",
                land_side="none",
            )

        self._last_scene = scene_type

        mask, fraction = self._segment(frame_bgr)

        # Temporal smoothing to stop wavelets from flickering the decision.
        if self._smoothed_mask is not None and self._smoothed_mask.shape == mask.shape:
            s = self.mask_smoothing
            self._smoothed_mask = cv2.addWeighted(
                mask.astype(np.float32), 1.0 - s, self._smoothed_mask, s, 0,
                dtype=cv2.CV_32F,
            )
        else:
            self._smoothed_mask = mask.astype(np.float32)

        smoothed = (self._smoothed_mask >= 128).astype(np.uint8) * 255

        # Detect where the land is relative to the water.  The dynamic
        # geofence uses this to place its boundary inside the water on the
        # correct side (horizontal shore or vertical shore).
        land_mask = self._build_land_mask(frame_bgr, smoothed)
        layout, land_side = infer_water_layout(smoothed, land_mask)

        analysis = WaterAnalysis(
            mask=smoothed,
            fraction=float(fraction),
            is_water_scene=fraction >= self.scene_water_fraction,
            reliable=True,
            scene_type=scene_type,
            land_mask=land_mask,
            layout=layout,
            land_side=land_side,
        )
        analysis._frame_width = frame_w
        analysis._frame_height = frame_h

        self._last_land_mask = land_mask
        self._last_layout = layout
        self._last_land_side = land_side
        return analysis

    def water_fraction(self, frame_bgr: np.ndarray) -> float:
        """Cheap helper used by the scene detector."""
        _, fraction = self._segment(frame_bgr)
        return fraction

    # --------------------------------------------------
    # SEGMENTATION
    # --------------------------------------------------

    def _segment(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        if w == 0 or h == 0:
            return np.zeros((1, 1), np.uint8), 0.0

        scale = self.working_width / float(w)
        small = cv2.resize(
            frame_bgr,
            (self.working_width, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hue, sat, val = cv2.split(hsv)

        kernel = np.ones((3, 3), np.uint8)

        # Pass 1: confident (saturated) water.  This is the seed that anchors
        # the pale-water region growing.
        hue_mask = cv2.inRange(hue, WATER_HUE_LOW, WATER_HUE_HIGH)
        sat_mask = cv2.inRange(sat, WATER_SAT_MIN, 255)
        val_mask = cv2.inRange(val, WATER_VAL_MIN, 255)
        seed = cv2.bitwise_and(
            hue_mask, cv2.bitwise_and(sat_mask, val_mask)
        )
        seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, kernel, iterations=1)
        seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, kernel, iterations=2)
        seed_fraction = float(np.count_nonzero(seed)) / float(seed.size)

        # Pass 2: pale grey-green water and white foam.  These are accepted
        # only if they are part of a connected region that also contains
        # seed water, which keeps dry sand, roads and vegetation out.
        pale = (
            (hue >= PALE_WATER_HUE_LOW)
            & (hue <= PALE_WATER_HUE_HIGH)
            & (sat >= PALE_WATER_SAT_MIN)
            & (val >= PALE_WATER_VAL_MIN)
        ).astype(np.uint8) * 255

        near_seed = cv2.dilate(
            seed,
            np.ones((FOAM_DILATE_PX, FOAM_DILATE_PX), np.uint8),
            iterations=1,
        )
        foam = (
            (sat < FOAM_SAT_MAX)
            & (val > FOAM_VAL_MIN)
            & (near_seed > 0)
        ).astype(np.uint8) * 255

        candidate = cv2.bitwise_or(pale, foam)
        candidate = cv2.bitwise_or(candidate, seed)
        candidate = cv2.morphologyEx(
            candidate, cv2.MORPH_CLOSE, kernel, iterations=2
        )

        if seed_fraction >= 0.005:
            water = self._keep_components_touching(candidate, seed)
        else:
            # No reliable water colour in this frame - do not invent a mask
            # from grey pixels on a land-only scene.
            water = seed

        water = cv2.morphologyEx(water, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Keep only reasonably large regions (removes blue clothing etc.).
        water = self._keep_large_components(water, min_area_ratio=0.004)

        fraction = float(np.count_nonzero(water)) / float(water.size)
        return water, fraction

    @staticmethod
    def _build_land_mask(frame_bgr: np.ndarray, water_mask: np.ndarray) -> np.ndarray:
        """Return a coarse land mask (0/255) at the water-mask resolution.

        Land is everything that is neither water nor sky.  Sky is only
        searched for above ``SKY_TOP_RATIO`` so bright sand at the bottom of
        a beach frame is not thrown away.  This is intentionally coarse -
        it only needs to tell us which side of the frame the shore is on.
        """
        h, w = water_mask.shape[:2]
        if h == 0 or w == 0:
            return np.zeros_like(water_mask)

        small = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hue, sat, val = cv2.split(hsv)

        rows = np.arange(h, dtype=np.int32).reshape(-1, 1)
        above_top = rows < int(h * SKY_TOP_RATIO)

        not_water = water_mask < 128
        # Blue sky or bright overcast/cloud.
        sky = (
            not_water
            & above_top
            & (
                (((hue >= 85) & (hue <= 140)) & (val >= 95))
                | ((sat < 45) & (val >= 130))
            )
        )

        land = not_water & (~sky)
        return (land.astype(np.uint8)) * 255

    @staticmethod
    def _keep_components_touching(
        candidate: np.ndarray, anchor: np.ndarray
    ) -> np.ndarray:
        """Keep candidate blobs that overlap (or touch) an anchor mask."""
        num, labels, stats, _ = cv2.connectedComponentsWithStats(
            candidate, connectivity=8
        )
        if num <= 1:
            return np.zeros_like(candidate)

        touched = cv2.dilate(anchor, np.ones((3, 3), np.uint8), iterations=1)
        anchor_labels = set(np.unique(labels[touched > 0])) - {0}
        out = np.zeros_like(candidate)

        for label in range(1, num):
            if (
                stats[label, cv2.CC_STAT_AREA] >= 24
                and label in anchor_labels
            ):
                out[labels == label] = 255

        return out

    @staticmethod
    def _keep_large_components(mask: np.ndarray, min_area_ratio: float) -> np.ndarray:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num <= 1:
            return mask

        h, w = mask.shape[:2]
        min_area = max(24, int(min_area_ratio * h * w))
        out = np.zeros_like(mask)

        for label in range(1, num):
            if stats[label, cv2.CC_STAT_AREA] >= min_area:
                out[labels == label] = 255

        return out


# --------------------------------------------------
# WATER / LAND LAYOUT DETECTION
# --------------------------------------------------

def _large_water_components(water: np.ndarray, min_area_ratio: float = 0.01) -> np.ndarray:
    """Boolean mask containing only water blobs worth considering."""
    mask = (water.astype(np.uint8)) * 255
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return water.astype(bool)

    out = np.zeros(mask.shape, dtype=bool)
    min_area = max(16, int(min_area_ratio * mask.size))
    for label in range(1, num):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            out |= labels == label
    return out


def infer_water_layout(
    water_mask: Optional[np.ndarray],
    land_mask: Optional[np.ndarray] = None,
) -> tuple:
    """Detect the water/land layout of a frame.

    Returns ``(orientation, land_side)`` where:

    * ``orientation`` is ``"horizontal"`` (shore above/below the water),
      ``"vertical"`` (shore left/right of the water) or ``"none"``.
    * ``land_side`` is ``"top"``, ``"bottom"``, ``"left"``, ``"right"`` or
      ``"none"``.

    ``"none"`` means there is no usable land/water split - for example a
    pool or underwater shot that is water everywhere - and the dynamic
    geofence must stay disabled.
    """
    if water_mask is None:
        return "none", "none"

    water = np.asarray(water_mask) > 128
    h, w = water.shape[:2]
    if h < 4 or w < 4:
        return "none", "none"

    water = _large_water_components(water, min_area_ratio=0.01)
    if not water.any() or float(water.mean()) < MIN_WATER_FRACTION_LAYOUT:
        return "none", "none"

    rows = np.flatnonzero(water.any(axis=1))
    cols = np.flatnonzero(water.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return "none", "none"

    row_span = (int(rows[-1]) - int(rows[0]) + 1) / float(h)
    col_span = (int(cols[-1]) - int(cols[0]) + 1) / float(w)

    if land_mask is not None and np.asarray(land_mask).shape[:2] == water.shape:
        land = np.asarray(land_mask) > 128
    else:
        # No colour information: treat all non-water as land.  This is a
        # fallback for callers that only provide the water mask.
        land = ~water

    band_y = max(1, int(round(h * SIDE_BAND_RATIO)))
    band_x = max(1, int(round(w * SIDE_BAND_RATIO)))
    scores = {
        "top": float(land[:band_y, :].mean()),
        "bottom": float(land[-band_y:, :].mean()),
        "left": float(land[:, :band_x].mean()),
        "right": float(land[:, -band_x:].mean()),
    }

    # The longer water extent tells us which way the shore runs.
    if col_span >= row_span * 1.25:
        orientation = "horizontal"
    elif row_span >= col_span * 1.25:
        orientation = "vertical"
    else:
        horizontal_score = max(scores["top"], scores["bottom"])
        vertical_score = max(scores["left"], scores["right"])
        if horizontal_score <= 0.0 and vertical_score <= 0.0:
            return "none", "none"
        orientation = (
            "horizontal" if horizontal_score >= vertical_score else "vertical"
        )

    if orientation == "horizontal":
        side = "bottom" if scores["bottom"] >= scores["top"] else "top"
    else:
        side = "right" if scores["right"] >= scores["left"] else "left"

    if scores[side] < LAND_SIDE_MIN_FRACTION:
        return "none", "none"

    return orientation, side


# --------------------------------------------------
# STANDALONE DEMO
# --------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python water_mask.py <image>")
        raise SystemExit(1)

    image = cv2.imread(sys.argv[1])
    if image is None:
        raise SystemExit(f"Could not read {sys.argv[1]}")

    estimator = WaterMaskEstimator()
    analysis = estimator.analyse(image, "surface")
    print(f"Water fraction: {analysis.fraction:.3f}")
    print(f"Is water scene: {analysis.is_water_scene}")

    vis = image.copy()
    if analysis.mask is not None:
        mask = cv2.resize(
            analysis.mask, (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        overlay = np.zeros_like(vis)
        overlay[:, :, 2] = mask
        vis = cv2.addWeighted(vis, 0.65, overlay, 0.35, 0)

    cv2.imshow("Water mask", vis)
    cv2.waitKey(0)
