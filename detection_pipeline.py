"""
detection_pipeline.py
=====================
Unified drowning-detection pipeline.

Stages
------
1. ``UnderwaterPreprocessor``  scene detection + colour/contrast repair
2. ``WaterMaskEstimator``      is this person actually in the water?
3. YOLO detector (``best.pt``)   person + drowning risk classification
   D-FINE-S ONNX platform detector (boat / surfboard boxes only)
4. ``SonarDetector``           classical blob detector fused on sonar frames
5. ``PersonTracker``           multi-object tracking + motion features
6. ``DrowningClassifier``      MediaPipe pose + temporal ``RiskEngine``

Usage
-----
    pipeline = DetectionPipeline(
        onnx_path="models/dfine_s_coco.onnx",
        pose_model_path="models/pose_landmarker_lite.task",
    )
    results = pipeline.process_frame(frame_bgr, frame_index, source_fps)
    annotated = pipeline.annotate_frame(frame_bgr, results)
    pipeline.close()

Every entry in ``results`` contains:
    track_id, risk_level, confidence, score, box, reasons, color,
    movement_status, speed, stationary_duration, in_water, water_ratio,
    cues, scene_type, source, event, ...
"""

from __future__ import annotations

import math
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _ORT_AVAILABLE = False
    print("[DetectionPipeline] WARNING: onnxruntime not installed.")

from drowning_classifier import (
    ClassificationResult,
    DrowningClassifier,
    PoseFeatures,
)
from drowning_package import box_overlap_fraction, compute_box_motion
from geofence import (
    Geofence,
    dynamic_boundary_points,
    dynamic_shoreline_points,
)
from risk_engine import RiskEngine, _noisy_or
from sonar_detector import SonarDetector, fuse_detections, is_probably_sonar
from swimming_tracker import SwimmingTrackConfirmer
from underwater_preprocessor import UnderwaterPreprocessor
from water_mask import WaterMaskEstimator


# --------------------------------------------------
# DETECTION / TRACKING CONFIGURATION
# --------------------------------------------------

INPUT_SIZE = 640
OVERLAP = 0.22
CONFIDENCE_DEFAULT = 0.40
NMS_THRESHOLD = 0.50

# Tracking
CONFIRM_HITS = 3
STATIC_WINDOW_SECONDS = 5.0
STATIC_THRESHOLD_PIXELS = 10.0
LOW_MOVEMENT_SPEED = 2.0
SUDDEN_SPEED_THRESHOLD = 25.0
SUDDEN_SPEED_CHANGE = 20.0
STATIONARY_ALERT_SECONDS = 5.0

# Alerts
ALERT_COOLDOWN_SECONDS = 8.0

RISK_COLORS = {
    "NORMAL": (0, 200, 80),
    "DISTRESS": (0, 200, 255),
    "DROWNING": (0, 0, 255),
    "UNKNOWN": (180, 180, 180),
}

RISK_PRIORITY = {"DROWNING": 3, "DISTRESS": 2, "NORMAL": 1, "UNKNOWN": 0}


def _is_drowning_label(name: str) -> bool:
    low = (name or "").lower()
    return any(k in low for k in ("drown", "struggl", "distress"))


def _is_person_label(name: str) -> bool:
    low = (name or "").lower()
    if _is_drowning_label(low):
        return False
    return (
        any(k in low for k in (
            "swimmer", "swimming", "floater", "person", "human", "head",
            "people",
        ))
        and "boat" not in low
    )


def _is_platform_label(name: str) -> bool:
    low = (name or "").lower()
    return any(
        k in low
        for k in (
            "boat", "surfboard", "surf board", "bodyboard", "jetski",
            "jet ski", "kayak", "ship", "vessel", "dinghy", "raft",
            "paddleboard", "paddle board", "platform", "buoy", "lifebuoy",
            "life buoy", "life_saving", "life saving", "life_ring",
            "life ring", "swim ring", "swim_ring", "inner tube",
            "float tube", "floating tube", "floating", "inflatable",
            "tube",
        )
    )


def _is_tube_label(name: str) -> bool:
    """Class names accepted from the optional separate tube detector."""
    low = (name or "").lower()
    return any(
        k in low
        for k in (
            "flotation", "floatie", "floaty", "swim_tube", "swim tube",
            "float tube", "floating tube", "inner tube", "swim ring",
            "swim_ring", "lifebuoy", "life buoy", "life_ring", "life ring",
            "life_saving", "life saving", "pool float", "inflatable",
            "tube",
        )
    )


def _box_overlap_coefficient(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection area divided by the smaller box area."""
    ax1, ay1, ax2, ay2 = [float(v) for v in a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in b[:4]]
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    smaller = min(area_a, area_b)
    return inter / smaller if smaller > 0.0 else 0.0


# Active distress cues that override tube suppression.  Calm/sleeping cues
# such as inactivity, horizontal_no_progress, no_forward_progress, bobbing,
# learned_model and drowning_package are intentionally NOT blockers: those
# are the cues that produce tube false alarms.  Pose loss IS kept as a guard
# so a child slipping/falling off a tube is not suppressed.  The thresholds
# below only block when an actual struggle/submersion/face-down signal is
# present.
TUBE_ACTIVE_DISTRESS_CUES = {
    "struggle": 0.30,
    "sinking": 0.35,
    "head_submerged": 0.45,
    "head_below": 0.45,
    "pose_lost": 0.40,
    "mouth_at_water": 0.15,
    "face_down": 0.20,
    "arm_push_down": 0.20,
    "arm_flail": 0.25,
    "arm_raised": 0.25,
    "distress_gesture": 0.25,
    "submerge_resurface": 0.30,
    "movement_stop": 0.20,
    "balance_loss": 0.25,
    "sudden_movement": 0.15,
    "appearance_drowning": 0.35,
}

# On-tube calm posture: resting/lying on the tube (near-horizontal) OR sitting
# / floating upright in it.  Diagonal, face-down, head-below-hip, or low
# visibility poses are not treated as confirmed calm.
TUBE_HORIZONTAL_MAX_DEG = 45.0
TUBE_UPRIGHT_MIN_DEG = 55.0
TUBE_MIN_CALM_VISIBILITY = 0.20


def _has_active_distress_cue(clf) -> bool:
    """True when a classification has a real struggle/submersion cue.

    Calm/sleeping cues (inactivity, bobbing, horizontal_no_progress, temporal
    package, learned model) deliberately do not block safe tube suppression.
    """
    cues = getattr(clf, "cues", None) or {}
    for name, threshold in TUBE_ACTIVE_DISTRESS_CUES.items():
        try:
            value = float(cues.get(name, 0.0) or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        if value >= float(threshold):
            return True
    features = getattr(clf, "features", None) or {}
    try:
        face_down = float(features.get("face_down", 0.0) or 0.0)
    except (TypeError, ValueError):
        face_down = 0.0
    return face_down >= 0.5


def _is_calm_on_tube(clf) -> bool:
    """True only for a visible, resting/upright posture on a flotation tube.

    Lying/resting (near-horizontal) and sitting/upright are both accepted;
    diagonal posture, low pose visibility, head-below-hip, or face-down
    detections are treated as unconfirmed and never suppress an alert.
    """
    try:
        visibility = float(
            getattr(clf, "pose_visibility_fraction", 0.0) or 0.0
        )
    except (TypeError, ValueError):
        visibility = 0.0
    if visibility < TUBE_MIN_CALM_VISIBILITY:
        return False
    if bool(getattr(clf, "head_below_hip", False)):
        return False
    features = getattr(clf, "features", None) or {}
    try:
        if float(features.get("face_down", 0.0) or 0.0) >= 0.5:
            return False
    except (TypeError, ValueError):
        return False
    try:
        angle = abs(float(getattr(clf, "body_angle_deg", 0.0) or 0.0))
    except (TypeError, ValueError):
        return False
    return (
        angle <= TUBE_HORIZONTAL_MAX_DEG
        or angle >= TUBE_UPRIGHT_MIN_DEG
    )


# Acute distress cues that must still escalate even after a track has shown
# swimming motion/posture (e.g. a swimmer who later goes under or stops
# moving).  Routine horizontal-swimming cues are deliberately absent.
SWIM_OVERRIDE_BLOCKING_CUES = {
    "inactivity": 0.40,
    "sinking": 0.35,
    "head_submerged": 0.45,
    "movement_stop": 0.35,
    "pose_lost": 0.45,
}


def _has_acute_drowning_cue(clf) -> bool:
    """True when acute distress cues should override a swimming-track latch."""
    cues = getattr(clf, "cues", None) or {}
    for name, threshold in SWIM_OVERRIDE_BLOCKING_CUES.items():
        try:
            value = float(cues.get(name, 0.0) or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        if value >= float(threshold):
            return True
    return False


def distance_confidence_threshold(
    box_height: float,
    frame_height: float,
    near_conf: float,
    far_conf: float,
    far_ratio: float = 0.12,
    near_ratio: float = 0.28,
) -> float:
    """Confidence threshold based on how large a person appears in the frame.

    A long-distance camera produces small person boxes; those need a lower
    threshold so real people are not dropped. A short-distance camera produces
    large boxes; those can use a higher threshold to reject false positives.

    ``far_ratio`` and ``near_ratio`` are box-height / frame-height fractions.
    Boxes at or below ``far_ratio`` use ``far_conf``; boxes at or above
    ``near_ratio`` use ``near_conf``; sizes in between are linearly blended.
    """
    near_conf = float(near_conf)
    # Never let the far threshold exceed the near threshold (e.g. when a
    # low-scoring fine-tuned model forces a low near_conf).
    far_conf = min(float(far_conf), near_conf)
    if frame_height <= 0:
        return near_conf

    ratio = max(0.0, float(box_height)) / float(frame_height)
    far_ratio = max(0.0, float(far_ratio))
    near_ratio = max(far_ratio + 1e-6, float(near_ratio))

    if ratio <= far_ratio:
        return far_conf
    if ratio >= near_ratio:
        return near_conf
    blend = (ratio - far_ratio) / (near_ratio - far_ratio)
    return far_conf + blend * (near_conf - far_conf)


# --------------------------------------------------
# GEOMETRY HELPERS
# --------------------------------------------------

def tile_positions(length: int, tile_size: int, overlap: float) -> List[int]:
    if length <= tile_size:
        return [0]
    stride = max(1, int(tile_size * (1.0 - overlap)))
    positions = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if positions[-1] != last:
        positions.append(last)
    return positions


def prepare_tile(rgb_tile: np.ndarray):
    image = Image.fromarray(rgb_tile)
    width, height = image.size

    ratio = min(INPUT_SIZE / width, INPUT_SIZE / height)
    new_w, new_h = max(1, int(width * ratio)), max(1, int(height * ratio))

    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)

    pad_w = (INPUT_SIZE - new_w) // 2
    pad_h = (INPUT_SIZE - new_h) // 2

    canvas = Image.new("RGB", (INPUT_SIZE, INPUT_SIZE))
    canvas.paste(resized, (pad_w, pad_h))

    data = np.asarray(canvas, dtype=np.float32) / 255.0
    data = np.transpose(data, (2, 0, 1))

    return data, ratio, pad_w, pad_h


def calculate_iou(a, b) -> float:
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _box_area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def calculate_iomin(a, b) -> float:
    """Intersection divided by the smaller box area (containment ratio)."""
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    min_area = min(_box_area(a), _box_area(b))
    return inter / min_area if min_area > 0 else 0.0


def consolidate_tile_fragments(
    detections: list,
    frame_height: int,
    min_fragment_height_ratio: float = 0.20,
    coverage_threshold: float = 0.60,
    min_fragments: int = 2,
) -> list:
    """Replace side-by-side tile fragments with one enclosing full-frame box.

    A large, close person can straddle a tile boundary. Each tile then returns
    a partial box that sits beside the other, so regular IoU NMS is not enough
    to merge them (the boxes overlap, but neither contains the other). When a
    dedicated full-frame pass sees the whole person, it covers two or more of
    those large fragments and becomes the single detection for that person.
    """
    if not detections:
        return []
    full_boxes = [d for d in detections if d.get("full_frame")]
    if not full_boxes:
        return detections

    fragments = [d for d in detections if not d.get("full_frame")]
    if len(fragments) < min_fragments:
        return detections

    min_height = max(1.0, float(frame_height) * min_fragment_height_ratio)
    used_fragments = set()
    merged_full_ids = set()
    replacements = []

    for full in sorted(full_boxes, key=lambda d: d["confidence"], reverse=True):
        fx1, fy1, fx2, fy2 = full["box"]
        covered = []
        for idx, frag in enumerate(fragments):
            if idx in used_fragments or frag["class_id"] != full["class_id"]:
                continue
            x1, y1, x2, y2 = frag["box"]
            if y2 - y1 < min_height:
                continue
            frag_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if frag_area <= 0:
                continue
            xx1 = max(fx1, x1)
            yy1 = max(fy1, y1)
            xx2 = min(fx2, x2)
            yy2 = min(fy2, y2)
            inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
            if inter / frag_area >= coverage_threshold:
                covered.append(idx)

        if len(covered) < min_fragments:
            continue

        merged = dict(full)
        merged["confidence"] = max(
            [full["confidence"]] + [fragments[i]["confidence"] for i in covered]
        )
        merged["source"] = "dfine_full_merged"
        merged["full_frame"] = True
        replacements.append(merged)
        used_fragments.update(covered)
        merged_full_ids.add(id(full))

    if not replacements:
        return detections

    result = [
        frag for idx, frag in enumerate(fragments)
        if idx not in used_fragments
    ]
    result.extend(replacements)
    result.extend(
        full for full in full_boxes if id(full) not in merged_full_ids
    )
    return result


def nms(
    detections: list,
    iou_threshold: float = NMS_THRESHOLD,
    containment_threshold: float = 0.72,
) -> list:
    if not detections:
        return []
    remaining = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    kept = []
    while remaining:
        best = remaining.pop(0)
        best_area = _box_area(best["box"])

        # If a smaller tile-clipped fragment or head crop has slightly higher
        # confidence than a full enclosing detection, promote the enclosing box.
        for idx, cand in enumerate(remaining):
            if cand["class_id"] != best["class_id"]:
                continue
            cand_area = _box_area(cand["box"])
            if (
                cand_area > 1.35 * best_area
                and cand["confidence"] >= 0.55 * best["confidence"]
                and calculate_iomin(best["box"], cand["box"]) >= containment_threshold
            ):
                best = remaining.pop(idx)
                best_area = cand_area
                break

        kept.append(best)
        remaining = [
            item for item in remaining
            if item["class_id"] != best["class_id"]
            or (
                calculate_iou(best["box"], item["box"]) < iou_threshold
                and calculate_iomin(best["box"], item["box"]) < containment_threshold
            )
        ]
    return kept


# --------------------------------------------------
# PERSON TRACKER
# --------------------------------------------------

class PersonTracker:
    """IoU + distance tracker with constant-velocity prediction."""

    def __init__(self, max_age: int = 3, iou_threshold: float = 0.10):
        self.next_id = 1
        self.tracks: Dict[int, dict] = {}
        self.max_age = max_age
        self.iou_threshold = iou_threshold

    @staticmethod
    def center(box):
        return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

    @staticmethod
    def diagonal(box):
        return math.hypot(max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1]))

    def _predicted_box(self, track):
        vx, vy = track.get("velocity", (0.0, 0.0))
        box = track["box"]
        return [box[0] + vx, box[1] + vy, box[2] + vx, box[3] + vy]

    def match_score(self, old_box, new_box):
        iou = calculate_iou(old_box, new_box)
        distance = math.dist(self.center(old_box), self.center(new_box))
        max_dist = max(20.0, self.diagonal(old_box) * 1.6)
        if iou < self.iou_threshold and distance > max_dist:
            return None
        return 0.62 * iou + 0.38 * max(0.0, 1.0 - distance / max_dist)

    # --------------------------------------------------
    # MOVEMENT FEATURES
    # --------------------------------------------------

    def movement_status(self, track, timestamp):
        history = track["history"]
        while history and history[0][0] < timestamp - STATIC_WINDOW_SECONDS:
            history.popleft()

        if len(history) < 2:
            track["previous_speed"] = 0.0
            track["stationary_since"] = None
            return "INSUFFICIENT_HISTORY", 0.0, 0.0, False

        prev_time, prev_center = history[-2]
        curr_center = history[-1][1]
        elapsed = timestamp - prev_time
        speed = math.dist(prev_center, curr_center) / elapsed if elapsed > 0 else 0.0

        # Smooth the raw speed so single-frame jitter does not trigger
        # "sudden movement".
        smoothed = 0.6 * speed + 0.4 * track.get("previous_speed", 0.0)
        previous_smoothed = track.get("previous_smoothed_speed", 0.0)
        track["previous_smoothed_speed"] = smoothed

        sudden = (
            smoothed >= SUDDEN_SPEED_THRESHOLD
            or (len(history) >= 3
                and smoothed - previous_smoothed >= SUDDEN_SPEED_CHANGE)
        )
        track["previous_speed"] = smoothed

        if smoothed <= LOW_MOVEMENT_SPEED:
            if track.get("stationary_since") is None:
                track["stationary_since"] = prev_time
        else:
            track["stationary_since"] = None

        stationary_dur = (
            timestamp - track["stationary_since"]
            if track.get("stationary_since") is not None else 0.0
        )

        possibly_static = False
        if timestamp - history[0][0] >= STATIC_WINDOW_SECONDS:
            first_center = history[0][1]
            max_disp = max(math.dist(first_center, pt) for _, pt in history)
            possibly_static = max_disp <= STATIC_THRESHOLD_PIXELS

        if possibly_static or stationary_dur >= STATIONARY_ALERT_SECONDS:
            status = "POSSIBLY_STATIC"
        elif sudden:
            status = "SUDDEN_MOVEMENT"
        elif smoothed > LOW_MOVEMENT_SPEED:
            status = "MOVING"
        else:
            status = "LOW_MOVEMENT"

        return status, smoothed, stationary_dur, sudden

    # --------------------------------------------------
    # UPDATE
    # --------------------------------------------------

    def update(self, detections, timestamp):
        track_ids = list(self.tracks.keys())
        candidates = []

        for track_id in track_ids:
            old_box = self._predicted_box(self.tracks[track_id])
            for idx, det in enumerate(detections):
                score = self.match_score(old_box, det["box"])
                if score is not None:
                    candidates.append((score, track_id, idx))

        candidates.sort(reverse=True)
        matched_tracks, matched_dets = set(), set()
        assignments = {}

        for score, track_id, idx in candidates:
            if track_id in matched_tracks or idx in matched_dets:
                continue
            track = self.tracks[track_id]
            det = detections[idx]

            if track["missed"] == 0:
                track["consecutive_hits"] += 1
            else:
                track["consecutive_hits"] = 1

            old_center = self.center(track["box"])
            new_center = self.center(det["box"])
            dt = max(1e-3, timestamp - track.get("last_update", timestamp - 0.5))
            track["velocity"] = (
                0.5 * track.get("velocity", (0.0, 0.0))[0]
                + 0.5 * (new_center[0] - old_center[0]) / dt,
                0.5 * track.get("velocity", (0.0, 0.0))[1]
                + 0.5 * (new_center[1] - old_center[1]) / dt,
            )

            track["hits"] += 1
            track["missed"] = 0
            track["box"] = det["box"]
            track["last_update"] = timestamp
            track["history"].append((timestamp, new_center))

            status, speed, stat_dur, sudden = self.movement_status(track, timestamp)

            if track["consecutive_hits"] >= CONFIRM_HITS:
                track["confirmed"] = True

            assignments[idx] = {
                "track_id": track_id,
                "confirmed": track["confirmed"],
                "consecutive_hits": track["consecutive_hits"],
                "movement_status": status,
                "speed": speed,
                "stationary_duration": stat_dur,
                "sudden_movement": sudden,
                "track_age": timestamp - track["created"],
            }
            matched_tracks.add(track_id)
            matched_dets.add(idx)

        for track_id in track_ids:
            if track_id not in matched_tracks:
                self.tracks[track_id]["missed"] += 1
                self.tracks[track_id]["consecutive_hits"] = 0
                self.tracks[track_id]["velocity"] = (0.0, 0.0)

        expired = [tid for tid, t in self.tracks.items() if t["missed"] > self.max_age]
        for tid in expired:
            del self.tracks[tid]

        for idx, det in enumerate(detections):
            if idx in matched_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            center = self.center(det["box"])
            self.tracks[tid] = {
                "box": det["box"],
                "hits": 1,
                "consecutive_hits": 1,
                "missed": 0,
                "confirmed": False,
                "history": deque([(timestamp, center)]),
                "previous_speed": 0.0,
                "previous_smoothed_speed": 0.0,
                "stationary_since": None,
                "velocity": (0.0, 0.0),
                "created": timestamp,
                "last_update": timestamp,
            }
            assignments[idx] = {
                "track_id": tid,
                "confirmed": False,
                "consecutive_hits": 1,
                "movement_status": "INSUFFICIENT_HISTORY",
                "speed": 0.0,
                "stationary_duration": 0.0,
                "sudden_movement": False,
                "track_age": 0.0,
            }

        return assignments

    # --------------------------------------------------
    # INTROSPECTION
    # --------------------------------------------------

    def confirmed_count(self) -> int:
        return sum(1 for t in self.tracks.values() if t["confirmed"])

    def active_count(self) -> int:
        return len(self.tracks)

    def reset(self):
        self.next_id = 1
        self.tracks.clear()


# --------------------------------------------------
# BYTETRACK PERSON TRACKER
# --------------------------------------------------

FALLBACK_TRACK_ID_BASE = 1_000_000


class ByteTrackPersonTracker(PersonTracker):
    """ByteTrack association with the pipeline's motion/confirmation state.

    Ultralytics' ``BYTETracker`` supplies Kalman-predicted, globally
    associated track IDs.  This wrapper keeps the pipeline contract that every
    detection receives an assignment and preserves the existing per-track
    confirmation and motion features (speed, stationary time, sudden movement).

    Two details matter for low-confidence person detection at 2 FPS:

    * ByteTrack normally withholds a new track's ID until its second matching
      frame.  Those unconfirmed tracklets are exposed here immediately so a
      person keeps one ID from their first detection.
    * If a detection is outside ByteTrack's association (for example a score
      below the configured high threshold or a duplicate-pool suppression),
      the old IoU/distance matcher re-associates it against existing wrapper
      tracks, or allocates a fallback ID in a separate high range.  No
      detection is silently dropped.
    """

    def __init__(
        self,
        max_age: int = 3,
        iou_threshold: float = 0.10,
        *,
        high_thresh: float = 0.10,
        low_thresh: float = 0.05,
        new_track_thresh: float = 0.10,
        match_thresh: float = 0.8,
        track_buffer: int = 3,
        fuse_score: bool = False,
    ):
        super().__init__(max_age=max_age, iou_threshold=iou_threshold)
        track_buffer = max(0, int(track_buffer))
        self._state_max_age = max(int(max_age), track_buffer)
        self._fallback_next_id = FALLBACK_TRACK_ID_BASE
        low_thresh = min(float(low_thresh), float(high_thresh))
        self._bt_settings = {
            "tracker_type": "bytetrack",
            "track_high_thresh": float(high_thresh),
            "track_low_thresh": float(low_thresh),
            "new_track_thresh": float(new_track_thresh),
            "track_buffer": track_buffer,
            "match_thresh": float(match_thresh),
            "fuse_score": bool(fuse_score),
        }
        self._bt = self._new_bytetrack()

    def _new_bytetrack(self):
        from types import SimpleNamespace

        from ultralytics.trackers.byte_tracker import BYTETracker

        return BYTETracker(SimpleNamespace(**self._bt_settings))

    def _next_fallback_id(self) -> int:
        tid = self._fallback_next_id
        self._fallback_next_id += 1
        return tid

    def _byte_track_ids(self, detections) -> Dict[int, int]:
        """Run BYTETracker once and return ``{detection_index: track_id}``."""
        from ultralytics.engine.results import Boxes

        if detections:
            data = np.asarray(
                [
                    [
                        float(det["box"][0]),
                        float(det["box"][1]),
                        float(det["box"][2]),
                        float(det["box"][3]),
                        float(det.get("confidence", 1.0)),
                        0.0,
                    ]
                    for det in detections
                ],
                dtype=np.float32,
            )
            height = max(1, int(math.ceil(float(data[:, 3].max()))))
            width = max(1, int(math.ceil(float(data[:, 2].max()))))
        else:
            data = np.zeros((0, 6), dtype=np.float32)
            height, width = 1, 1

        output = self._bt.update(Boxes(data, (height, width)))
        mapping: Dict[int, int] = {}
        if output is not None and getattr(output, "size", 0):
            rows = np.asarray(output)
            if rows.ndim == 2 and rows.shape[1] >= 8:
                for row in rows:
                    try:
                        idx = int(round(float(row[7])))
                        tid = int(round(float(row[4])))
                    except (TypeError, ValueError):
                        continue
                    if 0 <= idx < len(detections) and tid > 0:
                        mapping[idx] = tid

        # Confirmed tracks are in the update() output; newly created
        # (not-yet-activated) tracklets still live in tracked_stracks and
        # already carry their ByteTrack ID and current detection index.
        for track in getattr(self._bt, "tracked_stracks", []):
            try:
                idx = int(getattr(track, "idx", -1))
                tid = int(getattr(track, "track_id", 0))
            except (TypeError, ValueError):
                continue
            if 0 <= idx < len(detections) and tid > 0:
                mapping.setdefault(idx, tid)
        return mapping

    def _assign_unmapped_detections(
        self, detections, mapping: Dict[int, int]
    ) -> None:
        unmapped = [
            idx for idx in range(len(detections)) if idx not in mapping
        ]
        if not unmapped:
            return

        used_ids = set(mapping.values())
        candidates = []
        for tid, track in self.tracks.items():
            if tid in used_ids:
                continue
            predicted = self._predicted_box(track)
            for idx in unmapped:
                score = self.match_score(predicted, detections[idx]["box"])
                if score is not None:
                    candidates.append((score, tid, idx))
        candidates.sort(reverse=True)
        for _score, tid, idx in candidates:
            if tid in used_ids or idx in mapping:
                continue
            mapping[idx] = tid
            used_ids.add(tid)

        for idx in unmapped:
            if idx not in mapping:
                tid = self._next_fallback_id()
                mapping[idx] = tid
                used_ids.add(tid)

    def update(self, detections, timestamp):
        mapping = self._byte_track_ids(detections)
        self._assign_unmapped_detections(detections, mapping)

        assignments: Dict[int, dict] = {}
        matched_ids = set()
        for idx, det in enumerate(detections):
            tid = int(mapping[idx])
            if tid in matched_ids:
                tid = self._next_fallback_id()
            matched_ids.add(tid)

            track = self.tracks.get(tid)
            if track is None:
                center = self.center(det["box"])
                self.tracks[tid] = {
                    "box": det["box"],
                    "hits": 1,
                    "consecutive_hits": 1,
                    "missed": 0,
                    "confirmed": False,
                    "history": deque([(timestamp, center)]),
                    "previous_speed": 0.0,
                    "previous_smoothed_speed": 0.0,
                    "stationary_since": None,
                    "velocity": (0.0, 0.0),
                    "created": timestamp,
                    "last_update": timestamp,
                }
                assignments[idx] = {
                    "track_id": tid,
                    "confirmed": False,
                    "consecutive_hits": 1,
                    "movement_status": "INSUFFICIENT_HISTORY",
                    "speed": 0.0,
                    "stationary_duration": 0.0,
                    "sudden_movement": False,
                    "track_age": 0.0,
                }
                continue

            if track["missed"] == 0:
                track["consecutive_hits"] += 1
            else:
                track["consecutive_hits"] = 1

            old_center = self.center(track["box"])
            new_center = self.center(det["box"])
            dt = max(
                1e-3,
                timestamp - track.get("last_update", timestamp - 0.5),
            )
            old_velocity = track.get("velocity", (0.0, 0.0))
            track["velocity"] = (
                0.5 * old_velocity[0]
                + 0.5 * (new_center[0] - old_center[0]) / dt,
                0.5 * old_velocity[1]
                + 0.5 * (new_center[1] - old_center[1]) / dt,
            )

            track["hits"] += 1
            track["missed"] = 0
            track["box"] = det["box"]
            track["last_update"] = timestamp
            track["history"].append((timestamp, new_center))

            status, speed, stat_dur, sudden = self.movement_status(
                track, timestamp
            )
            if track["consecutive_hits"] >= CONFIRM_HITS:
                track["confirmed"] = True

            assignments[idx] = {
                "track_id": tid,
                "confirmed": track["confirmed"],
                "consecutive_hits": track["consecutive_hits"],
                "movement_status": status,
                "speed": speed,
                "stationary_duration": stat_dur,
                "sudden_movement": sudden,
                "track_age": timestamp - track["created"],
            }

        for tid, track in self.tracks.items():
            if tid not in matched_ids:
                track["missed"] += 1
                track["consecutive_hits"] = 0
                track["velocity"] = (0.0, 0.0)

        expired = [
            tid
            for tid, track in self.tracks.items()
            if track["missed"] > self._state_max_age
        ]
        for tid in expired:
            del self.tracks[tid]

        return assignments

    def reset(self):
        super().reset()
        self._fallback_next_id = FALLBACK_TRACK_ID_BASE
        self._bt = self._new_bytetrack()


def create_person_tracker(config) -> PersonTracker:
    """Build the configured person tracker backend.

    ``tracker: bytetrack`` (default) uses Kalman/ByteTrack association;
    ``tracker: custom`` keeps the legacy constant-velocity IoU tracker.
    """
    backend = str(getattr(config, "tracker", "bytetrack") or "bytetrack")
    backend = backend.strip().lower().replace("-", "_")
    if backend in ("bytetrack", "byte_track", "byte"):
        try:
            return ByteTrackPersonTracker(
                max_age=int(config.max_age),
                high_thresh=float(
                    getattr(config, "bytetrack_high_thresh", 0.10)
                ),
                low_thresh=float(
                    getattr(config, "bytetrack_low_thresh", 0.05)
                ),
                new_track_thresh=float(
                    getattr(config, "bytetrack_new_track_thresh", 0.10)
                ),
                match_thresh=float(
                    getattr(config, "bytetrack_match_thresh", 0.8)
                ),
                track_buffer=int(
                    getattr(config, "bytetrack_track_buffer", 3)
                ),
                fuse_score=bool(
                    getattr(config, "bytetrack_fuse_score", False)
                ),
            )
        except ImportError as exc:  # pragma: no cover - dependency guard
            print(
                "[DetectionPipeline] WARNING: ultralytics ByteTrack "
                f"unavailable ({exc}); falling back to PersonTracker."
            )
    elif backend not in ("custom", "person", "legacy"):
        print(
            f"[DetectionPipeline] WARNING: unknown tracker '{backend}'; "
            "falling back to PersonTracker."
        )
    return PersonTracker(max_age=int(config.max_age))


# --------------------------------------------------
# PIPELINE CONFIG
# --------------------------------------------------

@dataclass
class PipelineConfig:
    onnx_path: str = "models/dfine_s_coco.onnx"
    pose_model_path: str = "models/pose_landmarker_lite.task"
    max_age: int = 3
    # Tracker backend: ``bytetrack`` (Kalman/ByteTrack IDs) or ``custom``
    # (legacy IoU + distance PersonTracker).  The adapted ByteTrack values
    # match the pipeline's low person-confidence floor at 2 FPS.
    tracker: str = "bytetrack"
    bytetrack_high_thresh: float = 0.10
    bytetrack_low_thresh: float = 0.05
    bytetrack_new_track_thresh: float = 0.10
    bytetrack_match_thresh: float = 0.8
    bytetrack_track_buffer: int = 3
    bytetrack_fuse_score: bool = False
    tile_w: Optional[int] = None
    tile_h: Optional[int] = None
    overlap: float = OVERLAP
    batch_size: int = 8
    tta: bool = False
    # Detector routing. YOLO (fine-tuned ``best.pt``) runs person/drowning
    # detection. D-FINE runs alongside it in platform-only mode to supply
    # boat/ship/floating-object boxes for risk suppression; set
    # dfine_platform_only=False to restore the legacy D-FINE + YOLO person
    # ensemble.
    use_dfine: bool = True
    use_yolo: bool = True
    dfine_platform_only: bool = True
    # Conservative floor for D-FINE platform boxes. Stock COCO D-FINE is used
    # by default because it only emits a few boat/surfboard boxes at 0.40 on
    # the bundled clips; the optional dfine_swimmer checkpoint emits hundreds
    # of low-confidence platform boxes and must not be used at 0.20.
    dfine_platform_conf: float = 0.40
    # A platform box must be seen this many consecutive frames before it can
    # suppress a person's DROWNING/DISTRESS risk. One-frame false boat /
    # surfboard boxes otherwise hide genuine swimmers for the grace period.
    platform_box_confirm_hits: int = 2
    # Optional separate small YOLO tube/flotation detector. Empty path disables
    # it (default until a validated checkpoint is trained). The tube must
    # persist for tube_confirm_hits frames and overlap the person for
    # tube_overlap_hits consecutive confirmed observations before it can
    # suppress risk; even then, calm posture + no active distress cues are
    # required.
    tube_model_path: str = ""
    tube_conf: float = 0.25
    tube_imgsz: int = 640
    tube_device: Optional[str] = None
    tube_confirm_hits: int = 2
    tube_overlap_hits: int = 2
    tube_min_overlap: float = 0.20
    yolo_model_path: str = "best.pt"
    # best.pt outputs fairly low scores for real people (often 0.10-0.40);
    # this is the raw detector floor, while final boxes use conf/conf_far.
    yolo_conf: float = 0.02
    yolo_imgsz: int = 640
    yolo_device: Optional[str] = None
    # Confidence for a custom YOLO `drowning` class to escalate the risk level
    # directly (0.0 disables the direct escalation; the label is still logged).
    # best.pt drowning scores for real events are often 0.25-0.50.
    yolo_drowning_alert_conf: float = 0.30
    # Direct YOLO escalation must be sustained across this many consecutive
    # confirmed observations (2 samples at 2 fps = ~1 s), must have water
    # context, and on surface scenes must agree with the temporal risk model.
    yolo_drowning_confirm_hits: int = 2
    yolo_drowning_min_risk_score: float = 0.20
    yolo_drowning_min_water_ratio: float = 0.20
    # EMA smoothing of the per-track YOLO drowning score. A single noisy
    # frame cannot reach the alert threshold on its own (alpha 0.50 needs
    # roughly two frames to build up and damps isolated spikes).
    yolo_drowning_ema_alpha: float = 0.50
    # Hysteresis for direct YOLO escalation: once a track is escalated to
    # DROWNING, keep it while the smoothed score stays above this lower
    # threshold; drop the direct escalation below it.
    yolo_drowning_exit_conf: float = 0.20
    # Track-level observe-then-decide confirmation.  While a suspicious track
    # is being observed the model keeps its DROWNING/DISTRESS judgement but no
    # alert fires yet.  If the tracked person moves to another location
    # (camera-compensated displacement) the track is confirmed as a swimmer;
    # if the observation window ends with no location change the deferred
    # drowning/distress alert is allowed to fire.  Acute distress cues still
    # win after swimming.
    swimming_track_override: bool = True
    swimming_move_min_body_lengths: float = 1.0
    swimming_move_min_observations: int = 2
    swimming_observe_seconds: float = 1.5
    swimming_observe_min_observations: int = 3
    swimming_forward_window_seconds: float = 6.0
    swimming_forward_min_observations: int = 4
    swimming_forward_min_net_body_lengths: float = 0.75
    swimming_forward_min_straightness: float = 0.50
    swimming_horizontal_max_angle_deg: float = 40.0
    swimming_horizontal_min_pose_observations: int = 3
    swimming_horizontal_aspect_ratio: float = 1.35
    swimming_horizontal_min_motion_body_lengths: float = 0.50
    det_conf: Optional[float] = None
    # Distance-adaptive confidence: far/small boxes use ``conf_far``, near/
    # large boxes use ``det_conf``. This is opt-in at the code level; the
    # shipped YAML enables it. best.pt scores real people as low as ~0.10.
    distance_adaptive: bool = False
    conf_far: float = 0.10
    far_box_ratio: float = 0.12
    near_box_ratio: float = 0.28
    # Camera profile. ``shore`` runs the full drowning pipeline; ``pole``
    # only detects/tracks people and emits geofence-crossing events.
    camera_role: str = "shore"
    enable_pose: bool = True
    classify_risk: bool = True
    drowning_alerts: bool = True
    crossing_confirm_hits: int = 3
    enable_sonar: bool = True
    enable_water_mask: bool = True
    force_underwater: bool = False
    max_pose_tracks: int = 8
    use_learned_risk_model: bool = True
    behavior_onnx: str = "models/behavior_clf.onnx"
    use_behavior_model: bool = False
    behavior_weight: float = 0.55
    behavior_interval: float = 0.5
    behavior_min_box: float = 48.0
    superres: bool = False
    superres_model: str = "models/superres/ESPCN_x2.pb"
    superres_scale: int = 2
    superres_min_box: float = 24.0
    superres_max_box: float = 160.0
    superres_max_side: int = 640
    superres_sharpen: bool = True
    superres_clahe: bool = False
    # Temporal drowningpackage model (BiGRU + rules over 6s track window).
    drowning_package_dir: str = "models/drowningpackage"
    use_drowning_package: bool = True
    drowning_package_mode: str = "fused"
    # Keep the temporal model's cue below DISTRESS_ENTER (0.36) so it must be
    # corroborated by motion/pose cues. At 0.70 the busy-beach clip produced
    # many temporal-only false DISTRESS alarms.
    drowning_package_weight: float = 0.35
    # Require this many consecutive confirmed alert-worthy observations
    # (DISTRESS/DROWNING) before recording/emitting a risk alert. This also
    # delays the alert snapshot to the confirmed frame.
    alert_confirm_hits: int = 2
    alert_cooldown: float = ALERT_COOLDOWN_SECONDS
    geofence: Optional[dict] = None


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

class DetectionPipeline:
    """End-to-end drowning detection pipeline."""

    def __init__(
        self,
        onnx_path: str = "models/dfine_s_coco.onnx",
        pose_model_path: str = "models/pose_landmarker_lite.task",
        max_age: int = 3,
        config: Optional[PipelineConfig] = None,
    ):
        if config is None:
            config = PipelineConfig(
                onnx_path=onnx_path,
                pose_model_path=pose_model_path,
                max_age=max_age,
            )
        self.config = config
        self.config.camera_role = str(
            self.config.camera_role or "shore"
        ).lower()

        self._preprocessor = UnderwaterPreprocessor()
        self._water = WaterMaskEstimator()
        self._sonar = SonarDetector()
        self._classifier = DrowningClassifier(
            model_path=config.pose_model_path,
            risk_engine=RiskEngine(
                use_learned_model=config.use_learned_risk_model
            ),
            behavior_model_path=(
                config.behavior_onnx if config.use_behavior_model else None
            ),
            behavior_weight=config.behavior_weight,
            behavior_interval=config.behavior_interval,
            behavior_min_box=config.behavior_min_box,
            enable_pose=config.enable_pose,
            superres=config.superres,
            superres_model=config.superres_model,
            superres_scale=config.superres_scale,
            superres_min_box=config.superres_min_box,
            superres_max_box=config.superres_max_box,
            superres_max_side=config.superres_max_side,
            superres_sharpen=config.superres_sharpen,
            superres_clahe=config.superres_clahe,
            drowning_package_dir=(
                config.drowning_package_dir if config.use_drowning_package else None
            ),
            drowning_package_mode=config.drowning_package_mode,
            drowning_package_weight=config.drowning_package_weight,
        )
        self._tracker = create_person_tracker(config)
        self._swim_confirmer = SwimmingTrackConfirmer(
            enabled=config.swimming_track_override,
            move_min_body_lengths=config.swimming_move_min_body_lengths,
            move_min_observations=config.swimming_move_min_observations,
            observe_seconds=config.swimming_observe_seconds,
            observe_min_observations=config.swimming_observe_min_observations,
            forward_window_seconds=config.swimming_forward_window_seconds,
            forward_min_observations=config.swimming_forward_min_observations,
            forward_min_net_body_lengths=(
                config.swimming_forward_min_net_body_lengths
            ),
            forward_min_straightness=(
                config.swimming_forward_min_straightness
            ),
            horizontal_max_angle_deg=config.swimming_horizontal_max_angle_deg,
            horizontal_min_pose_observations=(
                config.swimming_horizontal_min_pose_observations
            ),
            horizontal_aspect_ratio=config.swimming_horizontal_aspect_ratio,
            motion_min_path_body_lengths=(
                config.swimming_horizontal_min_motion_body_lengths
            ),
        )
        self._geofence = Geofence.from_config(
            config.geofence, base_dir=Path(__file__).resolve().parent
        )
        self._session = None
        self._hf_model = None
        self._hf_processor = None
        self._hf_device = "cpu"
        self._backend = "none"
        self._id2label: Dict[int, str] = {0: "person"}
        self._person_class_ids: set = {0}
        self._platform_class_ids: set = set(self._geofence.platform_class_ids)
        self._other_class_ids: set = set(self._geofence.platform_class_ids)
        # YOLO ensemble state.
        self._yolo_model = None
        self._yolo_names: Dict[int, str] = {}
        self._yolo_person_ids: set = set()
        self._yolo_drowning_ids: set = set()
        self._yolo_platform_ids: set = set()
        self._yolo_lock = threading.Lock()
        # Optional separate tube/flotation detector state.
        self._tube_model = None
        self._tube_names: Dict[int, str] = {}
        self._tube_ids: set = set()
        self._tube_lock = threading.Lock()
        self._tube_history: List[dict] = []
        self._tube_person_hits: Dict[int, int] = {}
        self._session_lock = threading.Lock()
        self._detect_pool = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="ocean-detect"
        )
        self._scene_type = "surface"
        self._conf_threshold = CONFIDENCE_DEFAULT
        self._conf_far = float(config.conf_far)
        self._tile_cache: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self._last_levels: Dict[int, str] = {}
        self._last_alert_time: Dict[Tuple[int, str], float] = {}
        self._alert_lock = threading.Lock()
        # Direct YOLO drowning persistence per track, persistent platform
        # box history used before platform suppression, and EMA/hysteresis
        # state for direct YOLO escalation.
        self._yolo_drowning_hits: Dict[int, int] = {}
        self._yolo_drowning_ema: Dict[int, float] = {}
        self._yolo_drowning_active: set = set()
        self._alert_hits: Dict[int, int] = {}
        self._platform_history: List[dict] = []
        self._prev_motion_gray: Optional[np.ndarray] = None
        self._prev_motion_time: Optional[float] = None
        self._prev_gray: Optional[np.ndarray] = None

        self.alerts: List[dict] = []

        # Load D-FINE only when explicitly requested (ensemble/legacy mode),
        # or when YOLO is disabled so D-FINE is the only available detector.
        if self.config.use_dfine or not self.config.use_yolo:
            self._load_model(config.onnx_path)
        if self.config.use_yolo:
            self._load_yolo_model(config.yolo_model_path)
        if str(self.config.tube_model_path or "").strip():
            self._load_tube_model(self.config.tube_model_path)

    # --------------------------------------------------
    # CAMERA MOTION ESTIMATION
    # --------------------------------------------------

    def _estimate_camera_motion(self, frame_bgr: np.ndarray, timestamp: float) -> Optional[Sequence[float]]:
        """Estimate global camera panning/zooming velocity using phase correlation.

        Returns [vx, vy] in pixels/second, or [0.0, 0.0] if estimation fails.
        These values are subtracted from track features in the risk engine
        so that a panning camera does not look like swimming/sinking.
        """
        try:
            h_img, w_img = frame_bgr.shape[:2]
            small_w, small_h = 320, 180
            gray = cv2.cvtColor(
                cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            ).astype(np.float32)

            if self._prev_motion_gray is None or self._prev_motion_time is None:
                self._prev_motion_gray = gray
                self._prev_motion_time = timestamp
                return [0.0, 0.0]

            dt = max(1e-3, timestamp - self._prev_motion_time)
            try:
                (dx, dy), response = cv2.phaseCorrelate(self._prev_motion_gray, gray)
                # Ignore weak correlation or tiny sub-pixel ripple drift (e.g. ocean waves
                # on a static camera) so we do not inject artificial vertical velocity.
                if response < 0.55 or math.hypot(dx, dy) < 2.0:
                    dx, dy = 0.0, 0.0
            except cv2.error:
                dx, dy = 0.0, 0.0

            self._prev_motion_gray = gray
            self._prev_motion_time = timestamp

            vx = float(dx) * (w_img / small_w) / dt
            vy = float(dy) * (h_img / small_h) / dt
            return [vx, vy]
        except Exception:
            return [0.0, 0.0]

    # --------------------------------------------------
    # MODEL
    # --------------------------------------------------

    def _load_model(self, model_path: str):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"D-FINE model not found: {model_path}"
            )

        if path.is_dir():
            import torch
            from transformers import AutoImageProcessor, DFineForObjectDetection

            self._hf_device = "cuda" if torch.cuda.is_available() else "cpu"
            self._hf_processor = AutoImageProcessor.from_pretrained(str(path))
            self._hf_model = (
                DFineForObjectDetection.from_pretrained(str(path))
                .to(self._hf_device)
                .eval()
            )
            self._id2label = {
                int(k): str(v) for k, v in self._hf_model.config.id2label.items()
            }
            person_ids = {
                i for i, name in self._id2label.items() if _is_person_label(name)
            }
            self._person_class_ids = person_ids or {0}
            self._platform_class_ids = {
                i for i, name in self._id2label.items() if _is_platform_label(name)
            }
            self._other_class_ids = {
                i for i in self._id2label if i not in self._person_class_ids
            }
            self._backend = "hf"
            print(
                f"[DetectionPipeline] D-FINE HF model loaded: {model_path} "
                f"(device={self._hf_device}, classes={self._id2label})"
            )
            return

        if not _ORT_AVAILABLE:
            print("[DetectionPipeline] WARNING: onnxruntime unavailable; cannot load ONNX.")
            return

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 0

        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            print("[DetectionPipeline] Using CUDA for inference.")
        else:
            providers = ["CPUExecutionProvider"]
            print("[DetectionPipeline] Using CPU for inference.")

        self._session = ort.InferenceSession(
            model_path, sess_options=opts, providers=providers
        )
        self._person_class_ids = {0}
        self._platform_class_ids = set(self._geofence.platform_class_ids)
        self._other_class_ids = set(self._geofence.platform_class_ids)
        self._backend = "onnx"
        print(f"[DetectionPipeline] D-FINE ONNX model loaded: {model_path}")

    def _resolve_model_path(self, model_path: str) -> Path:
        path = Path(model_path)
        if path.exists():
            return path
        candidate = Path(__file__).resolve().parent / model_path
        return candidate if candidate.exists() else path

    def _load_yolo_model(self, model_path: str):
        """Load the Ultralytics YOLO model used in the D-FINE ensemble.

        The ensemble is mandatory, so a missing/broken checkpoint is a hard
        error. A bare filename such as ``yolo11s.pt`` is handed to Ultralytics'
        resolver (which downloads the official weights if absent); an explicit
        local path must exist.
        """
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "ultralytics is required for the D-FINE + YOLO ensemble. "
                "Install it with: pip install ultralytics"
            ) from exc

        path = self._resolve_model_path(model_path)
        if not path.is_file():
            explicit = Path(model_path)
            is_bare_name = (
                not explicit.is_absolute()
                and explicit.parent == Path(".")
            )
            if not is_bare_name:
                raise FileNotFoundError(
                    f"YOLO model not found: {model_path}. Place the "
                    "checkpoint in the project root or set YOLO_MODEL to a "
                    "local checkpoint."
                )

        try:
            model = YOLO(str(path))
        except Exception as exc:
            raise FileNotFoundError(
                f"YOLO model could not be loaded: {model_path} ({exc}). "
                "Place best.pt in the project root or set YOLO_MODEL to "
                "a local checkpoint."
            ) from exc
        names = getattr(model, "names", {}) or {}
        if isinstance(names, (list, tuple)):
            names = {i: str(v) for i, v in enumerate(names)}
        else:
            names = {int(k): str(v) for k, v in dict(names).items()}
        self._yolo_names = names
        self._yolo_person_ids = {
            i for i, n in names.items()
            if _is_drowning_label(n) or _is_person_label(n)
        }
        self._yolo_drowning_ids = {
            i for i, n in names.items() if _is_drowning_label(n)
        }
        # COCO's platform ids are 8=boat, 37=surfboard. The pole profile
        # deliberately lists only [8] (surfboards/bodyboards are flotation
        # aids, not exclusion platforms), so keep that distinction for YOLO
        # models using the standard COCO names. Custom names (ship, vessel,
        # platform, ...) are always treated as platforms.
        coco_platform_ids = {"boat": 8, "surfboard": 37}
        allowed_geofence_ids = set(self._geofence.platform_class_ids)
        self._yolo_platform_ids = {
            i for i, n in names.items()
            if _is_platform_label(n)
            and (
                coco_platform_ids.get(n.strip().lower()) is None
                or coco_platform_ids[n.strip().lower()] in allowed_geofence_ids
            )
        }
        self._yolo_model = model
        print(
            f"[DetectionPipeline] YOLO model loaded: {path} "
            f"(person={sorted(self._yolo_person_ids)}, "
            f"drowning={sorted(self._yolo_drowning_ids)}, "
            f"platform={sorted(self._yolo_platform_ids)})"
        )

    def _load_tube_model(self, model_path: str):
        """Load the optional separate tube/flotation detector.

        The model is independent of the person/platform detectors so a small
        dedicated checkpoint can supply tube boxes without changing the main
        person/drowning model. It is only loaded when ``tube_model_path`` is
        configured. A configured but unreadable checkpoint, or one with no
        tube-like class names (``tube``, ``swim_tube``, ``flotation_device``,
        ``floatie``, ``swim ring``, ...), is a hard error rather than a
        silent no-op.
        """
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "ultralytics is required for the tube detector. "
                "Install it with: pip install ultralytics"
            ) from exc

        path = self._resolve_model_path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Tube detector model not found: {model_path}. Place the "
                "checkpoint in the project root/models or set TUBE_MODEL_PATH "
                "to a local checkpoint."
            )
        try:
            model = YOLO(str(path))
        except Exception as exc:
            raise FileNotFoundError(
                f"Tube detector model could not be loaded: {model_path} "
                f"({exc})."
            ) from exc
        names = getattr(model, "names", {}) or {}
        if isinstance(names, (list, tuple)):
            names = {i: str(v) for i, v in enumerate(names)}
        else:
            names = {int(k): str(v) for k, v in dict(names).items()}
        tube_ids = {
            i for i, n in names.items() if _is_tube_label(n)
        }
        if not tube_ids:
            raise ValueError(
                f"Tube detector model {model_path} has no flotation/tube "
                f"classes (found {names})."
            )
        self._tube_model = model
        self._tube_names = names
        self._tube_ids = tube_ids
        print(
            f"[DetectionPipeline] Tube detector loaded: {path} "
            f"(classes={sorted(tube_ids)}, names={names})"
        )

    def _persistent_platform_boxes(
        self, platform_boxes: List[Sequence[float]]
    ) -> List[List[float]]:
        """Keep only platform boxes sustained across consecutive frames.

        D-FINE occasionally emits a one-frame false boat / surfboard box. If
        that box overlapped a swimmer it would trigger the platform grace
        period and hide a genuine DROWNING/DISTRESS alert. Platform boxes are
        matched to the previous frame by IoU and become eligible only after
        ``platform_box_confirm_hits`` consecutive observations.
        """
        boxes = [
            [float(v) for v in box[:4]]
            for box in platform_boxes
            if box is not None and len(box) >= 4
        ]
        required = max(1, int(self.config.platform_box_confirm_hits))
        if required <= 1:
            self._platform_history = [
                {"box": box, "hits": required} for box in boxes
            ]
            return boxes

        previous = self._platform_history
        used: set = set()
        history: List[dict] = []
        confirmed: List[List[float]] = []
        for box in boxes:
            best_index = -1
            best_iou = 0.0
            for index, entry in enumerate(previous):
                if index in used:
                    continue
                iou = calculate_iou(box, entry["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_index = index
            if best_index >= 0 and best_iou >= 0.20:
                hits = int(previous[best_index].get("hits", 0)) + 1
                used.add(best_index)
            else:
                hits = 1
            history.append({"box": box, "hits": hits})
            if hits >= required:
                confirmed.append(box)
        self._platform_history = history
        return confirmed

    def _detect_tube_boxes(self, frame_bgr: np.ndarray) -> List[dict]:
        """Run the optional tube detector on the raw colour frame.

        Returns a list of ``{"box", "confidence", "tube_label", ...}`` dicts.
        The model is trained independently of the person/drowning weights; it
        contributes only tube context for guarded risk suppression.
        """
        if self._tube_model is None or not self._tube_ids:
            return []
        device = self.config.tube_device
        if not device:
            try:
                import torch
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        with self._tube_lock:
            results = self._tube_model.predict(
                source=frame_bgr,
                conf=float(self.config.tube_conf),
                imgsz=int(self.config.tube_imgsz),
                classes=sorted(self._tube_ids),
                iou=NMS_THRESHOLD,
                device=device,
                verbose=False,
            )
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        height, width = frame_bgr.shape[:2]
        detections: List[dict] = []
        for box in boxes:
            try:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                xyxy = [float(v) for v in box.xyxy[0].tolist()]
            except Exception:
                continue
            if cls_id not in self._tube_ids:
                continue
            x1 = max(0.0, min(float(width), xyxy[0]))
            y1 = max(0.0, min(float(height), xyxy[1]))
            x2 = max(0.0, min(float(width), xyxy[2]))
            y2 = max(0.0, min(float(height), xyxy[3]))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            name = self._tube_names.get(cls_id, str(cls_id))
            detections.append({
                "class_id": cls_id,
                "confidence": conf,
                "box": [x1, y1, x2, y2],
                "source": "tube",
                "tube_label": name,
            })
        return detections

    def _persistent_tube_boxes(
        self, tube_detections: List[dict]
    ) -> List[dict]:
        """Keep only tube boxes sustained across consecutive frames.

        Mirrors the platform confirmation logic: a one-frame false tube box
        cannot suppress a real drowning. Boxes are matched to the previous
        frame by IoU and become eligible only after ``tube_confirm_hits``
        consecutive observations.
        """
        items: List[dict] = []
        for det in tube_detections or []:
            if not isinstance(det, dict):
                continue
            box = det.get("box")
            if box is None or len(box) < 4:
                continue
            item = dict(det)
            item["box"] = [float(v) for v in box[:4]]
            items.append(item)

        required = max(1, int(self.config.tube_confirm_hits))
        if required <= 1:
            self._tube_history = [
                {"box": item["box"], "hits": required} for item in items
            ]
            return items

        previous = self._tube_history
        used: set = set()
        history: List[dict] = []
        confirmed: List[dict] = []
        for item in items:
            box = item["box"]
            best_index = -1
            best_iou = 0.0
            for index, entry in enumerate(previous):
                if index in used:
                    continue
                iou = calculate_iou(box, entry["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_index = index
            if best_index >= 0 and best_iou >= 0.20:
                hits = int(previous[best_index].get("hits", 0)) + 1
                used.add(best_index)
            else:
                hits = 1
            history.append({"box": box, "hits": hits})
            if hits >= required:
                confirmed.append(item)
        self._tube_history = history
        return confirmed

    def _tube_overlap(
        self,
        person_box: Sequence[float],
        tube_boxes: Sequence,
    ) -> float:
        """Maximum overlap coefficient between a person and confirmed tubes."""
        best = 0.0
        for tube in tube_boxes or []:
            box = tube.get("box") if isinstance(tube, dict) else tube
            if box is None or len(box) < 4:
                continue
            value = _box_overlap_coefficient(person_box, box)
            if value > best:
                best = value
        return float(best)

    def _update_tube_state(
        self,
        track_id: int,
        person_box: Sequence[float],
        confirmed_track: bool,
        tube_boxes: Sequence,
    ) -> Tuple[float, int, bool]:
        """Update per-track tube overlap persistence and return (overlap, hits, on_tube)."""
        overlap = self._tube_overlap(person_box, tube_boxes)
        min_overlap = max(0.0, float(self.config.tube_min_overlap))
        overlap_ok = overlap > 0.0 and overlap >= min_overlap
        if confirmed_track and overlap_ok:
            hits = int(self._tube_person_hits.get(track_id, 0)) + 1
        else:
            hits = 0
        self._tube_person_hits[track_id] = hits
        required = max(1, int(self.config.tube_overlap_hits))
        on_tube = bool(confirmed_track and overlap_ok and hits >= required)
        return overlap, hits, on_tube

    # --------------------------------------------------
    # MAIN ENTRY POINT
    # --------------------------------------------------

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        source_fps: float,
        force_underwater: Optional[bool] = None,
    ) -> List[dict]:
        timestamp = frame_index / max(source_fps, 1.0)

        # Estimate global camera motion once per frame so the risk engine can
        # distinguish a panning camera from a swimmer / sinking person.
        camera_motion = self._estimate_camera_motion(frame_bgr, timestamp)

        force = (
            self.config.force_underwater
            if force_underwater is None else bool(force_underwater)
        )

        # 1. Scene analysis + enhancement
        pre = self._preprocessor.process_detailed(
            frame_bgr, force_underwater=force
        )
        self._scene_type = pre.scene_type
        det_conf = pre.confidence_threshold
        if self.config.det_conf is not None:
            # ``conf`` overrides the per-scene threshold for every scene.
            # Raise it (e.g. 0.55) to suppress false persons; lower it to
            # recover recall on distant / low-contrast people.
            det_conf = float(self.config.det_conf)
        elif self._backend == "hf":
            det_conf = min(det_conf, 0.25)
        self._conf_threshold = det_conf

        if self.config.distance_adaptive:
            # ``det_conf`` is the near/short-distance threshold. Keep the far
            # threshold at or below it, then run the detector low enough that
            # small/far people are not discarded before the per-box filter.
            self._conf_far = min(float(self.config.conf_far), det_conf)
            det_floor = max(0.05, min(det_conf, self._conf_far) - 0.05)
        else:
            self._conf_far = det_conf
            det_floor = det_conf
        if self.config.use_yolo and self._yolo_model is not None:
            # The ensemble fuses raw D-FINE and YOLO boxes before applying the
            # final fixed/adaptive person threshold, so both members must run
            # at the same low detection floor (matching the measured merge).
            det_floor = min(det_floor, float(self.config.yolo_conf))

        curr_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self._classifier.begin_frame(timestamp, camera_motion=camera_motion)

        # 2. Water mask (uses the original frame, not the enhanced one)
        if self.config.enable_water_mask:
            water = self._water.analyse(frame_bgr, pre.scene_type)
        else:
            water = None

        # 3. Detection (persons from YOLO + floating-object/platform boxes
        #    from D-FINE for risk suppression and near-object gating).
        # The fine-tuned YOLO best.pt was trained on raw colour frames;
        # underwater dehazing / CLAHE can erase its detections, so it runs on
        # the original frame. D-FINE keeps the preprocessed frame it was
        # measured on. The legacy person-ensemble mode keeps both on the
        # preprocessed frame.
        yolo_frame = None
        if self.config.use_yolo and (
            not self.config.use_dfine or self.config.dfine_platform_only
        ):
            yolo_frame = frame_bgr
        detections, platform_boxes, other_boxes = self._detect_all(
            pre.frame, det_floor, pre.scene_type, yolo_frame=yolo_frame
        )
        platform_boxes = self._persistent_platform_boxes(platform_boxes)

        # Optional separate tube/flotation detector. Its confirmed boxes are
        # only context for guarded suppression of calm on-tube tracks; they do
        # not enter platform/geofence exclusion like boats or surfboards.
        tube_detections = self._detect_tube_boxes(frame_bgr)
        confirmed_tube_boxes = self._persistent_tube_boxes(tube_detections)

        # 4. Sonar fusion
        if (
            self.config.enable_sonar
            and pre.scene_type in ("sonar", "grayscale")
        ):
            sonar_dets = self._sonar.detect(
                pre.frame, confidence_threshold=det_conf
            )
            if sonar_dets:
                detections = fuse_detections(detections, sonar_dets)

        # 5. Tracking
        assignments = self._tracker.update(detections, timestamp)

        # 6. Pose scheduling: only the largest in-water tracks get MediaPipe
        pose_targets = self._select_pose_targets(
            detections, assignments, water, pre.scene_type
        )

        # 7. Classification
        results: List[dict] = []
        for idx, det in enumerate(detections):
            info = assignments[idx]
            track_id = int(info["track_id"])
            (
                tube_overlap,
                tube_hits,
                on_tube,
            ) = self._update_tube_state(
                track_id=track_id,
                person_box=det["box"],
                confirmed_track=bool(info.get("confirmed", False)),
                tube_boxes=confirmed_tube_boxes,
            )

            in_water_ratio = None
            if water is not None:
                in_water_ratio = water.in_water_ratio(det["box"])

            pose: Optional[PoseFeatures] = None
            analyze_pose = (
                self.config.enable_pose
                and idx in pose_targets
                and det.get("source") != "sonar"
            )

            if analyze_pose:
                pose = self._classifier.pose.analyze(
                    frame_bgr, det["box"], track_id, timestamp,
                    allow_cached=True,
                )

            box_motion = compute_box_motion(self._prev_gray, curr_gray, det["box"])
            near_obj = box_overlap_fraction(det["box"], other_boxes) > 0.30

            if self.config.classify_risk:
                clf = self._classifier.classify(
                    frame_bgr=frame_bgr,
                    track_info=info,
                    box=det["box"],
                    timestamp=timestamp,
                    in_water_ratio=in_water_ratio,
                    scene_type=pre.scene_type,
                    analyze_pose=False,
                    pose=pose,
                    camera_motion=camera_motion,
                    box_motion=box_motion,
                    near_object=near_obj,
                )
            else:
                # Pole/geofence-only profile: no pose, behaviour, or drowning
                # risk. Keep a neutral result so annotation and CSV output
                # still have the same shape.
                clf = ClassificationResult(
                    risk_level="NORMAL",
                    confidence=float(det["confidence"]),
                    score=0.0,
                    in_water=bool(
                        in_water_ratio is None or in_water_ratio >= 0.20
                    ),
                    water_ratio=in_water_ratio,
                )

            # Track-level observe-then-decide evidence.  Accumulate the
            # camera-compensated location history across the whole person
            # track: a tracked person who changes location is a swimmer, while
            # a person who stays at one location after the observation window
            # keeps the model's drowning/distress alert.
            swim_evidence = self._swim_confirmer.update(
                track_id=track_id,
                timestamp=timestamp,
                box=det["box"],
                camera_motion=camera_motion,
                body_angle_deg=(
                    float(pose.body_angle_deg) if pose is not None else None
                ),
                pose_visibility=(
                    float(pose.visibility_fraction)
                    if pose is not None else None
                ),
                limb_motion=(
                    float(pose.arm_motion) + float(pose.leg_motion)
                    if pose is not None else 0.0
                ),
            )
            acute_distress = _has_acute_drowning_cue(clf)
            swimming_override = bool(
                self.config.classify_risk
                and self.config.swimming_track_override
                and swim_evidence.location_moved
                and not acute_distress
            )

            # Direct `drowning` / `struggling` / `distress` class from a
            # custom-trained YOLO checkpoint (the stock COCO YOLO11s has none).
            # The raw per-frame score is EMA-smoothed per track. A confident
            # smoothed score can escalate the risk level only after it is
            # sustained across confirmed observations, has water context, and
            # (on surface scenes) agrees with the temporal risk model. Once
            # escalated, hysteresis keeps DROWNING while the smoothed score
            # stays above `yolo_drowning_exit_conf`. The label is still
            # recorded as a cue otherwise.
            yolo_drowning_score = float(
                det.get("drowning_score", 0.0) or 0.0
            )
            yolo_smoothed = 0.0
            if self.config.classify_risk:
                ema_alpha = float(self.config.yolo_drowning_ema_alpha)
                ema_alpha = min(1.0, max(0.05, ema_alpha))
                previous_ema = self._yolo_drowning_ema.get(track_id, 0.0)
                yolo_smoothed = (
                    ema_alpha * max(0.0, yolo_drowning_score)
                    + (1.0 - ema_alpha) * previous_ema
                )
                self._yolo_drowning_ema[track_id] = yolo_smoothed

                alert_conf = float(self.config.yolo_drowning_alert_conf)
                exit_conf = float(self.config.yolo_drowning_exit_conf)
                if exit_conf <= 0.0 or exit_conf > alert_conf:
                    exit_conf = alert_conf
                scenario = (pre.scene_type or "surface").lower()
                min_water = float(self.config.yolo_drowning_min_water_ratio)
                water_ok = (
                    scenario in ("underwater", "sonar")
                    or in_water_ratio is None
                    or float(in_water_ratio) >= min_water
                )
                confirmed = bool(info.get("confirmed", False))
                active = track_id in self._yolo_drowning_active
                if active and not (
                    confirmed and water_ok and yolo_smoothed >= exit_conf
                ):
                    self._yolo_drowning_active.discard(track_id)
                    self._yolo_drowning_hits[track_id] = 0
                    active = False

                if yolo_drowning_score > 0.0:
                    clf.cues = dict(clf.cues)
                    clf.cues["yolo_drowning"] = round(yolo_drowning_score, 3)
                    clf.cues["yolo_drowning_smoothed"] = round(
                        yolo_smoothed, 3
                    )
                    clf.reasons = list(clf.reasons)
                    yolo_label = det.get("yolo_label") or "drowning"
                    clf.reasons.append(
                        f"YOLO detector classified person as '{yolo_label}' "
                        f"(conf {yolo_drowning_score:.2f})"
                    )

                if swimming_override:
                    # A confirmed swimmer must not be escalated or kept as
                    # DROWNING by the per-frame YOLO class.  Keep the raw cue
                    # logged for transparency, clear escalation state, and
                    # withdraw any earlier false alarm on this track.
                    self._yolo_drowning_active.discard(track_id)
                    self._yolo_drowning_hits[track_id] = 0
                    self._withdraw_track_risk_alerts(track_id)
                    if yolo_drowning_score > 0.0:
                        clf.cues = dict(clf.cues)
                        clf.cues["swimming_track"] = 1.0
                        clf.reasons = list(clf.reasons)
                        clf.reasons.append(
                            "YOLO drowning cue overridden: tracked person "
                            f"changed location ({swim_evidence.reason})"
                        )
                else:
                    above_conf = alert_conf > 0.0 and yolo_smoothed >= alert_conf
                    if active and yolo_smoothed >= exit_conf:
                        hits = self._yolo_drowning_hits.get(track_id, 1)
                    elif above_conf and water_ok and confirmed:
                        hits = self._yolo_drowning_hits.get(track_id, 0) + 1
                    else:
                        hits = 0
                    self._yolo_drowning_hits[track_id] = hits

                    risk_corroborated = True
                    if scenario not in ("underwater", "sonar"):
                        min_risk = float(
                            self.config.yolo_drowning_min_risk_score
                        )
                        risk_corroborated = (
                            clf.risk_level in ("DISTRESS", "DROWNING")
                            or float(clf.score) >= min_risk
                        )

                    escalate = bool(
                        active
                        and confirmed
                        and water_ok
                        and yolo_smoothed >= exit_conf
                    )
                    if not escalate and (
                        above_conf
                        and water_ok
                        and confirmed
                        and hits >= max(
                            1, int(self.config.yolo_drowning_confirm_hits)
                        )
                        and risk_corroborated
                    ):
                        self._yolo_drowning_active.add(track_id)
                        escalate = True

                    if (
                        escalate
                        and RISK_PRIORITY.get(clf.risk_level, 0)
                        < RISK_PRIORITY["DROWNING"]
                    ):
                        clf.risk_level = "DROWNING"
                        clf.score = max(float(clf.score), yolo_smoothed)
                        clf.confidence = max(
                            float(clf.confidence), yolo_smoothed
                        )
                    elif (
                        not active
                        and above_conf
                        and water_ok
                        and not risk_corroborated
                        and yolo_drowning_score > 0.0
                    ):
                        clf.reasons.append(
                            "YOLO drowning cue needs risk-model corroboration"
                        )
                    elif (
                        not active
                        and above_conf
                        and not water_ok
                        and yolo_drowning_score > 0.0
                    ):
                        clf.reasons.append(
                            "YOLO drowning cue ignored: insufficient water context"
                        )

            # Geofence (rip-current) check runs for every person track.
            # Platform boxes (boats / ships / floating objects) are passed so
            # passengers are excluded from geofence alerts AND drowning
            # risk, even when the geofence itself is disabled.
            #
            # Pole profiles set crossing_confirm_hits=5 so a single-frame
            # flicker cannot create a crossing event. Shore profiles keep
            # the tracker's normal confirmation (3 hits) by default.
            consecutive_hits = int(info.get("consecutive_hits", 0))
            confirmed_for_geofence = (
                bool(info["confirmed"])
                and consecutive_hits >= max(
                    1, int(self.config.crossing_confirm_hits)
                )
            )
            geofence_state = self._geofence.update(
                track_id=track_id,
                timestamp=timestamp,
                box=det["box"],
                frame_width=frame_bgr.shape[1],
                frame_height=frame_bgr.shape[0],
                confirmed=confirmed_for_geofence,
                track_age=float(info.get("track_age", 0.0)),
                in_water_ratio=in_water_ratio,
                scene_type=pre.scene_type,
                platform_boxes=platform_boxes,
                water_mask=water,
            )

            # Anyone on a detected platform (boat / ship / surfboard) must not
            # be shown as DROWNING or DISTRESS, regardless of YOLO/pose cues.
            # Floating tubes are handled separately below with narrower gating.
            platform_suppressed = False
            if geofence_state.excluded:
                self._yolo_drowning_active.discard(track_id)
                self._yolo_drowning_hits[track_id] = 0
            if geofence_state.excluded and clf.risk_level in (
                "DROWNING", "DISTRESS"
            ):
                clf.reasons = list(clf.reasons)
                clf.reasons.append(
                    "Risk suppressed: "
                    + (
                        geofence_state.exclusion_reason
                        or "person is on a floating object"
                    )
                )
                clf.risk_level = "NORMAL"
                clf.score = 0.0
                platform_suppressed = True

            # Optional tube/flotation suppression is intentionally narrower
            # than platform suppression: persistent tube+person overlap plus
            # confirmed calm/upright posture and no active distress cue.
            tube_suppressed = False
            if (
                not platform_suppressed
                and on_tube
                and clf.risk_level in ("DROWNING", "DISTRESS")
            ):
                if _has_active_distress_cue(clf):
                    clf.reasons = list(clf.reasons)
                    clf.reasons.append(
                        "Tube suppression skipped: active distress cue"
                    )
                elif not _is_calm_on_tube(clf):
                    clf.reasons = list(clf.reasons)
                    clf.reasons.append(
                        "Tube suppression skipped: posture not confirmed calm"
                    )
                else:
                    self._yolo_drowning_active.discard(track_id)
                    self._yolo_drowning_hits[track_id] = 0
                    clf.reasons = list(clf.reasons)
                    clf.reasons.append(
                        "Risk suppressed: calm posture on detected flotation "
                        f"tube (overlap {tube_overlap:.2f})"
                    )
                    clf.risk_level = "NORMAL"
                    clf.score = 0.0
                    tube_suppressed = True

            # Track-level swimmer decision (only after location change was
            # actually observed).  A confirmed swimmer with no acute distress
            # cue is reported as swimming/NORMAL even if the frame-by-frame
            # risk model produced DROWNING or DISTRESS.
            swim_suppressed = False
            if swimming_override and not platform_suppressed and not tube_suppressed:
                clf.cues = dict(clf.cues)
                clf.cues["swimming_track"] = 1.0
                if clf.risk_level in ("DROWNING", "DISTRESS"):
                    self._yolo_drowning_active.discard(track_id)
                    self._yolo_drowning_hits[track_id] = 0
                    self._withdraw_track_risk_alerts(track_id)
                    clf.reasons = list(clf.reasons)
                    clf.reasons.append(
                        "Risk overridden: tracked person changed location "
                        f"({swim_evidence.reason})"
                    )
                    clf.risk_level = "NORMAL"
                    clf.score = 0.0
                    swim_suppressed = True

            # Observe-then-decide: while the track has not yet shown a
            # location change and the observation window is still running,
            # keep the model's DROWNING/DISTRESS judgement but defer the
            # alert.  Once movement is seen it becomes a swimmer (above);
            # if the window finishes without movement the alert fires.
            alert_pending = bool(
                self.config.classify_risk
                and self.config.swimming_track_override
                and clf.risk_level in ("DROWNING", "DISTRESS")
                and swim_evidence.movement_verdict == "observing"
                and not platform_suppressed
                and not tube_suppressed
            )
            if alert_pending:
                clf.reasons = list(clf.reasons)
                clf.reasons.append(
                    "Alert deferred: observing tracked person for location "
                    "change (moved -> swimmer, stayed -> drowning)"
                )

            # Count consecutive confirmed alert-worthy observations. A risk
            # alert (and its snapshot) needs `alert_confirm_hits` of them, so
            # a one-frame spike never alerts. Only advance the level
            # transition once that evidence requirement is met and the
            # observation decision is no longer pending.
            alert_level = clf.risk_level in ("DROWNING", "DISTRESS")
            if info.get("confirmed", False) and alert_level:
                alert_hits = self._alert_hits.get(track_id, 0) + 1
            else:
                alert_hits = 0
            self._alert_hits[track_id] = alert_hits
            required_alert_hits = max(1, int(self.config.alert_confirm_hits))
            alert_ready = (
                bool(info.get("confirmed", False))
                and not alert_pending
                and (not alert_level or alert_hits >= required_alert_hits)
            )

            # Upward level transition = event (used by the alert log).
            # Only confirmed observations advance the transition state; a
            # track that first reaches DROWNING while unconfirmed must still
            # register an event on its first confirmed observation.
            previous = self._last_levels.get(track_id, "UNKNOWN")
            risk_event = (
                not alert_pending
                and RISK_PRIORITY.get(clf.risk_level, 0)
                > RISK_PRIORITY.get(previous, 0)
            )
            if alert_ready:
                self._last_levels[track_id] = clf.risk_level

            # A pole camera's only event is a geofence crossing. A shore
            # camera also emits risk-level transitions (DISTRESS/DROWNING).
            event = (
                bool(geofence_state.event)
                if self.config.camera_role == "pole"
                else bool(risk_event)
            )

            raw_yolo_label = str(det.get("yolo_label") or "").strip()
            if swimming_override:
                activity_label = "swimming"
            elif clf.risk_level == "DROWNING":
                activity_label = "drowning"
            elif clf.risk_level == "DISTRESS":
                activity_label = "distress"
            elif "swim" in raw_yolo_label.lower():
                activity_label = "swimming"
            elif _is_drowning_label(raw_yolo_label):
                activity_label = "drowning"
            else:
                activity_label = ""

            entry = {
                "track_id": track_id,
                "risk_level": clf.risk_level,
                "alert_level": (
                    "GEOFENCE" if geofence_state.breached else clf.risk_level
                ),
                "confidence": round(clf.confidence, 3),
                "score": round(clf.score, 3),
                "detection_confidence": round(det["confidence"], 3),
                "box": det["box"],
                "reasons": clf.reasons,
                "color": RISK_COLORS.get(clf.risk_level, RISK_COLORS["UNKNOWN"]),
                "movement_status": info["movement_status"],
                "speed": round(info["speed"], 2),
                "stationary_duration": round(info["stationary_duration"], 2),
                "sudden_movement": info["sudden_movement"],
                "confirmed": info["confirmed"],
                "camera_role": self.config.camera_role,
                "consecutive_hits": consecutive_hits,
                "track_age": round(info.get("track_age", 0.0), 2),
                "body_angle_deg": round(clf.body_angle_deg, 1),
                "pose_visibility": round(clf.pose_visibility_fraction, 2),
                "arm_asymmetry": round(clf.arm_asymmetry_ratio, 2),
                "head_below_hip": clf.head_below_hip,
                "in_water": clf.in_water,
                "water_ratio": (
                    round(in_water_ratio, 3)
                    if in_water_ratio is not None else None
                ),
                "cues": {k: round(v, 3) for k, v in clf.cues.items()},
                "features": dict(clf.features),
                "scene_type": pre.scene_type,
                "source": det.get("source", "dfine"),
                "detection_models": det.get(
                    "fused_sources", det.get("source", "dfine")
                ),
                "yolo_label": det.get("yolo_label", ""),
                "yolo_label_raw": raw_yolo_label,
                "activity_label": activity_label,
                "swimming_track": bool(swim_evidence.swimming),
                "swimming_override": bool(swimming_override),
                "swimming_suppressed": bool(swim_suppressed),
                "swimming_evidence": swim_evidence.as_dict(),
                "location_moved": bool(swim_evidence.location_moved),
                "movement_verdict": swim_evidence.movement_verdict,
                "alert_pending": bool(alert_pending),
                "alert_deferred": bool(alert_pending),
                "yolo_drowning_score": round(
                    float(det.get("drowning_score", 0.0) or 0.0), 3
                ),
                "yolo_drowning_smoothed": round(yolo_smoothed, 3),
                "alert_hits": alert_hits,
                "behavior_label": clf.behavior_label,
                "temporal_score": (
                    round(clf.temporal_score, 3)
                    if clf.temporal_score is not None else None
                ),
                "near_object": bool(near_obj),
                "event": bool(event),
                "geofence_breach": bool(geofence_state.breached),
                "geofence_event": bool(geofence_state.event),
                "geofence_zone": geofence_state.zone,
                "geofence_reason": geofence_state.reason,
                "on_platform": bool(geofence_state.excluded),
                "platform_suppressed": bool(platform_suppressed),
                "platform_reason": (
                    geofence_state.exclusion_reason
                    if geofence_state.excluded else None
                ),
                "on_tube": bool(on_tube),
                "tube_overlap": round(float(tube_overlap), 3),
                "tube_suppressed": bool(tube_suppressed),
                "timestamp": round(timestamp, 3),
                "frame_index": frame_index,
            }

            self._maybe_record_alert(entry, timestamp)
            results.append(entry)

        # Forget state for tracks that the tracker dropped.
        self._prev_gray = curr_gray
        self._prune_state()

        return results

    # --------------------------------------------------
    # POSE TARGET SELECTION
    # --------------------------------------------------

    def _select_pose_targets(
        self,
        detections: List[dict],
        assignments: Dict[int, dict],
        water,
        scene_type: str,
    ) -> set:
        if not self._classifier.pose.available:
            return set()

        # Match the size floor used by PoseAnalyzer.  With crop
        # super-resolution enabled, PoseAnalyzer accepts smaller distant
        # people (down to the SR min_box); keep target selection in sync so
        # those boxes are not rejected before they reach the SR/pose step.
        min_h, min_w = 44.0, 18.0
        sr = getattr(self._classifier, "superres", None)
        if sr is not None and getattr(sr, "available", False):
            min_h = max(16.0, float(getattr(sr, "min_box", 24.0)))
            min_w = max(10.0, min_h * 0.5)

        candidates = []
        for idx, det in enumerate(detections):
            box = det["box"]
            h = box[3] - box[1]
            w = box[2] - box[0]
            if h < min_h or w < min_w:
                continue
            if det.get("source") == "sonar":
                continue

            ratio = None
            if water is not None:
                ratio = water.in_water_ratio(box)

            if scene_type in ("underwater", "sonar"):
                in_water = True
            elif ratio is not None:
                in_water = ratio >= 0.20
            else:
                in_water = True  # unknown scene: do not exclude

            if not in_water:
                continue
            candidates.append((h * w, idx))

        candidates.sort(reverse=True)
        return {idx for _, idx in candidates[: self.config.max_pose_tracks]}

    # --------------------------------------------------
    # ALERTS
    # --------------------------------------------------

    def _withdraw_track_risk_alerts(self, track_id: int):
        """Remove already-recorded risk alerts for a track confirmed swimmer."""
        track_id = int(track_id)
        with self._alert_lock:
            self.alerts[:] = [
                alert for alert in self.alerts
                if not (
                    int(alert.get("track_id", -1)) == track_id
                    and alert.get("alert_type", "RISK") == "RISK"
                )
            ]

    def _maybe_record_alert(self, entry: dict, timestamp: float):
        """Record risk and geofence alerts independently.

        A swimmer can cross the geofence and later start drowning; both
        events matter, so neither alert type should suppress the other.
        """
        if not entry["confirmed"]:
            return
        if entry.get("alert_pending"):
            # Observe-then-decide: keep the DROWNING/DISTRESS judgement but
            # wait for the track-level location verdict before alerting.
            return

        track_id = entry["track_id"]
        pending = []  # (kind, reasons, zone)

        # Geofence is edge-triggered: one alert per crossing.  The
        # annotation keeps showing the breach until it clears.
        if entry.get("geofence_breach") and entry.get("geofence_event"):
            pending.append((
                "GEOFENCE",
                entry.get("geofence_reason") or "Geofence breach",
                entry.get("geofence_zone"),
            ))

        # Drowning / distress use the existing event + cooldown rule.
        # Pole profiles disable this: they only emit geofence crossings.
        # The alert requires enough consecutive confirmed alert-worthy
        # observations (see process_frame) so single-frame spikes stay quiet.
        required_alert_hits = max(1, int(self.config.alert_confirm_hits))
        alert_hits = int(entry.get("alert_hits", required_alert_hits))
        if (
            self.config.drowning_alerts
            and entry["risk_level"] in ("DROWNING", "DISTRESS")
            and alert_hits >= required_alert_hits
        ):
            kind = entry["risk_level"]
            key = (track_id, kind)
            with self._alert_lock:
                last = self._last_alert_time.get(key, -1e9)
                allow = bool(entry["event"]) or (
                    timestamp - last >= self.config.alert_cooldown
                )
                if allow:
                    self._last_alert_time[key] = timestamp
            if allow:
                pending.append((
                    kind,
                    "; ".join(entry["reasons"][:4]),
                    None,
                ))

        if not pending:
            return

        with self._alert_lock:
            for kind, reasons, zone in pending:
                self.alerts.append({
                    "timestamp": entry["timestamp"],
                    "frame": entry["frame_index"],
                    "track_id": track_id,
                    "risk_level": kind,
                    "alert_type": kind,
                    "geofence_zone": zone,
                    "confidence": entry["confidence"],
                    "score": entry["score"],
                    "in_water": entry["in_water"],
                    "reasons": reasons,
                })

    # --------------------------------------------------
    # DETECTION
    # --------------------------------------------------

    def _tile_size(self, width: int, height: int) -> Tuple[int, int]:
        key = (width, height)
        if key in self._tile_cache:
            return self._tile_cache[key]

        if self.config.tile_w and self.config.tile_h:
            size = (self.config.tile_w, self.config.tile_h)
        elif width <= 1920:
            size = (800, 640)
        elif width <= 3000:
            size = (1120, 800)
        else:
            size = (1280, 960)

        size = (min(size[0], width), min(size[1], height))
        self._tile_cache[key] = size
        return size

    def _detect(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float,
        scene_type: str = "surface",
    ) -> Tuple[List[dict], List[dict]]:
        """Run tiled D-FINE inference.

        Returns ``(person_detections, platform_boxes)``.  Platform boxes are
        boats / surfboards / jetskis and are used only to exclude passengers
        from geofence alerts; they are never tracked or classified as people.
        """
        persons, platforms, _ = self._detect_all(
            frame_bgr, confidence_threshold, scene_type
        )
        return persons, platforms

    def _run_dfine(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float,
    ) -> Tuple[List[dict], List[dict], List[dict]]:
        if self._backend == "hf":
            return self._detect_hf(frame_bgr, confidence_threshold)
        if self._backend == "onnx":
            return self._detect_onnx(frame_bgr, confidence_threshold)
        return [], [], []

    def _canonical_person_class_id(self) -> int:
        return min(self._person_class_ids) if self._person_class_ids else 0

    def _detect_yolo(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float,
    ) -> Tuple[List[dict], List[dict]]:
        """Run the YOLO ensemble member on the full frame.

        Returns ``(person_detections, platform_detections)``. Person boxes use
        source ``yolo``; custom classes containing "drown"/"struggl"/"distress"
        carry ``drowning_score`` so the pipeline can raise the risk directly.
        """
        if self._yolo_model is None:
            return [], []
        class_ids = sorted(self._yolo_person_ids | self._yolo_platform_ids)
        if not class_ids:
            return [], []

        height, width = frame_bgr.shape[:2]
        device = self.config.yolo_device
        if not device:
            try:
                import torch
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"

        with self._yolo_lock:
            results = self._yolo_model.predict(
                source=frame_bgr,
                conf=float(self.config.yolo_conf),
                imgsz=int(self.config.yolo_imgsz),
                classes=class_ids,
                iou=NMS_THRESHOLD,
                device=device,
                verbose=False,
            )
        if not results:
            return [], []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return [], []

        persons: List[dict] = []
        platforms: List[dict] = []
        for box in boxes:
            try:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                xyxy = [float(v) for v in box.xyxy[0].tolist()]
            except Exception:
                continue
            x1 = max(0.0, min(float(width), xyxy[0]))
            y1 = max(0.0, min(float(height), xyxy[1]))
            x2 = max(0.0, min(float(width), xyxy[2]))
            y2 = max(0.0, min(float(height), xyxy[3]))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            name = self._yolo_names.get(cls_id, str(cls_id))
            if cls_id in self._yolo_platform_ids:
                platforms.append({
                    "class_id": cls_id,
                    "confidence": conf,
                    "box": [x1, y1, x2, y2],
                    "source": "yolo",
                    "yolo_label": name,
                })
            elif cls_id in self._yolo_person_ids:
                is_drowning = cls_id in self._yolo_drowning_ids
                persons.append({
                    "class_id": cls_id,
                    "confidence": conf,
                    "box": [x1, y1, x2, y2],
                    "source": "yolo",
                    "yolo_label": name,
                    "drowning_score": conf if is_drowning else 0.0,
                })
        return persons, platforms

    def _filter_persons(
        self,
        persons: List[dict],
        frame_height: int,
        confidence_threshold: Optional[float] = None,
    ) -> List[dict]:
        """Apply the configured per-box person threshold.

        Adaptive mode uses box-height thresholds; fixed mode uses
        ``confidence_threshold`` (default: the current frame threshold set by
        ``process_frame``). The raw detection floor used before the ensemble
        merge is deliberately lower than this final threshold.
        """
        if self.config.distance_adaptive:
            return self._apply_distance_threshold(persons, frame_height)
        threshold = float(
            self._conf_threshold
            if confidence_threshold is None else confidence_threshold
        )
        return [
            d for d in persons
            if float(d.get("confidence", 0.0)) >= threshold
        ]

    def _merge_person_detections(
        self,
        dfine_persons: List[dict],
        yolo_persons: List[dict],
        frame_height: int,
    ) -> List[dict]:
        """Agreement-probability fusion of D-FINE and YOLO person boxes.

        Matched pairs (IoU >= 0.5) get confidence ``1-(1-sd)(1-sy)`` and a
        confidence-weighted box. Unmatched YOLO boxes are kept at 0.8x score
        (1.0x for a direct YOLO ``drowning`` class). The result is NMS'd, then
        filtered with the same fixed/adaptive threshold as D-FINE alone.
        """
        if not yolo_persons:
            return self._filter_persons(
                [dict(d) for d in dfine_persons], frame_height
            )
        used_df: set = set()
        matched: List[dict] = []
        yolo_only: List[dict] = []
        for yd in yolo_persons:
            best_iou, best_j = 0.0, -1
            for j, dd in enumerate(dfine_persons):
                if j in used_df:
                    continue
                value = calculate_iou(yd["box"], dd["box"])
                if value > best_iou:
                    best_iou, best_j = value, j
            if best_j >= 0 and best_iou >= NMS_THRESHOLD:
                used_df.add(best_j)
                dd = dfine_persons[best_j]
                sd = float(dd.get("confidence", 0.0))
                sy = float(yd.get("confidence", 0.0))
                wd = sd / max(1e-9, sd + sy)
                box = [
                    wd * float(dd["box"][k]) + (1.0 - wd) * float(yd["box"][k])
                    for k in range(4)
                ]
                item = dict(dd)
                item["box"] = box
                item["confidence"] = 1.0 - (1.0 - sd) * (1.0 - sy)
                # Keep D-FINE's source name so existing UI/tests stay stable.
                item["source"] = dd.get("source", "dfine")
                item["fused_sources"] = f"{item['source']}+yolo"
                item["yolo_label"] = yd.get("yolo_label", "")
                item["drowning_score"] = float(
                    yd.get("drowning_score", 0.0) or 0.0
                )
                matched.append(item)
            else:
                yolo_only.append(yd)

        merged = matched + [
            dict(dd) for j, dd in enumerate(dfine_persons) if j not in used_df
        ]
        canonical_id = self._canonical_person_class_id()
        for yd in yolo_only:
            score = float(yd.get("confidence", 0.0))
            drown_score = float(yd.get("drowning_score", 0.0) or 0.0)
            item = dict(yd)
            item["class_id"] = canonical_id
            item["confidence"] = score * (1.0 if drown_score > 0.0 else 0.8)
            item["source"] = "yolo"
            item["fused_sources"] = "yolo"
            item["yolo_label"] = yd.get("yolo_label", "")
            item["drowning_score"] = drown_score
            merged.append(item)

        # Plain class-agnostic person NMS (matches the measured ensemble).
        merged.sort(key=lambda d: float(d["confidence"]), reverse=True)
        kept: List[dict] = []
        for det in merged:
            if all(
                calculate_iou(det["box"], other["box"]) < NMS_THRESHOLD
                for other in kept
            ):
                kept.append(det)
        return self._filter_persons(kept, frame_height)

    def _merge_platform_boxes(
        self,
        dfine_boxes: List[Sequence[float]],
        yolo_platforms: List[dict],
        confidence_threshold: float,
    ) -> List[List[float]]:
        merged = [[float(v) for v in box] for box in dfine_boxes]
        candidates = [
            p for p in yolo_platforms
            if float(p.get("confidence", 0.0)) >= float(confidence_threshold)
        ]
        candidates.sort(
            key=lambda p: float(p.get("confidence", 0.0)), reverse=True
        )
        for platform in candidates:
            box = [float(v) for v in platform["box"]]
            if not any(
                calculate_iou(box, existing) >= NMS_THRESHOLD
                for existing in merged
            ):
                merged.append(box)
        return merged

    def _standalone_yolo_persons(
        self,
        yolo_persons: List[dict],
        frame_height: int,
    ) -> List[dict]:
        """Normalise standalone YOLO person/drowning detections.

        Both ``drowning`` and ``swimming`` (or COCO ``person``) boxes are
        mapped to canonical person tracks; ``drowning`` keeps its direct
        ``drowning_score``. Confidence is left as emitted by the checkpoint
        (no ensemble x0.8 down-weighting) and filtered with the configured
        fixed/adaptive person threshold.
        """
        canonical_id = self._canonical_person_class_id()
        items: List[dict] = []
        for yd in yolo_persons:
            item = dict(yd)
            item["class_id"] = canonical_id
            item["source"] = yd.get("source", "yolo")
            item["fused_sources"] = "yolo"
            item["yolo_label"] = yd.get("yolo_label", "")
            item["drowning_score"] = float(
                yd.get("drowning_score", 0.0) or 0.0
            )
            items.append(item)
        return self._filter_persons(items, frame_height)

    def _detect_all(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float,
        scene_type: str = "surface",
        yolo_frame: Optional[np.ndarray] = None,
    ) -> Tuple[List[dict], List[dict], List[dict]]:
        """Run the configured detector(s) and return ``(persons, platforms, others)``.

        ``frame_bgr`` is the D-FINE input (preprocessed frame). ``yolo_frame``
        optionally supplies the raw frame for YOLO-only / hybrid platform
        modes; legacy ensemble and D-FINE-only keep using ``frame_bgr``.
        """
        use_yolo = bool(self.config.use_yolo and self._yolo_model is not None)
        use_dfine = bool(
            self.config.use_dfine and self._backend in ("hf", "onnx")
        )
        y_frame = frame_bgr if yolo_frame is None else yolo_frame

        def _with_platform_context(others: List[Sequence[float]], platforms: List[Sequence[float]]):
            merged_others = list(others)
            if self._classifier.drowning_package is not None:
                for box in platforms:
                    if not any(
                        calculate_iou(box, existing) >= NMS_THRESHOLD
                        for existing in merged_others
                    ):
                        merged_others.append(box)
            return merged_others

        # YOLO-only mode.
        if use_yolo and not use_dfine:
            yolo_persons, yolo_platforms = self._detect_yolo(
                y_frame, confidence_threshold
            )
            persons = self._standalone_yolo_persons(
                yolo_persons, y_frame.shape[0]
            )
            platforms = self._merge_platform_boxes(
                [], yolo_platforms, confidence_threshold
            )
            return persons, platforms, _with_platform_context([], platforms)

        # D-FINE-only mode (legacy / optional).
        if use_dfine and not use_yolo:
            persons, platforms, others = self._run_dfine(
                frame_bgr, confidence_threshold
            )
            persons = self._filter_persons(persons, frame_bgr.shape[0])
            return persons, platforms, others

        if not use_yolo and not use_dfine:
            return [], [], []

        # Hybrid default: YOLO supplies person/drowning boxes; D-FINE runs in
        # platform-only mode for boats / ships / floating tubes. D-FINE person
        # detections are intentionally ignored.
        if self.config.dfine_platform_only:
            platform_threshold = max(
                float(confidence_threshold),
                float(self.config.dfine_platform_conf),
            )
            yolo_future = self._detect_pool.submit(
                self._detect_yolo, y_frame, confidence_threshold
            )
            dfine_future = self._detect_pool.submit(
                self._run_dfine, frame_bgr, platform_threshold
            )
            yolo_persons, yolo_platforms = yolo_future.result()
            _, dfine_platforms, dfine_others = dfine_future.result()
            persons = self._standalone_yolo_persons(
                yolo_persons, y_frame.shape[0]
            )
            platforms = self._merge_platform_boxes(
                dfine_platforms, yolo_platforms, platform_threshold
            )
            return (
                persons,
                platforms,
                _with_platform_context(dfine_others, platforms),
            )

        # Legacy D-FINE + YOLO person ensemble.
        dfine_future = self._detect_pool.submit(
            self._run_dfine, frame_bgr, confidence_threshold
        )
        yolo_future = self._detect_pool.submit(
            self._detect_yolo, y_frame, confidence_threshold
        )
        dfine_persons, dfine_platforms, dfine_others = dfine_future.result()
        yolo_persons, yolo_platforms = yolo_future.result()

        persons = self._merge_person_detections(
            dfine_persons, yolo_persons, frame_bgr.shape[0],
        )
        platforms = self._merge_platform_boxes(
            dfine_platforms, yolo_platforms, confidence_threshold
        )
        return (
            persons,
            platforms,
            _with_platform_context(dfine_others, platforms),
        )

    def _apply_distance_threshold(
        self, persons: List[dict], frame_height: int
    ) -> List[dict]:
        """Keep each person only if it clears its size-based threshold."""
        kept: List[dict] = []
        for det in persons:
            box = det.get("box") or (0, 0, 0, 0)
            box_h = float(box[3]) - float(box[1])
            threshold = distance_confidence_threshold(
                box_height=box_h,
                frame_height=float(frame_height),
                near_conf=self._conf_threshold,
                far_conf=self._conf_far,
                far_ratio=self.config.far_box_ratio,
                near_ratio=self.config.near_box_ratio,
            )
            if float(det.get("confidence", 0.0)) >= threshold:
                kept.append(det)
        return kept

    def _active_keep_classes(self) -> Tuple[set, set, set]:
        platform_classes = set()
        # Platform boxes are needed for passenger risk suppression even when
        # the geofence itself is disabled (e.g. shore cameras).
        if self._geofence.exclude_platforms:
            platform_classes = set(self._platform_class_ids)
        other_classes = (
            set(self._other_class_ids)
            if self._classifier.drowning_package is not None
            else set()
        )
        keep_classes = set(self._person_class_ids) | platform_classes | other_classes
        return keep_classes, platform_classes, other_classes

    def _detect_hf(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float,
    ) -> Tuple[List[dict], List[dict], List[dict]]:
        if self._hf_model is None or self._hf_processor is None:
            return [], [], []

        import torch

        keep_classes, platform_classes, other_classes = self._active_keep_classes()

        height, width = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[..., ::-1])

        tile_w, tile_h = self._tile_size(width, height)
        xs = tile_positions(width, tile_w, self.config.overlap)
        ys = tile_positions(height, tile_h, self.config.overlap)

        tiles = []
        for y in ys:
            for x in xs:
                tile = np.ascontiguousarray(
                    rgb[y: min(y + tile_h, height), x: min(x + tile_w, width)]
                )
                if tile.size == 0:
                    continue
                tiles.append((tile, x, y, tile.shape[1], tile.shape[0]))

        if not tiles:
            return [], [], []

        detections: List[dict] = []
        batch_size = max(1, self.config.batch_size)

        for start in range(0, len(tiles), batch_size):
            batch = tiles[start:start + batch_size]
            batch_imgs = [item[0] for item in batch]
            target_sizes = [(item[4], item[3]) for item in batch]

            inp = self._hf_processor(
                images=batch_imgs, return_tensors="pt"
            ).to(self._hf_device)
            with self._session_lock, torch.no_grad():
                outputs = self._hf_model(pixel_values=inp["pixel_values"])
            results = self._hf_processor.post_process_object_detection(
                outputs, threshold=confidence_threshold, target_sizes=target_sizes
            )

            for (_, tile_x, tile_y, _, _), res in zip(batch, results):
                boxes = res["boxes"].cpu().numpy()
                scores = res["scores"].cpu().numpy()
                labels = res["labels"].cpu().numpy()
                for label, box, score in zip(labels, boxes, scores):
                    class_id = int(label)
                    conf = float(score)
                    if class_id not in keep_classes or conf < confidence_threshold:
                        continue
                    self._append_box(
                        detections, box, conf, 1.0, 0, 0,
                        tile_x, tile_y, width, height, source="dfine_swimmer",
                        class_id=class_id,
                    )

            if self.config.tta:
                flipped_imgs = [np.ascontiguousarray(img[:, ::-1, :]) for img in batch_imgs]
                inp_f = self._hf_processor(
                    images=flipped_imgs, return_tensors="pt"
                ).to(self._hf_device)
                with self._session_lock, torch.no_grad():
                    outputs_f = self._hf_model(pixel_values=inp_f["pixel_values"])
                results_f = self._hf_processor.post_process_object_detection(
                    outputs_f, threshold=confidence_threshold, target_sizes=target_sizes
                )
                for (_, tile_x, tile_y, tw, _), res in zip(batch, results_f):
                    boxes = res["boxes"].cpu().numpy()
                    scores = res["scores"].cpu().numpy()
                    labels = res["labels"].cpu().numpy()
                    for label, box, score in zip(labels, boxes, scores):
                        class_id = int(label)
                        conf = float(score) * 0.98
                        if class_id not in keep_classes or conf < confidence_threshold:
                            continue
                        box_unflipped = [
                            tw - float(box[2]), float(box[1]),
                            tw - float(box[0]), float(box[3]),
                        ]
                        self._append_box(
                            detections, box_unflipped, conf, 1.0, 0, 0,
                            tile_x, tile_y, width, height,
                            source="dfine_swimmer_tta", class_id=class_id,
                        )

        kept = nms(detections)
        persons = [d for d in kept if d["class_id"] in self._person_class_ids]
        platforms = [d for d in kept if d["class_id"] in platform_classes]
        others = [d for d in kept if d["class_id"] in other_classes]
        return persons, [d["box"] for d in platforms], [d["box"] for d in others]

    def _detect_onnx(
        self,
        frame_bgr: np.ndarray,
        confidence_threshold: float,
    ) -> Tuple[List[dict], List[dict], List[dict]]:
        if self._session is None:
            return [], [], []

        keep_classes, platform_classes, other_classes = self._active_keep_classes()

        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        tile_w, tile_h = self._tile_size(width, height)
        xs = tile_positions(width, tile_w, self.config.overlap)
        ys = tile_positions(height, tile_h, self.config.overlap)

        tiles = []
        for y in ys:
            for x in xs:
                tile = rgb[y: min(y + tile_h, height), x: min(x + tile_w, width)]
                if tile.size == 0:
                    continue
                data, ratio, pad_w, pad_h = prepare_tile(tile)
                tiles.append((data, ratio, pad_w, pad_h, x, y))

        if not tiles:
            return [], [], []

        detections: List[dict] = []
        batch_size = max(1, self.config.batch_size)

        for start in range(0, len(tiles), batch_size):
            batch = tiles[start:start + batch_size]
            images = np.stack([item[0] for item in batch], axis=0)
            sizes = np.tile(
                np.array([[INPUT_SIZE, INPUT_SIZE]], dtype=np.int64),
                (len(batch), 1),
            )

            with self._session_lock:
                labels, boxes, scores = self._session.run(
                    None,
                    {"images": images, "orig_target_sizes": sizes},
                )

            for b, (_, ratio, pad_w, pad_h, tile_x, tile_y) in enumerate(batch):
                for label, box, score in zip(labels[b], boxes[b], scores[b]):
                    conf = float(score)
                    class_id = int(label)
                    if class_id not in keep_classes or conf < confidence_threshold:
                        continue
                    self._append_box(
                        detections, box, conf, ratio, pad_w, pad_h,
                        tile_x, tile_y, width, height, source="dfine",
                        class_id=class_id,
                    )

            # Test-time augmentation (horizontal flip) in the same batch.
            if self.config.tta:
                flipped = np.ascontiguousarray(images[:, :, :, ::-1])
                with self._session_lock:
                    labels_f, boxes_f, scores_f = self._session.run(
                        None,
                        {"images": flipped, "orig_target_sizes": sizes},
                    )
                for b, (_, ratio, pad_w, pad_h, tile_x, tile_y) in enumerate(batch):
                    for label, box, score in zip(
                        labels_f[b], boxes_f[b], scores_f[b]
                    ):
                        conf = float(score) * 0.98
                        class_id = int(label)
                        if class_id not in keep_classes or conf < confidence_threshold:
                            continue
                        # Undo the horizontal flip in the letterboxed space.
                        x1 = INPUT_SIZE - float(box[2])
                        x2 = INPUT_SIZE - float(box[0])
                        box_unflipped = [x1, box[1], x2, box[3]]
                        self._append_box(
                            detections, box_unflipped, conf, ratio,
                            pad_w, pad_h, tile_x, tile_y, width, height,
                            source="dfine_tta", class_id=class_id,
                        )

        # A close person can span a tile boundary and produce two side-by-side
        # fragments. Run one whole-frame pass when that happens so the tiled
        # boxes can be replaced by a single enclosing person box. The pass is
        # skipped for frames without large tile detections, so distant-small-
        # person recall is unchanged and the extra inference is not paid there.
        if len(tiles) > 1:
            large_fragments = [
                d for d in detections
                if d["class_id"] in self._person_class_ids
                and (d["box"][3] - d["box"][1]) >= 0.20 * height
            ]
            if len(large_fragments) >= 2:
                full_data, full_ratio, full_pad_w, full_pad_h = prepare_tile(rgb)
                full_images = np.expand_dims(full_data, axis=0)
                full_sizes = np.array(
                    [[INPUT_SIZE, INPUT_SIZE]], dtype=np.int64
                )
                with self._session_lock:
                    labels_full, boxes_full, scores_full = self._session.run(
                        None,
                        {
                            "images": full_images,
                            "orig_target_sizes": full_sizes,
                        },
                    )
                for label, box, score in zip(
                    labels_full[0], boxes_full[0], scores_full[0]
                ):
                    conf = float(score)
                    class_id = int(label)
                    if (
                        class_id not in self._person_class_ids
                        or conf < confidence_threshold
                    ):
                        continue
                    self._append_box(
                        detections, box, conf, full_ratio,
                        full_pad_w, full_pad_h, 0, 0, width, height,
                        source="dfine_full", class_id=class_id,
                        full_frame=True,
                    )
                detections = consolidate_tile_fragments(
                    detections, height
                )

        kept = nms(detections)
        persons = [d for d in kept if d["class_id"] in self._person_class_ids]
        platforms = [d for d in kept if d["class_id"] in platform_classes]
        others = [d for d in kept if d["class_id"] in other_classes]
        return persons, [d["box"] for d in platforms], [d["box"] for d in others]

    def _append_box(
        self,
        detections: List[dict],
        box,
        confidence: float,
        ratio: float,
        pad_w: int,
        pad_h: int,
        tile_x: int,
        tile_y: int,
        width: int,
        height: int,
        source: str,
        class_id: int = 0,
        full_frame: bool = False,
    ):
        x1 = max(0.0, min(width, (float(box[0]) - pad_w) / ratio + tile_x))
        y1 = max(0.0, min(height, (float(box[1]) - pad_h) / ratio + tile_y))
        x2 = max(0.0, min(width, (float(box[2]) - pad_w) / ratio + tile_x))
        y2 = max(0.0, min(height, (float(box[3]) - pad_h) / ratio + tile_y))

        if x2 - x1 < 2 or y2 - y1 < 2:
            return

        detections.append({
            "class_id": int(class_id),
            "confidence": confidence,
            "box": [x1, y1, x2, y2],
            "source": source,
            "full_frame": bool(full_frame),
        })

    def _prune_state(self):
        active = set(self._tracker.tracks.keys())
        self._swim_confirmer.retain_tracks(active)
        tracked_ids = (
            set(self._last_levels.keys())
            | set(self._yolo_drowning_hits.keys())
            | set(self._yolo_drowning_ema.keys())
            | self._yolo_drowning_active
            | set(self._alert_hits.keys())
            | set(self._tube_person_hits.keys())
        )
        for tid in list(tracked_ids):
            if tid not in active:
                self._last_levels.pop(tid, None)
                self._yolo_drowning_hits.pop(tid, None)
                self._yolo_drowning_ema.pop(tid, None)
                self._yolo_drowning_active.discard(tid)
                self._alert_hits.pop(tid, None)
                self._tube_person_hits.pop(tid, None)
                self._classifier.forget_track(tid)
                self._geofence.forget_track(tid)
        for key in list(self._last_alert_time.keys()):
            if key[0] not in active:
                self._last_alert_time.pop(key, None)

    # --------------------------------------------------
    # ANNOTATION
    # --------------------------------------------------

    def _draw_geofence_zones(self, annotated: np.ndarray):
        """Draw the configured safe / danger polygons or dynamic water boundary onto the frame."""
        gf = self._geofence
        if not gf.active:
            return

        h_img, w_img = annotated.shape[:2]

        # 1. Draw static polygon zones if configured
        for zone in gf.zones:
            pts = np.asarray(
                [
                    [
                        int(max(0.0, min(1.0, x)) * w_img),
                        int(max(0.0, min(1.0, y)) * h_img),
                    ]
                    for x, y in zone.points
                ],
                dtype=np.int32,
            )
            if len(pts) < 3:
                continue

            if zone.is_danger:
                color = (0, 0, 220)
                alpha = 0.16
                label = f"DANGER / RIP: {zone.name}"
            else:
                color = (0, 190, 90)
                alpha = 0.10
                label = f"SAFE ZONE: {zone.name}"

            overlay = annotated.copy()
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, alpha, annotated, 1.0 - alpha, 0, annotated)
            cv2.polylines(annotated, [pts], True, color, 2)

            lx, ly = pts[np.argmin(pts[:, 1])]
            cv2.putText(
                annotated, label[:52],
                (int(lx) + 4, max(16, int(ly) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1,
            )

        # 2. Draw Dynamic Water Geofence Boundary
        if gf.dynamic_water_mode:
            orientation = "none"
            land_side = "none"
            mask = None

            if self._water is not None:
                orientation = getattr(self._water, "_last_layout", "none")
                land_side = getattr(self._water, "_last_land_side", "none")
                if self._water._smoothed_mask is not None:
                    mask = (
                        (self._water._smoothed_mask >= 128).astype(np.uint8) * 255
                    )

            if mask is None or orientation == "none" or land_side == "none":
                # No land detected: dynamic geofence is intentionally off.
                cv2.putText(
                    annotated, "DYNAMIC GEOFENCE: OFF (NO LAND DETECTED)",
                    (20, h_img - 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 2,
                )
            else:
                def _to_px(points):
                    return np.asarray(
                        [
                            [
                                int(max(0.0, min(1.0, x)) * w_img),
                                int(max(0.0, min(1.0, y)) * h_img),
                            ]
                            for x, y in points
                        ],
                        dtype=np.int32,
                    )

                shore_pts = dynamic_shoreline_points(
                    mask, orientation, land_side
                )
                boundary_pts = dynamic_boundary_points(
                    mask, orientation, land_side, gf.water_offset_ratio
                )
                shore_px = _to_px(shore_pts) if len(shore_pts) > 1 else None
                boundary_px = _to_px(boundary_pts) if len(boundary_pts) > 1 else None

                # Green: where water actually meets land.
                if shore_px is not None:
                    cv2.polylines(
                        annotated, [shore_px], False, (0, 220, 100), 2
                    )
                    cv2.putText(
                        annotated, "OBSERVED SHORELINE",
                        (int(shore_px[0][0]) + 10, int(shore_px[0][1]) + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 100), 1,
                    )

                # Orange: fence pushed into the water (never onto land).
                if boundary_px is not None:
                    cv2.polylines(
                        annotated, [boundary_px], False, (0, 140, 255), 3
                    )
                    cv2.putText(
                        annotated,
                        f"DYNAMIC GEOFENCE: WATER BOUNDARY ({land_side.upper()} LAND)",
                        (int(boundary_px[0][0]) + 10,
                         max(25, int(boundary_px[0][1]) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 2,
                    )

    def annotate_frame(
        self,
        frame_bgr: np.ndarray,
        results: List[dict],
        scene_type: Optional[str] = None,
        show_cues: bool = True,
    ) -> np.ndarray:
        annotated = frame_bgr.copy()
        scene = (scene_type or self._scene_type or "surface").upper()
        h_img, w_img = annotated.shape[:2]

        # Geofence zones go underneath the person boxes.
        self._draw_geofence_zones(annotated)

        # Scene badge
        badge_text = f"Scene: {scene}"
        badge_color = (170, 90, 0) if scene in ("UNDERWATER", "SONAR") else (60, 60, 60)
        cv2.rectangle(annotated, (w_img - 250, 10), (w_img - 10, 42), badge_color, -1)
        cv2.putText(
            annotated, badge_text, (w_img - 244, 32),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2,
        )

        counts = {"DROWNING": 0, "DISTRESS": 0, "NORMAL": 0, "UNKNOWN": 0}
        geofence_count = 0
        geofence_color = (0, 140, 255)

        for entry in results:
            x1, y1, x2, y2 = [int(v) for v in entry["box"]]
            risk = entry["risk_level"]
            color = entry["color"]
            tid = entry["track_id"]
            score = float(entry.get("score") or 0.0)
            breach = bool(entry.get("geofence_breach"))
            if breach:
                geofence_count += 1

            counts[risk] = counts.get(risk, 0) + 1

            box_color = geofence_color if breach else color
            thickness = 4 if (breach or risk == "DROWNING") else (
                3 if risk == "DISTRESS" else 2
            )
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, thickness)

            tag = {"DROWNING": "[!]", "DISTRESS": "[?]"}.get(risk, "")
            prefix = "[GEO]" if breach else tag
            label = f"{prefix} {risk} #{tid}".strip()
            # Attach the continuous drowning probability (RiskEngine score) directly to each person.
            label += f" Drown: {score:.1%}"
            # Show the YOLO detector class too (drowning / swimming) so it is
            # clear which detector supplied the person box; risk_level above
            # is the temporal risk judgement, not the detector class.
            yolo_label = str(entry.get("yolo_label") or "").strip()
            if entry.get("swimming_override"):
                label += " | SWIM:track"
            elif entry.get("alert_pending"):
                label += " | OBSERVING"
            if yolo_label:
                yolo_conf = float(entry.get("detection_confidence") or 0.0)
                label += f" | YOLO:{yolo_label} {yolo_conf:.0%}"
            if entry.get("tube_suppressed"):
                label += " | TUBE:calm"
            elif entry.get("on_tube"):
                label += " | TUBE"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.53, 2)
            lx = min(x1, max(0, w_img - tw - 6))
            ly = max(th + 8, y1 - 4)
            cv2.rectangle(annotated, (lx, ly - th - 5), (lx + tw + 5, ly), box_color, -1)
            cv2.putText(
                annotated, label, (lx + 2, ly - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.53, (0, 0, 0), 2,
            )

            # Geofence anchor marker (waterline / feet point).
            if breach:
                if self._geofence.anchor == "center":
                    ax = int((x1 + x2) * 0.5)
                    ay = int((y1 + y2) * 0.5)
                else:
                    ax = int((x1 + x2) * 0.5)
                    ay = int(y2)
                cv2.circle(annotated, (ax, ay), 7, geofence_color, -1)
                cv2.circle(annotated, (ax, ay), 10, (255, 255, 255), 2)

            # Water state chip
            water_ratio = entry.get("water_ratio")
            if water_ratio is not None:
                water_text = f"water {water_ratio:.0%}"
                cv2.putText(
                    annotated, water_text, (x1 + 2, min(h_img - 4, y2 + 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.39,
                    (220, 220, 220) if entry.get("in_water") else (150, 150, 150), 1,
                )

            if breach and entry.get("geofence_reason"):
                cv2.putText(
                    annotated, entry["geofence_reason"][:70],
                    (x1, min(h_img - 18, y2 + 31)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, geofence_color, 1,
                )
            elif show_cues and risk in ("DROWNING", "DISTRESS") and entry["reasons"]:
                reason_text = entry["reasons"][0][:64]
                cv2.putText(
                    annotated, reason_text,
                    (x1, min(h_img - 18, y2 + 31)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1,
                )

        if counts["DROWNING"] > 0:
            overlay = annotated.copy()
            cv2.rectangle(overlay, (0, 0), (w_img, 48), (0, 0, 200), -1)
            cv2.addWeighted(overlay, 0.75, annotated, 0.25, 0, annotated)
            cv2.putText(
                annotated,
                f"  *** DROWNING ALERT — {counts['DROWNING']} person(s) at risk! ***",
                (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2,
            )
        elif geofence_count > 0:
            overlay = annotated.copy()
            cv2.rectangle(overlay, (0, 0), (w_img, 48), (0, 120, 220), -1)
            cv2.addWeighted(overlay, 0.72, annotated, 0.28, 0, annotated)
            cv2.putText(
                annotated,
                f"  GEOFENCE BREACH — {geofence_count} person(s) outside safe area "
                "(possible rip current)",
                (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2,
            )
        elif counts["DISTRESS"] > 0:
            overlay = annotated.copy()
            cv2.rectangle(overlay, (0, 0), (w_img, 40), (0, 130, 200), -1)
            cv2.addWeighted(overlay, 0.65, annotated, 0.35, 0, annotated)
            cv2.putText(
                annotated,
                f"  DISTRESS detected — {counts['DISTRESS']} person(s) need attention",
                (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2,
            )

        stats_text = (
            f"Drowning: {counts['DROWNING']}  "
            f"Distress: {counts['DISTRESS']}  "
            f"Geofence: {geofence_count}  "
            f"Normal: {counts['NORMAL']}  "
            f"Tracks: {self._tracker.active_count()}"
        )
        cv2.putText(
            annotated, stats_text, (10, h_img - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 210, 210), 1,
        )

        return annotated

    # --------------------------------------------------
    # LIFECYCLE
    # --------------------------------------------------

    def reset(self):
        self._tracker.reset()
        self._swim_confirmer.reset()
        self._classifier.reset()
        self._water.reset()
        self._sonar.reset()
        self._geofence.reset()
        self._last_levels.clear()
        self._yolo_drowning_hits.clear()
        self._yolo_drowning_ema.clear()
        self._yolo_drowning_active.clear()
        self._alert_hits.clear()
        self._platform_history.clear()
        self._tube_history.clear()
        self._tube_person_hits.clear()
        self._last_alert_time.clear()
        self._prev_motion_gray = None
        self._prev_motion_time = None
        self._prev_gray = None
        with self._alert_lock:
            self.alerts.clear()

    # --------------------------------------------------
    # GEOFENCE CONFIGURATION
    # --------------------------------------------------

    @property
    def geofence(self) -> Geofence:
        return self._geofence

    def set_geofence(self, payload: Optional[dict]) -> dict:
        """Replace the geofence at runtime (used by the web UI endpoint)."""
        self._geofence = Geofence.from_config(
            payload, base_dir=Path(__file__).resolve().parent
        )
        return self._geofence.as_dict()

    @property
    def scene_type(self) -> str:
        return self._scene_type

    @property
    def confidence_threshold(self) -> float:
        return self._conf_threshold

    @property
    def far_confidence_threshold(self) -> float:
        return self._conf_far

    @property
    def distance_adaptive(self) -> bool:
        return bool(self.config.distance_adaptive)

    def close(self):
        self._classifier.close()
        try:
            self._detect_pool.shutdown(wait=False, cancel_futures=True)
        except TypeError:  # pragma: no cover - older Python
            self._detect_pool.shutdown(wait=False)


# --------------------------------------------------
# OPTIONAL: IMAGE-ONLY HELPER
# --------------------------------------------------

def detect_image(
    pipeline: DetectionPipeline,
    image_bgr: np.ndarray,
    force_underwater: bool = False,
) -> Tuple[List[dict], np.ndarray]:
    """Run detection once on a still image and return annotated output."""
    results = pipeline.process_frame(
        image_bgr, frame_index=0, source_fps=1.0,
        force_underwater=force_underwater,
    )
    return results, pipeline.annotate_frame(image_bgr, results)
