"""Track-level observe-then-decide swimming/drowning confirmation.

The frame-by-frame detector may call the same swimmer ``drowning`` on some
frames and ``swimming`` on others.  Rather than overriding that label
immediately, this module follows each tracked person over time and checks
whether they change location (with camera panning compensated):

* While the track is still under observation the pipeline keeps showing the
  model's ``DROWNING``/``DISTRESS`` judgement but **does not alert yet**.
* If the tracked person moves from one location to another by at least
  ``move_min_body_lengths`` body lengths (displacement normalised by the
  average tracked box height, camera-compensated, latched), the track is
  confirmed as a **swimmer**: false drowning alerts are suppressed.
* If the observation window elapses with no location change, the track is
  ``stationary`` and the deferred drowning/distress alert is allowed to fire.

Forward-motion and horizontal-posture measurements are still recorded as
supporting evidence, but the final swimmer/drowning decision is based on the
track's location change, not on a single frame's posture.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Sequence, Set, Tuple


# --------------------------------------------------
# RESULT TYPE
# --------------------------------------------------

@dataclass
class SwimmingTrackEvidence:
    """Track-level observing / movement evidence for one frame."""

    swimming: bool = False
    forward_motion: bool = False
    horizontal_posture: bool = False
    horizontal_pose: bool = False
    horizontal_aspect: bool = False
    active_motion: bool = False
    latched: bool = False
    observations: int = 0
    net_body_lengths: float = 0.0
    path_body_lengths: float = 0.0
    straightness: float = 1.0
    median_body_angle_deg: Optional[float] = None
    horizontal_fraction: float = 0.0
    reason: str = ""
    # Track-level location movement (the final swimmer/drowning decision).
    location_moved: bool = False
    move_body_lengths: float = 0.0
    movement_verdict: str = "observing"  # observing | moving | stationary | disabled
    observation_seconds: float = 0.0

    def as_dict(self) -> dict:
        return {
            "swimming": bool(self.swimming),
            "forward_motion": bool(self.forward_motion),
            "horizontal_posture": bool(self.horizontal_posture),
            "horizontal_pose": bool(self.horizontal_pose),
            "horizontal_aspect": bool(self.horizontal_aspect),
            "active_motion": bool(self.active_motion),
            "latched": bool(self.latched),
            "observations": int(self.observations),
            "net_body_lengths": round(float(self.net_body_lengths), 3),
            "path_body_lengths": round(float(self.path_body_lengths), 3),
            "straightness": round(float(self.straightness), 3),
            "median_body_angle_deg": (
                None
                if self.median_body_angle_deg is None
                else round(float(self.median_body_angle_deg), 1)
            ),
            "horizontal_fraction": round(float(self.horizontal_fraction), 3),
            "reason": self.reason,
            "location_moved": bool(self.location_moved),
            "move_body_lengths": round(float(self.move_body_lengths), 3),
            "movement_verdict": self.movement_verdict,
            "observation_seconds": round(float(self.observation_seconds), 3),
        }


@dataclass
class _TrackState:
    samples: Deque[Tuple[float, float, float, float]] = field(
        default_factory=deque
    )  # (timestamp, camera-compensated cx, cy, box scale)
    poses: Deque[Tuple[float, float, float]] = field(
        default_factory=deque
    )  # (timestamp, body angle deg, visibility)
    aspects: Deque[Tuple[float, float]] = field(default_factory=deque)
    latched: bool = False
    observation_count: int = 0
    # Track-level location anchor (kept even after samples are pruned).
    start_x: Optional[float] = None
    start_y: Optional[float] = None
    first_timestamp: Optional[float] = None
    scale_sum: float = 0.0
    scale_count: int = 0
    peak_displacement_body: float = 0.0
    moved: bool = False


# --------------------------------------------------
# TRACK CONFIRMER
# --------------------------------------------------

class SwimmingTrackConfirmer:
    """Accumulates per-track location-change evidence for swimming."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        move_min_body_lengths: float = 1.0,
        move_min_observations: int = 2,
        observe_seconds: float = 1.5,
        observe_min_observations: int = 3,
        # Forward-motion/posture diagnostics (kept as supporting evidence).
        forward_window_seconds: float = 6.0,
        forward_min_observations: int = 4,
        forward_min_duration: float = 1.2,
        forward_min_net_body_lengths: float = 0.75,
        forward_min_straightness: float = 0.50,
        horizontal_window_seconds: float = 3.0,
        horizontal_max_angle_deg: float = 40.0,
        horizontal_min_visibility: float = 0.25,
        horizontal_min_pose_observations: int = 3,
        horizontal_min_fraction: float = 0.60,
        horizontal_aspect_ratio: float = 1.35,
        horizontal_min_aspect_observations: int = 3,
        motion_min_path_body_lengths: float = 0.50,
        limb_motion_min: float = 0.10,
    ):
        self.enabled = bool(enabled)
        self.move_min_body_lengths = max(
            0.0, float(move_min_body_lengths)
        )
        self.move_min_observations = max(1, int(move_min_observations))
        self.observe_seconds = max(0.0, float(observe_seconds))
        self.observe_min_observations = max(1, int(observe_min_observations))

        self.forward_window_seconds = max(
            0.1, float(forward_window_seconds)
        )
        self.forward_min_observations = max(
            2, int(forward_min_observations)
        )
        self.forward_min_duration = max(0.0, float(forward_min_duration))
        self.forward_min_net_body_lengths = max(
            0.0, float(forward_min_net_body_lengths)
        )
        self.forward_min_straightness = min(
            1.0, max(0.0, float(forward_min_straightness))
        )
        self.horizontal_window_seconds = max(
            0.1, float(horizontal_window_seconds)
        )
        self.horizontal_max_angle_deg = max(
            0.0, float(horizontal_max_angle_deg)
        )
        self.horizontal_min_visibility = max(
            0.0, float(horizontal_min_visibility)
        )
        self.horizontal_min_pose_observations = max(
            2, int(horizontal_min_pose_observations)
        )
        self.horizontal_min_fraction = min(
            1.0, max(0.0, float(horizontal_min_fraction))
        )
        self.horizontal_aspect_ratio = max(
            1.0, float(horizontal_aspect_ratio)
        )
        self.horizontal_min_aspect_observations = max(
            2, int(horizontal_min_aspect_observations)
        )
        self.motion_min_path_body_lengths = max(
            0.0, float(motion_min_path_body_lengths)
        )
        self.limb_motion_min = max(0.0, float(limb_motion_min))

        self._tracks: Dict[int, _TrackState] = {}
        # Accumulated background displacement (full-frame pixels) used to
        # remove camera panning from person tracks.
        self._camera_x = 0.0
        self._camera_y = 0.0
        self._last_camera_time: Optional[float] = None

    # --------------------------------------------------
    # LIFECYCLE
    # --------------------------------------------------

    def reset(self):
        self._tracks.clear()
        self._camera_x = 0.0
        self._camera_y = 0.0
        self._last_camera_time = None

    def forget_track(self, track_id: int):
        self._tracks.pop(int(track_id), None)

    def retain_tracks(self, active_ids: Set[int]):
        """Forget tracks no longer present in the person tracker."""
        if not active_ids:
            self._tracks.clear()
            return
        for tid in list(self._tracks):
            if tid not in active_ids:
                self._tracks.pop(tid, None)

    def track_ids(self) -> Set[int]:
        return set(self._tracks.keys())

    # --------------------------------------------------
    # CAMERA COMPENSATION
    # --------------------------------------------------

    def _advance_camera(
        self,
        timestamp: float,
        camera_motion: Optional[Sequence[float]],
    ):
        """Integrate camera velocity into a global background offset."""
        if self._last_camera_time is None:
            self._last_camera_time = float(timestamp)
            return
        dt = float(timestamp) - self._last_camera_time
        self._last_camera_time = float(timestamp)
        if dt <= 0.0:
            return
        if camera_motion is not None and len(camera_motion) >= 2:
            try:
                vx = float(camera_motion[0] or 0.0)
                vy = float(camera_motion[1] or 0.0)
            except (TypeError, ValueError):
                vx, vy = 0.0, 0.0
            self._camera_x += vx * dt
            self._camera_y += vy * dt

    # --------------------------------------------------
    # UPDATE
    # --------------------------------------------------

    def update(
        self,
        track_id: int,
        timestamp: float,
        box: Sequence[float],
        *,
        camera_motion: Optional[Sequence[float]] = None,
        body_angle_deg: Optional[float] = None,
        pose_visibility: Optional[float] = None,
        limb_motion: Optional[float] = None,
    ) -> SwimmingTrackEvidence:
        if not self.enabled:
            return SwimmingTrackEvidence(
                observations=0, movement_verdict="disabled"
            )

        timestamp = float(timestamp)
        track_id = int(track_id)
        self._advance_camera(timestamp, camera_motion)

        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)
        # Normalise location change by person box height, so a horizontal
        # swimmer with a wide (small-height) box does not need an unrealistically
        # large pixel displacement to be recognised as moving.
        scale = max(1.0, height)
        cx = (x1 + x2) * 0.5 - self._camera_x
        cy = (y1 + y2) * 0.5 - self._camera_y

        state = self._tracks.get(track_id)
        if state is None:
            state = _TrackState()
            state.start_x = cx
            state.start_y = cy
            state.first_timestamp = timestamp
            self._tracks[track_id] = state

        state.observation_count += 1
        state.scale_sum += scale
        state.scale_count += 1
        state.samples.append((timestamp, cx, cy, scale))
        state.aspects.append((timestamp, width / height))

        if body_angle_deg is not None and pose_visibility is not None:
            try:
                vis = float(pose_visibility)
                angle = abs(float(body_angle_deg))
            except (TypeError, ValueError):
                vis = 0.0
                angle = 90.0
            if math.isfinite(angle) and math.isfinite(vis):
                state.poses.append((timestamp, angle, vis))

        # Keep enough history for the widest analysis window.
        keep_seconds = max(
            self.forward_window_seconds,
            self.horizontal_window_seconds,
        ) + 0.5
        cutoff = timestamp - keep_seconds
        while state.samples and state.samples[0][0] < cutoff:
            state.samples.popleft()
        while state.aspects and state.aspects[0][0] < cutoff:
            state.aspects.popleft()
        pose_cutoff = timestamp - self.horizontal_window_seconds - 0.5
        while state.poses and state.poses[0][0] < pose_cutoff:
            state.poses.popleft()

        # ---------------- location change (primary verdict) ----------------
        mean_scale = max(
            1.0,
            state.scale_sum / max(1, state.scale_count),
        )
        anchor_x = (
            state.start_x if state.start_x is not None else cx
        )
        anchor_y = (
            state.start_y if state.start_y is not None else cy
        )
        displacement_px = math.hypot(cx - anchor_x, cy - anchor_y)
        displacement_body = displacement_px / mean_scale
        state.peak_displacement_body = max(
            state.peak_displacement_body, displacement_body
        )
        if (
            not state.moved
            and state.observation_count >= self.move_min_observations
            and displacement_body >= self.move_min_body_lengths
        ):
            state.moved = True
            state.latched = True

        first_timestamp = (
            state.first_timestamp
            if state.first_timestamp is not None
            else timestamp
        )
        observation_seconds = max(0.0, timestamp - first_timestamp)
        if state.moved:
            movement_verdict = "moving"
        elif (
            state.observation_count >= self.observe_min_observations
            and observation_seconds >= self.observe_seconds
        ):
            movement_verdict = "stationary"
        else:
            movement_verdict = "observing"

        # ---------------- forward motion (diagnostic) ----------------
        recent = [
            s for s in state.samples
            if s[0] >= timestamp - self.forward_window_seconds
        ]
        net_body = 0.0
        path_body = 0.0
        straightness = 1.0
        duration = 0.0
        forward_motion = False
        if len(recent) >= 2:
            duration = recent[-1][0] - recent[0][0]
            mean_window_scale = max(
                1.0,
                sum(s[3] for s in recent) / len(recent),
            )
            net_px = math.dist(
                (recent[0][1], recent[0][2]),
                (recent[-1][1], recent[-1][2]),
            )
            path_px = 0.0
            for prev, curr in zip(recent[:-1], recent[1:]):
                path_px += math.dist(
                    (prev[1], prev[2]), (curr[1], curr[2])
                )
            net_body = net_px / mean_window_scale
            path_body = path_px / mean_window_scale
            straightness = (
                net_px / path_px if path_px > 1e-9 else 0.0
            )
            forward_motion = (
                len(recent) >= self.forward_min_observations
                and duration >= self.forward_min_duration
                and net_body >= self.forward_min_net_body_lengths
                and straightness >= self.forward_min_straightness
            )

        # ---------------- horizontal posture (diagnostic) ----------------
        pose_samples = [
            p for p in state.poses
            if p[0] >= timestamp - self.horizontal_window_seconds
            and p[2] >= self.horizontal_min_visibility
        ]
        angles = [p[1] for p in pose_samples]
        median_angle: Optional[float] = None
        horizontal_fraction = 0.0
        horizontal_pose = False
        if angles:
            median_angle = float(statistics.median(angles))
            horizontal_fraction = sum(
                1 for a in angles
                if a <= self.horizontal_max_angle_deg
            ) / len(angles)
        if len(angles) >= self.horizontal_min_pose_observations:
            horizontal_pose = (
                median_angle is not None
                and median_angle <= self.horizontal_max_angle_deg
                and horizontal_fraction >= self.horizontal_min_fraction
            )

        aspect_values = [
            value for t, value in state.aspects
            if t >= timestamp - self.horizontal_window_seconds
        ]
        horizontal_aspect = False
        if len(aspect_values) >= self.horizontal_min_aspect_observations:
            horizontal_aspect = (
                float(statistics.median(aspect_values))
                >= self.horizontal_aspect_ratio
            )

        # Pose is more reliable when it is available; only fall back to the
        # box aspect ratio when there are not enough visible pose samples.
        if len(angles) >= self.horizontal_min_pose_observations:
            horizontal_posture = horizontal_pose
        else:
            horizontal_posture = horizontal_aspect

        try:
            limb = float(limb_motion or 0.0)
        except (TypeError, ValueError):
            limb = 0.0
        active_motion = bool(
            state.moved
            or forward_motion
            or path_body >= self.motion_min_path_body_lengths
            or limb >= self.limb_motion_min
        )

        # The final swimmer verdict is strictly based on location change so
        # a drowning/distress person who stays at one location is never
        # cleared just for lying horizontally or waving in place.
        is_swimming = bool(state.moved)

        if is_swimming:
            reason = (
                "moved location by "
                f"{state.peak_displacement_body:.2f} body lengths"
            )
        elif movement_verdict == "observing":
            reason = (
                "observing tracked person for location change "
                f"({observation_seconds:.1f}s, moved "
                f"{state.peak_displacement_body:.2f} body lengths)"
            )
        else:
            reason = (
                "stayed at one location for "
                f"{observation_seconds:.1f}s (no location change)"
            )

        return SwimmingTrackEvidence(
            swimming=is_swimming,
            forward_motion=forward_motion,
            horizontal_posture=horizontal_posture,
            horizontal_pose=horizontal_pose,
            horizontal_aspect=horizontal_aspect,
            active_motion=active_motion,
            latched=state.latched,
            observations=state.observation_count,
            net_body_lengths=net_body,
            path_body_lengths=path_body,
            straightness=straightness,
            median_body_angle_deg=median_angle,
            horizontal_fraction=horizontal_fraction,
            reason=reason,
            location_moved=state.moved,
            move_body_lengths=state.peak_displacement_body,
            movement_verdict=movement_verdict,
            observation_seconds=observation_seconds,
        )
