"""
drowning_package.py
===================
Runtime integration for the ``models/drowningpackage`` temporal behavior model.

Connects both the learned bidirectional GRU (``behavior_gru.onnx`` /
``behavior/behavior_gru.pt``) and the scale-invariant temporal rule scorer from
``models/drowningpackage/drown_core.py`` into the main AquaGuard pipeline.

The GRU expects a ``(1, 30, 10)`` window sampled at 5 Hz (6 seconds) with
per-frame features::

    [x_rel, y_rel, w_rel, h_rel, aspect, vx, vy, motion, near_object, visible]

Because the main pipeline may sample frames at a different rate (e.g. 2 FPS),
this module tracks processed frame timestamps and linearly interpolates
continuous observations onto the 5 Hz grid while preserving genuine missed
detections as ``visible = 0`` gaps.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # pragma: no cover - onnxruntime is a runtime dependency
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _ORT_AVAILABLE = False


NUM_FEATURES = 10
DEFAULT_PACKAGE_DIR = "models/drowningpackage"
DEFAULT_CLASSES = [
    "normal_swimming",
    "treading_floating",
    "playing_wading",
    "distress_drowning",
]
DEFAULT_RULE_PARAMS = {
    "disp_ref": 2.0,
    "motion_ref": 0.06,
    "min_gap": 2,
    "w_still": 0.4,
    "w_struggle": 0.3,
    "w_gaps": 0.3,
    "w_vertical": 0.0,
}


@dataclass
class DrowningPackageResult:
    score: float = 0.0
    gru_prob: float = 0.0
    rule_score: float = 0.0
    predicted_class: str = ""
    class_probs: Dict[str, float] = field(default_factory=dict)
    near_object: bool = False
    ready: bool = False
    details: Dict[str, float] = field(default_factory=dict)


@dataclass
class _TrackObs:
    timestamp: float
    cx: float
    cy: float
    w: float
    h: float
    motion: float
    near: float


def box_overlap_fraction(box: Sequence[float], others: Sequence[Sequence[float]]) -> float:
    """Fraction of ``box`` area covered by the most overlapping box in ``others``."""
    if not others:
        return 0.0
    bx1, by1, bx2, by2 = [float(v) for v in box]
    area = max(1e-6, (bx2 - bx1) * (by2 - by1))
    arr = np.asarray(others, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return 0.0
    ix1 = np.maximum(bx1, arr[:, 0])
    iy1 = np.maximum(by1, arr[:, 1])
    ix2 = np.minimum(bx2, arr[:, 2])
    iy2 = np.minimum(by2, arr[:, 3])
    inter = np.clip(ix2 - ix1, 0.0, None) * np.clip(iy2 - iy1, 0.0, None)
    return float((inter / area).max())


def compute_box_motion(
    prev_gray: Optional[np.ndarray],
    curr_gray: Optional[np.ndarray],
    box: Sequence[float],
) -> float:
    """Mean normalised grayscale frame difference inside ``box``."""
    if (
        prev_gray is None
        or curr_gray is None
        or prev_gray.shape != curr_gray.shape
        or curr_gray.ndim != 2
    ):
        return 0.0
    h, w = curr_gray.shape[:2]
    x1 = max(0, min(w, int(round(box[0]))))
    y1 = max(0, min(h, int(round(box[1]))))
    x2 = max(0, min(w, int(round(box[2]))))
    y2 = max(0, min(h, int(round(box[3]))))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0
    diff = np.abs(
        curr_gray[y1:y2, x1:x2].astype(np.float32)
        - prev_gray[y1:y2, x1:x2].astype(np.float32)
    )
    return float(diff.mean() / 255.0)


def rule_score_window(
    window: np.ndarray,
    params: Optional[Dict[str, float]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Scale-invariant temporal drowning rule score matching ``drown_core.rule_score``."""
    p = dict(DEFAULT_RULE_PARAMS, **(params or {}))
    vis = window[:, 9] > 0.0
    idx = np.where(vis)[0]
    if len(idx) < 3:
        return 0.0, {}

    disp = float(np.linalg.norm(window[idx[-1], :2] - window[idx[0], :2]))
    still = 1.0 - min(disp / max(1e-6, float(p["disp_ref"])), 1.0)
    struggle = (
        min(float(window[vis, 7].mean()) / max(1e-6, float(p["motion_ref"])), 1.0)
        * still
    )

    gaps = 0
    run = 0
    for missing in ~vis[idx[0]: idx[-1] + 1]:
        if missing:
            run += 1
        else:
            if run >= int(p["min_gap"]):
                gaps += 1
            run = 0
    gapc = min(gaps / 2.0, 1.0)

    vertical = float(np.clip((np.median(window[vis, 4]) - 0.8) / 0.6, 0.0, 1.0))
    near = float(window[vis, 8].mean()) > 0.5
    weights = (
        float(p["w_still"]),
        float(p["w_struggle"]),
        float(p["w_gaps"]),
        float(p["w_vertical"]),
    )
    denom = sum(weights) or 1.0
    score = (
        weights[0] * still
        + weights[1] * struggle
        + weights[2] * gapc
        + weights[3] * vertical
    ) / denom

    return (0.0 if near else float(score)), {
        "still": float(still),
        "struggle": float(struggle),
        "gaps": float(gaps),
        "vertical": float(vertical),
        "near": float(near),
    }


class DrowningPackageClassifier:
    """Temporal track behavior classifier backed by ``models/drowningpackage``."""

    def __init__(
        self,
        package_dir: str = DEFAULT_PACKAGE_DIR,
        mode: Optional[str] = "fused",
        fps: Optional[float] = None,
        win_seconds: Optional[float] = None,
    ):
        self.package_dir = Path(package_dir)
        self.config: dict = {}
        self._load_config()

        self.classes: List[str] = list(self.config.get("classes", DEFAULT_CLASSES))
        self.distress_index: int = (
            self.classes.index("distress_drowning")
            if "distress_drowning" in self.classes
            else len(self.classes) - 1
        )
        self.fps: float = float(fps if fps is not None else self.config.get("fps", 5.0))
        self.win_seconds: float = float(
            win_seconds if win_seconds is not None else self.config.get("win_seconds", 6.0)
        )
        self.win: int = max(4, int(round(self.fps * self.win_seconds)))
        self.rule_params: Dict[str, float] = dict(
            DEFAULT_RULE_PARAMS, **(self.config.get("rule_params") or {})
        )

        self._onnx_session = None
        self._onnx_input: Optional[str] = None
        self._pt_bundle: Optional[dict] = None
        self._load_model()

        requested_mode = (mode or self.config.get("mode") or "fused").lower()
        if requested_mode not in ("rule", "gru", "fused"):
            requested_mode = "fused"
        if requested_mode in ("gru", "fused") and not self.gru_available:
            print(
                "[DrowningPackage] WARNING: GRU weights not loaded; falling back to rule mode."
            )
            requested_mode = "rule"
        self.mode = requested_mode

        self._frame_times: Deque[float] = deque(maxlen=600)
        self._tracks: Dict[int, Deque[_TrackObs]] = {}
        self._cam_offset: Tuple[float, float] = (0.0, 0.0)
        self._last_cam_time: Optional[float] = None

    # --------------------------------------------------
    # LOADING
    # --------------------------------------------------

    def _load_config(self):
        cfg_path = self.package_dir / "config.json"
        if cfg_path.is_file():
            try:
                self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[DrowningPackage] Could not read {cfg_path}: {exc}")

    def _load_model(self):
        onnx_path = self.package_dir / "behavior_gru.onnx"
        if onnx_path.is_file() and _ORT_AVAILABLE:
            try:
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._onnx_session = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._onnx_input = self._onnx_session.get_inputs()[0].name
                print(
                    f"[DrowningPackage] Loaded GRU ONNX: {onnx_path} "
                    f"(classes={self.classes})"
                )
                return
            except Exception as exc:  # pragma: no cover
                print(f"[DrowningPackage] Could not load {onnx_path}: {exc}")
                self._onnx_session = None

        pt_path = self.package_dir / "behavior" / "behavior_gru.pt"
        if pt_path.is_file():
            try:
                import torch
                import torch.nn as nn

                ck = torch.load(str(pt_path), map_location="cpu", weights_only=False)
                classes = list(ck.get("classes", self.classes))

                class _BehaviorGRU(nn.Module):
                    def __init__(self, nf=NUM_FEATURES, nc=len(classes), hid=64):
                        super().__init__()
                        self.gru = nn.GRU(
                            nf, hid, 2, batch_first=True, dropout=0.2, bidirectional=True
                        )
                        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(hid * 2, nc))

                    def forward(self, x):
                        out, _ = self.gru(x)
                        return self.fc(out.mean(1))

                net = _BehaviorGRU(nc=len(classes))
                net.load_state_dict(ck["state"])
                net.eval()
                self.classes = classes
                if "distress_drowning" in self.classes:
                    self.distress_index = self.classes.index("distress_drowning")
                self._pt_bundle = {
                    "net": net,
                    "mu": np.asarray(ck["mu"], dtype=np.float32),
                    "sd": np.asarray(ck["sd"], dtype=np.float32),
                }
                print(f"[DrowningPackage] Loaded GRU PyTorch: {pt_path}")
            except Exception as exc:  # pragma: no cover
                print(f"[DrowningPackage] Could not load {pt_path}: {exc}")
                self._pt_bundle = None

    @property
    def available(self) -> bool:
        return self.package_dir.is_dir() or self.gru_available

    @property
    def gru_available(self) -> bool:
        return self._onnx_session is not None or self._pt_bundle is not None

    # --------------------------------------------------
    # LIFECYCLE
    # --------------------------------------------------

    def reset(self):
        self._frame_times.clear()
        self._tracks.clear()
        self._cam_offset = (0.0, 0.0)
        self._last_cam_time = None

    def forget_track(self, track_id: int):
        self._tracks.pop(int(track_id), None)

    def begin_frame(
        self,
        timestamp: float,
        camera_motion: Optional[Sequence[float]] = None,
    ):
        """Record a processed frame timestamp and integrate camera motion offset."""
        t = float(timestamp)
        if not self._frame_times or t > self._frame_times[-1] + 1e-6:
            self._frame_times.append(t)

        if self._last_cam_time is not None and camera_motion is not None and len(camera_motion) >= 2:
            dt = max(0.0, t - self._last_cam_time)
            ox, oy = self._cam_offset
            self._cam_offset = (
                ox + float(camera_motion[0] or 0.0) * dt,
                oy + float(camera_motion[1] or 0.0) * dt,
            )
        self._last_cam_time = t

    # --------------------------------------------------
    # FEATURE WINDOW & SCORING
    # --------------------------------------------------

    def update(
        self,
        track_id: int,
        timestamp: float,
        box: Sequence[float],
        motion: float = 0.0,
        near_object: bool = False,
    ) -> DrowningPackageResult:
        """Append one track observation and evaluate the temporal window."""
        tid = int(track_id)
        t = float(timestamp)
        x1, y1, x2, y2 = [float(v) for v in box]
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        cx = (x1 + x2) * 0.5 - self._cam_offset[0]
        cy = (y1 + y2) * 0.5 - self._cam_offset[1]

        obs_list = self._tracks.setdefault(tid, deque(maxlen=256))
        obs_list.append(
            _TrackObs(
                timestamp=t,
                cx=cx,
                cy=cy,
                w=w,
                h=h,
                motion=float(motion),
                near=1.0 if near_object else 0.0,
            )
        )

        # Keep slightly more than one window of observations.
        cutoff = t - (self.win_seconds + 2.0)
        while obs_list and obs_list[0].timestamp < cutoff:
            obs_list.popleft()

        window = self._build_window(obs_list, t)
        if window is None:
            return DrowningPackageResult(near_object=bool(near_object), ready=False)

        r_score, r_details = rule_score_window(window, self.rule_params)
        probs = self._predict_gru(window) if self.gru_available else None

        if probs is not None:
            g_prob = float(probs[self.distress_index])
            class_probs = {
                name: float(probs[i])
                for i, name in enumerate(self.classes)
                if i < len(probs)
            }
            pred_idx = int(np.argmax(probs))
            pred_label = (
                self.classes[pred_idx] if pred_idx < len(self.classes) else ""
            )
        else:
            g_prob = 0.0
            class_probs = {}
            pred_label = ""

        if self.mode == "rule":
            combined = r_score
        elif self.mode == "gru":
            combined = 0.0 if near_object else g_prob
        else:
            combined = 0.0 if near_object else 0.5 * (r_score + g_prob)

        return DrowningPackageResult(
            score=float(np.clip(combined, 0.0, 1.0)),
            gru_prob=float(np.clip(g_prob, 0.0, 1.0)),
            rule_score=float(np.clip(r_score, 0.0, 1.0)),
            predicted_class=pred_label,
            class_probs=class_probs,
            near_object=bool(near_object),
            ready=True,
            details=r_details,
        )

    def _has_processed_frame_between(self, t_a: float, t_b: float) -> bool:
        lo = t_a + 1e-4
        hi = t_b - 1e-4
        if hi <= lo:
            return False
        for ft in self._frame_times:
            if lo < ft < hi:
                return True
        return False

    def _build_window(
        self,
        obs_list: Sequence[_TrackObs],
        t_now: float,
    ) -> Optional[np.ndarray]:
        if len(obs_list) < 2:
            return None

        dt_grid = 1.0 / max(1e-3, self.fps)
        t_start = t_now - (self.win - 1) * dt_grid
        grid_times = [t_start + i * dt_grid for i in range(self.win)]

        # Map each observation onto the 5 Hz grid and linearly fill across
        # sampling intervals where no intermediate frame was missed.
        slots: List[Optional[_TrackObs]] = [None] * self.win

        def slot_index(ts: float) -> int:
            return int(round((ts - t_start) / dt_grid))

        recent = [o for o in obs_list if o.timestamp >= t_start - dt_grid]
        if len(recent) < 2:
            return None

        for idx, obs in enumerate(recent):
            si = slot_index(obs.timestamp)
            if 0 <= si < self.win:
                slots[si] = obs

            if idx == 0:
                continue
            prev = recent[idx - 1]
            span = obs.timestamp - prev.timestamp
            if span <= 1.35 * dt_grid:
                continue
            if self._has_processed_frame_between(prev.timestamp, obs.timestamp):
                # Genuine missed detection -> keep empty slots as visibility gaps.
                continue

            # Continuous tracking at lower sample FPS: interpolate across grid slots.
            s_lo = max(0, slot_index(prev.timestamp) + 1)
            s_hi = min(self.win - 1, slot_index(obs.timestamp) - 1)
            for s in range(s_lo, s_hi + 1):
                tg = grid_times[s]
                if tg <= prev.timestamp or tg >= obs.timestamp:
                    continue
                alpha = (tg - prev.timestamp) / max(1e-6, span)
                slots[s] = _TrackObs(
                    timestamp=tg,
                    cx=prev.cx + alpha * (obs.cx - prev.cx),
                    cy=prev.cy + alpha * (obs.cy - prev.cy),
                    w=prev.w + alpha * (obs.w - prev.w),
                    h=prev.h + alpha * (obs.h - prev.h),
                    motion=prev.motion + alpha * (obs.motion - prev.motion),
                    near=1.0 if (prev.near > 0.5 and obs.near > 0.5) else 0.0,
                )

        present = [s for s in slots if s is not None]
        if len(present) < max(3, int(0.3 * self.win)):
            return None

        size = float(np.median([max(s.w, s.h) for s in present])) + 1e-6
        ox, oy = present[0].cx, present[0].cy

        arr = np.zeros((self.win, NUM_FEATURES), dtype=np.float32)
        prev_obs: Optional[_TrackObs] = None
        for i, obs in enumerate(slots):
            if obs is None:
                continue
            vx = vy = 0.0
            if prev_obs is not None:
                vx = (obs.cx - prev_obs.cx) / size
                vy = (obs.cy - prev_obs.cy) / size
            arr[i] = [
                (obs.cx - ox) / size,
                (obs.cy - oy) / size,
                obs.w / size,
                obs.h / size,
                min(obs.h / max(obs.w, 1e-6), 5.0),
                vx,
                vy,
                obs.motion,
                obs.near,
                1.0,
            ]
            prev_obs = obs
        return arr

    def _predict_gru(self, window: np.ndarray) -> Optional[np.ndarray]:
        if self._onnx_session is not None and self._onnx_input is not None:
            try:
                out = self._onnx_session.run(
                    None, {self._onnx_input: window[None, ...].astype(np.float32)}
                )[0]
                return np.asarray(out, dtype=np.float32).reshape(-1)
            except Exception:
                return None

        if self._pt_bundle is not None:
            try:
                import torch

                norm = (window - self._pt_bundle["mu"]) / self._pt_bundle["sd"]
                x = torch.from_numpy(norm[None, ...]).float()
                with torch.no_grad():
                    logits = self._pt_bundle["net"](x)
                    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                return np.asarray(probs, dtype=np.float32).reshape(-1)
            except Exception:
                return None

        return None


__all__ = [
    "DrowningPackageClassifier",
    "DrowningPackageResult",
    "box_overlap_fraction",
    "compute_box_motion",
    "rule_score_window",
    "DEFAULT_PACKAGE_DIR",
]
