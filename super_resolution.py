"""super_resolution.py
=====================
Optional **box-focused** super-resolution for person crops.

D-FINE still detects on the full frame / tiles.  This module only operates on
the *crop* of a detected person before the downstream pose and behaviour models
see it, so small or distant swimmers are given more pixels to work with.

Backends (first available wins):

1. OpenCV ``cv2.dnn_superres`` with an ESPCN / EDSR / FSRCNN / LapSRN ``.pb``
   model (default: ``models/superres/ESPCN_x2.pb``, ~86 KB).
2. Lanczos upscale + unsharp mask fallback.  This requires no model file and
   keeps the pipeline working if the SR model is missing, but it is *not*
   learned super-resolution.

The resolver is deliberately conservative: it only runs for boxes inside
``[min_box, max_box]`` pixels and caps the upscaled side at ``max_side`` so a
single huge crop cannot stall a frame.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


DEFAULT_MODEL_PATH = "models/superres/ESPCN_x2.pb"
_ALGORITHMS = ("espcn", "edsr", "fsrcnn", "lapsrn")


class SuperResolver:
    """Upscale + sharpen a person crop before pose/behaviour inference."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        scale: int = 2,
        enabled: bool = True,
        min_box: float = 24.0,
        max_box: float = 160.0,
        max_side: int = 640,
        sharpen: bool = True,
        clahe: bool = False,
        fallback: bool = True,
    ):
        self.model_path = str(model_path)
        self.scale = max(1, int(scale))
        self.enabled = bool(enabled)
        self.min_box = max(1.0, float(min_box))
        self.max_box = max(self.min_box, float(max_box))
        self.max_side = max(64, int(max_side))
        self.sharpen = bool(sharpen)
        self.clahe = bool(clahe)
        self.fallback = bool(fallback)

        self._sr = None
        self._lock = threading.Lock()
        self._clahe = (
            cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            if self.clahe else None
        )
        self._algorithm = self._algorithm_from_path(self.model_path)
        self.backend = "none"

        if self.enabled:
            self._load()

    # --------------------------------------------------
    # LOADING
    # --------------------------------------------------

    @staticmethod
    def _algorithm_from_path(path: str) -> str:
        name = Path(path).stem.lower()
        for algorithm in _ALGORITHMS:
            if algorithm in name:
                return algorithm
        return "espcn"

    def _load(self):
        if not Path(self.model_path).is_file():
            if self.fallback:
                self.backend = "lanczos"
                print(
                    "[SuperResolver] SR model not found at "
                    f"{self.model_path}; using Lanczos + sharpen fallback."
                )
            else:
                print(
                    "[SuperResolver] SR model not found at "
                    f"{self.model_path}; super-resolution disabled."
                )
            return

        if not hasattr(cv2, "dnn_superres"):
            if self.fallback:
                self.backend = "lanczos"
                print(
                    "[SuperResolver] cv2.dnn_superres is unavailable "
                    "(install opencv-contrib-python); using Lanczos fallback."
                )
            return

        try:
            sr = cv2.dnn_superres.DnnSuperResImpl_create()
            sr.readModel(self.model_path)
            sr.setModel(self._algorithm, self.scale)
            self._sr = sr
            self.backend = f"dnn_superres:{self._algorithm} x{self.scale}"
            print(
                f"[SuperResolver] Loaded {self.model_path} "
                f"({self.backend})"
            )
        except Exception as exc:  # pragma: no cover - bad model file
            print(f"[SuperResolver] Could not load {self.model_path}: {exc}")
            self._sr = None
            if self.fallback:
                self.backend = "lanczos"

    # --------------------------------------------------
    # PUBLIC API
    # --------------------------------------------------

    @property
    def available(self) -> bool:
        return self.enabled and (self._sr is not None or self.fallback)

    @property
    def using_model(self) -> bool:
        return self._sr is not None

    def should_apply(self, box_w: float, box_h: float) -> bool:
        """Return True when a box is in the useful size range for SR."""
        if not self.available:
            return False
        longest = max(float(box_w), float(box_h))
        shortest = min(float(box_w), float(box_h))
        if shortest < self.min_box:
            return False
        if longest > self.max_box:
            return False
        return True

    def enhance(
        self,
        crop_bgr: np.ndarray,
        box_w: Optional[float] = None,
        box_h: Optional[float] = None,
    ) -> np.ndarray:
        """Return an upscaled/sharpened crop (or the original when skipped)."""
        if not self.enabled or crop_bgr is None or crop_bgr.size == 0:
            return crop_bgr

        if box_w is not None and box_h is not None:
            if not self.should_apply(box_w, box_h):
                return crop_bgr

        height, width = crop_bgr.shape[:2]
        if min(height, width) < 12:
            # Too small for the SR network to do anything sensible.
            return crop_bgr

        output = None
        if self._sr is not None:
            try:
                with self._lock:
                    output = self._sr.upsample(crop_bgr)
            except Exception:  # pragma: no cover - backend/runtime issue
                output = None

        if output is None:
            if not self.fallback:
                return crop_bgr
            output = cv2.resize(
                crop_bgr,
                (width * self.scale, height * self.scale),
                interpolation=cv2.INTER_LANCZOS4,
            )

        out_h, out_w = output.shape[:2]
        if max(out_h, out_w) > self.max_side:
            ratio = self.max_side / float(max(out_h, out_w))
            output = cv2.resize(
                output,
                (max(1, int(round(out_w * ratio))),
                 max(1, int(round(out_h * ratio)))),
                interpolation=cv2.INTER_AREA,
            )

        if self._clahe is not None and output.ndim == 3 and output.shape[2] == 3:
            lab = cv2.cvtColor(output, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_ch = self._clahe.apply(l_ch)
            output = cv2.cvtColor(
                cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR
            )

        if self.sharpen:
            blurred = cv2.GaussianBlur(output, (0, 0), 1.0)
            output = cv2.addWeighted(output, 1.5, blurred, -0.5, 0)

        return np.ascontiguousarray(output)

    def close(self):  # pragma: no cover - OpenCV releases on GC
        self._sr = None


__all__ = ["SuperResolver", "DEFAULT_MODEL_PATH"]
