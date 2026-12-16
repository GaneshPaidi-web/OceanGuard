"""behavior_classifier.py
========================
Optional appearance-based drowning cue.

A small CNN (MobileNet / ResNet) is trained on **cropped persons** labelled
Swimming / Struggling / Drowning (see ``tools/train_behavior_classifier.py``)
and exported to ONNX.  At runtime this wrapper takes a person crop and returns
the probability that the crop looks like distress.

It is deliberately *not* a decision maker: the temporal :class:`RiskEngine`
smooths the score and combines it with motion/pose cues, so a single ambiguous
frame cannot raise an alarm.

The ONNX file may be accompanied by a sidecar ``<name>.json`` with::

    {"input_size": 224,
     "class_names": ["safe", "distress"],
     "distress_indices": [1]}

If the sidecar is missing, binary output (index 1 = distress) is assumed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:  # pragma: no cover - onnxruntime is a runtime dependency
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _ORT_AVAILABLE = False


IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_MODEL_PATH = "models/behavior_clf.onnx"


def crop_box(
    frame_bgr: np.ndarray,
    box: Sequence[float],
    pad: float = 0.06,
) -> Optional[np.ndarray]:
    """Crop ``box`` from a BGR frame with a little padding, clamped to bounds."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    height, width = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    dx = box_w * pad
    dy = box_h * pad

    x1 = int(max(0, min(width - 1, round(x1 - dx))))
    y1 = int(max(0, min(height - 1, round(y1 - dy))))
    x2 = int(max(x1 + 1, min(width, round(x2 + dx))))
    y2 = int(max(y1 + 1, min(height, round(y2 + dy))))

    crop = frame_bgr[y1:y2, x1:x2]
    return crop if crop.size else None


class BehaviorClassifier:
    """ONNX person-crop classifier returning ``P(distress)`` in ``[0, 1]``."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        input_size: int = 224,
        distress_indices: Optional[Sequence[int]] = None,
        superres=None,
    ):
        self.model_path = str(model_path)
        self.input_size = int(input_size)
        self._superres = superres
        self.class_names: List[str] = []
        self.distress_indices: Optional[List[int]] = (
            [int(i) for i in distress_indices] if distress_indices else None
        )
        self._session = None
        self._input_name: Optional[str] = None
        self._output_name: Optional[str] = None
        self._load()

    # --------------------------------------------------
    # LOADING
    # --------------------------------------------------

    def _load(self):
        path = Path(self.model_path)
        if not path.is_file():
            return
        if not _ORT_AVAILABLE:  # pragma: no cover
            print("[BehaviorClassifier] WARNING: onnxruntime not installed.")
            return

        self._read_sidecar(path)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            self._session = ort.InferenceSession(
                self.model_path,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:  # pragma: no cover - corrupt/incompatible model
            print(f"[BehaviorClassifier] Could not load {self.model_path}: {exc}")
            self._session = None
            return

        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

        if self.distress_indices is None:
            self.distress_indices = self._default_distress_indices()
        print(
            f"[BehaviorClassifier] Loaded {self.model_path} "
            f"(classes={self.class_names or 'unknown'}, "
            f"distress_indices={self.distress_indices})"
        )

    def _read_sidecar(self, path: Path):
        meta_path = path.with_suffix(".json")
        if not meta_path.is_file():
            return
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.input_size = int(data.get("input_size", self.input_size))
        self.class_names = list(data.get("class_names", self.class_names))
        if self.distress_indices is None and data.get("distress_indices"):
            self.distress_indices = [int(i) for i in data["distress_indices"]]

    def _num_classes(self) -> int:
        shape = self._session.get_outputs()[0].shape
        last = shape[-1] if shape else None
        if isinstance(last, int) and last > 0:
            return last
        return len(self.class_names) or 2

    def _default_distress_indices(self) -> List[int]:
        if self.class_names:
            names = [n.lower() for n in self.class_names]
            distress = [
                i for i, name in enumerate(names)
                if any(k in name for k in ("distress", "drown", "struggl", "danger"))
            ]
            if distress:
                return distress
        n = self._num_classes()
        return [1] if n <= 2 else list(range(1, n))

    # --------------------------------------------------
    # INFERENCE
    # --------------------------------------------------

    @property
    def available(self) -> bool:
        return self._session is not None

    def predict(self, crop_bgr: np.ndarray) -> float:
        """Return ``P(distress)`` for a BGR person crop (0.0 if unavailable)."""
        if not self.available or crop_bgr is None or crop_bgr.size == 0:
            return 0.0

        resized = cv2.resize(
            crop_bgr, (self.input_size, self.input_size),
            interpolation=cv2.INTER_AREA,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        tensor = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)

        try:
            output = self._session.run(
                [self._output_name], {self._input_name: tensor}
            )[0]
        except Exception:
            return 0.0

        probs = self._as_probabilities(np.asarray(output).reshape(-1))
        indices = self.distress_indices or [1]
        if probs.size == 0:
            return 0.0
        indices = [i for i in indices if 0 <= i < probs.size] or [probs.size - 1]
        return float(np.clip(np.sum(probs[indices]), 0.0, 1.0))

    def predict_box(
        self,
        frame_bgr: np.ndarray,
        box: Sequence[float],
        pad: float = 0.06,
    ) -> float:
        """Crop ``box`` from ``frame_bgr``, optionally super-resolve it, and classify."""
        crop = crop_box(frame_bgr, box, pad=pad)
        if crop is None:
            return 0.0
        if self._superres is not None:
            x1, y1, x2, y2 = [float(v) for v in box]
            crop = self._superres.enhance(
                crop, box_w=x2 - x1, box_h=y2 - y1
            )
        return self.predict(crop)

    @staticmethod
    def _as_probabilities(values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return values
        total = float(np.sum(values))
        if (
            np.all(values >= 0.0)
            and np.all(values <= 1.0)
            and abs(total - 1.0) <= 1e-3
        ):
            return values.astype(np.float64)
        shifted = values.astype(np.float64) - float(np.max(values))
        exp = np.exp(shifted)
        denom = float(np.sum(exp)) or 1.0
        return exp / denom

    def close(self):  # pragma: no cover - onnxruntime cleans up on exit
        self._session = None


__all__ = ["BehaviorClassifier", "crop_box", "DEFAULT_MODEL_PATH"]
