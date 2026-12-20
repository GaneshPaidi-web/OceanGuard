"""
config.py
=========
Central configuration for the AquaGuard pipeline.

Resolution order (later wins):

1. Built-in defaults (:data:`DEFAULTS`).
2. ``configs/pipeline.yaml`` (or the file named by ``AQUAGUARD_CONFIG``).
3. Environment variables (``DFINE_ONNX``, ``DFINE_CONF``,
   ``DFINE_CONF_FAR``, ``DISTANCE_ADAPTIVE``, ``FAR_BOX_RATIO``,
   ``NEAR_BOX_RATIO``, ``CAMERA_ROLE``, ``ENABLE_POSE``,
   ``CLASSIFY_RISK``, ``DROWNING_ALERTS``, ``CROSSING_CONFIRM_HITS``,
   ``POSE_MODEL``, ``SAMPLE_FPS``, ``BATCH_SIZE``, ``ENABLE_TTA``,
   ``YOLO_MODEL``, ``YOLO_CONF``, ``YOLO_IMGSZ``, ``YOLO_DEVICE``,
   ``YOLO_DROWNING_ALERT_CONF``, ``STREAM_SOURCE``, ``MAX_UPLOAD_MB``,
   ``HOST``, ``PORT``).

Relative paths are resolved against the project root, so the app works no
matter which directory it is started from.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "pipeline.yaml"

# Camera-role profiles used by the web upload form and the CLI ``--config``
# option. Keep this list authoritative: an unknown role falls back to shore.
CAMERA_PROFILE_FILES: Dict[str, str] = {
    "shore": "configs/cameras/shore.yaml",
    "pole": "configs/cameras/pole.yaml",
}
CAMERA_ROLE_LABELS: Dict[str, str] = {
    "shore": "Shore camera",
    "pole": "Pole camera",
}


DEFAULTS: Dict[str, Any] = {
    "detector": {
        "onnx": "models/dfine_s_coco.onnx",
        # Detector confidence for all scenes. The COCO model is well
        # calibrated; raise toward 0.55 to cut false persons, lower toward
        # 0.35 to recover recall. The fine-tuned dfine_swimmer model scores
        # much lower, so use ~0.25 when DFINE_ONNX points at it.
        "conf": 0.45,
        # Distance-adaptive confidence. When enabled, far/small person boxes
        # use ``conf_far`` and near/large boxes use ``conf``. The shipped
        # configs/pipeline.yaml enables this; the code default stays off so
        # direct PipelineConfig() users keep the old fixed-threshold behavior.
        "distance_adaptive": False,
        "conf_far": 0.30,
        "far_box_ratio": 0.12,
        "near_box_ratio": 0.28,
        # Camera profile. ``shore`` = full drowning pipeline; ``pole`` =
        # geofence-crossing only (no pose, behaviour, risk, or SR).
        "camera_role": "shore",
        "enable_pose": True,
        "classify_risk": True,
        "drowning_alerts": True,
        "crossing_confirm_hits": 3,
        "pose": "models/pose_landmarker_lite.task",
        "batch_size": 8,
        "tta": False,
        # Required D-FINE + YOLO ensemble. Ultralytics YOLO runs alongside
        # D-FINE on every frame; person boxes are fused by agreement
        # probability and boat/ship/platform boxes are unioned for geofence
        # exclusion. ``yolo_model`` accepts any Ultralytics checkpoint; custom
        # classes like ``drowning`` / ``swimming`` / ``ship`` are mapped by
        # name (stock COCO yolo11s.pt has no drowning class).
        "yolo_model": "yolo11s.pt",
        "yolo_conf": 0.05,
        "yolo_imgsz": 640,
        "yolo_device": None,  # None = auto (CUDA if available, else CPU)
        "yolo_drowning_alert_conf": 0.60,
        "overlap": 0.18,
        "tile_w": None,
        "tile_h": None,
        "enable_sonar": True,
        "enable_water_mask": True,
        "max_pose_tracks": 8,
        "use_learned_risk_model": True,
        # Temporal drowningpackage model (BiGRU + rules over 6s track window).
        "drowning_package": "models/drowningpackage",
        "use_drowning_package": True,
        "drowning_package_mode": "fused",
        "drowning_package_weight": 0.70,
        # Optional appearance classifier (cropped-person CNN). Disabled by
        # default; enable after training tools/train_behavior_classifier.py.
        "behavior_onnx": "models/behavior_clf.onnx",
        "use_behavior_model": False,
        "behavior_weight": 0.55,
        "behavior_interval": 0.5,
        "behavior_min_box": 48.0,
        # Box-focused super-resolution for pose/behaviour crops. Off by
        # default; enable when small/distant people need more pixels.
        "superres": False,
        "superres_model": "models/superres/ESPCN_x2.pb",
        "superres_scale": 2,
        "superres_min_box": 24.0,
        "superres_max_box": 160.0,
        "superres_max_side": 640,
        "superres_sharpen": True,
        "superres_clahe": False,
    },
    "processing": {
        "sample_fps": 2.0,
        "max_upload_mb": 500,
        "force_underwater": False,
    },
    "stream": {
        # ``source`` is the shared fallback.  Set shore_source / pole_source
        # to run both live feeds from different cameras.
        "source": "",
        "shore_source": "",
        "pole_source": "",
        "max_width": 960,
        "min_process_interval": 0.7,
    },
    "geofence": {
        "enabled": None,  # None = use the value in configs/geofence.json
        "config_file": "configs/geofence.json",
    },
    "server": {
        "host": "127.0.0.1",
        "port": 5000,
        "secret_key": "aquaguard-development-key",
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    return default if raw is None else _as_bool(raw)


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load YAML config merged with defaults and environment overrides."""
    config = copy.deepcopy(DEFAULTS)

    candidate = Path(path) if path else DEFAULT_CONFIG_PATH
    if path is None:
        env_path = os.environ.get("AQUAGUARD_CONFIG")
        if env_path:
            candidate = Path(env_path)

    if candidate.is_file():
        try:
            import yaml

            with candidate.open("r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh) or {}
            if not isinstance(loaded, dict):
                print(f"[config] {candidate} is not a mapping; ignoring.")
            else:
                config = _deep_merge(config, loaded)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[config] Could not read {candidate}: {exc}")
    elif path is not None:
        raise FileNotFoundError(f"Config file not found: {candidate}")

    detector = config.setdefault("detector", {})
    processing = config.setdefault("processing", {})
    stream = config.setdefault("stream", {})
    server = config.setdefault("server", {})

    # Environment overrides.
    detector["onnx"] = os.environ.get(
        "DFINE_ONNX", os.environ.get("DFINE_MODEL", detector.get("onnx"))
    )
    if "DFINE_CONF" in os.environ:
        detector["conf"] = float(os.environ["DFINE_CONF"])
    detector["distance_adaptive"] = _env_bool(
        "DISTANCE_ADAPTIVE", bool(detector.get("distance_adaptive", False))
    )
    if "DFINE_CONF_FAR" in os.environ:
        detector["conf_far"] = float(os.environ["DFINE_CONF_FAR"])
    if "FAR_BOX_RATIO" in os.environ:
        detector["far_box_ratio"] = float(os.environ["FAR_BOX_RATIO"])
    if "NEAR_BOX_RATIO" in os.environ:
        detector["near_box_ratio"] = float(os.environ["NEAR_BOX_RATIO"])
    detector["camera_role"] = str(
        os.environ.get("CAMERA_ROLE", detector.get("camera_role", "shore"))
    ).lower()
    detector["enable_pose"] = _env_bool(
        "ENABLE_POSE", bool(detector.get("enable_pose", True))
    )
    detector["classify_risk"] = _env_bool(
        "CLASSIFY_RISK", bool(detector.get("classify_risk", True))
    )
    detector["drowning_alerts"] = _env_bool(
        "DROWNING_ALERTS", bool(detector.get("drowning_alerts", True))
    )
    if "CROSSING_CONFIRM_HITS" in os.environ:
        detector["crossing_confirm_hits"] = int(
            os.environ["CROSSING_CONFIRM_HITS"]
        )
    detector["pose"] = os.environ.get("POSE_MODEL", detector.get("pose"))
    detector["behavior_onnx"] = os.environ.get(
        "BEHAVIOR_ONNX", detector.get("behavior_onnx")
    )
    detector["drowning_package"] = os.environ.get(
        "DROWNING_PACKAGE", detector.get("drowning_package")
    )
    detector["use_drowning_package"] = _env_bool(
        "USE_DROWNING_PACKAGE", bool(detector.get("use_drowning_package", True))
    )
    detector["drowning_package_mode"] = os.environ.get(
        "DROWNING_PACKAGE_MODE", detector.get("drowning_package_mode", "fused")
    )
    if "BATCH_SIZE" in os.environ:
        detector["batch_size"] = int(os.environ["BATCH_SIZE"])
    detector["tta"] = _env_bool("ENABLE_TTA", bool(detector.get("tta")))
    detector["yolo_model"] = os.environ.get(
        "YOLO_MODEL", detector.get("yolo_model", "yolo11s.pt")
    )
    if "YOLO_CONF" in os.environ:
        detector["yolo_conf"] = float(os.environ["YOLO_CONF"])
    if "YOLO_IMGSZ" in os.environ:
        detector["yolo_imgsz"] = int(os.environ["YOLO_IMGSZ"])
    if "YOLO_DEVICE" in os.environ:
        detector["yolo_device"] = os.environ["YOLO_DEVICE"] or None
    if "YOLO_DROWNING_ALERT_CONF" in os.environ:
        detector["yolo_drowning_alert_conf"] = float(
            os.environ["YOLO_DROWNING_ALERT_CONF"]
        )
    detector["superres"] = _env_bool(
        "SUPERRES", bool(detector.get("superres", False))
    )
    detector["superres_model"] = os.environ.get(
        "SUPERRES_MODEL", detector.get("superres_model")
    )
    if "SUPERRES_SCALE" in os.environ:
        detector["superres_scale"] = int(os.environ["SUPERRES_SCALE"])

    if "SAMPLE_FPS" in os.environ:
        processing["sample_fps"] = float(os.environ["SAMPLE_FPS"])
    if "MAX_UPLOAD_MB" in os.environ:
        processing["max_upload_mb"] = int(os.environ["MAX_UPLOAD_MB"])

    stream["source"] = os.environ.get("STREAM_SOURCE", stream.get("source", ""))
    stream["shore_source"] = os.environ.get(
        "STREAM_SOURCE_SHORE", stream.get("shore_source", "")
    )
    stream["pole_source"] = os.environ.get(
        "STREAM_SOURCE_POLE", stream.get("pole_source", "")
    )
    server["host"] = os.environ.get("HOST", server.get("host", "127.0.0.1"))
    if "PORT" in os.environ:
        server["port"] = int(os.environ["PORT"])

    # Resolve model paths so a different CWD does not break startup.
    for key in (
        "onnx", "pose", "behavior_onnx", "superres_model", "drowning_package"
    ):
        value = detector.get(key)
        if value and not Path(value).is_absolute():
            detector[key] = str(PROJECT_ROOT / value)

    return config


def normalize_camera_role(role: Optional[str]) -> str:
    """Return a valid camera role, falling back to ``shore``."""
    value = str(role or "shore").strip().lower()
    return value if value in CAMERA_PROFILE_FILES else "shore"


def load_camera_profile(role: Optional[str]) -> Dict[str, Any]:
    """Load the YAML profile for ``role``.

    The role is forced after environment overrides so a global ``CAMERA_ROLE``
    cannot silently turn a pole job into a shore job (or vice versa). This is
    what lets one upload form process both camera types in the same app.
    """
    role = normalize_camera_role(role)
    path = PROJECT_ROOT / CAMERA_PROFILE_FILES[role]
    config = load_config(str(path)) if path.is_file() else load_config()
    config.setdefault("detector", {})["camera_role"] = role
    return config


def pipeline_kwargs(config: Dict[str, Any]) -> Dict[str, Any]:
    """Translate a loaded config into ``PipelineConfig`` keyword arguments."""
    from detection_pipeline import PipelineConfig

    detector = config.get("detector", {})
    processing = config.get("processing", {})
    defaults = PipelineConfig()
    conf_val = detector.get("conf", defaults.det_conf)
    return {
        "onnx_path": detector.get("onnx", defaults.onnx_path),
        "pose_model_path": detector.get("pose", defaults.pose_model_path),
        "tile_w": detector.get("tile_w", defaults.tile_w),
        "tile_h": detector.get("tile_h", defaults.tile_h),
        "overlap": detector.get("overlap", defaults.overlap),
        "batch_size": int(detector.get("batch_size", defaults.batch_size)),
        "tta": _as_bool(detector.get("tta", defaults.tta)),
        "yolo_model_path": detector.get(
            "yolo_model", defaults.yolo_model_path
        ),
        "yolo_conf": float(detector.get("yolo_conf", defaults.yolo_conf)),
        "yolo_imgsz": int(detector.get("yolo_imgsz", defaults.yolo_imgsz)),
        "yolo_device": detector.get("yolo_device", defaults.yolo_device) or None,
        "yolo_drowning_alert_conf": float(
            detector.get(
                "yolo_drowning_alert_conf", defaults.yolo_drowning_alert_conf
            )
        ),
        "det_conf": float(conf_val) if conf_val is not None else None,
        "distance_adaptive": _as_bool(
            detector.get("distance_adaptive", defaults.distance_adaptive)
        ),
        "conf_far": float(detector.get("conf_far", defaults.conf_far)),
        "far_box_ratio": float(
            detector.get("far_box_ratio", defaults.far_box_ratio)
        ),
        "near_box_ratio": float(
            detector.get("near_box_ratio", defaults.near_box_ratio)
        ),
        "camera_role": str(
            detector.get("camera_role", defaults.camera_role)
        ).lower(),
        "enable_pose": _as_bool(
            detector.get("enable_pose", defaults.enable_pose)
        ),
        "classify_risk": _as_bool(
            detector.get("classify_risk", defaults.classify_risk)
        ),
        "drowning_alerts": _as_bool(
            detector.get("drowning_alerts", defaults.drowning_alerts)
        ),
        "crossing_confirm_hits": int(
            detector.get("crossing_confirm_hits", defaults.crossing_confirm_hits)
        ),
        "enable_sonar": _as_bool(detector.get("enable_sonar", defaults.enable_sonar)),
        "enable_water_mask": _as_bool(
            detector.get("enable_water_mask", defaults.enable_water_mask)
        ),
        "max_pose_tracks": int(
            detector.get("max_pose_tracks", defaults.max_pose_tracks)
        ),
        "use_learned_risk_model": _as_bool(
            detector.get("use_learned_risk_model", defaults.use_learned_risk_model)
        ),
        "behavior_onnx": detector.get("behavior_onnx", defaults.behavior_onnx),
        "use_behavior_model": _as_bool(
            detector.get("use_behavior_model", defaults.use_behavior_model)
        ),
        "behavior_weight": float(
            detector.get("behavior_weight", defaults.behavior_weight)
        ),
        "behavior_interval": float(
            detector.get("behavior_interval", defaults.behavior_interval)
        ),
        "behavior_min_box": float(
            detector.get("behavior_min_box", defaults.behavior_min_box)
        ),
        "superres": _as_bool(
            detector.get("superres", defaults.superres)
        ),
        "superres_model": detector.get(
            "superres_model", defaults.superres_model
        ),
        "superres_scale": int(
            detector.get("superres_scale", defaults.superres_scale)
        ),
        "superres_min_box": float(
            detector.get("superres_min_box", defaults.superres_min_box)
        ),
        "superres_max_box": float(
            detector.get("superres_max_box", defaults.superres_max_box)
        ),
        "superres_max_side": int(
            detector.get("superres_max_side", defaults.superres_max_side)
        ),
        "superres_sharpen": _as_bool(
            detector.get("superres_sharpen", defaults.superres_sharpen)
        ),
        "superres_clahe": _as_bool(
            detector.get("superres_clahe", defaults.superres_clahe)
        ),
        "drowning_package_dir": detector.get(
            "drowning_package", defaults.drowning_package_dir
        ),
        "use_drowning_package": _as_bool(
            detector.get("use_drowning_package", defaults.use_drowning_package)
        ),
        "drowning_package_mode": str(
            detector.get("drowning_package_mode", defaults.drowning_package_mode)
        ),
        "drowning_package_weight": float(
            detector.get("drowning_package_weight", defaults.drowning_package_weight)
        ),
        "force_underwater": _as_bool(
            processing.get("force_underwater", defaults.force_underwater)
        ),
        "geofence": config.get("geofence", {}),
    }
