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
   ``YOLO_DROWNING_ALERT_CONF``, ``YOLO_DROWNING_CONFIRM_HITS``,
   ``YOLO_DROWNING_MIN_RISK_SCORE``, ``YOLO_DROWNING_MIN_WATER_RATIO``,
   ``YOLO_DROWNING_EMA_ALPHA``, ``YOLO_DROWNING_EXIT_CONF``,
   ``SWIMMING_TRACK_OVERRIDE``, ``SWIMMING_MOVE_MIN_BODY_LENGTHS``,
   ``SWIMMING_MOVE_MIN_OBSERVATIONS``, ``SWIMMING_OBSERVE_SECONDS``,
   ``SWIMMING_OBSERVE_MIN_OBSERVATIONS``,
   ``SWIMMING_FORWARD_MIN_OBSERVATIONS``,
   ``SWIMMING_FORWARD_MIN_NET_BODY_LENGTHS``,
   ``SWIMMING_HORIZONTAL_MAX_ANGLE_DEG``,
   ``SWIMMING_HORIZONTAL_ASPECT_RATIO``, ``TRACKER``,
   ``BYTETRACK_HIGH_THRESH``, ``BYTETRACK_LOW_THRESH``,
   ``BYTETRACK_NEW_TRACK_THRESH``, ``BYTETRACK_MATCH_THRESH``,
   ``BYTETRACK_TRACK_BUFFER``, ``BYTETRACK_FUSE_SCORE``,
   ``TUBE_MODEL_PATH``, ``TUBE_CONF``, ``TUBE_IMGSZ``, ``TUBE_DEVICE``,
   ``TUBE_CONFIRM_HITS``, ``TUBE_OVERLAP_HITS``, ``TUBE_MIN_OVERLAP``,
   ``ALERT_CONFIRM_HITS``, ``DROWNING_PACKAGE_WEIGHT``,
   ``USE_YOLO``, ``USE_DFINE``,
   ``DFINE_PLATFORM_ONLY``, ``DFINE_PLATFORM_CONF``, ``STREAM_SOURCE``,
   ``MAX_UPLOAD_MB``, ``HOST``, ``PORT``).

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
        # Stock COCO D-FINE ONNX platform detector (COCO boat / surfboard).
        # With ``dfine_platform_only`` enabled it only supplies platform
        # boxes; YOLO supplies person/drowning boxes. The optional
        # dfine_swimmer checkpoint has buoy/life_saving_appliances classes
        # but measured at conf 0.20 it emits 44-257 false platform boxes per
        # frame, so it is not the default.
        "onnx": "models/dfine_s_coco.onnx",
        # Detector confidence for all scenes. Raise toward 0.55 to cut false
        # persons, lower toward 0.35 to recover recall. In the default hybrid
        # mode YOLO persons are filtered by the distance-adaptive values below.
        "conf": 0.15,
        # Distance-adaptive confidence. When enabled, far/small person boxes
        # use ``conf_far`` and near/large boxes use ``conf``. The shipped
        # configs/pipeline.yaml enables this; the code default stays off so
        # direct PipelineConfig() users keep the old fixed-threshold behavior.
        "distance_adaptive": False,
        "conf_far": 0.10,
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
        # Detector routing. YOLO (fine-tuned best.pt) detects persons and
        # drowning/swimming; D-FINE runs alongside it in platform-only mode
        # to detect boats/ships/floating objects. Set dfine_platform_only:
        # false to restore the legacy D-FINE + YOLO person ensemble.
        "use_dfine": True,
        "use_yolo": True,
        "dfine_platform_only": True,
        "dfine_platform_conf": 0.40,
        "platform_box_confirm_hits": 2,
        "yolo_model": "best.pt",
        "yolo_conf": 0.02,
        "yolo_imgsz": 640,
        "yolo_device": None,  # None = auto (CUDA if available, else CPU)
        "yolo_drowning_alert_conf": 0.30,
        "yolo_drowning_confirm_hits": 2,
        "yolo_drowning_min_risk_score": 0.20,
        "yolo_drowning_min_water_ratio": 0.20,
        "yolo_drowning_ema_alpha": 0.50,
        "yolo_drowning_exit_conf": 0.20,
        # Track-level observe-then-decide confirmation. While a suspicious
        # track is being observed the model keeps its DROWNING/DISTRESS
        # judgement but alerts are deferred. If the tracked person moves to
        # another location (camera-compensated) by at least
        # swimming_move_min_body_lengths body lengths they are confirmed as a
        # swimmer; if the observation window ends with no location change the
        # deferred drowning/distress alert fires. Acute distress cues still win.
        "swimming_track_override": True,
        "swimming_move_min_body_lengths": 1.0,
        "swimming_move_min_observations": 2,
        "swimming_observe_seconds": 1.5,
        "swimming_observe_min_observations": 3,
        "swimming_forward_window_seconds": 6.0,
        "swimming_forward_min_observations": 4,
        "swimming_forward_min_net_body_lengths": 0.75,
        "swimming_forward_min_straightness": 0.50,
        "swimming_horizontal_max_angle_deg": 40.0,
        "swimming_horizontal_min_pose_observations": 3,
        "swimming_horizontal_aspect_ratio": 1.35,
        "swimming_horizontal_min_motion_body_lengths": 0.50,
        # Person tracker backend and adapted ByteTrack thresholds.  ByteTrack
        # keeps one ID for the same person across frames/motion; the adapted
        # values cover low-confidence detections at 2 FPS (stock 0.25 high
        # threshold dropped most of them).  Set tracker: custom to restore
        # the legacy IoU + distance PersonTracker.
        "tracker": "bytetrack",
        "bytetrack_high_thresh": 0.10,
        "bytetrack_low_thresh": 0.05,
        "bytetrack_new_track_thresh": 0.10,
        "bytetrack_match_thresh": 0.8,
        "bytetrack_track_buffer": 3,
        "bytetrack_fuse_score": False,
        # Optional separate tube/flotation detector (empty path disables it).
        # A confirmed tube box must overlap a person for tube_overlap_hits
        # consecutive confirmed observations before calm-posture suppression
        # is allowed; active distress/face-down cues always preserve alerts.
        "tube_model_path": "",
        "tube_conf": 0.25,
        "tube_imgsz": 640,
        "tube_device": None,
        "tube_confirm_hits": 2,
        "tube_overlap_hits": 2,
        "tube_min_overlap": 0.20,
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
        # Temporal-model cue must be corroborated by motion/pose cues.
        "drowning_package_weight": 0.35,
        # Consecutive confirmed DISTRESS/DROWNING observations before alert.
        "alert_confirm_hits": 2,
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
        # Person must overlap a platform for this many frames before being
        # suppressed; shipped configs use 2.
        "platform_confirm_hits": 2,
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
    if "DROWNING_PACKAGE_WEIGHT" in os.environ:
        detector["drowning_package_weight"] = float(
            os.environ["DROWNING_PACKAGE_WEIGHT"]
        )
    if "ALERT_CONFIRM_HITS" in os.environ:
        detector["alert_confirm_hits"] = int(
            os.environ["ALERT_CONFIRM_HITS"]
        )
    if "BATCH_SIZE" in os.environ:
        detector["batch_size"] = int(os.environ["BATCH_SIZE"])
    detector["tta"] = _env_bool("ENABLE_TTA", bool(detector.get("tta")))
    detector["use_yolo"] = _env_bool(
        "USE_YOLO", bool(detector.get("use_yolo", True))
    )
    detector["use_dfine"] = _env_bool(
        "USE_DFINE", bool(detector.get("use_dfine", True))
    )
    detector["dfine_platform_only"] = _env_bool(
        "DFINE_PLATFORM_ONLY",
        bool(detector.get("dfine_platform_only", True)),
    )
    if "DFINE_PLATFORM_CONF" in os.environ:
        detector["dfine_platform_conf"] = float(
            os.environ["DFINE_PLATFORM_CONF"]
        )
    if "PLATFORM_BOX_CONFIRM_HITS" in os.environ:
        detector["platform_box_confirm_hits"] = int(
            os.environ["PLATFORM_BOX_CONFIRM_HITS"]
        )
    detector["yolo_model"] = os.environ.get(
        "YOLO_MODEL", detector.get("yolo_model", "best.pt")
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
    if "YOLO_DROWNING_CONFIRM_HITS" in os.environ:
        detector["yolo_drowning_confirm_hits"] = int(
            os.environ["YOLO_DROWNING_CONFIRM_HITS"]
        )
    if "YOLO_DROWNING_MIN_RISK_SCORE" in os.environ:
        detector["yolo_drowning_min_risk_score"] = float(
            os.environ["YOLO_DROWNING_MIN_RISK_SCORE"]
        )
    if "YOLO_DROWNING_MIN_WATER_RATIO" in os.environ:
        detector["yolo_drowning_min_water_ratio"] = float(
            os.environ["YOLO_DROWNING_MIN_WATER_RATIO"]
        )
    if "YOLO_DROWNING_EMA_ALPHA" in os.environ:
        detector["yolo_drowning_ema_alpha"] = float(
            os.environ["YOLO_DROWNING_EMA_ALPHA"]
        )
    if "YOLO_DROWNING_EXIT_CONF" in os.environ:
        detector["yolo_drowning_exit_conf"] = float(
            os.environ["YOLO_DROWNING_EXIT_CONF"]
        )
    detector["swimming_track_override"] = _env_bool(
        "SWIMMING_TRACK_OVERRIDE",
        bool(detector.get("swimming_track_override", True)),
    )
    if "SWIMMING_MOVE_MIN_BODY_LENGTHS" in os.environ:
        detector["swimming_move_min_body_lengths"] = float(
            os.environ["SWIMMING_MOVE_MIN_BODY_LENGTHS"]
        )
    if "SWIMMING_MOVE_MIN_OBSERVATIONS" in os.environ:
        detector["swimming_move_min_observations"] = int(
            os.environ["SWIMMING_MOVE_MIN_OBSERVATIONS"]
        )
    if "SWIMMING_OBSERVE_SECONDS" in os.environ:
        detector["swimming_observe_seconds"] = float(
            os.environ["SWIMMING_OBSERVE_SECONDS"]
        )
    if "SWIMMING_OBSERVE_MIN_OBSERVATIONS" in os.environ:
        detector["swimming_observe_min_observations"] = int(
            os.environ["SWIMMING_OBSERVE_MIN_OBSERVATIONS"]
        )
    if "SWIMMING_FORWARD_MIN_OBSERVATIONS" in os.environ:
        detector["swimming_forward_min_observations"] = int(
            os.environ["SWIMMING_FORWARD_MIN_OBSERVATIONS"]
        )
    if "SWIMMING_FORWARD_MIN_NET_BODY_LENGTHS" in os.environ:
        detector["swimming_forward_min_net_body_lengths"] = float(
            os.environ["SWIMMING_FORWARD_MIN_NET_BODY_LENGTHS"]
        )
    if "SWIMMING_HORIZONTAL_MAX_ANGLE_DEG" in os.environ:
        detector["swimming_horizontal_max_angle_deg"] = float(
            os.environ["SWIMMING_HORIZONTAL_MAX_ANGLE_DEG"]
        )
    if "SWIMMING_HORIZONTAL_ASPECT_RATIO" in os.environ:
        detector["swimming_horizontal_aspect_ratio"] = float(
            os.environ["SWIMMING_HORIZONTAL_ASPECT_RATIO"]
        )
    detector["tracker"] = str(
        os.environ.get("TRACKER", detector.get("tracker", "bytetrack"))
    ).lower()
    if "BYTETRACK_HIGH_THRESH" in os.environ:
        detector["bytetrack_high_thresh"] = float(
            os.environ["BYTETRACK_HIGH_THRESH"]
        )
    if "BYTETRACK_LOW_THRESH" in os.environ:
        detector["bytetrack_low_thresh"] = float(
            os.environ["BYTETRACK_LOW_THRESH"]
        )
    if "BYTETRACK_NEW_TRACK_THRESH" in os.environ:
        detector["bytetrack_new_track_thresh"] = float(
            os.environ["BYTETRACK_NEW_TRACK_THRESH"]
        )
    if "BYTETRACK_MATCH_THRESH" in os.environ:
        detector["bytetrack_match_thresh"] = float(
            os.environ["BYTETRACK_MATCH_THRESH"]
        )
    if "BYTETRACK_TRACK_BUFFER" in os.environ:
        detector["bytetrack_track_buffer"] = int(
            os.environ["BYTETRACK_TRACK_BUFFER"]
        )
    detector["bytetrack_fuse_score"] = _env_bool(
        "BYTETRACK_FUSE_SCORE", bool(detector.get("bytetrack_fuse_score", False))
    )
    tube_model_path = (
        detector.get("tube_model_path")
        or detector.get("tube_model")
        or ""
    )
    detector["tube_model_path"] = os.environ.get(
        "TUBE_MODEL_PATH",
        os.environ.get("TUBE_MODEL", tube_model_path),
    )
    if "TUBE_CONF" in os.environ:
        detector["tube_conf"] = float(os.environ["TUBE_CONF"])
    if "TUBE_IMGSZ" in os.environ:
        detector["tube_imgsz"] = int(os.environ["TUBE_IMGSZ"])
    if "TUBE_DEVICE" in os.environ:
        detector["tube_device"] = os.environ["TUBE_DEVICE"] or None
    if "TUBE_CONFIRM_HITS" in os.environ:
        detector["tube_confirm_hits"] = int(
            os.environ["TUBE_CONFIRM_HITS"]
        )
    if "TUBE_OVERLAP_HITS" in os.environ:
        detector["tube_overlap_hits"] = int(
            os.environ["TUBE_OVERLAP_HITS"]
        )
    if "TUBE_MIN_OVERLAP" in os.environ:
        detector["tube_min_overlap"] = float(
            os.environ["TUBE_MIN_OVERLAP"]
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
        "use_dfine": _as_bool(
            detector.get("use_dfine", defaults.use_dfine)
        ),
        "use_yolo": _as_bool(
            detector.get("use_yolo", defaults.use_yolo)
        ),
        "dfine_platform_only": _as_bool(
            detector.get(
                "dfine_platform_only", defaults.dfine_platform_only
            )
        ),
        "dfine_platform_conf": float(
            detector.get(
                "dfine_platform_conf", defaults.dfine_platform_conf
            )
        ),
        "platform_box_confirm_hits": int(
            detector.get(
                "platform_box_confirm_hits",
                defaults.platform_box_confirm_hits,
            )
        ),
        "yolo_model_path": str(detector.get(
            "yolo_model", defaults.yolo_model_path
        )),
        "yolo_conf": float(detector.get("yolo_conf", defaults.yolo_conf)),
        "yolo_imgsz": int(detector.get("yolo_imgsz", defaults.yolo_imgsz)),
        "yolo_device": detector.get("yolo_device", defaults.yolo_device) or None,
        "yolo_drowning_alert_conf": float(
            detector.get(
                "yolo_drowning_alert_conf", defaults.yolo_drowning_alert_conf
            )
        ),
        "yolo_drowning_confirm_hits": int(
            detector.get(
                "yolo_drowning_confirm_hits",
                defaults.yolo_drowning_confirm_hits,
            )
        ),
        "yolo_drowning_min_risk_score": float(
            detector.get(
                "yolo_drowning_min_risk_score",
                defaults.yolo_drowning_min_risk_score,
            )
        ),
        "yolo_drowning_min_water_ratio": float(
            detector.get(
                "yolo_drowning_min_water_ratio",
                defaults.yolo_drowning_min_water_ratio,
            )
        ),
        "yolo_drowning_ema_alpha": float(
            detector.get(
                "yolo_drowning_ema_alpha",
                defaults.yolo_drowning_ema_alpha,
            )
        ),
        "yolo_drowning_exit_conf": float(
            detector.get(
                "yolo_drowning_exit_conf",
                defaults.yolo_drowning_exit_conf,
            )
        ),
        "swimming_track_override": _as_bool(
            detector.get(
                "swimming_track_override",
                defaults.swimming_track_override,
            )
        ),
        "swimming_move_min_body_lengths": float(
            detector.get(
                "swimming_move_min_body_lengths",
                defaults.swimming_move_min_body_lengths,
            )
        ),
        "swimming_move_min_observations": int(
            detector.get(
                "swimming_move_min_observations",
                defaults.swimming_move_min_observations,
            )
        ),
        "swimming_observe_seconds": float(
            detector.get(
                "swimming_observe_seconds",
                defaults.swimming_observe_seconds,
            )
        ),
        "swimming_observe_min_observations": int(
            detector.get(
                "swimming_observe_min_observations",
                defaults.swimming_observe_min_observations,
            )
        ),
        "swimming_forward_window_seconds": float(
            detector.get(
                "swimming_forward_window_seconds",
                defaults.swimming_forward_window_seconds,
            )
        ),
        "swimming_forward_min_observations": int(
            detector.get(
                "swimming_forward_min_observations",
                defaults.swimming_forward_min_observations,
            )
        ),
        "swimming_forward_min_net_body_lengths": float(
            detector.get(
                "swimming_forward_min_net_body_lengths",
                defaults.swimming_forward_min_net_body_lengths,
            )
        ),
        "swimming_forward_min_straightness": float(
            detector.get(
                "swimming_forward_min_straightness",
                defaults.swimming_forward_min_straightness,
            )
        ),
        "swimming_horizontal_max_angle_deg": float(
            detector.get(
                "swimming_horizontal_max_angle_deg",
                defaults.swimming_horizontal_max_angle_deg,
            )
        ),
        "swimming_horizontal_min_pose_observations": int(
            detector.get(
                "swimming_horizontal_min_pose_observations",
                defaults.swimming_horizontal_min_pose_observations,
            )
        ),
        "swimming_horizontal_aspect_ratio": float(
            detector.get(
                "swimming_horizontal_aspect_ratio",
                defaults.swimming_horizontal_aspect_ratio,
            )
        ),
        "swimming_horizontal_min_motion_body_lengths": float(
            detector.get(
                "swimming_horizontal_min_motion_body_lengths",
                defaults.swimming_horizontal_min_motion_body_lengths,
            )
        ),
        "tracker": str(
            detector.get("tracker", defaults.tracker) or defaults.tracker
        ),
        "bytetrack_high_thresh": float(
            detector.get(
                "bytetrack_high_thresh", defaults.bytetrack_high_thresh
            )
        ),
        "bytetrack_low_thresh": float(
            detector.get("bytetrack_low_thresh", defaults.bytetrack_low_thresh)
        ),
        "bytetrack_new_track_thresh": float(
            detector.get(
                "bytetrack_new_track_thresh",
                defaults.bytetrack_new_track_thresh,
            )
        ),
        "bytetrack_match_thresh": float(
            detector.get(
                "bytetrack_match_thresh", defaults.bytetrack_match_thresh
            )
        ),
        "bytetrack_track_buffer": int(
            detector.get(
                "bytetrack_track_buffer", defaults.bytetrack_track_buffer
            )
        ),
        "bytetrack_fuse_score": _as_bool(
            detector.get("bytetrack_fuse_score", defaults.bytetrack_fuse_score)
        ),
        "tube_model_path": str(
            detector.get("tube_model_path")
            or detector.get("tube_model")
            or defaults.tube_model_path
        ),
        "tube_conf": float(
            detector.get("tube_conf", defaults.tube_conf)
        ),
        "tube_imgsz": int(
            detector.get("tube_imgsz", defaults.tube_imgsz)
        ),
        "tube_device": (
            detector.get("tube_device", defaults.tube_device) or None
        ),
        "tube_confirm_hits": int(
            detector.get("tube_confirm_hits", defaults.tube_confirm_hits)
        ),
        "tube_overlap_hits": int(
            detector.get("tube_overlap_hits", defaults.tube_overlap_hits)
        ),
        "tube_min_overlap": float(
            detector.get("tube_min_overlap", defaults.tube_min_overlap)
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
        "alert_confirm_hits": int(
            detector.get("alert_confirm_hits", defaults.alert_confirm_hits)
        ),
        "force_underwater": _as_bool(
            processing.get("force_underwater", defaults.force_underwater)
        ),
        "geofence": config.get("geofence", {}),
    }
