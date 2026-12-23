"""
app.py
======
OceanGuard AI — drowning detection web application.

The original Flask app only drew a frame counter on the video.  This version
runs the full detection pipeline:

    upload -> background job -> YOLO / D-FINE + pose + risk engine -> annotated MP4
           -> de-duplicated alert log -> results dashboard

It also serves a live MJPEG dashboard (``/stream``) so the same pipeline can
be pointed at a beach camera, an underwater camera or a sonar feed.

Run:
    python app.py
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    url_for,
    flash,
)
from werkzeug.utils import secure_filename

from config import (
    CAMERA_ROLE_LABELS,
    load_camera_profile,
    load_config,
    normalize_camera_role,
    pipeline_kwargs,
)
from detection_pipeline import DetectionPipeline, PipelineConfig
from geofence import Geofence
from video_processor import VideoProcessor


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "uploads"
OUTPUT_FOLDER = BASE_DIR / "outputs"
CAMERA_LOCATIONS_PATH = BASE_DIR / "configs" / "camera_locations.json"
UPLOAD_FOLDER.mkdir(exist_ok=True)
OUTPUT_FOLDER.mkdir(exist_ok=True)
CAMERA_LOCATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)

CONFIG = load_config()
DEFAULT_CAMERA_ROLE = normalize_camera_role(
    CONFIG.get("detector", {}).get("camera_role", "shore")
)
DEFAULT_PROFILE = load_camera_profile(DEFAULT_CAMERA_ROLE)
# Edit the geofence file that belongs to the default camera profile.
GEOFENCE_CONFIG_REL = str(
    DEFAULT_PROFILE.get("geofence", {}).get(
        "config_file", "configs/geofence.json"
    )
)
GEOFENCE_PATH = Path(GEOFENCE_CONFIG_REL)
if not GEOFENCE_PATH.is_absolute():
    GEOFENCE_PATH = BASE_DIR / GEOFENCE_PATH
ONNX_PATH = DEFAULT_PROFILE["detector"]["onnx"]
POSE_MODEL_PATH = DEFAULT_PROFILE["detector"]["pose"]
YOLO_MODEL_PATH = DEFAULT_PROFILE["detector"].get("yolo_model", "best.pt")
USE_DFINE = bool(DEFAULT_PROFILE["detector"].get("use_dfine", True))
DFINE_PLATFORM_ONLY = bool(
    DEFAULT_PROFILE["detector"].get("dfine_platform_only", True)
)


def geofence_path_for_role(role: str):
    """Return the geofence file and relative path for a camera role."""
    profile = load_camera_profile(role)
    relative = str(
        profile.get("geofence", {}).get("config_file", "configs/geofence.json")
    )
    path = Path(relative)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path, relative


# --------------------------------------------------
# CAMERA LOCATIONS
# --------------------------------------------------

DEFAULT_CAMERA_LOCATIONS = {
    "shore": {
        "label": "Shore camera",
        "lat": None,
        "lng": None,
        "heading": None,
        "fov": 70.0,
        "zoom": 16,
        "updated_at": None,
    },
    "pole": {
        "label": "Pole camera",
        "lat": None,
        "lng": None,
        "heading": None,
        "fov": 70.0,
        "zoom": 16,
        "updated_at": None,
    },
}


def _camera_location_default(role: str) -> dict:
    role = normalize_camera_role(role)
    return dict(DEFAULT_CAMERA_LOCATIONS[role])


def load_camera_locations() -> dict:
    """Read the persistent camera locations JSON, filling in defaults."""
    locations = {
        role: _camera_location_default(role)
        for role in DEFAULT_CAMERA_LOCATIONS
    }
    if not CAMERA_LOCATIONS_PATH.exists():
        return locations

    try:
        with CAMERA_LOCATIONS_PATH.open("r", encoding="utf-8") as fh:
            saved = json.load(fh)
    except (OSError, ValueError) as exc:
        app.logger.warning("Could not read camera locations: %s", exc)
        return locations

    if not isinstance(saved, dict):
        return locations

    for role in locations:
        entry = saved.get(role)
        if isinstance(entry, dict):
            locations[role].update(entry)
    return locations


def save_camera_locations(locations: dict):
    """Atomically persist camera locations so a crash cannot truncate it."""
    CAMERA_LOCATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = CAMERA_LOCATIONS_PATH.with_suffix(".json.tmp")
    with temp_path.open("w", encoding="utf-8") as fh:
        json.dump(locations, fh, indent=2)
        fh.write("\n")
    os.replace(temp_path, CAMERA_LOCATIONS_PATH)


def camera_location_for_role(role: str) -> dict:
    role = normalize_camera_role(role)
    return dict(load_camera_locations().get(role, _camera_location_default(role)))


def _optional_float(value, field: str):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a number")


def _frame_position_label(frame_x) -> str:
    if frame_x is None:
        return "Frame position unknown"
    try:
        x = float(frame_x)
    except (TypeError, ValueError):
        return "Frame position unknown"
    if x < 0.34:
        return "Left of frame"
    if x > 0.66:
        return "Right of frame"
    return "Centre of frame"


def _approx_person_position(camera: dict, event: dict) -> Optional[dict]:
    """Estimate a person pin from the camera pose and their frame position.

    This is intentionally labelled approximate.  It assumes the camera is
    level, the person is about 1.7 m tall, and the box height is a usable
    distance proxy.  If no heading has been configured, the pin stays on the
    camera itself instead of inventing a direction.
    """
    lat = camera.get("lat")
    lng = camera.get("lng")
    if lat is None or lng is None:
        return None

    try:
        lat = float(lat)
        lng = float(lng)
    except (TypeError, ValueError):
        return None

    heading = camera.get("heading")
    if heading is None or heading == "":
        return {
            "lat": round(lat, 7),
            "lng": round(lng, 7),
            "approximate": False,
            "distance_m": None,
            "bearing": None,
            "note": (
                "Camera heading is not set; the event pin is at the "
                "camera location."
            ),
        }

    try:
        heading = float(heading) % 360.0
        fov = float(camera.get("fov") or 70.0)
    except (TypeError, ValueError):
        heading = 0.0
        fov = 70.0

    fov = max(10.0, min(170.0, fov))
    frame_x = event.get("frame_x")
    try:
        frame_x = 0.5 if frame_x is None else float(frame_x)
    except (TypeError, ValueError):
        frame_x = 0.5
    frame_x = max(0.0, min(1.0, frame_x))

    distance = 25.0
    bbox_h = event.get("bbox_height_ratio")
    if bbox_h is not None:
        try:
            bbox_h = float(bbox_h)
        except (TypeError, ValueError):
            bbox_h = 0.0
        if bbox_h > 0.0:
            frame_w = event.get("frame_width") or 16.0
            frame_h = event.get("frame_height") or 9.0
            try:
                aspect = float(frame_w) / max(1.0, float(frame_h))
            except (TypeError, ValueError):
                aspect = 16.0 / 9.0
            # Convert horizontal FOV to vertical FOV for the distance
            # estimate.  A typical person is assumed to be 1.7 m tall.
            vfov = 2.0 * math.atan(
                math.tan(math.radians(fov) / 2.0) / max(0.1, aspect)
            )
            distance = 1.7 / max(
                0.02, 2.0 * math.tan(vfov / 2.0) * bbox_h
            )
    distance = max(3.0, min(120.0, distance))

    bearing = (heading + (frame_x - 0.5) * fov) % 360.0
    dlat = distance * math.cos(math.radians(bearing)) / 111320.0
    dlng = (
        distance
        * math.sin(math.radians(bearing))
        / (111320.0 * max(0.1, math.cos(math.radians(lat))))
    )
    return {
        "lat": round(lat + dlat, 7),
        "lng": round(lng + dlng, 7),
        "approximate": True,
        "distance_m": round(distance, 1),
        "bearing": round(bearing, 1),
        "note": (
            "Approximate pin calculated from the camera heading, field of "
            "view, and the person's position in the footage."
        ),
    }


def build_map_events(alerts: list, camera: dict) -> list:
    events = []
    for alert in alerts:
        level = alert.get("risk_level")
        if level not in ("DROWNING", "DISTRESS", "GEOFENCE"):
            continue
        position = _approx_person_position(camera, alert)
        snapshot_name = alert.get("snapshot_name")
        events.append({
            "timestamp": float(alert.get("timestamp") or 0.0),
            "track_id": alert.get("track_id"),
            "risk_level": level,
            "alert_type": alert.get("alert_type"),
            "confidence": alert.get("confidence"),
            "reasons": alert.get("reasons") or "",
            "geofence_zone": alert.get("geofence_zone"),
            "frame_position": _frame_position_label(alert.get("frame_x")),
            "snapshot_name": snapshot_name,
            "snapshot_url": (
                url_for("output_file", filename=snapshot_name)
                if snapshot_name else None
            ),
            "lat": position["lat"] if position else None,
            "lng": position["lng"] if position else None,
            "approximate": position["approximate"] if position else False,
            "distance_m": position["distance_m"] if position else None,
            "bearing": position["bearing"] if position else None,
            "location_note": (
                position["note"] if position
                else "Camera location is not set."
            ),
        })
    events.sort(key=lambda e: e["timestamp"])
    return events

IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp"}
VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "m4v", "webm"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

DEFAULT_SAMPLE_FPS = float(CONFIG["processing"]["sample_fps"])
MAX_ALERTS_KEPT = 200

app = Flask(__name__)
app.secret_key = os.environ.get(
    "SECRET_KEY", CONFIG["server"].get("secret_key", "aquaguard-development-key")
)
app.config["MAX_CONTENT_LENGTH"] = int(
    CONFIG["processing"]["max_upload_mb"]
) * 1024 * 1024


# --------------------------------------------------
# PIPELINE SINGLETON
# --------------------------------------------------

_pipelines: Dict[str, DetectionPipeline] = {}
_pipeline_lock = threading.Lock()
_job_lock = threading.Lock()
_process_lock = threading.Lock()


def _new_pipeline(role: str = DEFAULT_CAMERA_ROLE) -> DetectionPipeline:
    role = normalize_camera_role(role)
    profile = load_camera_profile(role)
    return DetectionPipeline(config=PipelineConfig(**pipeline_kwargs(profile)))


def get_pipeline(role: Optional[str] = None) -> DetectionPipeline:
    """Return the cached pipeline for a camera role.

    Uploads can select ``shore`` or ``pole`` independently. Each role gets its
    own pipeline so tracker/risk state never leaks between camera types. The
    heavy jobs are still serialised by ``_process_lock`` in ``_run_job``.
    """
    role = normalize_camera_role(role or DEFAULT_CAMERA_ROLE)
    with _pipeline_lock:
        if role not in _pipelines:
            print(f"[app] Loading {CAMERA_ROLE_LABELS.get(role, role)} pipeline…")
            _pipelines[role] = _new_pipeline(role)
            print(f"[app] {role} pipeline ready.")
        return _pipelines[role]


# --------------------------------------------------
# JOB MANAGER
# --------------------------------------------------

class Job:
    def __init__(self, job_id: str, file_path: str, file_type: str,
                 original_name: str, options: dict):
        self.id = job_id
        self.file_path = file_path
        self.file_type = file_type
        self.original_name = original_name
        self.options = options
        self.status = "queued"       # queued | running | done | error
        self.progress = 0.0
        self.message = "Queued…"
        self.result: Optional[dict] = None
        self.error: Optional[str] = None
        self.created = time.time()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "status": self.status,
            "progress": round(self.progress, 3),
            "message": self.message,
            "error": self.error,
            "result": self.result,
            "original_name": self.original_name,
            "file_type": self.file_type,
            "camera_role": self.options.get(
                "camera_role", DEFAULT_CAMERA_ROLE
            ),
        }


_jobs: Dict[str, Job] = {}


def _update_job(job: Job, fraction: float, message: str):
    job.progress = max(0.0, min(1.0, float(fraction)))
    job.message = message


def _run_job(job: Job):
    try:
        with _process_lock:          # one heavy job at a time on CPU
            pipeline = get_pipeline(job.options.get("camera_role"))
            processor = VideoProcessor(pipeline)

            job.status = "running"
            _update_job(job, 0.01, "Starting pipeline…")

            def report(fraction: float, message: str):
                _update_job(job, fraction, message)

            if job.file_type == "image":
                result = processor.process_image(
                    job.file_path,
                    str(OUTPUT_FOLDER),
                    force_underwater=(
                        True if job.options.get("force_underwater") else None
                    ),
                    progress=report,
                    job_id=job.id,
                )
            else:
                result = processor.process(
                    job.file_path,
                    str(OUTPUT_FOLDER),
                    sample_fps=job.options.get("sample_fps", DEFAULT_SAMPLE_FPS),
                    max_frames=job.options.get("max_frames", 0),
                    force_underwater=(
                        True if job.options.get("force_underwater") else None
                    ),
                    progress=report,
                    job_id=job.id,
                )

            if not result.success:
                job.status = "error"
                job.error = result.error or "Processing failed."
                job.message = job.error
                return

            job.result = result.as_dict()
            job.status = "done"
            job.progress = 1.0
            job.message = "Complete"
    except Exception as exc:  # pragma: no cover - defensive
        job.status = "error"
        job.error = str(exc)
        job.message = f"Processing failed: {exc}"
        app.logger.exception("Job %s failed", job.id)


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def allowed_file(filename: str) -> bool:
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def _cleanup_old_jobs(max_age_seconds: int = 6 * 3600):
    now = time.time()
    with _job_lock:
        stale = [jid for jid, job in _jobs.items()
                 if now - job.created > max_age_seconds]
        for jid in stale:
            _jobs.pop(jid, None)


# --------------------------------------------------
# ROUTES
# --------------------------------------------------

@app.route("/")
def home():
    return render_template(
        "index.html",
        max_upload_mb=CONFIG["processing"]["max_upload_mb"],
    )


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        flash("Please select a file.")
        return redirect(url_for("home"))

    file = request.files["file"]
    if not file.filename:
        flash("No file selected.")
        return redirect(url_for("home"))

    if not allowed_file(file.filename):
        flash("Unsupported file type.")
        return redirect(url_for("home"))

    original_name = secure_filename(file.filename)
    extension = original_name.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{extension}"
    file_path = UPLOAD_FOLDER / unique_name
    file.save(str(file_path))

    file_type = "image" if extension in IMAGE_EXTENSIONS else "video"

    camera_role = normalize_camera_role(
        request.form.get("camera_role", DEFAULT_CAMERA_ROLE)
    )
    options = {
        "force_underwater": request.form.get("force_underwater") == "1",
        "sample_fps": float(request.form.get("sample_fps", DEFAULT_SAMPLE_FPS)),
        "camera_role": camera_role,
    }

    job_id = uuid.uuid4().hex[:12]
    job = Job(job_id, str(file_path), file_type, original_name, options)

    with _job_lock:
        _jobs[job_id] = job

    _cleanup_old_jobs()

    thread = threading.Thread(target=_run_job, args=(job,), daemon=True)
    thread.start()

    return redirect(url_for("results", job_id=job_id))


@app.route("/results/<job_id>")
def results(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        flash("That analysis session has expired. Please upload again.")
        return redirect(url_for("home"))

    job_role = normalize_camera_role(
        job.options.get("camera_role", DEFAULT_CAMERA_ROLE)
    )
    try:
        profile_conf = pipeline_kwargs(load_camera_profile(job_role)).get(
            "det_conf"
        )
    except Exception:
        profile_conf = None

    base_camera_location = camera_location_for_role(job_role)

    # Base metadata that the template can always render.
    context = {
        "job_id": job.id,
        "original_name": job.original_name,
        "filename": Path(job.file_path).name,
        "file_type": job.file_type,
        "camera_role": job_role,
        "camera_role_label": CAMERA_ROLE_LABELS.get(job_role, job_role),
        "processing": job.status in ("queued", "running"),
        "scene_type": "surface",
        "conf_threshold": profile_conf if profile_conf is not None else "0.15",
        "width": 0,
        "height": 0,
        "fps": 0,
        "output_fps": 0,
        "frame_count": 0,
        "processed_count": 0,
        "duration": 0,
        "alerts": [],
        "drowning_count": 0,
        "distress_count": 0,
        "normal_count": 0,
        "unknown_count": 0,
        "geofence_count": 0,
        "geofence_alert_count": 0,
        "csv_name": None,
        "alerts_csv_name": None,
        "output_name": None,
        "preview_name": None,
        "stats": {},
        "risk_people": [],
        "camera_location": base_camera_location,
        "map_events": [],
        "map_data": {"camera": base_camera_location, "events": []},
        "error": job.error,
    }

    if job.status == "error":
        context["error"] = job.error
        return render_template("results.html", **context)

    if job.status == "done" and job.result:
        result = job.result
        stats = result.get("stats", {})
        result_role = normalize_camera_role(
            stats.get("camera_role", job_role)
        )
        result_camera_location = camera_location_for_role(result_role)
        result_alerts = result.get("alerts", [])
        result_risk_people = result.get("risk_people", [])
        for person in result_risk_people:
            person["frame_position"] = _frame_position_label(
                person.get("frame_x")
            )
        map_events = build_map_events(
            result_alerts, result_camera_location
        )
        context.update({
            "processing": False,
            "output_name": result.get("output_name"),
            "preview_name": result.get("preview_name"),
            "csv_name": result.get("csv_name"),
            "alerts_csv_name": result.get("alerts_csv_name"),
            "alerts": result_alerts,
            "risk_people": result_risk_people,
            "stats": stats,
            "camera_role": result_role,
            "camera_role_label": CAMERA_ROLE_LABELS.get(
                result_role, job_role
            ),
            "camera_location": result_camera_location,
            "map_events": map_events,
            "map_data": {
                "camera": result_camera_location,
                "events": map_events,
            },
            "scene_type": stats.get("scene_type", "surface"),
            "conf_threshold": stats.get(
                "conf_threshold",
                profile_conf if profile_conf is not None else 0.15,
            ),
            "width": stats.get("width", 0),
            "height": stats.get("height", 0),
            "fps": stats.get("fps", 0),
            "output_fps": stats.get("output_fps", 0),
            "frame_count": stats.get("frame_count", 0),
            "processed_count": stats.get("processed_count", 0),
            "duration": stats.get("duration", 0),
            "drowning_count": stats.get("drowning_count", 0),
            "distress_count": stats.get("distress_count", 0),
            "normal_count": stats.get("normal_count", 0),
            "unknown_count": stats.get("unknown_count", 0),
            "geofence_count": stats.get("geofence_count", 0),
            "geofence_alert_count": stats.get("geofence_alert_count", 0),
            "tracks": result.get("tracks", []),
        })

    return render_template("results.html", **context)


# --------------------------------------------------
# PDF REPORT
# --------------------------------------------------

@app.route("/results/<job_id>/report.pdf")
def download_report(job_id: str):
    job = _jobs.get(job_id)
    if job is None or job.status != "done" or not job.result:
        flash("That report is not ready yet. Please run the analysis again.")
        return redirect(url_for("home"))

    from io import BytesIO
    from xml.sax.saxutils import escape

    from PIL import Image as PILImage
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        Image as RLImage,
        KeepTogether,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    result = job.result
    stats = result.get("stats", {})
    role = normalize_camera_role(stats.get("camera_role", DEFAULT_CAMERA_ROLE))
    camera = camera_location_for_role(role)
    alerts = result.get("alerts", [])
    risk_people = result.get("risk_people", [])
    for person in risk_people:
        person["frame_position"] = _frame_position_label(
            person.get("frame_x")
        )
    map_events = build_map_events(alerts, camera)

    def location_text(event):
        if event.get("lat") is None or event.get("lng") is None:
            return "Camera location not set"
        suffix = "approx." if event.get("approximate") else "camera"
        return (
            f"{event['lat']:.6f}, {event['lng']:.6f} "
            f"<font size='7' color='#64748b'>({suffix})</font>"
        )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="OGTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#0f2740"),
        spaceAfter=2,
        alignment=TA_LEFT,
    ))
    styles.add(ParagraphStyle(
        name="OGSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        name="OGH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        leading=16,
        textColor=colors.HexColor("#0284c7"),
        spaceBefore=10,
        spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="OGBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#0f2740"),
    ))
    styles.add(ParagraphStyle(
        name="OGSmall",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=7.6,
        leading=10,
        textColor=colors.HexColor("#3f5f7a"),
    ))
    styles.add(ParagraphStyle(
        name="OGNote",
        parent=styles["BodyText"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#64748b"),
    ))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#dbeafe"))
        canvas.line(15 * mm, 13 * mm, 195 * mm, 13 * mm)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(
            15 * mm, 8.5 * mm,
            "OceanGuard AI — Detection Report"
        )
        canvas.drawRightString(
            195 * mm, 8.5 * mm, f"Page {doc.page}"
        )
        canvas.restoreState()

    story = []
    story.append(Paragraph("OceanGuard AI Detection Report", styles["OGTitle"]))
    story.append(Paragraph(
        (
            f"Generated {datetime.now().astimezone().strftime('%d %b %Y, %H:%M')}"
            f" &nbsp;·&nbsp; Job {escape(job.id)}"
            f" &nbsp;·&nbsp; {escape(job.original_name)}"
        ),
        styles["OGSub"],
    ))

    summary_rows = [
        ["Source file", job.original_name],
        ["Camera profile", CAMERA_ROLE_LABELS.get(role, role)],
        ["File type", job.file_type.title()],
        [
            "Resolution",
            f"{stats.get('width', 0)} × {stats.get('height', 0)} px",
        ],
        ["Duration", f"{stats.get('duration', 0)} s"],
        ["Frames processed", str(stats.get("processed_count", 0))],
        ["Unique people", str(stats.get("unique_tracks", 0))],
        ["Drowning events", str(stats.get("drowning_count", 0))],
        ["Distress events", str(stats.get("distress_count", 0))],
        ["Geofence crossings", str(stats.get("geofence_alert_count", 0))],
        ["Scene type", str(stats.get("scene_type", "surface")).title()],
        [
            "Confidence threshold",
            str(stats.get("conf_threshold", "—")),
        ],
    ]
    summary = Table(summary_rows, colWidths=[48 * mm, 132 * mm])
    summary.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#3f5f7a")),
        ("TEXTCOLOR", (1, 0), (1, -1), colors.HexColor("#0f2740")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [
            colors.white, colors.HexColor("#f4fbff"),
        ]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#e2e8f0")),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(Paragraph("Run Summary", styles["OGH2"]))
    story.append(summary)

    story.append(Paragraph("Camera Location", styles["OGH2"]))
    if camera.get("lat") is None or camera.get("lng") is None:
        story.append(Paragraph(
            "No camera location has been saved yet. Open Camera Map in "
            "OceanGuard AI to set the shore and pole camera positions.",
            styles["OGNote"],
        ))
    else:
        heading = camera.get("heading")
        heading_text = f"{heading}°" if heading is not None else "Not set"
        location_rows = [
            ["Label", camera.get("label") or role.title()],
            ["Latitude", f"{float(camera['lat']):.7f}"],
            ["Longitude", f"{float(camera['lng']):.7f}"],
            ["Camera heading", heading_text],
            ["Horizontal FOV", f"{camera.get('fov') or 70}°"],
            ["Last updated", camera.get("updated_at") or "—"],
        ]
        location_table = Table(location_rows, colWidths=[48 * mm, 132 * mm])
        location_table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#3f5f7a")),
            ("TEXTCOLOR", (1, 0), (1, -1), colors.HexColor("#0f2740")),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [
                colors.white, colors.HexColor("#f4fbff"),
            ]),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#e2e8f0")),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(location_table)

    # Snapshot section: risk people plus any geofence snapshots.
    snapshot_items = []
    seen_snapshots = set()
    for person in risk_people:
        name = person.get("snapshot_name")
        if not name or name in seen_snapshots:
            continue
        path = OUTPUT_FOLDER / name
        if path.is_file():
            seen_snapshots.add(name)
            snapshot_items.append({
                "kind": "risk",
                "title": (
                    f"{person.get('risk_level', 'RISK')} · "
                    f"Track #{person.get('track_id')}"
                ),
                "timestamp": person.get("timestamp", 0),
                "confidence": person.get("confidence", 0),
                "frame_position": person.get("frame_position"),
                "reasons": person.get("reasons", ""),
                "path": path,
            })
    for alert in alerts:
        name = alert.get("snapshot_name")
        if not name or name in seen_snapshots:
            continue
        path = OUTPUT_FOLDER / name
        if path.is_file():
            seen_snapshots.add(name)
            snapshot_items.append({
                "kind": "event",
                "title": (
                    f"{alert.get('risk_level', 'EVENT')} · "
                    f"Track #{alert.get('track_id')}"
                ),
                "timestamp": alert.get("timestamp", 0),
                "confidence": alert.get("confidence", 0),
                "frame_position": _frame_position_label(
                    alert.get("frame_x")
                ),
                "reasons": alert.get("reasons", ""),
                "path": path,
            })

    story.append(Paragraph("Captured People & Events", styles["OGH2"]))
    if not snapshot_items:
        story.append(Paragraph(
            "No person snapshots were captured for this run.",
            styles["OGNote"],
        ))
    else:
        for item in snapshot_items:
            image_flowable = None
            try:
                with PILImage.open(item["path"]) as img:
                    width_px, height_px = img.size
                max_w, max_h = 58 * mm, 46 * mm
                scale = min(
                    max_w / max(1, width_px),
                    max_h / max(1, height_px),
                )
                image_flowable = RLImage(
                    str(item["path"]),
                    width=width_px * scale,
                    height=height_px * scale,
                )
            except Exception:
                image_flowable = None

            details = [
                Paragraph(
                    f"<b>{escape(item['title'])}</b>",
                    styles["OGBody"],
                ),
                Paragraph(
                    (
                        f"Time {float(item['timestamp'] or 0):.1f}s · "
                        f"Confidence {float(item['confidence'] or 0) * 100:.0f}%"
                    ),
                    styles["OGSmall"],
                ),
                Paragraph(
                    f"Footage position: {escape(item['frame_position'] or '—')}",
                    styles["OGSmall"],
                ),
                Paragraph(
                    f"Reasons: {escape(item['reasons'] or '—')}",
                    styles["OGSmall"],
                ),
            ]
            row = Table(
                [[image_flowable or Paragraph("No image", styles["OGSmall"]),
                  details]],
                colWidths=[62 * mm, 118 * mm],
            )
            row.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fbfeff")),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            story.append(KeepTogether(row))
            story.append(Spacer(1, 5))

    story.append(Paragraph("Event Log", styles["OGH2"]))
    if not map_events:
        story.append(Paragraph(
            "No drowning, distress or geofence events were detected.",
            styles["OGNote"],
        ))
    else:
        event_rows = [[
            Paragraph("<b>Time</b>", styles["OGSmall"]),
            Paragraph("<b>Track</b>", styles["OGSmall"]),
            Paragraph("<b>Risk</b>", styles["OGSmall"]),
            Paragraph("<b>Conf.</b>", styles["OGSmall"]),
            Paragraph("<b>Footage position</b>", styles["OGSmall"]),
            Paragraph("<b>Approx. location</b>", styles["OGSmall"]),
            Paragraph("<b>Reasons</b>", styles["OGSmall"]),
        ]]
        for event in map_events:
            event_rows.append([
                Paragraph(
                    f"{float(event.get('timestamp') or 0):.1f}s",
                    styles["OGSmall"],
                ),
                Paragraph(
                    f"#{escape(str(event.get('track_id', '—')))}",
                    styles["OGSmall"],
                ),
                Paragraph(
                    escape(str(event.get("risk_level") or "—")),
                    styles["OGSmall"],
                ),
                Paragraph(
                    (
                        f"{float(event.get('confidence') or 0) * 100:.0f}%"
                    ),
                    styles["OGSmall"],
                ),
                Paragraph(
                    escape(event.get("frame_position") or "—"),
                    styles["OGSmall"],
                ),
                Paragraph(location_text(event), styles["OGSmall"]),
                Paragraph(
                    escape(event.get("reasons") or "—"),
                    styles["OGSmall"],
                ),
            ])
        event_table = Table(
            event_rows,
            colWidths=[
                14 * mm, 13 * mm, 20 * mm, 14 * mm,
                25 * mm, 36 * mm, 58 * mm,
            ],
            repeatRows=1,
        )
        event_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e0f2fe")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                colors.white, colors.HexColor("#f8fcff"),
            ]),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#e2e8f0")),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(event_table)

    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Location note: person pins are approximate. They are calculated "
        "from the saved camera position, camera heading, horizontal field "
        "of view, and the person's position/size in the footage. Set the "
        "camera heading and field of view on the Camera Map page for better "
        "placement. The pin remains at the camera location when no heading "
        "is configured.",
        styles["OGNote"],
    ))

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=18 * mm,
        title=f"OceanGuard AI Report - {job.id}",
        author="OceanGuard AI",
        subject="Drowning detection analysis report",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    buffer.seek(0)

    return send_file(
        buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"oceanguard_report_{job.id}.pdf",
    )


# --------------------------------------------------
# CAMERA MAP / LOCATION SETTINGS
# --------------------------------------------------

@app.route("/locations")
def locations_page():
    return render_template(
        "locations.html",
        camera_locations=load_camera_locations(),
        camera_role_labels=CAMERA_ROLE_LABELS,
    )


@app.route("/api/camera-locations", methods=["GET", "POST"])
def camera_locations_api():
    if request.method == "GET":
        return jsonify({
            "ok": True,
            "locations": load_camera_locations(),
        })

    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({
            "ok": False,
            "error": "Expected a JSON object",
        }), 400

    requested_role = str(payload.get("role") or "shore").strip().lower()
    if requested_role not in DEFAULT_CAMERA_LOCATIONS:
        return jsonify({
            "ok": False,
            "error": "Role must be 'shore' or 'pole'",
        }), 400
    role = normalize_camera_role(requested_role)
    locations = load_camera_locations()
    entry = dict(locations.get(role, _camera_location_default(role)))

    if payload.get("clear"):
        entry.update({
            "lat": None,
            "lng": None,
            "heading": None,
            "updated_at": None,
        })
    else:
        try:
            lat = _optional_float(payload.get("lat"), "Latitude")
            lng = _optional_float(payload.get("lng"), "Longitude")
            heading = _optional_float(payload.get("heading"), "Heading")
            fov = _optional_float(payload.get("fov"), "Field of view")
            zoom = _optional_float(payload.get("zoom"), "Zoom")
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

        if lat is None or lng is None:
            return jsonify({
                "ok": False,
                "error": "Latitude and longitude are required",
            }), 400
        if not (math.isfinite(lat) and math.isfinite(lng)):
            return jsonify({
                "ok": False,
                "error": "Latitude and longitude must be finite numbers",
            }), 400
        if not -90.0 <= lat <= 90.0:
            return jsonify({
                "ok": False,
                "error": "Latitude must be between -90 and 90",
            }), 400
        if not -180.0 <= lng <= 180.0:
            return jsonify({
                "ok": False,
                "error": "Longitude must be between -180 and 180",
            }), 400
        if heading is not None and not 0.0 <= heading <= 360.0:
            return jsonify({
                "ok": False,
                "error": "Heading must be between 0 and 360 degrees",
            }), 400
        if fov is not None and not 10.0 <= fov <= 170.0:
            return jsonify({
                "ok": False,
                "error": "Field of view must be between 10 and 170 degrees",
            }), 400
        if zoom is not None and not 1.0 <= zoom <= 20.0:
            return jsonify({
                "ok": False,
                "error": "Zoom must be between 1 and 20",
            }), 400

        label = str(payload.get("label") or entry.get("label") or role)
        entry.update({
            "label": label[:80],
            "lat": round(lat, 7),
            "lng": round(lng, 7),
            "heading": (
                round(heading % 360.0, 1)
                if heading is not None else None
            ),
            "fov": round(fov, 1) if fov is not None else 70.0,
            "zoom": int(round(zoom)) if zoom is not None else 16,
            "updated_at": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
        })

    locations[role] = entry
    save_camera_locations(locations)

    return jsonify({
        "ok": True,
        "role": role,
        "location": entry,
        "locations": locations,
    })


@app.route("/job/<job_id>")
def job_status(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        return jsonify({"error": "not_found"}), 404
    return jsonify(job.to_dict())


@app.route("/uploads/<path:filename>")
def uploaded_file(filename: str):
    return send_from_directory(str(UPLOAD_FOLDER), filename)


@app.route("/outputs/<path:filename>")
def output_file(filename: str):
    return send_from_directory(str(OUTPUT_FOLDER), filename)


@app.route("/health")
def health():
    default_pipeline = _pipelines.get(DEFAULT_CAMERA_ROLE)
    return jsonify({
        "status": "ok",
        "pipeline_loaded": bool(_pipelines),
        "pipeline_roles": sorted(_pipelines),
        "camera_role": DEFAULT_CAMERA_ROLE,
        "onnx": ONNX_PATH,
        "yolo_model": YOLO_MODEL_PATH,
        "use_dfine": USE_DFINE,
        "dfine_platform_only": DFINE_PLATFORM_ONLY,
        "dfine_platform_conf": float(
            DEFAULT_PROFILE["detector"].get("dfine_platform_conf", 0.40)
        ),
        "use_yolo": bool(
            DEFAULT_PROFILE["detector"].get("use_yolo", True)
        ),
        "pose_model": POSE_MODEL_PATH,
        "drowning_package": DEFAULT_PROFILE["detector"].get(
            "drowning_package"
        ),
        "drowning_package_enabled": bool(
            DEFAULT_PROFILE["detector"].get("use_drowning_package", False)
        ),
        "geofence_enabled": bool(
            default_pipeline is not None and default_pipeline.geofence.active
        ),
        "jobs": len(_jobs),
    })


# --------------------------------------------------
# GEOFENCE CONFIGURATION API
# --------------------------------------------------

@app.route("/geofence", methods=["GET", "POST"])
def geofence_api():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Expected a JSON object"}), 400

    role = normalize_camera_role(
        payload.get("role") or request.args.get("role") or DEFAULT_CAMERA_ROLE
    )
    pipeline = get_pipeline(role)
    geofence_path, geofence_rel = geofence_path_for_role(role)

    if request.method == "GET":
        return jsonify(pipeline.geofence.as_dict())

    # Merge over the current state so the UI can send only what it changed
    # (typically "enabled" and "zones") without losing tuning values.
    merged = dict(pipeline.geofence.as_dict())
    merged.update(payload)

    probe = Geofence.from_config(merged, base_dir=BASE_DIR)
    if bool(merged.get("enabled", probe.enabled)) and not probe.zones:
        # The pole profile uses a dynamic water fence and legitimately has no
        # hand-drawn zones. Only enforce the zone rule for static geofences.
        if not probe.dynamic_water_mode:
            return jsonify({
                "ok": False,
                "error": "At least one zone with 3+ points is required",
            }), 400

    state = probe.as_dict()
    geofence_path.parent.mkdir(parents=True, exist_ok=True)
    with geofence_path.open("w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)

    reload_payload = {
        "config_file": geofence_rel,
        "enabled": state["enabled"],
    }
    pipeline.set_geofence(reload_payload)
    streamer = _streamers.get(role)
    if streamer is not None:
        streamer.pipeline.set_geofence(reload_payload)

    return jsonify({"ok": True, "geofence": pipeline.geofence.as_dict()})


# --------------------------------------------------
# LIVE STREAM
# --------------------------------------------------

class LiveStreamer:
    """Processes a camera / video source and serves annotated MJPEG frames."""

    def __init__(
        self,
        pipeline: DetectionPipeline,
        source: str = "",
        max_width: int = 960,
        min_process_interval: float = 0.7,
        role: str = "shore",
    ):
        self.pipeline = pipeline
        self.source = source
        self.max_width = max_width
        self.min_process_interval = min_process_interval
        self.role = role
        self._frame_lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._alerts: deque = deque(maxlen=MAX_ALERTS_KEPT)
        self._status = "STOPPED"
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._frame_index = 0

    # --------------------------------------------------

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._status = "STOPPED"

    def latest_jpeg(self) -> Optional[bytes]:
        with self._frame_lock:
            return self._jpeg

    def alerts_snapshot(self) -> list:
        return list(self._alerts)

    def status(self) -> str:
        return self._status

    # --------------------------------------------------

    def _open_source(self):
        if self.source.isdigit():
            return cv2.VideoCapture(int(self.source))
        if self.source and Path(self.source).exists():
            return cv2.VideoCapture(self.source)
        return cv2.VideoCapture(0)

    def _loop(self):
        cap = self._open_source()
        if not cap.isOpened():
            # Last resort: loop a bundled clip so the dashboard still works.
            fallback = BASE_DIR / "test_images" / "beach.mp4"
            if fallback.exists():
                cap = cv2.VideoCapture(str(fallback))
            if not cap.isOpened():
                self._status = "NO SOURCE"
                self._render_placeholder("No camera or video source available")
                return

        self._status = "LIVE"
        source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        frame_delay = 1.0 / max(1.0, min(60.0, source_fps))
        last_process = 0.0
        cached_results = []
        cached_annotated = None
        self.pipeline.reset()

        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                # Loop file sources.
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok:
                    break

            h, w = frame.shape[:2]
            if w > self.max_width:
                scale = self.max_width / float(w)
                frame = cv2.resize(frame, (self.max_width, int(h * scale)))

            now = time.perf_counter()
            if now - last_process >= self.min_process_interval:
                last_process = now
                try:
                    results = self.pipeline.process_frame(
                        frame,
                        frame_index=self._frame_index,
                        source_fps=max(1.0, source_fps),
                    )
                    cached_results = results
                    cached_annotated = self.pipeline.annotate_frame(frame, results)

                    for entry in results:
                        if entry.get("geofence_event") and entry.get("geofence_breach"):
                            self._alerts.append({
                                "timestamp": entry["timestamp"],
                                "track_id": entry["track_id"],
                                "risk_level": "GEOFENCE",
                                "alert_type": "GEOFENCE",
                                "geofence_zone": entry.get("geofence_zone"),
                                "confidence": entry["confidence"],
                                "reasons": (
                                    entry.get("geofence_reason")
                                    or "Person crossed the safety geofence"
                                ),
                            })
                        if entry.get("swimming_override"):
                            track_id = entry.get("track_id")
                            self._alerts = deque(
                                (
                                    alert for alert in self._alerts
                                    if not (
                                        alert.get("track_id") == track_id
                                        and alert.get("alert_type", "RISK") == "RISK"
                                    )
                                ),
                                maxlen=MAX_ALERTS_KEPT,
                            )
                        if (
                            entry["event"]
                            and not entry.get("alert_pending")
                            and entry["risk_level"] in ("DROWNING", "DISTRESS")
                        ):
                            self._alerts.append({
                                "timestamp": entry["timestamp"],
                                "track_id": entry["track_id"],
                                "risk_level": entry["risk_level"],
                                "alert_type": "RISK",
                                "geofence_zone": None,
                                "confidence": entry["confidence"],
                                "reasons": "; ".join(entry["reasons"][:3]),
                            })
                except Exception as exc:  # pragma: no cover
                    app.logger.exception("Live processing failed: %s", exc)

            display = cached_annotated if cached_annotated is not None else frame
            if display.shape[:2] != frame.shape[:2]:
                display = cv2.resize(display, (frame.shape[1], frame.shape[0]))

            ok, buffer = cv2.imencode(
                ".jpg", display, [int(cv2.IMWRITE_JPEG_QUALITY), 78]
            )
            if ok:
                with self._frame_lock:
                    self._jpeg = buffer.tobytes()

            self._frame_index += 1
            time.sleep(frame_delay * 0.5)

        cap.release()
        self._status = "STOPPED"

    def _render_placeholder(self, text: str):
        frame = np.zeros((360, 960, 3), dtype=np.uint8)
        cv2.putText(
            frame, text, (30, 180), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (200, 200, 200), 2,
        )
        ok, buffer = cv2.imencode(".jpg", frame)
        if ok:
            with self._frame_lock:
                self._jpeg = buffer.tobytes()


# Each camera role gets its own streamer and detection pipeline.  Shore and
# pole feeds therefore keep independent sources, trackers, alerts and control
# state.
_streamers: Dict[str, LiveStreamer] = {}
_streamer_lock = threading.Lock()


def _stream_role(role: Optional[str] = None) -> str:
    return normalize_camera_role(role or DEFAULT_CAMERA_ROLE)


def get_streamer(role: Optional[str] = None) -> LiveStreamer:
    role = _stream_role(role)
    with _streamer_lock:
        if role not in _streamers:
            stream = CONFIG.get("stream", {})
            # A role-specific source wins; ``source`` remains a shared
            # backward-compatible fallback.
            source = (
                stream.get(f"{role}_source")
                or stream.get("source", "")
            )
            # The streamer gets its own pipeline: a live feed and a batch job
            # must not share tracker/hysteresis state.
            _streamers[role] = LiveStreamer(
                _new_pipeline(role),
                source=source,
                max_width=int(stream.get("max_width", 960)),
                min_process_interval=float(
                    stream.get("min_process_interval", 0.7)
                ),
                role=role,
            )
        return _streamers[role]


@app.route("/stream")
def stream_page():
    return render_template(
        "stream.html",
        camera_role_labels=CAMERA_ROLE_LABELS,
    )


@app.route("/video_feed")
@app.route("/video_feed/<role>")
def video_feed(role=None):
    streamer = get_streamer(_stream_role(role or request.args.get("role")))
    streamer.start()

    def generate():
        while True:
            jpeg = streamer.latest_jpeg()
            if jpeg:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                    + jpeg + b"\r\n"
                )
            time.sleep(0.08)

    return app.response_class(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/stream_alerts")
@app.route("/stream_alerts/<role>")
def stream_alerts(role=None):
    role = _stream_role(role or request.args.get("role"))
    streamer = get_streamer(role)
    return jsonify({
        "role": role,
        "status": streamer.status(),
        "alerts": streamer.alerts_snapshot(),
    })


@app.route("/stream_control", methods=["POST"])
@app.route("/stream_control/<role>", methods=["POST"])
def stream_control(role=None):
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        payload = {}
    role = _stream_role(
        role or payload.get("role") or request.args.get("role")
    )
    streamer = get_streamer(role)
    action = payload.get("action", request.form.get("action", ""))
    if action == "stop":
        streamer.stop()
    else:
        streamer.start()
    return jsonify({"role": role, "status": streamer.status()})


# --------------------------------------------------
# ERROR HANDLERS
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):
    flash("File is too large. Increase MAX_UPLOAD_MB to allow larger uploads.")
    return redirect(url_for("home"))


@app.errorhandler(500)
def internal_error(error):  # pragma: no cover
    app.logger.exception("Unhandled error")
    return render_template("results.html", error=str(error),
                           processing=False, file_type="video"), 500


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    print("------------------------------------")
    print("OCEANGUARD AI — DROWNING DETECTION")
    print("------------------------------------")
    print("Project:", BASE_DIR)
    if not USE_DFINE:
        detector_mode = "YOLO-only"
    elif DFINE_PLATFORM_ONLY:
        detector_mode = "YOLO + D-FINE platform detection"
    else:
        detector_mode = "D-FINE + YOLO ensemble"
    print("Detector:", detector_mode)
    print("YOLO:    ", YOLO_MODEL_PATH)
    if USE_DFINE:
        print("D-FINE:  ", ONNX_PATH)
    print("Pose:    ", POSE_MODEL_PATH)
    print("Package: ", CONFIG["detector"].get("drowning_package"),
          f"(enabled={CONFIG['detector'].get('use_drowning_package')}, "
          f"mode={CONFIG['detector'].get('drowning_package_mode')})")
    print("Sample FPS:", DEFAULT_SAMPLE_FPS)
    print("------------------------------------")

    app.run(
        host=CONFIG["server"]["host"],
        port=int(CONFIG["server"]["port"]),
        debug=False,
        threaded=True,
    )
