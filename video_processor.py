"""
video_processor.py
==================
End-to-end file processing for the Flask app and the CLI.

``VideoProcessor`` walks a video, runs :class:`detection_pipeline.DetectionPipeline`
on sampled frames, writes an annotated MP4, builds a per-detection CSV and a
de-duplicated alert log, and returns a result dictionary the UI can render.

Everything runs on CPU if necessary; the sampling rate is the main speed
knob.  ``sample_fps=2`` is enough for drowning behaviour, which unfolds over
seconds rather than frames.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2

from detection_pipeline import (
    DetectionPipeline,
    RISK_PRIORITY,
)


# A NORMAL track is only useful in the shore track summary when the same
# tracker ID persists for a few sampled frames.  One- or two-frame normal
# detections are usually background people / detector flicker.
SHORE_NORMAL_MIN_OBSERVATIONS = 3


def filter_shore_track_summary(
    track_summary: Dict[int, dict],
    camera_role: str,
    min_normal_observations: int = SHORE_NORMAL_MIN_OBSERVATIONS,
) -> Dict[int, dict]:
    """Filter transient NORMAL tracks from a shore camera summary.

    DROWNING and DISTRESS tracks are always kept.  A NORMAL track is kept
    only when its track ID was observed at least ``min_normal_observations``
    times.  Pole cameras are returned unchanged because their summary is
    geofence-oriented.
    """
    if (camera_role or "").lower() != "shore":
        return dict(track_summary)

    minimum = max(1, int(min_normal_observations))
    return {
        track_id: summary
        for track_id, summary in track_summary.items()
        if summary.get("max_risk") != "NORMAL"
        or int(summary.get("observations", 0)) >= minimum
    }


def _frame_metrics(frame, box) -> dict:
    """Return normalised footage coordinates for an event/person."""
    if frame is None or box is None or len(box) < 4:
        return {}
    try:
        height, width = frame.shape[:2]
        if height <= 0 or width <= 0:
            return {}
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        box_h = max(0.0, y2 - y1)
        return {
            "frame_width": int(width),
            "frame_height": int(height),
            "frame_x": round(((x1 + x2) / 2.0) / width, 4),
            "frame_y": round(((y1 + y2) / 2.0) / height, 4),
            "bbox_height_ratio": round(box_h / height, 4),
        }
    except Exception:
        return {}


def _save_person_snapshot(
    frame,
    box,
    output_dir: Path,
    filename: str,
) -> Optional[str]:
    """Save a padded crop of one detected person as a JPEG snapshot.

    The snapshot is taken from the original frame (not the annotated
    overlay) so the review cards show the person clearly.  Returns the file
    name when the write succeeds, otherwise ``None``.
    """
    if frame is None:
        return None

    try:
        height, width = frame.shape[:2]
        if height <= 0 or width <= 0:
            return None

        if box is None or len(box) < 4:
            crop = frame.copy()
        else:
            x1, y1, x2, y2 = [float(v) for v in box[:4]]
            box_w = max(1.0, x2 - x1)
            box_h = max(1.0, y2 - y1)
            pad = max(8, int(round(0.18 * max(box_w, box_h))))
            left = max(0, int(round(x1)) - pad)
            top = max(0, int(round(y1)) - pad)
            right = min(width, int(round(x2)) + pad)
            bottom = min(height, int(round(y2)) + pad)
            if right <= left or bottom <= top:
                crop = frame.copy()
            else:
                crop = frame[top:bottom, left:right]

        if crop is None or crop.size == 0:
            return None

        crop_h, crop_w = crop.shape[:2]
        if crop_w > 720:
            scale = 720.0 / crop_w
            crop = cv2.resize(
                crop,
                (720, max(1, int(round(crop_h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        elif crop_w < 240:
            scale = 240.0 / max(1, crop_w)
            crop = cv2.resize(
                crop,
                (240, max(1, int(round(crop_h * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )

        path = Path(output_dir) / filename
        ok = cv2.imwrite(
            str(path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88]
        )
        return filename if ok else None
    except Exception:
        return None


# --------------------------------------------------
# FFMPEG DISCOVERY
# --------------------------------------------------

KNOWN_FFMPEG = (
    r"C:\Users\GANESH PAIDI\AppData\Local\Microsoft\WinGet"
    r"\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
    r"\ffmpeg-9.0.2-full_build\bin\ffmpeg.exe"
)


def find_ffmpeg() -> Optional[str]:
    env = os.environ.get("FFMPEG_PATH")
    if env and Path(env).is_file():
        return env

    found = shutil.which("ffmpeg")
    if found:
        return found

    if Path(KNOWN_FFMPEG).is_file():
        return KNOWN_FFMPEG

    return None


# --------------------------------------------------
# RESULT
# --------------------------------------------------

@dataclass
class ProcessingResult:
    success: bool = False
    error: Optional[str] = None
    output_name: Optional[str] = None
    preview_name: Optional[str] = None
    csv_name: Optional[str] = None
    alerts_csv_name: Optional[str] = None
    alerts: List[dict] = field(default_factory=list)
    stats: Dict[str, object] = field(default_factory=dict)
    tracks: List[dict] = field(default_factory=list)
    risk_people: List[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "success": self.success,
            "error": self.error,
            "output_name": self.output_name,
            "preview_name": self.preview_name,
            "csv_name": self.csv_name,
            "alerts_csv_name": self.alerts_csv_name,
            "alerts": self.alerts,
            "stats": self.stats,
            "tracks": self.tracks,
            "risk_people": self.risk_people,
        }


ProgressCallback = Callable[[float, str], None]


# --------------------------------------------------
# PROCESSOR
# --------------------------------------------------

class VideoProcessor:
    def __init__(self, pipeline: DetectionPipeline):
        self.pipeline = pipeline

    # --------------------------------------------------
    # VIDEO
    # --------------------------------------------------

    def process(
        self,
        input_path: str,
        output_dir: str,
        sample_fps: float = 2.0,
        max_frames: int = 0,
        force_underwater: Optional[bool] = None,
        progress: Optional[ProgressCallback] = None,
        job_id: Optional[str] = None,
        dump_features: Optional[str] = None,
    ) -> ProcessingResult:
        input_path = str(input_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        video = cv2.VideoCapture(input_path)
        if not video.isOpened():
            return ProcessingResult(success=False, error="Could not open video.")

        source_fps = float(video.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if source_fps <= 0:
            source_fps = 25.0
        if width <= 0 or height <= 0:
            video.release()
            return ProcessingResult(success=False, error="Invalid video dimensions.")

        duration = total_frames / source_fps if total_frames else 0.0

        frame_step = max(1, int(round(source_fps / max(0.1, sample_fps))))
        output_fps = source_fps / frame_step

        run_id = job_id or uuid.uuid4().hex[:12]
        base = Path(input_path).stem or "video"

        output_name = f"{run_id}_{base}_processed.mp4"
        output_path = output_dir / output_name
        preview_name = f"{run_id}_{base}_preview.jpg"
        preview_path = output_dir / preview_name
        csv_name = f"{run_id}_{base}_detections.csv"
        csv_path = output_dir / csv_name
        alerts_csv_name = f"{run_id}_{base}_alerts.csv"
        alerts_csv_path = output_dir / alerts_csv_name

        temp_name = f"{run_id}_{base}_temp.mp4"
        temp_path = output_dir / temp_name

        writer = cv2.VideoWriter(
            str(temp_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            max(1.0, output_fps),
            (width, height),
        )

        if not writer.isOpened():
            video.release()
            return ProcessingResult(success=False, error="Could not create output video.")

        self.pipeline.reset()

        alerts: List[dict] = []
        alerted: set = set()
        prev_levels: Dict[int, str] = {}
        # Observe-then-decide: alert-worthy entries for a track that is still
        # being observed are held here.  If the track moves (swimmer) they are
        # discarded; if the clip ends with no location change they are emitted
        # as the deferred drowning/distress alert.
        pending_risk_alerts: Dict[int, dict] = {}
        required_alert_hits = max(
            1,
            int(getattr(self.pipeline.config, "alert_confirm_hits", 1) or 1),
        )
        track_summary: Dict[int, dict] = {}
        max_risk_seen: Dict[int, str] = {}
        risk_people_by_track: Dict[int, dict] = {}

        frame_index = 0
        sample_count = 0
        total_detections = 0
        started = time.perf_counter()
        last_progress = 0.0

        csv_file = csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "frame_index", "timestamp_seconds", "track_id", "confirmed",
            "camera_role", "consecutive_hits",
            "risk_level", "risk_score", "risk_confidence",
            "detection_confidence", "movement_status", "speed_px_s",
            "stationary_seconds", "in_water", "water_ratio",
            "body_angle_deg", "pose_visibility",
            "face_visibility", "head_pitch_deg", "head_tilt_back",
            "mouth_at_water", "face_down",
            "arm_motion", "arm_push_down", "arm_flail",
            "leg_motion", "leg_asymmetry", "leg_coordination",
            "risk_cues", "source", "yolo_label",
            "activity_label", "swimming_override",
            "movement_verdict", "alert_pending",
            "geofence_breach", "geofence_event", "geofence_zone",
            "on_platform", "on_tube", "tube_overlap", "tube_suppressed",
            "x1", "y1", "x2", "y2", "reasons",
        ])

        # Optional feature dump for tools/train_risk_model.py.  The ``label``
        # column is deliberately left empty: label it by hand, or train with
        # ``--pseudo-labels`` to calibrate against the rule engine.
        feature_file = None
        feature_writer = None
        feature_columns = []
        if dump_features:
            from risk_engine import FEATURE_ORDER

            feature_columns = list(FEATURE_ORDER)
            feature_path = Path(dump_features)
            feature_path.parent.mkdir(parents=True, exist_ok=True)
            feature_file = feature_path.open("w", newline="", encoding="utf-8")
            feature_writer = csv.writer(feature_file)
            feature_writer.writerow(
                [
                    "source", "frame_index", "timestamp_seconds",
                    "track_id", "label", "risk_level", "risk_score",
                    "confirmed", "in_water", "scene_type",
                ] + feature_columns
            )

        try:
            while True:
                ok, frame = video.read()
                if not ok:
                    break

                if frame_index % frame_step != 0:
                    frame_index += 1
                    continue

                timestamp = frame_index / source_fps

                results = self.pipeline.process_frame(
                    frame,
                    frame_index=frame_index,
                    source_fps=source_fps,
                    force_underwater=force_underwater,
                )

                annotated = self.pipeline.annotate_frame(frame, results)
                writer.write(annotated)

                if sample_count == 0:
                    cv2.imwrite(str(preview_path), annotated)

                for entry in results:
                    tid = int(entry["track_id"])
                    level = entry["risk_level"]

                    # Per-track summary
                    score = float(entry.get("score") or 0.0)
                    summary = track_summary.setdefault(tid, {
                        "track_id": tid,
                        "first_seen": entry["timestamp"],
                        "last_seen": entry["timestamp"],
                        "max_risk": "NORMAL",
                        "max_score": 0.0,
                        "in_water": False,
                        "geofence": False,
                        "best_confidence": 0.0,
                        "reasons": [],
                        "observations": 0,
                        "swimming": False,
                        "swimming_override": False,
                        "activity_label": "",
                    })
                    summary["observations"] += 1
                    summary["last_seen"] = entry["timestamp"]
                    summary["swimming_override"] = bool(
                        entry.get("swimming_override")
                    )
                    summary["swimming"] = (
                        summary["swimming"]
                        or bool(entry.get("swimming_override"))
                        or bool(entry.get("swimming_track"))
                    )
                    if entry.get("activity_label"):
                        summary["activity_label"] = entry["activity_label"]
                    summary["max_score"] = max(summary["max_score"], score)
                    summary["in_water"] = summary["in_water"] or bool(entry["in_water"])
                    summary["geofence"] = summary["geofence"] or bool(
                        entry.get("geofence_breach")
                    )
                    if RISK_PRIORITY.get(level, 0) > RISK_PRIORITY.get(summary["max_risk"], 0):
                        summary["max_risk"] = level
                        summary["best_confidence"] = entry["confidence"]
                        summary["reasons"] = entry["reasons"][:3]
                    max_risk_seen[tid] = summary["max_risk"]

                    # Alert on upward transition only, after enough
                    # consecutive confirmed alert-worthy observations.
                    previous = prev_levels.get(tid, "UNKNOWN")
                    alert_hits = int(
                        entry.get("alert_hits", required_alert_hits)
                    )
                    alert_pending = bool(entry.get("alert_pending"))
                    swimmer_or_suppressed = bool(
                        entry.get("swimming_override")
                        or entry.get("movement_verdict") == "moving"
                        or summary.get("swimming_override")
                        or entry.get("platform_suppressed")
                        or entry.get("tube_suppressed")
                    )
                    # A confirmed swimmer (location change observed) or a
                    # suppressed/normal frame never keeps a held risk alert.
                    if swimmer_or_suppressed or (
                        not alert_pending
                        and level not in ("DROWNING", "DISTRESS")
                    ):
                        pending_risk_alerts.pop(tid, None)
                    if (
                        alert_pending
                        and entry["confirmed"]
                        and level in ("DROWNING", "DISTRESS")
                        and alert_hits >= required_alert_hits
                    ):
                        # Hold the alert while observing; keep the first
                        # alert-worthy snapshot for the final decision.
                        existing = pending_risk_alerts.get(tid)
                        if (
                            existing is None
                            or RISK_PRIORITY.get(level, 0)
                            > RISK_PRIORITY.get(existing["risk_level"], 0)
                        ):
                            snapshot_name = _save_person_snapshot(
                                frame,
                                entry.get("box"),
                                output_dir,
                                (
                                    f"{run_id}_{base}_pending_{tid}_"
                                    f"{level.lower()}_{entry['frame_index']}.jpg"
                                ),
                            )
                            frame_metrics = _frame_metrics(
                                frame, entry.get("box")
                            )
                            pending_risk_alerts[tid] = {
                                "timestamp": entry["timestamp"],
                                "frame": entry["frame_index"],
                                "track_id": tid,
                                "risk_level": level,
                                "alert_type": "RISK",
                                "geofence_zone": None,
                                "confidence": entry["confidence"],
                                "score": entry["score"],
                                "in_water": entry["in_water"],
                                "reasons": "; ".join(entry["reasons"][:4]),
                                "snapshot_name": snapshot_name,
                                **frame_metrics,
                            }
                    elif (
                        not alert_pending
                        and not swimmer_or_suppressed
                        and RISK_PRIORITY.get(level, 0) > RISK_PRIORITY.get(previous, 0)
                        and level in ("DROWNING", "DISTRESS")
                        and entry["confirmed"]
                        and alert_hits >= required_alert_hits
                    ):
                        pending_risk_alerts.pop(tid, None)
                        key = (tid, level)
                        if key not in alerted:
                            alerted.add(key)
                            snapshot_name = _save_person_snapshot(
                                frame,
                                entry.get("box"),
                                output_dir,
                                (
                                    f"{run_id}_{base}_alert_{tid}_"
                                    f"{level.lower()}_{entry['frame_index']}.jpg"
                                ),
                            )
                            reason_text = "; ".join(entry["reasons"][:4])
                            frame_metrics = _frame_metrics(
                                frame, entry.get("box")
                            )
                            alerts.append({
                                "timestamp": entry["timestamp"],
                                "frame": entry["frame_index"],
                                "track_id": tid,
                                "risk_level": level,
                                "alert_type": "RISK",
                                "geofence_zone": None,
                                "confidence": entry["confidence"],
                                "score": entry["score"],
                                "in_water": entry["in_water"],
                                "reasons": reason_text,
                                "snapshot_name": snapshot_name,
                                **frame_metrics,
                            })

                            # Keep one review card per person, preferring the
                            # highest risk level reached by that track.
                            previous_person = risk_people_by_track.get(tid)
                            if (
                                previous_person is None
                                or RISK_PRIORITY.get(level, 0)
                                > RISK_PRIORITY.get(
                                    previous_person["risk_level"], 0
                                )
                            ):
                                risk_people_by_track[tid] = {
                                    "track_id": tid,
                                    "risk_level": level,
                                    "timestamp": entry["timestamp"],
                                    "confidence": entry["confidence"],
                                    "score": entry["score"],
                                    "in_water": entry["in_water"],
                                    "snapshot_name": snapshot_name,
                                    "reasons": reason_text,
                                    **frame_metrics,
                                }
                    # Geofence (rip-current) alert: one per track crossing.
                    if (
                        entry.get("geofence_breach")
                        and entry.get("geofence_event")
                        and entry["confirmed"]
                    ):
                        key = (tid, "GEOFENCE")
                        if key not in alerted:
                            alerted.add(key)
                            snapshot_name = _save_person_snapshot(
                                frame,
                                entry.get("box"),
                                output_dir,
                                (
                                    f"{run_id}_{base}_geofence_{tid}_"
                                    f"{entry['frame_index']}.jpg"
                                ),
                            )
                            frame_metrics = _frame_metrics(
                                frame, entry.get("box")
                            )
                            alerts.append({
                                "timestamp": entry["timestamp"],
                                "frame": entry["frame_index"],
                                "track_id": tid,
                                "risk_level": "GEOFENCE",
                                "alert_type": "GEOFENCE",
                                "geofence_zone": entry.get("geofence_zone"),
                                "confidence": entry["confidence"],
                                "score": entry["score"],
                                "in_water": entry["in_water"],
                                "reasons": (
                                    entry.get("geofence_reason")
                                    or "Person crossed the safety geofence"
                                ),
                                "snapshot_name": snapshot_name,
                                **frame_metrics,
                            })
                    # Only confirmed observations advance the alert transition
                    # state, and risk-worthy levels wait until the confirmation
                    # hit requirement is met. A track can become DROWNING while
                    # it is still unconfirmed (e.g. on its second hit) or on
                    # its first alert-worthy confirmed observation; advancing
                    # state early would make the first fully confirmed
                    # observation look like a non-transition and skip the
                    # snapshot/alert.
                    if (
                        entry["confirmed"]
                        and not alert_pending
                        and (
                            level not in ("DROWNING", "DISTRESS")
                            or alert_hits >= required_alert_hits
                        )
                    ):
                        prev_levels[tid] = level

                    feats = entry.get("features") or {}
                    csv_writer.writerow([
                        entry["frame_index"],
                        entry["timestamp"],
                        tid,
                        entry["confirmed"],
                        entry.get("camera_role", "shore"),
                        entry.get("consecutive_hits", 0),
                        level,
                        entry["score"],
                        entry["confidence"],
                        entry["detection_confidence"],
                        entry["movement_status"],
                        entry["speed"],
                        entry["stationary_duration"],
                        entry["in_water"],
                        entry["water_ratio"],
                        entry["body_angle_deg"],
                        entry["pose_visibility"],
                        round(float(feats.get("face_visibility", 0.0)), 2),
                        round(float(feats.get("head_pitch_deg", 0.0)), 1),
                        int(float(feats.get("head_tilt_back", 0.0)) >= 0.5),
                        int(float(feats.get("mouth_at_water", 0.0)) >= 0.5),
                        int(float(feats.get("face_down", 0.0)) >= 0.5),
                        round(float(feats.get("arm_motion", 0.0)), 3),
                        round(float(feats.get("arm_push_down", 0.0)), 3),
                        round(float(feats.get("arm_flail", 0.0)), 3),
                        round(float(feats.get("leg_motion", 0.0)), 3),
                        round(float(feats.get("leg_asymmetry", 1.0)), 2),
                        round(float(feats.get("leg_coordination", 1.0)), 2),
                        "; ".join(
                            f"{name}={value:.2f}"
                            for name, value in sorted(
                                (entry.get("cues") or {}).items()
                            )
                        ),
                        entry["source"],
                        entry.get("yolo_label", ""),
                        entry.get("activity_label", ""),
                        entry.get("swimming_override", False),
                        entry.get("movement_verdict", ""),
                        entry.get("alert_pending", False),
                        entry.get("geofence_breach", False),
                        entry.get("geofence_event", False),
                        entry.get("geofence_zone") or "",
                        entry.get("on_platform", False),
                        entry.get("on_tube", False),
                        round(float(entry.get("tube_overlap", 0.0) or 0.0), 3),
                        entry.get("tube_suppressed", False),
                        round(entry["box"][0], 2),
                        round(entry["box"][1], 2),
                        round(entry["box"][2], 2),
                        round(entry["box"][3], 2),
                        " | ".join(entry["reasons"][:4]),
                    ])

                    if feature_writer is not None:
                        feature_writer.writerow(
                            [
                                Path(input_path).name,
                                entry["frame_index"],
                                entry["timestamp"],
                                tid,
                                "",
                                level,
                                entry["score"],
                                entry["confirmed"],
                                entry["in_water"],
                                entry.get("scene_type", ""),
                            ]
                            + [feats.get(name, 0.0) for name in feature_columns]
                        )

                total_detections += len(results)
                sample_count += 1

                if progress is not None:
                    if total_frames > 0:
                        fraction = min(0.97, frame_index / total_frames)
                    else:
                        fraction = 0.5
                    # Throttle callbacks to ~1 % steps.
                    if fraction - last_progress >= 0.01:
                        last_progress = fraction
                        progress(
                            fraction,
                            f"Analysing frame {frame_index}/{total_frames or '?'} "
                            f"({len(results)} detections)",
                        )

                if max_frames and sample_count >= max_frames:
                    break

                frame_index += 1

        except Exception as exc:
            video.release()
            writer.release()
            csv_file.close()
            if feature_file is not None:
                feature_file.close()
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            return ProcessingResult(success=False, error=f"Processing failed: {exc}")

        finally:
            video.release()
            if writer is not None:
                writer.release()
            if not csv_file.closed:
                csv_file.close()
            if feature_file is not None and not feature_file.closed:
                feature_file.close()

        if sample_count == 0:
            temp_path.unlink(missing_ok=True)
            return ProcessingResult(success=False, error="No video frames could be processed.")

        # --------------------------------------------------
        # ENCODE
        # --------------------------------------------------
        if progress is not None:
            progress(0.98, "Encoding output video…")

        encoded = self._encode_h264(temp_path, output_path)
        if encoded:
            temp_path.unlink(missing_ok=True)
        elif temp_path.exists():
            # Fall back to the mp4v file so the UI still has a video.
            shutil.move(str(temp_path), str(output_path))

        if not output_path.exists():
            return ProcessingResult(success=False, error="Could not write output video.")

        # --------------------------------------------------
        # OBSERVE-THEN-DECIDE FINALIZATION
        # --------------------------------------------------
        # Track-level swimming override is the final verdict for that track:
        # clear earlier frame-level DROWNING/DISTRESS summaries and risk
        # alerts from the same track.  A later acute-distress frame clears
        # `swimming_override` in the loop above, so real deterioration after
        # swimming still alerts.
        swimming_override_tracks = {
            tid for tid, summary in track_summary.items()
            if summary.get("swimming_override")
        }
        # Any still-held alert for a track that never changed location is
        # emitted now (end of clip): the observation is over and the person
        # stayed in one place, so the drowning/distress alert finally fires.
        for tid, candidate in list(pending_risk_alerts.items()):
            if tid in swimming_override_tracks:
                continue
            alert = dict(candidate)
            alert["reasons"] = (
                alert.get("reasons", "")
                + "; confirmed after observation: no location change"
            ).strip("; ")
            alerts.append(alert)
            previous_person = risk_people_by_track.get(tid)
            if (
                previous_person is None
                or RISK_PRIORITY.get(alert["risk_level"], 0)
                > RISK_PRIORITY.get(previous_person["risk_level"], 0)
            ):
                risk_people_by_track[tid] = {
                    "track_id": tid,
                    "risk_level": alert["risk_level"],
                    "timestamp": alert["timestamp"],
                    "confidence": alert["confidence"],
                    "score": alert["score"],
                    "in_water": alert["in_water"],
                    "snapshot_name": alert["snapshot_name"],
                    "reasons": alert["reasons"],
                    **{
                        key: alert[key]
                        for key in (
                            "frame_width", "frame_height", "frame_x",
                            "frame_y", "bbox_height_ratio",
                        )
                        if key in alert
                    },
                }
        pending_risk_alerts.clear()

        # --------------------------------------------------
        # STATS
        # --------------------------------------------------
        for tid in swimming_override_tracks:
            summary = track_summary[tid]
            summary["max_risk"] = "NORMAL"
            summary["reasons"] = [
                "Classified as swimming (tracked person changed location)"
            ]
            summary["activity_label"] = "swimming"
        if swimming_override_tracks:
            alerts = [
                alert for alert in alerts
                if not (
                    alert.get("alert_type", "RISK") == "RISK"
                    and alert.get("track_id") in swimming_override_tracks
                )
            ]
            risk_people_by_track = {
                tid: person
                for tid, person in risk_people_by_track.items()
                if not (
                    tid in swimming_override_tracks
                    and person.get("risk_level") in ("DROWNING", "DISTRESS")
                )
            }

        # --------------------------------------------------
        # ALERT CSV
        # --------------------------------------------------
        # Written after the swimmer reconciliation so alerts withdrawn for a
        # track later confirmed as swimming do not reappear in the file.
        with alerts_csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer_csv = csv.writer(fh)
            writer_csv.writerow([
                "timestamp_seconds", "frame", "track_id", "risk_level",
                "alert_type", "geofence_zone", "confidence", "score",
                "in_water", "reasons",
            ])
            for alert in alerts:
                writer_csv.writerow([
                    alert["timestamp"], alert["frame"], alert["track_id"],
                    alert["risk_level"], alert.get("alert_type", "RISK"),
                    alert.get("geofence_zone") or "",
                    alert["confidence"], alert["score"],
                    alert["in_water"], alert["reasons"],
                ])

        # Keep the scene-level water flag based on every detected track, not
        # just the tracks that survive the shore summary filter.
        all_tracks_in_water = any(
            s["in_water"] for s in track_summary.values()
        )
        track_summary = filter_shore_track_summary(
            track_summary, self.pipeline.config.camera_role
        )

        drowning_tracks = {s["track_id"] for s in track_summary.values()
                           if s["max_risk"] == "DROWNING"}
        distress_tracks = {s["track_id"] for s in track_summary.values()
                           if s["max_risk"] == "DISTRESS"}
        normal_tracks = {s["track_id"] for s in track_summary.values()
                         if s["max_risk"] == "NORMAL"}
        unknown_tracks = {s["track_id"] for s in track_summary.values()
                          if s["max_risk"] == "UNKNOWN"}

        elapsed = time.perf_counter() - started
        stats = {
            "source_name": Path(input_path).name,
            "width": width,
            "height": height,
            "fps": round(source_fps, 2),
            "output_fps": round(output_fps, 2),
            "frame_count": total_frames,
            "processed_count": sample_count,
            "duration": round(duration, 2),
            "sample_fps": round(sample_fps, 2),
            "elapsed_seconds": round(elapsed, 1),
            "throughput_fps": round(sample_count / elapsed, 2) if elapsed > 0 else 0.0,
            "scene_type": self.pipeline.scene_type,
            "camera_role": self.pipeline.config.camera_role,
            "crossing_confirm_hits": self.pipeline.config.crossing_confirm_hits,
            "conf_threshold": self.pipeline.confidence_threshold,
            "conf_far": self.pipeline.far_confidence_threshold,
            "distance_adaptive": self.pipeline.distance_adaptive,
            "total_detections": total_detections,
            "unique_tracks": len(track_summary),
            "confirmed_tracks": sum(1 for s in track_summary.values()
                                    if s["max_risk"] != "UNKNOWN"),
            "drowning_count": len(drowning_tracks),
            "distress_count": len(distress_tracks),
            "normal_count": len(normal_tracks),
            "swimming_override_count": len(swimming_override_tracks),
            "unknown_count": len(unknown_tracks),
            "geofence_count": sum(
                1 for s in track_summary.values() if s.get("geofence")
            ),
            "geofence_alert_count": sum(
                1 for a in alerts if a.get("alert_type") == "GEOFENCE"
            ),
            "water_scene": self.pipeline.scene_type in
                           ("underwater", "sonar") or
                           all_tracks_in_water,
            "alert_count": len(alerts),
        }

        tracks = sorted(
            track_summary.values(),
            key=lambda s: (
                RISK_PRIORITY.get(s["max_risk"], 0),
                s.get("max_score", 0.0),
                s["last_seen"],
            ),
            reverse=True,
        )
        risk_people = sorted(
            risk_people_by_track.values(),
            key=lambda p: (
                RISK_PRIORITY.get(p["risk_level"], 0),
                float(p.get("confidence") or 0.0),
                float(p.get("timestamp") or 0.0),
            ),
            reverse=True,
        )

        if progress is not None:
            progress(1.0, "Done")

        return ProcessingResult(
            success=True,
            output_name=output_name,
            preview_name=preview_name if preview_path.exists() else None,
            csv_name=csv_name,
            alerts_csv_name=alerts_csv_name,
            alerts=alerts,
            stats=stats,
            tracks=tracks,
            risk_people=risk_people,
        )

    # --------------------------------------------------
    # IMAGE
    # --------------------------------------------------

    def process_image(
        self,
        input_path: str,
        output_dir: str,
        force_underwater: Optional[bool] = None,
        progress: Optional[ProgressCallback] = None,
        job_id: Optional[str] = None,
    ) -> ProcessingResult:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        image = cv2.imread(str(input_path))
        if image is None:
            return ProcessingResult(success=False, error="Could not read image.")

        run_id = job_id or uuid.uuid4().hex[:12]
        base = Path(input_path).stem or "image"
        output_name = f"{run_id}_{base}_processed.jpg"
        output_path = output_dir / output_name

        self.pipeline.reset()
        if progress is not None:
            progress(0.2, "Preparing image…")

        results = self.pipeline.process_frame(
            image, frame_index=0, source_fps=1.0,
            force_underwater=force_underwater,
        )

        # Still images get a pose-only assessment in addition to the
        # movement-based result (which is UNKNOWN without history).
        from water_mask import WaterMaskEstimator

        water = WaterMaskEstimator().analyse(image, self.pipeline.scene_type)
        for entry in results:
            if entry["risk_level"] == "UNKNOWN":
                static = self.pipeline._classifier.classify_static(
                    image,
                    entry["box"],
                    in_water_ratio=(
                        water.in_water_ratio(entry["box"])
                        if water.reliable else
                        (1.0 if self.pipeline.scene_type in ("underwater", "sonar") else None)
                    ),
                    scene_type=self.pipeline.scene_type,
                )
                entry["risk_level"] = static.risk_level
                entry["confidence"] = round(static.confidence, 3)
                entry["reasons"] = static.reasons
                entry["score"] = round(static.score, 3)
                entry["in_water"] = static.in_water
                entry["color"] = {
                    "NORMAL": (0, 200, 80),
                    "DISTRESS": (0, 200, 255),
                    "DROWNING": (0, 0, 255),
                    "UNKNOWN": (180, 180, 180),
                }[static.risk_level]

        annotated = self.pipeline.annotate_frame(image, results)
        cv2.imwrite(str(output_path), annotated)

        alerts = []
        risk_people = []
        for entry in results:
            if entry["risk_level"] in ("DROWNING", "DISTRESS"):
                tid = int(entry["track_id"])
                level = entry["risk_level"]
                snapshot_name = _save_person_snapshot(
                    image,
                    entry.get("box"),
                    output_dir,
                    f"{run_id}_{base}_alert_{tid}_{level.lower()}_0.jpg",
                )
                reason_text = "; ".join(entry["reasons"][:4])
                frame_metrics = _frame_metrics(
                    image, entry.get("box")
                )
                alerts.append({
                    "timestamp": 0.0,
                    "frame": 0,
                    "track_id": tid,
                    "risk_level": level,
                    "alert_type": "RISK",
                    "geofence_zone": None,
                    "confidence": entry["confidence"],
                    "score": entry["score"],
                    "in_water": entry["in_water"],
                    "reasons": reason_text,
                    "snapshot_name": snapshot_name,
                    **frame_metrics,
                })
                risk_people.append({
                    "track_id": tid,
                    "risk_level": level,
                    "timestamp": 0.0,
                    "confidence": entry["confidence"],
                    "score": entry["score"],
                    "in_water": entry["in_water"],
                    "snapshot_name": snapshot_name,
                    "reasons": reason_text,
                    **frame_metrics,
                })

        risk_people.sort(
            key=lambda p: (
                RISK_PRIORITY.get(p["risk_level"], 0),
                float(p.get("confidence") or 0.0),
            ),
            reverse=True,
        )

        if progress is not None:
            progress(1.0, "Done")

        return ProcessingResult(
            success=True,
            output_name=output_name,
            preview_name=output_name,
            alerts=alerts,
            risk_people=risk_people,
            stats={
                "source_name": Path(input_path).name,
                "width": image.shape[1],
                "height": image.shape[0],
                "scene_type": self.pipeline.scene_type,
                "camera_role": self.pipeline.config.camera_role,
                "crossing_confirm_hits": self.pipeline.config.crossing_confirm_hits,
                "conf_threshold": self.pipeline.confidence_threshold,
                "conf_far": self.pipeline.far_confidence_threshold,
                "distance_adaptive": self.pipeline.distance_adaptive,
                "unique_tracks": len(results),
                "total_detections": len(results),
                "alert_count": len(alerts),
                "geofence_count": sum(
                    1 for r in results if r.get("geofence_breach")
                ),
                "geofence_alert_count": sum(
                    1 for a in alerts if a.get("alert_type") == "GEOFENCE"
                ),
                "drowning_count": sum(1 for r in results if r["risk_level"] == "DROWNING"),
                "distress_count": sum(1 for r in results if r["risk_level"] == "DISTRESS"),
                "normal_count": sum(1 for r in results if r["risk_level"] == "NORMAL"),
            },
        )

    # --------------------------------------------------
    # ENCODING
    # --------------------------------------------------

    @staticmethod
    def _encode_h264(source: Path, destination: Path) -> bool:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            return False

        command = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", str(source),
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            str(destination),
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=1800
            )
            return result.returncode == 0 and destination.exists()
        except Exception:
            return False


# --------------------------------------------------
# CLI
# --------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Run the full drowning-detection pipeline on a file."
    )
    parser.add_argument("input")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--config", default=None,
                        help="YAML config (default: configs/pipeline.yaml)")
    parser.add_argument("--onnx", default=None)
    parser.add_argument(
        "--yolo",
        default=None,
        help="Ultralytics YOLO checkpoint (default: best.pt, fine-tuned "
             "drowning/swimming detector). Use YOLO_MODEL to override.",
    )
    parser.add_argument(
        "--yolo-conf",
        type=float,
        default=None,
        help="Raw YOLO detection confidence floor (default 0.02; final "
             "person threshold is --conf/--conf-far)",
    )
    parser.add_argument("--pose", default=None)
    parser.add_argument("--conf", type=float, default=None,
                        help="Near/large-person confidence. Passing this "
                             "without --conf-far switches to fixed-threshold "
                             "mode (one threshold for every box).")
    parser.add_argument("--conf-far", type=float, default=None,
                        help="Far/small-person confidence for distance-adaptive "
                             "mode")
    parser.add_argument("--no-distance-adaptive", action="store_true",
                        help="Disable size-based thresholds; use --conf for "
                             "every box")
    parser.add_argument("--far-box-ratio", type=float, default=None,
                        help="Box-height/frame-height fraction treated as far "
                             "(default 0.12)")
    parser.add_argument("--near-box-ratio", type=float, default=None,
                        help="Box-height/frame-height fraction treated as near "
                             "(default 0.28)")
    parser.add_argument("--drowning-package", default=None)
    parser.add_argument("--no-drowning-package", action="store_true")
    parser.add_argument("--sample-fps", type=float, default=None)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--force-underwater", action="store_true")
    parser.add_argument("--tta", action="store_true", help="Enable flip TTA (slower)")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--dump-features",
        default=None,
        help="Write per-track risk features to this CSV for "
             "tools/train_risk_model.py",
    )

    args = parser.parse_args()

    from config import load_config, pipeline_kwargs
    from detection_pipeline import PipelineConfig

    loaded = load_config(args.config)
    kwargs = pipeline_kwargs(loaded)
    if args.onnx:
        kwargs["onnx_path"] = args.onnx
    if args.yolo:
        kwargs["yolo_model_path"] = args.yolo
    if args.yolo_conf is not None:
        kwargs["yolo_conf"] = args.yolo_conf
    if args.pose:
        kwargs["pose_model_path"] = args.pose
    if args.conf is not None:
        kwargs["det_conf"] = args.conf
    if args.conf_far is not None:
        kwargs["conf_far"] = args.conf_far
    if args.far_box_ratio is not None:
        kwargs["far_box_ratio"] = args.far_box_ratio
    if args.near_box_ratio is not None:
        kwargs["near_box_ratio"] = args.near_box_ratio
    # A bare --conf means "use exactly this threshold" (the old behavior).
    # Keep adaptive mode only when the user also supplies --conf-far.
    if args.conf is not None and args.conf_far is None:
        kwargs["distance_adaptive"] = False
    if args.no_distance_adaptive:
        kwargs["distance_adaptive"] = False
    if args.drowning_package:
        kwargs["drowning_package_dir"] = args.drowning_package
        kwargs["use_drowning_package"] = True
    if args.no_drowning_package:
        kwargs["use_drowning_package"] = False
    if args.tta:
        kwargs["tta"] = True
    if args.batch_size:
        kwargs["batch_size"] = args.batch_size
    if args.force_underwater:
        kwargs["force_underwater"] = True

    sample_fps = (
        args.sample_fps
        if args.sample_fps is not None
        else float(loaded["processing"]["sample_fps"])
    )

    config = PipelineConfig(**kwargs)
    pipeline = DetectionPipeline(config=config)
    processor = VideoProcessor(pipeline)

    def report(fraction: float, message: str):
        print(f"[{fraction*100:5.1f}%] {message}")

    path = Path(args.input)
    force = True if args.force_underwater else None
    if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        result = processor.process_image(
            str(path), args.output_dir,
            force_underwater=force, progress=report,
        )
    else:
        result = processor.process(
            str(path), args.output_dir,
            sample_fps=sample_fps,
            max_frames=args.max_frames,
            force_underwater=force,
            progress=report,
            dump_features=args.dump_features,
        )

    pipeline.close()

    if not result.success:
        print("ERROR:", result.error)
        raise SystemExit(1)

    print("\nDone.")
    for key, value in result.stats.items():
        print(f"  {key}: {value}")
    print(f"  output: {result.output_name}")
    if result.alerts:
        print(f"  alerts: {len(result.alerts)}")
        for alert in result.alerts[:10]:
            print(f"    {alert['timestamp']:>7.2f}s  #{alert['track_id']}  "
                  f"{alert['risk_level']}  {alert['reasons']}")


if __name__ == "__main__":
    main()
