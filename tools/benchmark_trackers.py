"""Benchmark the custom OceanGuard tracker against ByteTrack and BoT-SORT.

The benchmark feeds *identical* YOLO ``best.pt`` detections to every tracker
on frames sampled at 2 FPS (the pipeline default), so differences come from
the tracker rather than the detector.  Detection filtering mirrors the hybrid
pipeline: shore clips use the distance-adaptive threshold, pole clips use the
fixed threshold from their camera profile.

Because the repository has no human-labelled track ground truth, ID switches
and fragmentation are measured against a pseudo-reference built from
detector-box continuity:

* ``adjacent`` links: detections in consecutive sampled frames with IoU >= 0.3.
* ``short_gap`` links: detections separated by 1-3 missed sampled frames whose
  centres are close relative to the box size (a proxy for re-association after
  wave occlusion / detector flicker).

All metrics are proxy measurements; inspect the raw counts and the caveats in
``docs/TRACKER_BENCHMARK.md`` before drawing conclusions.

Usage::

    python tools/benchmark_trackers.py
    python tools/benchmark_trackers.py --clips test_images/beach.mp4 --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import load_camera_profile, pipeline_kwargs  # noqa: E402
from detection_pipeline import (  # noqa: E402
    NMS_THRESHOLD,
    PersonTracker,
    _is_drowning_label,
    _is_person_label,
    calculate_iou,
    distance_confidence_threshold,
)

# Representative clips covering both camera profiles, single and multiple
# people, shore and pole views.  Role determines which profile's detection
# threshold is applied.
DEFAULT_CLIPS: List[Tuple[str, str]] = [
    ("test_images/beach.mp4", "shore"),
    ("test_images/multi_person.mp4", "shore"),
    ("test_images/multi_person_test.mp4", "shore"),
    ("test_images/shore/gemini-omni-1.1-flash_a_CAMERA_AND_SUBJECT_P.mp4", "shore"),
    ("test_images/shore/minimax-h3_b_CAMERA_AND_SUBJECT_P.mp4", "shore"),
    (
        "test_images/shore/vecteezy_cartoon-character-drowning-in-ocean-"
        "waving-for-help_79019170.mp4",
        "shore",
    ),
    ("test_images/pole/dreamina-seedance-2.0-720p_a_Generate_a_highly_re.mp4", "pole"),
    ("test_images/pole/dreamina-seedance-2.6_a_Generate_a_highly_re.mp4", "pole"),
    ("test_images/pole/minimax-h3-max_b_Generate_a_highly_re.mp4", "pole"),
]

# Adapted thresholds align ByteTrack / BoT-SORT with the pipeline's low person
# confidence floor (0.10-0.15).  ``fuse_score=False`` avoids multiplying IoU
# similarity by low detector confidence, which otherwise rejects track matches
# for scores below ~0.20 with the default 0.8 match threshold.
ADAPTED_OVERRIDES = {
    "track_high_thresh": 0.10,
    "track_low_thresh": 0.05,
    "new_track_thresh": 0.10,
    "track_buffer": 3,
    "fuse_score": False,
}

TRACKER_SPECS: Dict[str, Optional[Dict[str, Any]]] = {
    "custom": None,
    "bytetrack_default": {"yaml": "bytetrack.yaml", "overrides": {}},
    "botsort_default": {"yaml": "botsort.yaml", "overrides": {}},
    "bytetrack_adapted": {"yaml": "bytetrack.yaml", "overrides": ADAPTED_OVERRIDES},
    "botsort_adapted": {"yaml": "botsort.yaml", "overrides": ADAPTED_OVERRIDES},
}


def _make_ultralytics_tracker(spec: Dict[str, Any], device: str = "cpu"):
    """Instantiate an Ultralytics tracker from its packaged YAML config."""
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(spec["yaml"])))
    cfg.device = device
    for key, value in (spec.get("overrides") or {}).items():
        setattr(cfg, key, value)
    cls = BYTETracker if "byte" in spec["yaml"] else BOTSORT
    return cls(cfg)


def _make_tracker(name: str, device: str = "cpu"):
    spec = TRACKER_SPECS[name]
    if spec is None:
        return PersonTracker(max_age=3, iou_threshold=0.10)
    return _make_ultralytics_tracker(spec, device=device)


def _boxes_object(detections: Sequence[dict], frame_shape: Tuple[int, int]):
    from ultralytics.engine.results import Boxes

    height, width = frame_shape
    if detections:
        data = np.asarray(
            [
                [
                    float(det["box"][0]),
                    float(det["box"][1]),
                    float(det["box"][2]),
                    float(det["box"][3]),
                    float(det["confidence"]),
                    0.0,
                ]
                for det in detections
            ],
            dtype=np.float32,
        )
    else:
        data = np.zeros((0, 6), dtype=np.float32)
    return Boxes(data, (height, width))


def _update_tracker(
    name: str,
    tracker: Any,
    detections: Sequence[dict],
    frame: np.ndarray,
    frame_shape: Tuple[int, int],
    timestamp: float,
) -> Dict[int, Optional[int]]:
    """Return {detection_index: track_id} for one sampled frame."""
    if name == "custom":
        assignments = tracker.update(
            [{"box": det["box"]} for det in detections], timestamp
        )
        return {
            int(idx): int(info["track_id"])
            for idx, info in assignments.items()
        }

    boxes = _boxes_object(detections, frame_shape)
    output = tracker.update(boxes, img=frame)
    mapping: Dict[int, Optional[int]] = {}
    if output is not None and len(output):
        for row in output:
            try:
                det_idx = int(round(float(row[7])))
                track_id = int(round(float(row[4])))
            except (IndexError, TypeError, ValueError):
                continue
            if 0 <= det_idx < len(detections):
                mapping[det_idx] = track_id
    return mapping


def _box_diag(box: Sequence[float]) -> float:
    return math.hypot(
        max(1.0, float(box[2]) - float(box[0])),
        max(1.0, float(box[3]) - float(box[1])),
    )


def _box_center(box: Sequence[float]) -> Tuple[float, float]:
    return (
        (float(box[0]) + float(box[2])) * 0.5,
        (float(box[1]) + float(box[3])) * 0.5,
    )


def _link_frames(
    prev_records: Sequence[dict],
    curr_records: Sequence[dict],
    *,
    adjacent: bool,
) -> List[Tuple[int, int]]:
    """Greedy 1-1 pseudo-GT links between detections in two frames."""
    candidates = []
    for i, left in enumerate(prev_records):
        for j, right in enumerate(curr_records):
            box_a = left["box"]
            box_b = right["box"]
            iou = calculate_iou(box_a, box_b)
            if adjacent:
                if iou >= 0.30:
                    candidates.append((iou, i, j))
            else:
                dist = math.dist(_box_center(box_a), _box_center(box_b))
                max_dist = max(
                    40.0, 0.75 * max(_box_diag(box_a), _box_diag(box_b))
                )
                if iou >= 0.10 or dist <= max_dist:
                    # Prefer high IoU, then closest centre.
                    score = iou + 1.0 / (1.0 + dist)
                    candidates.append((score, i, j))
    candidates.sort(reverse=True)
    used_left, used_right = set(), set()
    links: List[Tuple[int, int]] = []
    for _score, i, j in candidates:
        if i in used_left or j in used_right:
            continue
        used_left.add(i)
        used_right.add(j)
        links.append((i, j))
    return links


def _tracker_summary(
    name: str,
    records: Sequence[dict],
    adjacent_links: Sequence[Tuple[dict, dict]],
    gap_links: Sequence[Tuple[dict, dict]],
) -> Dict[str, Any]:
    detections = len(records)
    counts: Counter = Counter()
    covered_detections = 0
    for rec in records:
        tid = rec["ids"].get(name)
        if tid is not None:
            covered_detections += 1
            counts[int(tid)] += 1

    def _link_stats(links: Sequence[Tuple[dict, dict]], covered_only: bool = True):
        covered = 0
        switches = 0
        missing = 0
        total = len(links)
        for left, right in links:
            a = left["ids"].get(name)
            b = right["ids"].get(name)
            if a is None or b is None:
                missing += 1
                continue
            covered += 1
            if int(a) != int(b):
                switches += 1
        return {
            "total_links": total,
            "covered_links": covered,
            "missing_id_links": missing,
            "id_switches": switches,
            "switch_rate": (switches / covered) if covered else None,
        }

    adj = _link_stats(adjacent_links)
    gap = _link_stats(gap_links)
    total_ids = len(counts)
    short_ids = sum(1 for value in counts.values() if value <= 2)
    one_hit = sum(1 for value in counts.values() if value == 1)
    return {
        "coverage": (covered_detections / detections) if detections else None,
        "covered_detections": covered_detections,
        "detections": detections,
        "distinct_track_ids": total_ids,
        "short_track_ids_le2": short_ids,
        "singleton_track_ids": one_hit,
        "mean_detections_per_track": (
            covered_detections / total_ids if total_ids else None
        ),
        "adjacent": adj,
        "short_gap": gap,
    }


def _aggregate(
    per_clip: Sequence[dict], tracker_names: Iterable[str]
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    total_detections = sum(c["detections"] for c in per_clip)
    for name in tracker_names:
        total_covered = 0
        total_ids = 0
        total_short = 0
        total_singleton = 0
        adj_total = adj_covered = adj_switches = adj_missing = 0
        gap_total = gap_covered = gap_switches = gap_missing = 0
        for clip in per_clip:
            stats = clip["trackers"][name]
            total_covered += stats["covered_detections"]
            total_ids += stats["distinct_track_ids"]
            total_short += stats["short_track_ids_le2"]
            total_singleton += stats["singleton_track_ids"]
            adj = stats["adjacent"]
            adj_total += adj["total_links"]
            adj_covered += adj["covered_links"]
            adj_switches += adj["id_switches"]
            adj_missing += adj["missing_id_links"]
            gap = stats["short_gap"]
            gap_total += gap["total_links"]
            gap_covered += gap["covered_links"]
            gap_switches += gap["id_switches"]
            gap_missing += gap["missing_id_links"]
        result[name] = {
            "coverage": (
                total_covered / total_detections if total_detections else None
            ),
            "covered_detections": total_covered,
            "distinct_track_ids": total_ids,
            "short_track_ids_le2": total_short,
            "singleton_track_ids": total_singleton,
            "mean_detections_per_track": (
                total_covered / total_ids if total_ids else None
            ),
            "adjacent": {
                "total_links": adj_total,
                "covered_links": adj_covered,
                "missing_id_links": adj_missing,
                "id_switches": adj_switches,
                "switch_rate": (
                    adj_switches / adj_covered if adj_covered else None
                ),
            },
            "short_gap": {
                "total_links": gap_total,
                "covered_links": gap_covered,
                "missing_id_links": gap_missing,
                "id_switches": gap_switches,
                "switch_rate": (
                    gap_switches / gap_covered if gap_covered else None
                ),
            },
        }
    result["_totals"] = {
        "detections": total_detections,
        "clips": len(per_clip),
    }
    return result


def _profile_detector_settings(role: str) -> Dict[str, Any]:
    cfg = pipeline_kwargs(load_camera_profile(role))
    return {
        "adaptive": bool(cfg.get("distance_adaptive")),
        "near_conf": float(cfg.get("det_conf") or 0.15),
        "far_conf": float(cfg.get("conf_far") or 0.10),
        "far_ratio": float(cfg.get("far_box_ratio") or 0.12),
        "near_ratio": float(cfg.get("near_box_ratio") or 0.28),
        "yolo_conf": float(cfg.get("yolo_conf") or 0.02),
        "yolo_imgsz": int(cfg.get("yolo_imgsz") or 640),
    }


def _resolve_paths(model_path: str) -> Path:
    path = Path(model_path)
    if path.is_file():
        return path
    candidate = ROOT / model_path
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"YOLO model not found: {model_path}")


def _yolo_person_ids(model: Any) -> List[int]:
    names = getattr(model, "names", {}) or {}
    if isinstance(names, (list, tuple)):
        names = {i: str(v) for i, v in enumerate(names)}
    return sorted(
        int(i)
        for i, name in names.items()
        if _is_drowning_label(name) or _is_person_label(name)
    )


def _detect_frame(
    model: Any,
    frame: np.ndarray,
    *,
    class_ids: Sequence[int],
    yolo_conf: float,
    yolo_imgsz: int,
    device: str,
) -> List[dict]:
    results = model.predict(
        source=frame,
        conf=float(yolo_conf),
        imgsz=int(yolo_imgsz),
        classes=list(class_ids),
        iou=NMS_THRESHOLD,
        device=device,
        verbose=False,
    )
    if not results:
        return []
    boxes = getattr(results[0], "boxes", None)
    if boxes is None:
        return []
    height, width = frame.shape[:2]
    detections: List[dict] = []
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
        detections.append({
            "box": [x1, y1, x2, y2],
            "confidence": conf,
            "class_id": cls_id,
        })
    return detections


def _filter_detections(
    detections: Sequence[dict], frame_height: int, settings: Dict[str, Any]
) -> List[dict]:
    kept: List[dict] = []
    for det in detections:
        box = det["box"]
        box_h = float(box[3]) - float(box[1])
        if settings["adaptive"]:
            threshold = distance_confidence_threshold(
                box_height=box_h,
                frame_height=frame_height,
                near_conf=settings["near_conf"],
                far_conf=settings["far_conf"],
                far_ratio=settings["far_ratio"],
                near_ratio=settings["near_ratio"],
            )
        else:
            threshold = settings["near_conf"]
        if float(det["confidence"]) >= threshold:
            kept.append(det)
    return kept


def benchmark_clip(
    clip_path: Path,
    role: str,
    model: Any,
    tracker_names: Sequence[str],
    device: str = "cpu",
    sample_fps: float = 2.0,
) -> dict:
    settings = _profile_detector_settings(role)
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {clip_path}")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if source_fps <= 0:
        source_fps = 25.0
    frame_step = max(1, int(round(source_fps / max(0.1, sample_fps))))
    class_ids = _yolo_person_ids(model)

    trackers = {name: _make_tracker(name, device=device) for name in tracker_names}
    by_frame: List[List[dict]] = []
    sampled_frames: List[int] = []
    total_read = 0

    frame_index = 0
    started = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % frame_step != 0:
            frame_index += 1
            continue

        height, width = frame.shape[:2]
        timestamp = frame_index / source_fps
        raw = _detect_frame(
            model,
            frame,
            class_ids=class_ids,
            yolo_conf=settings["yolo_conf"],
            yolo_imgsz=settings["yolo_imgsz"],
            device=device,
        )
        detections = _filter_detections(raw, height, settings)

        per_tracker_ids: Dict[str, Dict[int, Optional[int]]] = {}
        for name in tracker_names:
            per_tracker_ids[name] = _update_tracker(
                name,
                trackers[name],
                detections,
                frame,
                (height, width),
                timestamp,
            )

        records: List[dict] = []
        for det_idx, det in enumerate(detections):
            records.append({
                "frame_index": frame_index,
                "timestamp": timestamp,
                "box": det["box"],
                "confidence": det["confidence"],
                "ids": {
                    name: per_tracker_ids[name].get(det_idx)
                    for name in tracker_names
                },
            })
        by_frame.append(records)
        sampled_frames.append(frame_index)
        frame_index += 1
        total_read += 1

    cap.release()

    # Build pseudo-GT links between the last non-empty detection frame and the
    # current detection frame, separating adjacent-frame links from short-gap
    # re-association links (1-3 missed sampled frames).
    all_records: List[dict] = [rec for frame_recs in by_frame for rec in frame_recs]
    adjacent_links: List[Tuple[dict, dict]] = []
    gap_links: List[Tuple[dict, dict]] = []
    detection_frames = [
        (idx, recs) for idx, recs in enumerate(by_frame) if recs
    ]
    for pos in range(1, len(detection_frames)):
        prev_idx, prev_recs = detection_frames[pos - 1]
        curr_idx, curr_recs = detection_frames[pos]
        missing_sampled = curr_idx - prev_idx - 1
        if missing_sampled < 0 or missing_sampled > 3:
            continue
        is_adjacent = missing_sampled == 0
        links = _link_frames(prev_recs, curr_recs, adjacent=is_adjacent)
        for i, j in links:
            pair = (prev_recs[i], curr_recs[j])
            if is_adjacent:
                adjacent_links.append(pair)
            else:
                gap_links.append(pair)

    tracker_results = {
        name: _tracker_summary(name, all_records, adjacent_links, gap_links)
        for name in tracker_names
    }
    persistent_frames = sum(1 for recs in by_frame if recs)
    detection_count = len(all_records)
    return {
        "path": str(clip_path),
        "role": role,
        "source_fps": round(source_fps, 3),
        "sample_fps": sample_fps,
        "frame_step": frame_step,
        "sampled_frames": len(sampled_frames),
        "frames_with_detections": persistent_frames,
        "detections": detection_count,
        "detector_thresholds": settings,
        "pseudo_links": {
            "adjacent": len(adjacent_links),
            "short_gap": len(gap_links),
        },
        "trackers": tracker_results,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clips",
        nargs="*",
        default=None,
        help="Optional clip paths. Use --role to set their camera role.",
    )
    parser.add_argument(
        "--role",
        choices=("shore", "pole"),
        default="shore",
        help="Role for clips supplied via --clips (default: shore).",
    )
    parser.add_argument("--model", default="best.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-fps", type=float, default=2.0)
    parser.add_argument(
        "--json",
        default=str(ROOT / "outputs" / "tracker_benchmark.json"),
        help="Path for the raw JSON results.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    model_path = _resolve_paths(args.model)
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    tracker_names = list(TRACKER_SPECS.keys())
    if args.clips:
        clips = [
            (str(Path(p)), args.role)
            for p in args.clips
        ]
    else:
        clips = DEFAULT_CLIPS

    per_clip: List[dict] = []
    for raw_path, role in clips:
        clip_path = Path(raw_path)
        if not clip_path.is_absolute():
            clip_path = ROOT / clip_path
        if not clip_path.is_file():
            print(f"[skip] missing clip: {raw_path}")
            continue
        print(f"[benchmark] {raw_path} ({role}) ...", flush=True)
        result = benchmark_clip(
            clip_path,
            role,
            model,
            tracker_names,
            device=args.device,
            sample_fps=args.sample_fps,
        )
        per_clip.append(result)
        summary = ", ".join(
            f"{name}:switch(adj)={result['trackers'][name]['adjacent']['id_switches']}"
            f"/{result['trackers'][name]['adjacent']['covered_links']}"
            for name in tracker_names
        )
        print(
            f"  sampled={result['sampled_frames']} detections={result['detections']} "
            f"links={result['pseudo_links']} | {summary}",
            flush=True,
        )

    output = {
        "model": str(model_path),
        "sample_fps": args.sample_fps,
        "clips": per_clip,
        "aggregate": _aggregate(per_clip, tracker_names),
    }
    out_path = Path(args.json)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"[saved] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
