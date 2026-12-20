"""Evaluate OceanGuard detector models on the local pose test split.

Reproduces the measured numbers in ``docs/MODEL_REPORT.md`` and the raw JSON
in ``docs/model_metrics_coco.json`` / ``docs/model_metrics_dfine_swimmer.json``.

Supports:
* ONNX D-FINE models (``models/dfine_s_coco.onnx`` and its ``.onnx.data``)
* HuggingFace D-FINE directories (``models/dfine_swimmer``)

Both the labelled ``drowning`` and ``swimming`` boxes are treated as "person"
for threshold-independent AP / mAP and operating-point precision / recall.
Per-class recall is also reported against each labelled class's own boxes.

Examples
--------
    python tools/evaluate_pose_models.py ^
        --model models/dfine_s_coco.onnx --name coco ^
        --out docs/model_metrics_coco.json

    python tools/evaluate_pose_models.py ^
        --model models/dfine_swimmer --name dfine_swimmer ^
        --out docs/model_metrics_dfine_swimmer.json

Defaults evaluate ``models/pose/test`` (156 images, 477 boxes). Add
``--limit 10`` for a quick smoke run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detection_pipeline import DetectionPipeline, PipelineConfig  # noqa: E402


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_image(preds, gt, iou_thr):
    """Greedy confidence-ranked matching. Returns (scores, tps)."""
    order = sorted(range(len(preds)), key=lambda i: preds[i][0], reverse=True)
    used = [False] * len(gt)
    scores, tps = [], []
    for idx in order:
        score, box = preds[idx]
        best_iou, best_j = 0.0, -1
        for j, (_, gt_box) in enumerate(gt):
            if used[j]:
                continue
            v = iou(box, gt_box)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_j >= 0 and best_iou >= iou_thr:
            used[best_j] = True
            scores.append(float(score))
            tps.append(1)
        else:
            scores.append(float(score))
            tps.append(0)
    return scores, tps


def ap_from_scores(scores, tps, total_gt):
    if not scores or total_gt <= 0:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    tps_sorted = np.asarray(tps, dtype=np.float64)[order]
    tp_cum = np.cumsum(tps_sorted)
    fp_cum = np.cumsum(1.0 - tps_sorted)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(1.0, tp_cum + fp_cum)
    # 101-point interpolation (COCO-style) for AP@IoU.
    mrec = np.linspace(0.0, 1.0, 101)
    mpre = np.zeros_like(mrec)
    for idx, r in enumerate(mrec):
        mask = recalls >= r
        mpre[idx] = float(precisions[mask].max()) if mask.any() else 0.0
    return float(mpre.mean())


def compute_metrics(per_image, conf_thresholds, iou_thr=0.5):
    total_gt = sum(len(gt) for _, gt in per_image)
    by_iou = {}
    for t in np.arange(0.5, 1.0, 0.05):
        all_scores, all_tps = [], []
        for preds, gt in per_image:
            s, tp = match_image(preds, gt, float(t))
            all_scores.extend(s)
            all_tps.extend(tp)
        by_iou[round(float(t), 2)] = ap_from_scores(all_scores, all_tps, total_gt)
    ap50 = by_iou[0.5]
    map50_95 = float(np.mean(list(by_iou.values())))

    # Determine best F1 across confidence thresholds at IoU 0.5.
    all_matches = []
    for preds, gt in per_image:
        s, t = match_image(preds, gt, iou_thr)
        all_matches.extend(zip(s, t))
    scores_arr = np.asarray([m[0] for m in all_matches], dtype=float)
    tps_arr = np.asarray([m[1] for m in all_matches], dtype=int)
    order = np.argsort(-scores_arr, kind="mergesort")
    sc = scores_arr[order]
    tp_c = np.cumsum(tps_arr[order])
    fp_c = np.cumsum(1 - tps_arr[order])
    rec_c = tp_c / max(1, total_gt)
    prec_c = tp_c / np.maximum(1.0, tp_c + fp_c)
    f1_c = 2 * prec_c * rec_c / np.maximum(1e-9, prec_c + rec_c)
    best_idx = int(np.argmax(f1_c)) if len(f1_c) else 0
    best_thr = float(sc[best_idx]) if len(sc) else 0.0
    best_f1 = float(f1_c[best_idx]) if len(f1_c) else 0.0

    def point(thr):
        tp = fp = fn = 0
        img_hits = 0
        for preds, gt in per_image:
            kept = [p for p in preds if p[0] >= thr]
            _, t = match_image(kept, gt, iou_thr)
            itp = int(sum(t))
            ifp = len(kept) - itp
            ifn = len(gt) - itp
            tp += itp
            fp += ifp
            fn += ifn
            if ifp == 0 and ifn == 0:
                img_hits += 1
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-9, precision + recall)
        accuracy = tp / max(1, tp + fp + fn)
        return {
            "threshold": thr,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "accuracy": round(accuracy, 4),
            "image_accuracy": round(img_hits / max(1, len(per_image)), 4),
            "images_perfect": img_hits,
        }

    points = [point(t) for t in conf_thresholds]
    return {
        "images": len(per_image),
        "gt_boxes": total_gt,
        "detections": len(all_matches),
        "ap50": round(ap50, 4),
        "ap75": round(by_iou[0.75], 4),
        "map50_95": round(map50_95, 4),
        "ap_by_iou": {str(k): round(v, 4) for k, v in by_iou.items()},
        "best_f1_threshold": round(best_thr, 4),
        "best_f1": round(best_f1, 4),
        "operating_points": points,
    }


def main():
    ap = argparse.ArgumentParser(
        description="Evaluate a D-FINE ONNX model or fine-tuned transformer directory "
        "on a COCO-annotated image split.",
    )
    ap.add_argument(
        "--model",
        required=True,
        help="ONNX file (e.g. models/dfine_s_coco.onnx) or HF D-FINE directory "
        "(e.g. models/dfine_swimmer)",
    )
    ap.add_argument("--name", default=None, help="Label stored in the JSON (default: model path)")
    ap.add_argument("--images", default=str(ROOT / "models" / "pose" / "test"))
    ap.add_argument(
        "--annotations",
        default=str(ROOT / "models" / "pose" / "test" / "_annotations.coco.json"),
    )
    ap.add_argument("--pose", default=str(ROOT / "models" / "pose_landmarker_lite.task"))
    ap.add_argument("--limit", type=int, default=0, help="Evaluate only the first N images")
    ap.add_argument("--min-conf", type=float, default=0.05)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8],
    )
    ap.add_argument("--out", required=True, help="Metrics JSON output path")
    args = ap.parse_args()
    name = args.name or args.model

    ann = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    images_by_id = {img["id"]: img for img in ann.get("images", [])}
    cats = {int(c["id"]): c["name"] for c in ann.get("categories", [])}
    gt_by_name = defaultdict(list)
    for a in ann.get("annotations", []):
        img = images_by_id.get(a.get("image_id"))
        if img is None:
            continue
        x, y, w, h = a["bbox"]
        gt_by_name[img["file_name"]].append(
            (int(a["category_id"]), [float(x), float(y), float(x + w), float(y + h)])
        )

    image_paths = sorted(
        p
        for p in Path(args.images).rglob("*")
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
    )
    if args.limit:
        image_paths = image_paths[: args.limit]
    if not image_paths:
        raise SystemExit(f"No images found under {args.images}")
    print(
        f"[{name}] images={len(image_paths)} "
        f"gt={sum(len(gt_by_name[p.name]) for p in image_paths)}",
        flush=True,
    )

    t0 = time.perf_counter()
    pipeline = DetectionPipeline(
        config=PipelineConfig(
            onnx_path=args.model,
            pose_model_path=args.pose,
            enable_sonar=False,
            enable_water_mask=False,
            batch_size=4,
            tta=False,
        )
    )
    load_s = time.perf_counter() - t0
    print(f"[{name}] model loaded in {load_s:.1f}s backend={pipeline._backend}", flush=True)

    preds_by_name = {}
    latencies = []
    try:
        for idx, path in enumerate(image_paths, 1):
            frame = cv2.imread(str(path))
            if frame is None:
                continue
            t1 = time.perf_counter()
            pre = pipeline._preprocessor.process_detailed(  # noqa: SLF001
                frame, force_underwater=False
            )
            detections, _ = pipeline._detect(  # noqa: SLF001
                pre.frame, args.min_conf, pre.scene_type
            )
            dt = time.perf_counter() - t1
            latencies.append(dt)
            preds_by_name[path.name] = [
                (float(d["confidence"]), [float(v) for v in d["box"]])
                for d in detections
            ]
            if idx % 5 == 0 or idx == len(image_paths):
                print(f"[{name}] {idx}/{len(image_paths)} last={dt:.2f}s", flush=True)
    finally:
        pipeline.close()

    per_image = [
        (preds_by_name.get(p.name, []), gt_by_name[p.name])
        for p in image_paths
        if p.exists()
    ]
    result = compute_metrics(per_image, args.thresholds, iou_thr=args.iou)
    result["name"] = name
    result["model"] = args.model
    result["load_seconds"] = round(load_s, 3)
    result["latency_seconds"] = {
        "mean": round(float(np.mean(latencies)), 4),
        "median": round(float(np.median(latencies)), 4),
        "p95": round(float(np.percentile(latencies, 95)), 4),
        "min": round(float(np.min(latencies)), 4),
        "max": round(float(np.max(latencies)), 4),
        "throughput_img_s": round(len(latencies) / max(1e-9, sum(latencies)), 3),
    }

    result["per_class_recall"] = {}
    for cid, cname in cats.items():
        if cid == 0:
            continue
        gt_count = sum(1 for p in image_paths for c, _ in gt_by_name[p.name] if c == cid)
        if not gt_count:
            continue
        row = {"gt_boxes": gt_count}
        for thr in (0.2, 0.25, 0.35, 0.5):
            tp = 0
            for p in image_paths:
                gt = [(c, b) for c, b in gt_by_name[p.name] if c == cid]
                preds = [(s, b) for s, b in preds_by_name.get(p.name, []) if s >= thr]
                _, t = match_image(preds, gt, args.iou)
                tp += int(sum(t))
            row[str(thr)] = round(tp / gt_count, 4)
        result["per_class_recall"][cname] = row

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    pred_path = out.with_suffix(".preds.json")
    pred_path.write_text(json.dumps(preds_by_name), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("ap_by_iou",)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
