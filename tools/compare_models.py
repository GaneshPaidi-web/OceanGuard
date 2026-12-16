"""
tools/compare_models.py
=======================
Compare **D-FINE** and **YOLO** on the same images and ground truth and report
precision / recall / F1 / accuracy / AP@0.5 / mAP@0.5:0.95.

Both models are evaluated with the same matching code and the same confidence
threshold, so the numbers are directly comparable *on this dataset*.

Examples
--------
    python tools/compare_models.py ^
        --images datasets/drowning/images/val ^
        --annotations datasets/drowning/annotations/instances_val.json ^
        --dfine models/dfine_s_coco.onnx ^
        --yolo yolo11n.pt ^
        --conf-threshold 0.35 ^
        --out docs/model_comparison

    # YOLO-format labels instead of COCO JSON
    python tools/compare_models.py --images ... --labels .../labels/val ...

Notes
-----
* "Accuracy" is not a standard detection metric.  We report two variants:
  - ``accuracy``      = TP / (TP + FP + FN)  (set overlap)
  - ``image_accuracy``= fraction of images with no FP and no FN
* By default classes are **merged** (every box is "person"), which is the
  right question for a person detector.  Use ``--no-merge-classes`` plus
  ``--class-ids`` to evaluate per class.
* D-FINE is run through the project's tiled pipeline; YOLO uses Ultralytics
  defaults at ``--imgsz``.  That is the real comparison of how each runs here.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate as evalmod  # reuse iou / load_coco / load_yolo


def log(message: str):
    print(f"[compare] {message}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare D-FINE and YOLO on the same dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--images", required=True, help="Image directory")
    parser.add_argument("--annotations", help="COCO JSON ground truth")
    parser.add_argument("--labels", help="YOLO labels directory ground truth")
    parser.add_argument("--dfine", default="models/dfine_s_coco.onnx",
                        help="D-FINE ONNX path")
    parser.add_argument("--pose", default="models/pose_landmarker_lite.task")
    parser.add_argument("--yolo", default="yolo11n.pt", help="YOLO weights")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf-threshold", type=float, default=0.35,
                        help="Operating point for P/R/F1/accuracy")
    parser.add_argument("--min-conf", type=float, default=0.05,
                        help="Low threshold kept for AP computation")
    parser.add_argument("--iou", type=float, default=0.5,
                        help="IoU threshold for AP@0.5 and matching")
    parser.add_argument("--class-ids", default="0",
                        help="Comma-separated class ids (default 0 = person)")
    parser.add_argument("--no-merge-classes", action="store_true",
                        help="Keep class ids instead of merging all to person")
    parser.add_argument("--limit", type=int, default=0, help="Debug: cap images")
    parser.add_argument("--out", default="docs/model_comparison",
                        help="Output prefix (writes .json/.csv/.md)")
    parser.add_argument("--device", default=None, help="YOLO device (cpu/cuda)")
    return parser.parse_args(argv)


# --------------------------------------------------
# PREDICTORS
# --------------------------------------------------

def predict_dfine(args, image_paths: List[Path]) -> List[List[Tuple[float, List[float]]]]:
    import cv2
    from detection_pipeline import DetectionPipeline, PipelineConfig

    pipeline = DetectionPipeline(config=PipelineConfig(
        onnx_path=args.dfine,
        pose_model_path=args.pose,
        enable_sonar=False,
        enable_water_mask=False,
    ))
    predictions: List[List[Tuple[float, List[float]]]] = []
    try:
        for index, path in enumerate(image_paths, 1):
            frame = cv2.imread(str(path))
            if frame is None:
                predictions.append([])
                continue
            pre = pipeline._preprocessor.process_detailed(  # noqa: SLF001
                frame, force_underwater=False
            )
            detections, _ = pipeline._detect(  # noqa: SLF001
                pre.frame, args.min_conf, pre.scene_type
            )
            predictions.append([
                (float(d["confidence"]), [float(v) for v in d["box"]])
                for d in detections
            ])
            if index % 10 == 0 or index == len(image_paths):
                print(f"\r  D-FINE: {index}/{len(image_paths)}",
                      end="", file=sys.stderr)
    finally:
        pipeline.close()
    print("", file=sys.stderr)
    return predictions


def predict_yolo(args, image_paths: List[Path]) -> List[List[Tuple[float, List[float]]]]:
    from ultralytics import YOLO

    model = YOLO(args.yolo)
    class_ids = [int(c) for c in args.class_ids.split(",") if c.strip()]
    kwargs = {
        "conf": args.min_conf,
        "imgsz": args.imgsz,
        "verbose": False,
    }
    if args.device:
        kwargs["device"] = args.device
    if not args.no_merge_classes:
        kwargs["classes"] = class_ids

    predictions: List[List[Tuple[float, List[float]]]] = []
    for index, path in enumerate(image_paths, 1):
        result = model.predict(source=str(path), **kwargs)[0]
        boxes = []
        if result.boxes is not None:
            for box in result.boxes:
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                boxes.append((confidence, [x1, y1, x2, y2]))
        predictions.append(boxes)
        if index % 10 == 0 or index == len(image_paths):
            print(f"\r  YOLO: {index}/{len(image_paths)}",
                  end="", file=sys.stderr)
    print("", file=sys.stderr)
    return predictions


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def match_at(
    per_image: Sequence[Tuple[List[Tuple[float, List[float]]],
                              List[Tuple[int, List[float]]]]],
    iou_threshold: float,
) -> Tuple[List[float], List[int], List[int]]:
    scores: List[float] = []
    tps: List[int] = []
    gt_counts: List[int] = []
    for preds, gt in per_image:
        order = sorted(range(len(preds)), key=lambda i: preds[i][0], reverse=True)
        used = [False] * len(gt)
        for idx in order:
            score, box = preds[idx]
            best_iou, best_j = 0.0, -1
            for j, (_, gt_box) in enumerate(gt):
                if used[j]:
                    continue
                value = evalmod.iou(box, gt_box)
                if value > best_iou:
                    best_iou, best_j = value, j
            if best_j >= 0 and best_iou >= iou_threshold:
                used[best_j] = True
                scores.append(score)
                tps.append(1)
            else:
                scores.append(score)
                tps.append(0)
        gt_counts.append(len(gt))
    return scores, tps, gt_counts


def average_precision(scores: List[float], tps: List[int], total_gt: int) -> float:
    if not scores or total_gt <= 0:
        return 0.0
    order = np.argsort(-np.asarray(scores))
    tps_sorted = np.asarray(tps)[order]
    tp_cum = np.cumsum(tps_sorted)
    fp_cum = np.cumsum(1 - tps_sorted)
    recalls = tp_cum / max(1, total_gt)
    precisions = tp_cum / np.maximum(1, tp_cum + fp_cum)
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    return float(np.sum(np.diff(mrec) * mpre[:-1]))


def compute_metrics(per_image, conf_threshold: float, iou_threshold: float) -> dict:
    total_gt = sum(len(gt) for _, gt in per_image)
    scores, tps, gt_counts = match_at(per_image, iou_threshold)

    ap50 = average_precision(scores, tps, total_gt)

    ap_values = []
    for threshold in np.arange(0.5, 1.0, 0.05):
        s, t, _ = match_at(per_image, float(threshold))
        ap_values.append(average_precision(s, t, total_gt))
    map50_95 = float(np.mean(ap_values)) if ap_values else 0.0

    selected = [(score, tp) for score, tp in zip(scores, tps)
                if score >= conf_threshold]
    tp = sum(tp for _, tp in selected)
    fp = len(selected) - tp
    fn = total_gt - tp
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, total_gt)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    accuracy = tp / max(1, tp + fp + fn)

    image_hits = 0
    for preds, gt in per_image:
        kept = [p for p in preds if p[0] >= conf_threshold]
        s, t, _ = match_at([(kept, gt)], iou_threshold)
        image_tp = sum(t)
        image_fp = len(kept) - image_tp
        image_fn = len(gt) - image_tp
        if image_fp == 0 and image_fn == 0:
            image_hits += 1
    image_accuracy = image_hits / max(1, len(per_image))

    return {
        "images": len(per_image),
        "gt_boxes": total_gt,
        "detections": len(scores),
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "accuracy": round(float(accuracy), 4),
        "image_accuracy": round(float(image_accuracy), 4),
        "ap50": round(float(ap50), 4),
        "map50_95": round(float(map50_95), 4),
    }


# --------------------------------------------------
# OUTPUT
# --------------------------------------------------

def write_outputs(results: Dict[str, dict], args, out_prefix: Path,
                  image_count: int, gt_boxes: int):
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "dataset": {
            "images": image_count,
            "gt_boxes": gt_boxes,
            "conf_threshold": args.conf_threshold,
            "min_conf": args.min_conf,
            "iou": args.iou,
            "merged_classes": not args.no_merge_classes,
        },
        "models": results,
    }
    json_path = out_prefix.with_suffix(".json")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = out_prefix.with_suffix(".csv")
    fields = ["model", "precision", "recall", "f1", "accuracy",
              "image_accuracy", "ap50", "map50_95", "tp", "fp", "fn"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for name, metrics in results.items():
            row = {"model": name}
            row.update({key: metrics.get(key) for key in fields[1:]})
            writer.writerow(row)

    md_path = out_prefix.with_suffix(".md")
    lines = [
        "# Model comparison — D-FINE vs YOLO\n",
        f"- Images: {image_count}",
        f"- Ground-truth boxes: {gt_boxes}",
        f"- Confidence threshold: {args.conf_threshold}",
        f"- IoU threshold: {args.iou}",
        f"- Classes merged to person: {not args.no_merge_classes}",
        "",
        "| Model | Precision | Recall | F1 | Accuracy | Image acc. | AP@0.5 | mAP@0.5:0.95 | TP | FP | FN |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in results.items():
        lines.append(
            f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['f1']:.3f} | {m['accuracy']:.3f} | {m['image_accuracy']:.3f} | "
            f"{m['ap50']:.3f} | {m['map50_95']:.3f} | "
            f"{m['tp']} | {m['fp']} | {m['fn']} |"
        )
    lines += [
        "",
        "> Accuracy = TP / (TP + FP + FN); image accuracy = fraction of images "
        "with no false positive and no false negative.",
        "> Same images, ground truth, IoU and confidence threshold for both models.",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")

    log(f"Wrote {json_path}")
    log(f"Wrote {csv_path}")
    log(f"Wrote {md_path}")


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    images_dir = Path(args.images)
    image_paths = sorted(
        p for p in images_dir.rglob("*")
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
    )
    if args.limit:
        image_paths = image_paths[: args.limit]
    if not image_paths:
        raise SystemExit(f"No images found under {images_dir}")

    if args.annotations:
        ground_truth = evalmod.load_coco(Path(args.annotations))
    elif args.labels:
        ground_truth = evalmod.load_yolo(Path(args.labels), [images_dir])
    else:
        raise SystemExit("Pass --annotations (COCO JSON) or --labels (YOLO dir)")

    class_ids = {int(c) for c in args.class_ids.split(",") if c.strip()}

    def gt_for(name: str):
        entries = ground_truth.get(name, [])
        if args.no_merge_classes:
            return [item for item in entries if item[0] in class_ids]
        return [(0, box) for _, box in entries]

    gt_by_image = {path.name: gt_for(path.name) for path in image_paths}
    gt_boxes = sum(len(v) for v in gt_by_image.values())
    log(f"{len(image_paths)} images, {gt_boxes} ground-truth boxes")

    results: Dict[str, dict] = {}

    log("Running D-FINE...")
    dfine_preds = predict_dfine(args, image_paths)
    results["D-FINE"] = compute_metrics(
        list(zip(dfine_preds, [gt_by_image[p.name] for p in image_paths])),
        args.conf_threshold, args.iou,
    )

    log("Running YOLO...")
    yolo_preds = predict_yolo(args, image_paths)
    if not args.no_merge_classes:
        yolo_preds = [[(score, box) for score, box in preds]
                      for preds in yolo_preds]
    results["YOLO"] = compute_metrics(
        list(zip(yolo_preds, [gt_by_image[p.name] for p in image_paths])),
        args.conf_threshold, args.iou,
    )

    header = (f"{'Model':<8} {'Prec':>7} {'Rec':>7} {'F1':>7} "
              f"{'Acc':>7} {'ImgAcc':>7} {'AP50':>7} {'mAP':>7} "
              f"{'TP':>5} {'FP':>5} {'FN':>5}")
    print("\n" + header)
    print("-" * len(header))
    for name, m in results.items():
        print(f"{name:<8} {m['precision']:>7.3f} {m['recall']:>7.3f} "
              f"{m['f1']:>7.3f} {m['accuracy']:>7.3f} "
              f"{m['image_accuracy']:>7.3f} {m['ap50']:>7.3f} "
              f"{m['map50_95']:>7.3f} {m['tp']:>5} {m['fp']:>5} {m['fn']:>5}")

    write_outputs(results, args, Path(args.out), len(image_paths), gt_boxes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
