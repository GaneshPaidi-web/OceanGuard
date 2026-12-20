"""Fine-tune D-FINE on the prepared single-class Roboflow person dataset.

Uses HuggingFace Transformers (``DFineForObjectDetection``) starting from the
COCO-pretrained checkpoint ``ustc-community/dfine-small-coco``.

Input
-----
The output folder of ``prepare_roboflow_dataset.py`` containing
``train.json`` / ``valid.json`` / ``test.json`` (single class ``person``).

Output
------
<output-dir>/
    best/                       HuggingFace model + processor (best val score)
        config.json
        model.safetensors
        preprocessor_config.json
    last/                       final epoch model + processor
    checkpoint_last.pt          last epoch weights + optimizer + scheduler
    history.json                per-epoch loss + validation metrics
    baseline_test.json          (optional) COCO-pretrained baseline on test split
    metrics_test.json           best model on the Roboflow test split
    metrics_<extra>.json        (optional) best model on an extra COCO folder
                                (e.g. models/pose/test)

The app loads the saved ``best/`` directory directly (``DFINE_ONNX=<path to
best dir>`` selects the HuggingFace backend in ``detection_pipeline.py``).

Typical Colab run
-----------------
    python tools/colab/finetune_dfine_hf.py \
        --data-dir /content/water_person \
        --output-dir /content/drive/MyDrive/OceanGuard/dfine_water \
        --epochs 15 --batch-size 8 --img-size 640 \
        --lr 1e-4 --backbone-lr 5e-5 --workers 2 \
        --eval-baseline
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

try:
    from transformers import AutoImageProcessor, DFineConfig, DFineForObjectDetection
except ImportError as exc:  # pragma: no cover - depends on environment
    raise SystemExit(
        "D-FINE needs a recent HuggingFace Transformers (tested with 5.12.0).\n"
        "Run inside Colab:  pip install -U transformers\n"
        f"Original error: {exc}"
    ) from exc


# ---------------------------------------------------------------------------
# Logging / small helpers
# ---------------------------------------------------------------------------

def log(message: str) -> None:
    print(f"[finetune_dfine] {message}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dump_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# COCO loading -> single-class person records (boxes in pixel xywh)
# ---------------------------------------------------------------------------

def load_records(
    json_path: Path,
    base_dir: Optional[Path] = None,
    limit: int = 0,
) -> List[dict]:
    """Read a COCO JSON and return person-only records with pixel ``xywh`` boxes."""
    json_path = Path(json_path).resolve()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    base = Path(base_dir).resolve() if base_dir else json_path.parent

    anns_by_image: Dict[int, list] = defaultdict(list)
    for ann in data.get("annotations", []):
        if int(ann.get("iscrowd", 0) or 0) != 0:
            continue
        if "bbox" not in ann:
            continue
        anns_by_image[int(ann["image_id"])].append(ann)

    records: List[dict] = []
    skipped_missing = 0
    for image_info in data.get("images", []):
        stored_path = image_info.get("image_path")
        if stored_path:
            image_path = Path(stored_path)
        else:
            image_path = base / str(image_info.get("file_name", ""))
        if not image_path.exists():
            skipped_missing += 1
            continue

        width = int(image_info.get("width") or 0)
        height = int(image_info.get("height") or 0)
        if width <= 0 or height <= 0:
            try:
                with Image.open(image_path) as im:
                    width, height = im.size
            except Exception:
                continue

        boxes: List[List[float]] = []
        for ann in anns_by_image.get(int(image_info["id"]), []):
            try:
                x, y, w, h = [float(v) for v in ann["bbox"][:4]]
            except Exception:
                continue
            if not all(v == v for v in (x, y, w, h)):
                continue
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(width), x + w), min(float(height), y + h)
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            boxes.append([round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)])

        if not boxes:
            continue

        records.append(
            {
                "id": int(image_info["id"]),
                "path": str(image_path),
                "width": width,
                "height": height,
                "boxes_xywh": boxes,
            }
        )

    if skipped_missing:
        log(f"WARNING: {skipped_missing} images in {json_path.name} were missing on disk")
    if limit and limit > 0:
        records = records[:limit]
    return records


def find_extra_coco_json(extra_dir: Path) -> Path:
    """Locate the COCO JSON for an extra test folder (e.g. models/pose/test)."""
    extra_dir = Path(extra_dir).expanduser().resolve()
    if extra_dir.is_file():
        return extra_dir
    direct = extra_dir / "_annotations.coco.json"
    if direct.exists():
        return direct
    candidates = sorted(extra_dir.rglob("_annotations.coco.json"))
    if not candidates:
        raise SystemExit(f"No _annotations.coco.json found in {extra_dir}")
    # Prefer a test split if there are several.
    for cand in candidates:
        if "test" in [p.lower() for p in cand.parent.parts]:
            return cand
    return candidates[0]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class DetectionDataset(Dataset):
    """Preprocesses images + person boxes with the HF D-FINE image processor."""

    def __init__(self, records: Sequence[dict], processor):
        self.records = list(records)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        with Image.open(rec["path"]) as im:
            image = im.convert("RGB")
        anns = [
            {
                "bbox": box,
                "category_id": 0,
                "area": max(0.0, float(box[2]) * float(box[3])),
                "iscrowd": 0,
            }
            for box in rec["boxes_xywh"]
        ]
        processed = self.processor(
            images=image,
            annotations={"image_id": rec["id"], "annotations": anns},
            return_tensors="pt",
        )
        labels = processed["labels"][0]
        labels = {k: v for k, v in labels.items()}
        gt_boxes = [
            [float(x), float(y), float(x + w), float(y + h)]
            for x, y, w, h in rec["boxes_xywh"]
        ]
        return {
            "pixel_values": processed["pixel_values"][0],
            "labels": labels,
            "orig_size": (image.height, image.width),
            "gt_boxes": gt_boxes,
            "path": rec["path"],
        }


def train_collate(batch: Sequence[dict]) -> dict:
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch], dim=0),
        "labels": [b["labels"] for b in batch],
    }


def eval_collate(batch: Sequence[dict]) -> dict:
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch], dim=0),
        "orig_sizes": [b["orig_size"] for b in batch],
        "gt_boxes": [b["gt_boxes"] for b in batch],
    }


def move_labels_to_device(labels: Sequence[dict], device: torch.device) -> List[dict]:
    moved = []
    for lab in labels:
        moved.append(
            {
                k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                for k, v in lab.items()
            }
        )
    return moved


# ---------------------------------------------------------------------------
# Metrics (same AP / operating-point definitions as tools/evaluate_pose_models.py)
# ---------------------------------------------------------------------------

CONF_THRESHOLDS = (0.10, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60)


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


PERSON_KEYWORDS = ("person", "human", "swimmer", "floater", "head", "people")
NON_PERSON_KEYWORDS = ("boat", "surfboard", "jetski", "kayak", "ship", "raft", "paddleboard")


def person_ids_from_config(config) -> set:
    ids = set()
    for key, value in config.id2label.items():
        name = str(value).lower()
        if any(bad in name for bad in NON_PERSON_KEYWORDS):
            continue
        if any(good in name for good in PERSON_KEYWORDS):
            ids.add(int(key))
    return ids or {0}


def print_metrics(name: str, metrics: dict) -> None:
    log(
        f"[{name}] AP@0.50={metrics['ap50']:.4f}  AP@0.75={metrics['ap75']:.4f}  "
        f"mAP@0.50:0.95={metrics['map50_95']:.4f}  bestF1={metrics['best_f1']:.4f} "
        f"@conf={metrics['best_f1_threshold']:.4f}  images={metrics['images']}  "
        f"gt_boxes={metrics['gt_boxes']}"
    )
    for pt in metrics["operating_points"]:
        if abs(pt["threshold"] - 0.25) < 1e-6 or abs(pt["threshold"] - 0.35) < 1e-6:
            log(
                f"    @conf {pt['threshold']:.2f}: P={pt['precision']:.4f} "
                f"R={pt['recall']:.4f} F1={pt['f1']:.4f} acc={pt['accuracy']:.4f}"
            )


# ---------------------------------------------------------------------------
# Model / processor loading
# ---------------------------------------------------------------------------

def load_processor(model_id: str, img_size: Optional[int] = None):
    processor = AutoImageProcessor.from_pretrained(model_id)
    if img_size:
        processor.size = {"height": int(img_size), "width": int(img_size)}
    return processor


def build_single_class_model(model_id: str, device: torch.device):
    """Load COCO-pretrained D-FINE and replace the 80-class head with 1 class."""
    config = DFineConfig.from_pretrained(model_id)
    config.id2label = {0: "person"}
    config.label2id = {"person": 0}
    model = DFineForObjectDetection.from_pretrained(
        model_id, config=config, ignore_mismatched_sizes=True
    )
    return model.to(device)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_records(
    model,
    processor,
    records: Sequence[dict],
    device: torch.device,
    batch_size: int = 8,
    workers: int = 2,
    score_threshold: float = 0.01,
) -> dict:
    dataset = DetectionDataset(records, processor)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=eval_collate,
        pin_memory=(device.type == "cuda"),
        persistent_workers=workers > 0,
    )
    was_training = model.training
    model.eval()
    person_ids = person_ids_from_config(model.config)
    per_image = []
    for batch in loader:
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        outputs = model(pixel_values=pixel_values)
        results = processor.post_process_object_detection(
            outputs, threshold=score_threshold, target_sizes=batch["orig_sizes"]
        )
        for res, gt_boxes in zip(results, batch["gt_boxes"]):
            scores = res["scores"].detach().cpu().numpy()
            labels = res["labels"].detach().cpu().numpy()
            boxes = res["boxes"].detach().cpu().numpy()
            preds = [
                (float(score), [float(x) for x in box])
                for score, label, box in zip(scores, labels, boxes)
                if int(label) in person_ids
            ]
            gt = [("person", [float(x) for x in box]) for box in gt_boxes]
            per_image.append((preds, gt))
    if was_training:
        model.train()
    return compute_metrics(per_image, CONF_THRESHOLDS)


def default_collate_workers(workers: int) -> int:
    return max(0, int(workers))


# ---------------------------------------------------------------------------
# Optimizer / scheduler
# ---------------------------------------------------------------------------

def build_optimizer(model, lr: float, backbone_lr: float, weight_decay: float):
    groups = {"backbone_decay": [], "backbone_no_decay": [], "head_decay": [], "head_no_decay": []}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_backbone = ".backbone." in name or name.startswith("backbone.")
        no_decay = (
            param.ndim <= 1
            or name.endswith(".bias")
            or "norm" in name.lower()
            or ".bn" in name.lower()
        )
        prefix = "backbone" if is_backbone else "head"
        groups[prefix + ("_no_decay" if no_decay else "_decay")].append(param)

    param_groups = []
    for key in ("backbone_decay", "backbone_no_decay", "head_decay", "head_no_decay"):
        if not groups[key]:
            continue
        group_lr = backbone_lr if key.startswith("backbone") else lr
        param_groups.append(
            {
                "params": groups[key],
                "lr": group_lr,
                "weight_decay": 0.0 if key.endswith("no_decay") else weight_decay,
                "name": key,
            }
        )
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)


def make_scheduler(optimizer, total_steps: int, warmup_ratio: float, min_lr_ratio: float):
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def resolve_amp(device: torch.device, requested: str) -> Tuple[bool, Optional[torch.dtype]]:
    if device.type != "cuda" or requested == "fp32":
        return False, None
    if requested == "fp16":
        return True, torch.float16
    if requested == "bf16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16
        log("bf16 requested but not supported on this GPU; falling back to fp16")
        return True, torch.float16
    # auto
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune HuggingFace D-FINE (single 'person' class) on Roboflow water data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-dir", required=True,
                        help="Folder with train.json / valid.json / test.json from prepare_roboflow_dataset.py")
    parser.add_argument("--output-dir", default="output/dfine_water_hf",
                        help="Where models, checkpoints and metrics are written")
    parser.add_argument("--model-id", default="ustc-community/dfine-small-coco",
                        help="HF Hub D-FINE checkpoint (e.g. ustc-community/dfine-nano-coco, dfine-small-coco)")
    parser.add_argument("--img-size", type=int, default=None,
                        help="Training input size (default 640). Ignored with --eval-only unless passed")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1,
                        help="Gradient accumulation steps (effective batch = batch-size * grad-accum)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for decoder/heads")
    parser.add_argument("--backbone-lr", type=float, default=5e-5, help="Learning rate for backbone")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=1, help="Validate every N epochs")
    parser.add_argument("--selection-metric", choices=["map50_95", "ap50", "best_f1"],
                        default="map50_95", help="Validation metric used to pick best/")
    parser.add_argument("--patience", type=int, default=0,
                        help="Early stopping patience in epochs (0 = disabled)")
    parser.add_argument("--amp", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=25, help="Print every N optimizer steps")
    parser.add_argument("--limit", type=int, default=0,
                        help="Debug: use only the first N images of every split")
    parser.add_argument("--baseline", action="store_true",
                        help="Evaluate the unmodified COCO checkpoint on the test split first")
    parser.add_argument("--extra-test-dir", default=None,
                        help="Optional extra COCO folder (e.g. models/pose/test) to evaluate after training")
    parser.add_argument("--extra-test-name", default="pose_test",
                        help="Name used for the extra evaluation metrics file")
    parser.add_argument("--model-dir", default=None,
                        help="With --eval-only: model folder to evaluate (default <output-dir>/best)")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip training; evaluate an existing model folder")
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore checkpoint_last.pt and start from epoch 1")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)

    data_dir = Path(args.data_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        log(f"GPU: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")
    else:
        log("WARNING: running on CPU. Fine-tuning D-FINE is only practical on a Colab GPU.")

    split_paths = {name: data_dir / f"{name}.json" for name in ("train", "valid", "test")}
    records = {}
    for name, path in split_paths.items():
        if path.exists():
            records[name] = load_records(path, limit=args.limit)
            log(f"{name}: {len(records[name])} images")
        else:
            records[name] = []
    if not records["train"] and not args.eval_only:
        raise SystemExit(f"No train.json found or empty in {data_dir}")
    if not records["valid"]:
        records["valid"] = records["train"][: max(1, len(records["train"]) // 10)] if records["train"] else []
    if not records["test"]:
        log("WARNING: no test split found; final evaluation will be skipped")

    extra_records = None
    if args.extra_test_dir:
        extra_json = find_extra_coco_json(Path(args.extra_test_dir))
        extra_records = load_records(extra_json, base_dir=extra_json.parent, limit=args.limit)
        log(f"extra test [{args.extra_test_name}]: {len(extra_records)} images ({extra_json})")

    train_img_size = args.img_size or 640
    workers = default_collate_workers(args.workers)
    amp_enabled, amp_dtype = resolve_amp(device, args.amp)
    log(
        f"model={args.model_id} device={device} img_size={train_img_size} "
        f"amp={str(amp_dtype).replace('torch.', '') if amp_enabled else 'off'} "
        f"workers={workers}"
    )

    # --eval-only -----------------------------------------------------------
    if args.eval_only:
        model_dir = Path(args.model_dir).expanduser().resolve() if args.model_dir else (out_dir / "best")
        if not model_dir.exists():
            raise SystemExit(f"Model folder not found: {model_dir}")
        processor = load_processor(str(model_dir), args.img_size)
        model = DFineForObjectDetection.from_pretrained(str(model_dir)).to(device).eval()
        log(f"Loaded {model_dir} (classes={model.config.id2label})")
        if records["test"]:
            metrics = evaluate_records(
                model, processor, records["test"], device,
                batch_size=args.eval_batch_size, workers=workers,
            )
            dump_json(out_dir / "metrics_test.json", metrics)
            print_metrics("test", metrics)
        if extra_records is not None:
            extra_metrics = evaluate_records(
                model, processor, extra_records, device,
                batch_size=args.eval_batch_size, workers=workers,
            )
            dump_json(out_dir / f"metrics_{args.extra_test_name}.json", extra_metrics)
            print_metrics(args.extra_test_name, extra_metrics)
        return

    processor = load_processor(args.model_id, train_img_size)

    # Optional baseline: COCO-pretrained 80-class model on the Roboflow test split
    baseline_path = out_dir / "baseline_test.json"
    if args.baseline and records["test"] and not baseline_path.exists():
        log("Evaluating COCO-pretrained baseline on the test split ...")
        baseline_model = DFineForObjectDetection.from_pretrained(args.model_id).to(device).eval()
        baseline_metrics = evaluate_records(
            baseline_model, processor, records["test"], device,
            batch_size=args.eval_batch_size, workers=workers,
        )
        dump_json(baseline_path, baseline_metrics)
        print_metrics("baseline_test", baseline_metrics)
        del baseline_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Build the single-class model (only class head / denoising embedding reinit)
    log("Loading pretrained D-FINE and replacing the 80-class head with 1 'person' class ...")
    model = build_single_class_model(args.model_id, device)
    model.train()

    train_dataset = DetectionDataset(records["train"], processor)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=workers,
        collate_fn=train_collate,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        persistent_workers=workers > 0,
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, args.grad_accum)))
    total_steps = max(1, steps_per_epoch * args.epochs)
    log(
        f"train images={len(records['train'])} batches/epoch={len(train_loader)} "
        f"optimizer steps/epoch={steps_per_epoch} total steps={total_steps}"
    )

    optimizer = build_optimizer(model, args.lr, args.backbone_lr, args.weight_decay)
    scheduler = make_scheduler(optimizer, total_steps, args.warmup_ratio, args.min_lr_ratio)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    start_epoch = 0
    best_metric = -1.0
    best_epoch = -1
    history: List[dict] = []
    ckpt_path = out_dir / "checkpoint_last.pt"
    if ckpt_path.exists() and not args.fresh:
        log(f"Resuming from {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved_args = ckpt.get("args", {})
        saved_img_size = saved_args.get("img_size") or 640
        if int(saved_img_size) != int(train_img_size):
            raise SystemExit(
                f"Checkpoint used img_size={saved_img_size} but current --img-size={train_img_size}. "
                "Use the same value or pass --fresh to start over."
            )
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scaler.is_enabled() and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_metric = float(ckpt.get("best_metric", -1.0))
        best_epoch = int(ckpt.get("best_epoch", -1))
        history = list(ckpt.get("history", []))
        log(f"Resuming at epoch {start_epoch + 1}/{args.epochs} (best metric={best_metric:.4f})")

    if args.fresh and not args.eval_only:
        import shutil

        for stale in (out_dir / "best", out_dir / "last"):
            if stale.exists():
                shutil.rmtree(stale)
    best_dir = out_dir / "best"
    last_dir = out_dir / "last"
    selection_metric = args.selection_metric
    run_start = time.time()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_start = time.time()
        running_loss = 0.0
        micro_batches = 0
        opt_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = move_labels_to_device(batch["labels"], device)
            with torch.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=amp_enabled
            ):
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss / max(1, args.grad_accum)
            if not torch.isfinite(loss):
                log(f"WARNING: non-finite loss at epoch {epoch + 1} step {step + 1}; skipping batch")
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            running_loss += float(loss.detach().item()) * max(1, args.grad_accum)
            micro_batches += 1

            is_last = (step + 1) >= len(train_loader)
            if ((step + 1) % max(1, args.grad_accum) == 0) or is_last:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                opt_steps += 1
                if args.log_every > 0 and opt_steps % args.log_every == 0:
                    elapsed = time.time() - epoch_start
                    avg = running_loss / max(1, micro_batches)
                    cur_lr = optimizer.param_groups[-1]["lr"]
                    log(
                        f"epoch {epoch + 1}/{args.epochs} step {opt_steps}/{steps_per_epoch} "
                        f"loss={avg:.3f} lr={cur_lr:.2e} elapsed={elapsed / 60:.1f}min"
                    )

        train_loss = running_loss / max(1, micro_batches)
        train_seconds = time.time() - epoch_start
        record = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 5),
            "train_seconds": round(train_seconds, 1),
        }

        should_eval = (args.eval_every > 0) and (
            (epoch + 1) % args.eval_every == 0 or (epoch + 1) == args.epochs
        )
        if should_eval and records["valid"]:
            val_metrics = evaluate_records(
                model, processor, records["valid"], device,
                batch_size=args.eval_batch_size, workers=workers,
            )
            record["val"] = val_metrics
            selection_value = float(val_metrics[selection_metric])
            is_best = selection_value > best_metric
            if is_best:
                best_metric = selection_value
                best_epoch = epoch + 1
                model.save_pretrained(str(best_dir))
                processor.save_pretrained(str(best_dir))
            record["selection_metric"] = selection_metric
            record["selection_value"] = round(selection_value, 4)
            record["is_best"] = bool(is_best)
            elapsed_total = time.time() - run_start
            done_epochs = epoch + 1 - start_epoch
            rem_epochs = args.epochs - (epoch + 1)
            eta_min = (elapsed_total / max(1, done_epochs)) * rem_epochs / 60.0
            log(
                f"EPOCH {epoch + 1}/{args.epochs} loss={train_loss:.3f} "
                f"val_{selection_metric}={selection_value:.4f} "
                f"val_mAP50:95={val_metrics['map50_95']:.4f} val_AP50={val_metrics['ap50']:.4f} "
                f"style={'BEST' if is_best else 'ok'} "
                f"epoch_time={train_seconds / 60:.1f}min ETA_remaining~{eta_min:.0f}min"
            )
        else:
            log(
                f"EPOCH {epoch + 1}/{args.epochs} loss={train_loss:.3f} "
                f"epoch_time={train_seconds / 60:.1f}min"
            )

        history.append(record)
        dump_json(out_dir / "history.json", history)
        if scaler.is_enabled():
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_metric": best_metric,
                    "best_epoch": best_epoch,
                    "history": history,
                    "args": {**vars(args), "img_size": train_img_size},
                },
                ckpt_path,
            )
        else:
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_metric": best_metric,
                    "best_epoch": best_epoch,
                    "history": history,
                    "args": {**vars(args), "img_size": train_img_size},
                },
                ckpt_path,
            )

        if args.patience > 0 and best_epoch > 0 and (epoch + 1 - best_epoch) >= args.patience:
            log(f"Early stopping: no improvement for {args.patience} epochs (best epoch {best_epoch})")
            break

    # Save final state as a HF folder too (for convenience / fallback).
    model.save_pretrained(str(last_dir))
    processor.save_pretrained(str(last_dir))
    total_min = (time.time() - run_start) / 60.0
    log(f"Training finished in {total_min:.1f} min; best {selection_metric}={best_metric:.4f} at epoch {best_epoch}")

    # Final evaluation uses the best checkpoint on the test split + extra test set.
    model_dir = best_dir if (best_dir / "config.json").exists() else last_dir
    log(f"Evaluating {model_dir} ...")
    best_model = DFineForObjectDetection.from_pretrained(str(model_dir)).to(device).eval()
    best_processor = AutoImageProcessor.from_pretrained(str(model_dir))

    if records["test"]:
        test_metrics = evaluate_records(
            best_model, best_processor, records["test"], device,
            batch_size=args.eval_batch_size, workers=workers,
        )
        test_metrics["model_dir"] = str(model_dir)
        dump_json(out_dir / "metrics_test.json", test_metrics)
        print_metrics("test", test_metrics)
    if extra_records is not None:
        extra_metrics = evaluate_records(
            best_model, best_processor, extra_records, device,
            batch_size=args.eval_batch_size, workers=workers,
        )
        extra_metrics["model_dir"] = str(model_dir)
        dump_json(out_dir / f"metrics_{args.extra_test_name}.json", extra_metrics)
        print_metrics(args.extra_test_name, extra_metrics)

    log(f"Done. Best model folder: {model_dir}")
    log(f"Colab download: zip -r dfine_water_best.zip {model_dir}")


if __name__ == "__main__":
    main()
