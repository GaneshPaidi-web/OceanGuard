"""
tools/make_behavior_crops.py
============================
Turn a COCO-format detection dataset (the output of ``prepare_dataset.py``)
into cropped person images grouped by behaviour class, ready for
``tools/train_behavior_classifier.py``.

Example
-------
    python tools/make_behavior_crops.py \
        --dataset datasets/drowning_behavior \
        --out crops \
        --size 224 \
        --max-per-class 1500

Output layout::

    crops/train/safe/<image>_<ann>.jpg
    crops/train/distress/<image>_<ann>.jpg
    crops/val/safe/...
    crops/val/distress/...

By default classes are mapped to a binary task: Swimming -> safe,
Struggling/Drowning -> distress.  Use ``--class-map`` to override, or
``--keep-classes`` to keep the original class names as folders.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CLASS_MAP = {
    "swimming": "safe",
    "swim": "safe",
    "normal": "safe",
    "safe": "safe",
    "struggling": "distress",
    "struggle": "distress",
    "drowning": "distress",
    "drown": "distress",
    "distress": "distress",
}


def log(message: str):
    print(f"[crops] {message}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop persons from a COCO dataset into behaviour classes",
    )
    parser.add_argument("--dataset", default="datasets/drowning_behavior",
                        help="COCO dataset root (images/ + annotations/)")
    parser.add_argument("--out", default="crops", help="Output crop root")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--size", type=int, default=224,
                        help="Square crop size in pixels")
    parser.add_argument("--pad", type=float, default=0.06,
                        help="Extra padding around each box (fraction)")
    parser.add_argument("--min-box", type=float, default=24.0,
                        help="Skip boxes smaller than this (pixels)")
    parser.add_argument("--max-per-class", type=int, default=0,
                        help="Cap crops per class per split (0 = no cap)")
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--keep-classes", action="store_true",
                        help="Use original class names instead of safe/distress")
    parser.add_argument("--class-map", default=None,
                        help="JSON file mapping class name -> folder name")
    parser.add_argument("--sr", action="store_true",
                        help="Apply box-focused super-resolution before resizing")
    parser.add_argument("--sr-model", default="models/superres/ESPCN_x2.pb",
                        help="SR .pb model (ESPCN/EDSR/FSRCNN/LapSRN)")
    parser.add_argument("--sr-scale", type=int, default=2)
    parser.add_argument("--sr-min-box", type=float, default=24.0)
    parser.add_argument("--sr-max-box", type=float, default=160.0)
    return parser.parse_args(argv)


def load_class_map(path: Optional[str], keep_classes: bool) -> Optional[Dict[str, str]]:
    if keep_classes:
        return None
    if path:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            return {str(k).lower(): str(v) for k, v in data.items()}
        except Exception as exc:
            raise SystemExit(f"Could not read --class-map {path}: {exc}")
    return dict(DEFAULT_CLASS_MAP)


def folder_for(class_name: str, class_map: Optional[Dict[str, str]]) -> str:
    if class_map is None:
        return class_name.strip() or "person"
    mapped = class_map.get(class_name.strip().lower())
    if mapped is None:
        log(f"WARNING: class '{class_name}' not in class map; keeping it as-is")
        return class_name.strip() or "person"
    return mapped


def crop_with_padding(
    image,
    bbox: List[float],
    pad: float,
):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    dx = bw * pad
    dy = bh * pad
    x1 = int(max(0, round(x1 - dx)))
    y1 = int(max(0, round(y1 - dy)))
    x2 = int(min(width, round(x2 + dx)))
    y2 = int(min(height, round(y2 + dy)))
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def process_split(
    dataset: Path,
    split: str,
    out_root: Path,
    class_map: Optional[Dict[str, str]],
    size: int,
    pad: float,
    min_box: float,
    max_per_class: int,
    jpeg_quality: int,
    superres=None,
) -> Counter:
    ann_path = dataset / "annotations" / f"instances_{split}.json"
    image_dir = dataset / "images" / split
    if not ann_path.is_file():
        log(f"{split}: no annotations at {ann_path} (skipped)")
        return Counter()
    if not image_dir.is_dir():
        log(f"{split}: no images at {image_dir} (skipped)")
        return Counter()

    payload = json.loads(ann_path.read_text(encoding="utf-8"))
    categories = {int(c["id"]): str(c["name"]) for c in payload.get("categories", [])}
    images = {
        int(img["id"]): img["file_name"]
        for img in payload.get("images", [])
    }
    annotations = payload.get("annotations", [])
    log(f"{split}: {len(images)} images, {len(annotations)} boxes")

    counts: Counter = Counter()
    saved = 0
    skipped_small = 0
    skipped_cap = 0
    missing_images = 0
    image_cache: Dict[str, object] = {}

    for ann in annotations:
        image_id = int(ann.get("image_id", -1))
        file_name = images.get(image_id)
        if not file_name:
            continue
        category = categories.get(int(ann.get("category_id", 0)), "person")
        folder = folder_for(category, class_map)
        if max_per_class > 0 and counts[folder] >= max_per_class:
            skipped_cap += 1
            continue

        bbox = ann.get("bbox") or []
        if len(bbox) != 4:
            continue
        if max(float(bbox[2]), float(bbox[3])) < min_box:
            skipped_small += 1
            continue

        image = image_cache.get(file_name)
        if image is None:
            path = image_dir / file_name
            if not path.is_file():
                missing_images += 1
                continue
            image = cv2.imread(str(path))
            if image is None:
                missing_images += 1
                continue
            image_cache[file_name] = image

        crop = crop_with_padding(image, bbox, pad)
        if crop is None or crop.size == 0:
            continue
        if superres is not None:
            crop_h, crop_w = crop.shape[:2]
            crop = superres.enhance(crop, box_w=crop_w, box_h=crop_h)
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)

        target_dir = out_root / split / folder
        target_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(file_name).stem
        target = target_dir / f"{stem}_{int(ann.get('id', saved)):06d}.jpg"
        if not cv2.imwrite(
            str(target), crop,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
        ):
            continue

        counts[folder] += 1
        saved += 1

    log(
        f"{split}: saved {saved} crops "
        f"({dict(counts)}) | small={skipped_small} "
        f"capped={skipped_cap} missing_images={missing_images}"
    )
    return counts


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    dataset = Path(args.dataset)
    if not dataset.is_absolute():
        dataset = PROJECT_ROOT / dataset
    out_root = Path(args.out)
    if not out_root.is_absolute():
        out_root = PROJECT_ROOT / out_root

    if not dataset.is_dir():
        raise SystemExit(f"Dataset not found: {dataset}")

    class_map = load_class_map(args.class_map, args.keep_classes)
    superres = None
    if args.sr:
        from super_resolution import SuperResolver

        superres = SuperResolver(
            model_path=args.sr_model,
            scale=args.sr_scale,
            min_box=args.sr_min_box,
            max_box=args.sr_max_box,
        )
        log(f"Super-resolution: {superres.backend}")

    total: Counter = Counter()
    for split in args.splits:
        total.update(process_split(
            dataset=dataset,
            split=split,
            out_root=out_root,
            class_map=class_map,
            size=args.size,
            pad=args.pad,
            min_box=args.min_box,
            max_per_class=args.max_per_class,
            jpeg_quality=args.jpeg_quality,
            superres=superres,
        ))

    log(f"Done. {sum(total.values())} crops in {out_root}")
    log(f"Per class: {dict(total)}")
    if not total:
        raise SystemExit("No crops were written — check the dataset layout.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
