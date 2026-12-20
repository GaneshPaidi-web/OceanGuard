"""Convert the COCO-format ``models/pose`` export into an Ultralytics YOLO dataset.

The local ``models/pose/{train,valid,test}/_annotations.coco.json`` files are a
Roboflow export with a category quirk::

    [{"id": 0, "name": "drowning"},
     {"id": 1, "name": "drowning"},
     {"id": 2, "name": "swimming"}]

Both ``drowning`` category ids are merged into YOLO class ``0``; ``swimming``
becomes class ``1``. The duplicate category ids come from a merged Roboflow
"drowning" group and are normal for this dataset.

Output layout (ready for ``yolo11s.pt`` fine-tuning)::

    <out>/dataset.yaml
    <out>/images/train/*.jpg
    <out>/images/valid/*.jpg
    <out>/images/test/*.jpg
    <out>/labels/train/*.txt
    <out>/labels/valid/*.txt
    <out>/labels/test/*.txt
    <out>/dataset_summary.json

Example::

    python tools/colab/prepare_yolo_drowning_dataset.py \
        --data-dir models/pose \
        --out datasets/yolo_drowning
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

CLASS_NAMES: Tuple[str, ...] = ("drowning", "swimming")
DEFAULT_SPLITS: Tuple[str, ...] = ("train", "valid", "test")


def class_for_category(name: str) -> Optional[int]:
    """Map a COCO category name to the YOLO class id (or None if irrelevant)."""
    low = str(name or "").strip().lower()
    if any(k in low for k in ("drown", "struggl", "distress")):
        return 0
    if any(k in low for k in ("swim", "float", "person", "human")):
        return 1
    return None


def _box_to_yolo(
    bbox: Iterable[float], width: float, height: float
) -> Optional[Tuple[float, float, float, float]]:
    x, y, w, h = [float(v) for v in bbox]
    if width <= 0 or height <= 0:
        return None
    x1 = max(0.0, min(width, x))
    y1 = max(0.0, min(height, y))
    x2 = max(0.0, min(width, x + w))
    y2 = max(0.0, min(height, y + h))
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        return None
    return (
        (x1 + x2) / 2.0 / width,
        (y1 + y2) / 2.0 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def convert_split(
    split_dir: Path,
    out_dir: Path,
    split: str,
    copy_images: bool = True,
) -> Dict[str, object]:
    """Convert one COCO split folder to YOLO images/labels."""
    ann_path = split_dir / "_annotations.coco.json"
    if not ann_path.is_file():
        raise FileNotFoundError(f"COCO annotation file not found: {ann_path}")

    data = json.loads(ann_path.read_text(encoding="utf-8"))
    categories = {
        int(cat["id"]): str(cat.get("name", ""))
        for cat in data.get("categories", [])
    }
    images = {
        int(img["id"]): img for img in data.get("images", [])
    }
    labels_by_image: Dict[int, List[str]] = {iid: [] for iid in images}
    counts: Counter = Counter()
    skipped = 0
    unknown_categories: Counter = Counter()

    for ann in data.get("annotations", []):
        iid = int(ann.get("image_id", -1))
        img = images.get(iid)
        if img is None:
            skipped += 1
            continue
        cat_name = categories.get(int(ann.get("category_id", -1)), "")
        cls_id = class_for_category(cat_name)
        if cls_id is None:
            unknown_categories[cat_name] += 1
            skipped += 1
            continue
        if int(ann.get("iscrowd", 0)) == 1:
            skipped += 1
            continue
        norm = _box_to_yolo(
            ann.get("bbox", [0, 0, 0, 0]),
            float(img.get("width", 0)),
            float(img.get("height", 0)),
        )
        if norm is None:
            skipped += 1
            continue
        cx, cy, bw, bh = norm
        labels_by_image[iid].append(
            f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
        )
        counts[CLASS_NAMES[cls_id]] += 1

    img_out = out_dir / "images" / split
    lbl_out = out_dir / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    converted_images = 0
    missing_images = 0
    for iid, img in images.items():
        file_name = Path(str(img.get("file_name", ""))).name
        if not file_name:
            continue
        src = split_dir / str(img.get("file_name", ""))
        if not src.is_file():
            src = split_dir / file_name
        if not src.is_file():
            missing_images += 1
            continue
        dst = img_out / file_name
        if copy_images:
            if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)
        elif not dst.exists():
            try:
                dst.hardlink_to(src)
            except OSError:
                shutil.copy2(src, dst)

        # Non-empty label file is required only if the image has boxes; an
        # empty file marks it as a background image for Ultralytics.
        lines = labels_by_image.get(iid, [])
        (lbl_out / f"{Path(file_name).stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        converted_images += 1

    return {
        "split": split,
        "images": converted_images,
        "missing_images": missing_images,
        "boxes": int(sum(counts.values())),
        "boxes_by_class": dict(counts),
        "skipped_annotations": skipped,
        "unknown_categories": dict(unknown_categories),
    }


def prepare_dataset(
    data_dir: Path,
    out_dir: Path,
    splits: Iterable[str] = DEFAULT_SPLITS,
    copy_images: bool = True,
) -> Dict[str, object]:
    """Convert all splits and write ``dataset.yaml`` + summary JSON."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_summaries = []
    for split in splits:
        split_dir = data_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split folder not found: {split_dir}")
        summary = convert_split(split_dir, out_dir, split, copy_images)
        split_summaries.append(summary)
        print(
            f"[prepare_yolo] {split}: {summary['images']} images, "
            f"{summary['boxes']} boxes {summary['boxes_by_class']}"
            + (
                f", missing_images={summary['missing_images']}"
                if summary["missing_images"] else ""
            )
        )

    yaml_path = out_dir / "dataset.yaml"
    yaml_text = "\n".join([
        "# Generated by tools/colab/prepare_yolo_drowning_dataset.py",
        f"path: {out_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/valid",
        "test: images/test",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
        *[f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)],
        "",
    ])
    yaml_path.write_text(yaml_text, encoding="utf-8")

    summary = {
        "source": str(data_dir),
        "output": str(out_dir),
        "dataset_yaml": str(yaml_path),
        "class_names": list(CLASS_NAMES),
        "category_mapping": {
            "drowning (ids 0 and 1)": "drowning -> class 0",
            "swimming (id 2)": "swimming -> class 1",
        },
        "splits": split_summaries,
    }
    (out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[prepare_yolo] wrote {yaml_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Convert models/pose COCO export to Ultralytics YOLO format"
    )
    parser.add_argument("--data-dir", default="models/pose",
                        help="Folder containing train/valid/test COCO splits")
    parser.add_argument("--out", default="datasets/yolo_drowning",
                        help="Output YOLO dataset folder")
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument("--link", action="store_true",
                        help="Hard-link images instead of copying (same drive)")
    args = parser.parse_args()
    prepare_dataset(
        Path(args.data_dir), Path(args.out), args.splits,
        copy_images=not args.link,
    )


if __name__ == "__main__":
    main()
