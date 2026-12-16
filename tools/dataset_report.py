"""
tools/dataset_report.py
=======================
Generate a reviewer-friendly report for a detection dataset:

* ``docs/dataset_report.md``  — provenance, splits, class counts, box stats
* ``docs/dataset_stats.json`` — the same numbers, machine readable
* ``docs/dataset_samples.jpg``— a labelled sample grid

Supports the two layouts this project produces:

* **COCO** — ``annotations/instances_{split}.json`` + ``images/{split}/``
  (the output of ``tools/prepare_dataset.py``).
* **YOLO** — ``images/{split}/`` + ``labels/{split}/`` + ``data.yaml``
  (the raw Figshare/Kaggle/Roboflow layout).

Examples
--------
    python tools/dataset_report.py --dataset datasets/underwater_drowning
    python tools/dataset_report.py --dataset datasets/drowning --source figshare
    python tools/dataset_report.py --dataset datasets/drowning_behavior --out docs

The raw images are intentionally *not* committed; the report is reproducible
from the download + prepare commands recorded in ``docs/DATASET.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

PALETTE = [
    (56, 56, 255), (0, 165, 255), (0, 200, 80), (200, 80, 200),
    (255, 180, 0), (0, 255, 255), (180, 105, 255), (100, 200, 255),
]

PROVENANCE = {
    "figshare": {
        "name": "Underwater Drowning Detection Dataset",
        "authors": "Alzaabi et al. (2025)",
        "url": "https://figshare.com/articles/dataset/"
               "Underwater_Drowning_Detection_Dataset/29497235",
        "license": "CC BY 4.0",
        "download": "python tools/download_datasets.py --figshare-underwater",
        "classes": "Swimming / Struggling / Drowning (YOLO boxes, 640x640)",
        "size": "5,613 images, ~1.6 GB",
    },
    "kaggle": {
        "name": "Swimming and Drowning DataSet (Kaggle)",
        "authors": "alanoudawaji",
        "url": "https://www.kaggle.com/datasets/alanoudawaji/"
               "swimming-and-drowning-dataset",
        "license": "See Kaggle dataset page",
        "download": "python tools/download_datasets.py --kaggle "
                    "alanoudawaji/swimming-and-drowning-dataset",
        "classes": "Swimming / Drowning",
        "size": "See Kaggle dataset page",
    },
    "roboflow": {
        "name": "Roboflow Universe drowning projects",
        "authors": "Various",
        "url": "https://universe.roboflow.com/",
        "license": "See each project page",
        "download": "python tools/download_datasets.py --roboflow "
                    "drowning-detection/person-detection-in-water/1",
        "classes": "person / swimmer / drowning (varies)",
        "size": "4,474–7,295 images (varies)",
    },
}


def log(message: str):
    print(f"[report] {message}")


# --------------------------------------------------
# FORMAT DETECTION
# --------------------------------------------------

def detect_format(root: Path) -> str:
    if (root / "annotations").is_dir() and list(
        (root / "annotations").glob("instances_*.json")
    ):
        return "coco"
    if (root / "data.yaml").is_file() or (root / "labels").is_dir():
        return "yolo"
    if (root / "images").is_dir():
        return "yolo"
    raise SystemExit(
        f"Could not detect COCO or YOLO layout in {root}. "
        "Expected annotations/instances_*.json or data.yaml + labels/."
    )


def list_images(folder: Path) -> List[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def image_size(path: Path) -> Tuple[int, int]:
    try:
        from PIL import Image
        with Image.open(path) as image:
            return int(image.width), int(image.height)
    except Exception:
        image = cv2.imread(str(path))
        if image is None:
            return 0, 0
        return int(image.shape[1]), int(image.shape[0])


# --------------------------------------------------
# COCO
# --------------------------------------------------

def collect_coco(root: Path) -> dict:
    splits: Dict[str, dict] = {}
    class_boxes: Counter = Counter()
    class_images: Dict[str, set] = defaultdict(set)
    areas: List[float] = []
    boxes_per_image: List[int] = []
    sizes: List[Tuple[int, int]] = []
    samples: List[dict] = []

    for ann_path in sorted((root / "annotations").glob("instances_*.json")):
        split = ann_path.stem.replace("instances_", "")
        payload = json.loads(ann_path.read_text(encoding="utf-8"))
        categories = {
            int(c["id"]): str(c["name"])
            for c in payload.get("categories", [])
        }
        images = {int(i["id"]): i for i in payload.get("images", [])}
        annotations = payload.get("annotations", [])

        per_class: Counter = Counter()
        per_image: Counter = Counter()
        for ann in annotations:
            class_id = int(ann.get("category_id", 0))
            name = categories.get(class_id, str(class_id))
            per_class[name] += 1
            per_image[int(ann.get("image_id", -1))] += 1
            class_boxes[name] += 1
            class_images[name].add((split, int(ann.get("image_id", -1))))
            area = ann.get("area")
            if area is None:
                bbox = ann.get("bbox") or [0, 0, 0, 0]
                area = float(bbox[2]) * float(bbox[3])
            areas.append(float(area))

        for image in images.values():
            width = int(image.get("width", 0))
            height = int(image.get("height", 0))
            if width and height:
                sizes.append((width, height))
        boxes_per_image.extend(per_image.values())

        image_dir = root / "images" / split
        for image_id, count in per_image.most_common():
            if len(samples) >= 200:
                break
            image = images.get(image_id)
            if not image:
                continue
            path = image_dir / image["file_name"]
            if path.is_file():
                samples.append({
                    "path": path,
                    "split": split,
                    "boxes": [
                        (int(a["category_id"]),
                         [float(v) for v in a["bbox"]])
                        for a in annotations
                        if int(a.get("image_id", -1)) == image_id
                    ],
                    "categories": categories,
                })

        splits[split] = {
            "images": len(images),
            "boxes": len(annotations),
            "classes": dict(per_class),
        }

    return {
        "format": "coco",
        "splits": splits,
        "class_boxes": dict(class_boxes),
        "class_images": {k: len(v) for k, v in class_images.items()},
        "areas": areas,
        "boxes_per_image": boxes_per_image,
        "sizes": sizes,
        "samples": samples,
    }


# --------------------------------------------------
# YOLO
# --------------------------------------------------

def read_yolo_names(root: Path) -> List[str]:
    data_yaml = root / "data.yaml"
    if not data_yaml.is_file():
        classes_txt = root / "classes.txt"
        if classes_txt.is_file():
            return [
                line.strip() for line in
                classes_txt.read_text(encoding="utf-8", errors="ignore").splitlines()
                if line.strip()
            ]
        return []
    try:
        import yaml
        data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    except Exception:
        return []
    names = data.get("names", [])
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names)]
    return [str(n) for n in names]


def parse_yolo_labels(path: Path) -> List[Tuple[int, List[float]]]:
    boxes = []
    if not path.is_file():
        return boxes
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        fields = line.split()
        if len(fields) < 5:
            continue
        try:
            class_id = int(float(fields[0]))
            cx, cy, bw, bh = [float(v) for v in fields[1:5]]
        except ValueError:
            continue
        boxes.append((class_id, [cx, cy, bw, bh]))
    return boxes


def collect_yolo(root: Path) -> dict:
    names = read_yolo_names(root)
    splits: Dict[str, dict] = {}
    class_boxes: Counter = Counter()
    class_images: Dict[str, set] = defaultdict(set)
    areas: List[float] = []
    boxes_per_image: List[int] = []
    sizes: List[Tuple[int, int]] = []
    samples: List[dict] = []

    split_dirs = [
        p.name for p in (root / "images").iterdir()
        if p.is_dir()
    ] if (root / "images").is_dir() else []
    if not split_dirs and (root / "labels").is_dir():
        split_dirs = [""]

    for split in sorted(split_dirs):
        image_dir = root / "images" / split if split else root / "images"
        label_dir = root / "labels" / split if split else root / "labels"
        images = list_images(image_dir)
        per_class: Counter = Counter()
        per_image: Counter = Counter()

        for image_path in images:
            label_path = label_dir / (image_path.stem + ".txt")
            boxes = parse_yolo_labels(label_path)
            if boxes:
                per_image[image_path] += len(boxes)
            for class_id, box in boxes:
                name = names[class_id] if 0 <= class_id < len(names) else str(class_id)
                per_class[name] += 1
                class_boxes[name] += 1
                class_images[name].add(str(image_path))
                areas.append(float(box[2]) * float(box[3]))

            if boxes and len(samples) < 200:
                width, height = image_size(image_path)
                if width and height:
                    sizes.append((width, height))
                samples.append({
                    "path": image_path,
                    "split": split or "all",
                    "boxes": boxes,
                    "names": names,
                    "size": (width, height),
                })

        boxes_per_image.extend(per_image.values())
        splits[split or "all"] = {
            "images": len(images),
            "boxes": int(sum(per_class.values())),
            "classes": dict(per_class),
        }

    return {
        "format": "yolo",
        "names": names,
        "splits": splits,
        "class_boxes": dict(class_boxes),
        "class_images": {k: len(v) for k, v in class_images.items()},
        "areas": areas,
        "boxes_per_image": boxes_per_image,
        "sizes": sizes,
        "samples": samples,
    }


# --------------------------------------------------
# SAMPLE GRID
# --------------------------------------------------

def draw_samples(samples: List[dict], out_path: Path, max_samples: int = 12,
                 thumb: int = 320, cols: int = 4) -> bool:
    if not samples:
        return False
    random.Random(42).shuffle(samples)
    chosen = samples[:max_samples]
    rows = (len(chosen) + cols - 1) // cols
    grid = np.full((rows * thumb, cols * thumb, 3), 245, dtype=np.uint8)

    for index, sample in enumerate(chosen):
        image = cv2.imread(str(sample["path"]))
        if image is None:
            continue
        height, width = image.shape[:2]
        scale = min(thumb / max(1, width), thumb / max(1, height))
        resized = cv2.resize(image, (int(width * scale), int(height * scale)))
        tile = np.full((thumb, thumb, 3), 245, dtype=np.uint8)
        y0 = (thumb - resized.shape[0]) // 2
        x0 = (thumb - resized.shape[1]) // 2
        tile[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized

        categories = sample.get("categories") or {}
        names = sample.get("names") or []
        yolo = sample.get("format") == "yolo" or bool(names and not categories)

        for class_id, box in sample["boxes"]:
            if yolo:
                cx, cy, bw, bh = box
                x1 = (cx - bw / 2) * resized.shape[1]
                y1 = (cy - bh / 2) * resized.shape[0]
                x2 = (cx + bw / 2) * resized.shape[1]
                y2 = (cy + bh / 2) * resized.shape[0]
                label = names[class_id] if 0 <= class_id < len(names) else str(class_id)
            else:
                x1, y1, bw, bh = box
                x1 *= scale
                y1 *= scale
                x2 = (x1 + bw * scale)
                y2 = (y1 + bh * scale)
                label = categories.get(class_id, str(class_id))

            color = PALETTE[class_id % len(PALETTE)]
            p1 = (int(x0 + x1), int(y0 + y1))
            p2 = (int(x0 + x2), int(y0 + y2))
            cv2.rectangle(tile, p1, p2, color, 2)
            cv2.putText(
                tile, str(label), (p1[0] + 2, max(12, p1[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
            )

        row, col = divmod(index, cols)
        grid[row * thumb:(row + 1) * thumb, col * thumb:(col + 1) * thumb] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88]))


# --------------------------------------------------
# STATS + MARKDOWN
# --------------------------------------------------

def summarize(stats: dict) -> dict:
    areas = np.asarray(stats["areas"], dtype=np.float64) if stats["areas"] else np.array([])
    boxes_per_image = stats["boxes_per_image"]
    sizes = stats["sizes"]

    summary = {
        "format": stats["format"],
        "splits": stats["splits"],
        "class_boxes": stats["class_boxes"],
        "class_images": stats["class_images"],
        "totals": {
            "images": int(sum(s["images"] for s in stats["splits"].values())),
            "boxes": int(sum(s["boxes"] for s in stats["splits"].values())),
            "classes": len(stats["class_boxes"]),
        },
    }

    if boxes_per_image:
        summary["boxes_per_image"] = {
            "mean": round(float(np.mean(boxes_per_image)), 2),
            "median": round(float(np.median(boxes_per_image)), 2),
            "max": int(max(boxes_per_image)),
        }
    if sizes:
        widths = [w for w, _ in sizes]
        heights = [h for _, h in sizes]
        summary["image_size"] = {
            "min_width": int(min(widths)), "max_width": int(max(widths)),
            "min_height": int(min(heights)), "max_height": int(max(heights)),
        }
    if areas.size:
        summary["box_area"] = {
            "small_lt_32px": int(np.sum(areas < 32 * 32)),
            "medium_32_to_96px": int(np.sum((areas >= 32 * 32) & (areas < 96 * 96))),
            "large_ge_96px": int(np.sum(areas >= 96 * 96)),
        }
    return summary


def write_markdown(summary: dict, out_path: Path, root: Path,
                   provenance: Optional[dict], has_figure: bool):
    lines = []
    lines.append("# Dataset Report\n")
    if provenance:
        lines.append("## Provenance\n")
        lines.append(f"- **Name:** {provenance['name']}")
        lines.append(f"- **Authors:** {provenance['authors']}")
        lines.append(f"- **Source:** {provenance['url']}")
        lines.append(f"- **License:** {provenance['license']}")
        lines.append(f"- **Classes:** {provenance['classes']}")
        lines.append(f"- **Size:** {provenance['size']}")
        lines.append(f"- **Download:** `{provenance['download']}`")
        lines.append("")
    lines.append("## Dataset\n")
    lines.append(f"- **Local path:** `{root}`")
    lines.append(f"- **Layout:** {summary['format'].upper()}")
    lines.append(f"- **Total images:** {summary['totals']['images']}")
    lines.append(f"- **Total boxes:** {summary['totals']['boxes']}")
    lines.append(f"- **Classes:** {summary['totals']['classes']}")
    lines.append("")

    lines.append("## Splits\n")
    lines.append("| Split | Images | Boxes | Classes |")
    lines.append("| --- | ---: | ---: | --- |")
    for split, info in summary["splits"].items():
        classes = ", ".join(f"{k}: {v}" for k, v in info["classes"].items()) or "—"
        lines.append(f"| {split} | {info['images']} | {info['boxes']} | {classes} |")
    lines.append("")

    lines.append("## Class distribution\n")
    lines.append("| Class | Boxes | Images |")
    lines.append("| --- | ---: | ---: |")
    for name, boxes in sorted(
        summary["class_boxes"].items(), key=lambda kv: kv[1], reverse=True
    ):
        lines.append(f"| {name} | {boxes} | {summary['class_images'].get(name, 0)} |")
    lines.append("")

    if "boxes_per_image" in summary:
        bpi = summary["boxes_per_image"]
        lines.append("## Boxes per image\n")
        lines.append(f"- Mean: {bpi['mean']} | Median: {bpi['median']} | Max: {bpi['max']}")
        lines.append("")
    if "image_size" in summary:
        size = summary["image_size"]
        lines.append("## Image sizes\n")
        lines.append(
            f"- Width: {size['min_width']}–{size['max_width']} px | "
            f"Height: {size['min_height']}–{size['max_height']} px"
        )
        lines.append("")
    if "box_area" in summary:
        area = summary["box_area"]
        lines.append("## Box sizes (COCO buckets)\n")
        lines.append(
            f"- Small (<32px): {area['small_lt_32px']} | "
            f"Medium (32–96px): {area['medium_32_to_96px']} | "
            f"Large (≥96px): {area['large_ge_96px']}"
        )
        lines.append("")

    if has_figure:
        lines.append("## Samples\n")
        lines.append("![Dataset samples](dataset_samples.jpg)\n")

    lines.append("## Reproduce\n")
    lines.append("```powershell")
    lines.append("python tools/download_datasets.py --figshare-underwater")
    lines.append("python tools/prepare_dataset.py --format yolo \\")
    lines.append("  --source datasets/underwater_drowning --out datasets/drowning \\")
    lines.append("  --data-yaml datasets/underwater_drowning/data.yaml --class-mode person")
    lines.append("python tools/dataset_report.py --dataset datasets/underwater_drowning")
    lines.append("```")
    lines.append("")
    lines.append("> Raw images are not committed because of size; this report and the "
                 "download/prepare commands make the dataset reproducible.\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a dataset report (markdown + JSON + sample grid)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, help="Dataset root")
    parser.add_argument("--out", default="docs", help="Output directory")
    parser.add_argument("--source", choices=["auto", "figshare", "kaggle",
                                             "roboflow", "none"],
                        default="auto")
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    root = Path(args.dataset)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    if not root.is_dir():
        raise SystemExit(f"Dataset not found: {root}")
    out = Path(args.out)
    if not out.is_absolute():
        out = PROJECT_ROOT / out

    fmt = detect_format(root)
    log(f"Detected {fmt.upper()} layout in {root}")
    stats = collect_coco(root) if fmt == "coco" else collect_yolo(root)
    if fmt == "yolo":
        for sample in stats["samples"]:
            sample["format"] = "yolo"
    summary = summarize(stats)

    source = args.source
    if source == "auto":
        text = str(root).lower()
        if "underwater" in text or "figshare" in text:
            source = "figshare"
        elif "kaggle" in text:
            source = "kaggle"
        elif "roboflow" in text:
            source = "roboflow"
        else:
            source = "none"
    provenance = PROVENANCE.get(source) if source != "none" else None

    figure_path = out / "dataset_samples.jpg"
    has_figure = draw_samples(stats["samples"], figure_path,
                              max_samples=args.max_samples)

    stats_path = out / "dataset_stats.json"
    out.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(
        json.dumps({"provenance": provenance, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    report_path = out / "dataset_report.md"
    write_markdown(summary, report_path, root, provenance, has_figure)

    log(f"Wrote {report_path}")
    log(f"Wrote {stats_path}")
    if has_figure:
        log(f"Wrote {figure_path}")
    log(
        f"Totals: {summary['totals']['images']} images, "
        f"{summary['totals']['boxes']} boxes, "
        f"{summary['totals']['classes']} classes"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
