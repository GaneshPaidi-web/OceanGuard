"""Download and convert the Roboflow "Person Detection in Water" dataset.

Designed for:
    https://universe.roboflow.com/drowning-detection/person-detection-in-water/dataset/1

What it does
------------
1. (Optional) Downloads a Roboflow Universe object-detection dataset with the
   official ``roboflow`` Python package (needs a free Roboflow account/API key).
   You can also point it at an already extracted dataset folder (``--data-dir``)
   or a zip downloaded from the Roboflow web UI (``--zip``).
2. Reads every ``_annotations.coco.json`` split exported by Roboflow.
3. Merges all source classes (e.g. ``human``) into ONE class ``person`` (id 0),
   drops invalid/crowd boxes, clamps boxes to the image bounds and drops images
   that have no usable boxes.
4. Writes canonical single-class COCO files that ``finetune_dfine_hf.py`` can
   read directly:

       <out>/train.json
       <out>/valid.json
       <out>/test.json
       <out>/dataset_info.json

The images themselves are NOT copied; each JSON stores each image's absolute
path so the Roboflow raw folder must remain in place while training.

Example (Colab)
---------------
    export ROBOFLOW_API_KEY="..."
    python tools/colab/prepare_roboflow_dataset.py \
        --workspace drowning-detection \
        --project person-detection-in-water \
        --version 1 \
        --out /content/water_person

Or using the zip downloaded manually from Roboflow:
    python tools/colab/prepare_roboflow_dataset.py \
        --zip /content/person-detection-in-water.zip \
        --out /content/water_person
"""
from __future__ import annotations

import argparse
import json
import os
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_WORKSPACE = "drowning-detection"
DEFAULT_PROJECT = "person-detection-in-water"
DEFAULT_VERSION = 1


def log(message: str) -> None:
    print(f"[prepare_roboflow] {message}", flush=True)


# ---------------------------------------------------------------------------
# Download / extraction
# ---------------------------------------------------------------------------

def download_roboflow(
    api_key: str,
    workspace: str,
    project: str,
    version: int,
    fmt: str,
    dest: Path,
) -> Path:
    try:
        from roboflow import Roboflow
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise SystemExit(
            "The 'roboflow' package is required for downloading. "
            "Install it with: pip install roboflow"
        ) from exc

    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"Downloading Roboflow {workspace}/{project} v{version} as '{fmt}' -> {dest}")
    rf = Roboflow(api_key=api_key)
    version_obj = rf.workspace(workspace).project(project).version(int(version))
    try:
        dataset = version_obj.download(fmt, location=str(dest), overwrite=True)
    except TypeError:
        # Older roboflow SDK versions do not accept overwrite=.
        dataset = version_obj.download(fmt, location=str(dest))
    location = Path(getattr(dataset, "location", dest))
    log(f"Downloaded to {location}")
    return location


def extract_zip(zip_path: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    log(f"Extracting {zip_path} -> {dest}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    return dest


def find_dataset_root(root: Path) -> Path:
    """Find the folder that holds the Roboflow split folders."""
    candidates = [root]
    candidates.extend(p for p in root.iterdir() if p.is_dir()) if root.exists() else []
    for candidate in candidates:
        if _find_coco_split_files(candidate):
            return candidate
    # One more level deep, in case the zip had wrapper folders.
    for folder in [p for p in root.rglob("*") if p.is_dir()][:200]:
        if _find_coco_split_files(folder):
            return folder
    raise SystemExit(f"Could not find any _annotations.coco.json under {root}")


def _find_coco_split_files(root: Path) -> Dict[str, Path]:
    """Return {'train': path/to/_annotations.coco.json, ...} under ``root``."""
    found: Dict[str, Path] = {}
    if not root.exists():
        return found
    aliases = {"train": "train", "valid": "valid", "validation": "valid", "test": "test"}
    for json_path in sorted(root.rglob("_annotations.coco.json")):
        # Prefer the shallowest JSON per split.
        split = None
        for part in reversed(json_path.parent.parts):
            low = part.lower()
            if low in aliases:
                split = aliases[low]
                break
        if split is None:
            stem = json_path.parent.name.lower()
            if stem in aliases:
                split = aliases[stem]
        if split is None:
            split = "all"
        if split not in found or len(json_path.parts) < len(found[split].parts):
            found[split] = json_path
    return found


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def _clamp_bbox(bbox, width: int, height: int) -> Optional[List[float]]:
    try:
        x, y, w, h = [float(v) for v in bbox[:4]]
    except (TypeError, ValueError):
        return None
    if not all(v == v for v in (x, y, w, h)):  # NaN check
        return None
    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(float(width), x + w)
    y2 = min(float(height), y + h)
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        return None
    return [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]


def convert_split(json_path: Path, split: str) -> Tuple[dict, Counter]:
    """Convert one Roboflow COCO JSON to a single-class ``person`` split."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    base_dir = json_path.parent
    source_categories = {
        int(c["id"]): str(c.get("name", c["id"]))
        for c in data.get("categories", [])
        if "id" in c
    }
    source_counts: Counter = Counter()

    anns_by_image: Dict[int, list] = defaultdict(list)
    for ann in data.get("annotations", []):
        if int(ann.get("iscrowd", 0) or 0) != 0:
            continue
        anns_by_image[int(ann["image_id"])].append(ann)

    images_out: List[dict] = []
    annotations_out: List[dict] = []
    next_image_id = 1
    next_ann_id = 1
    missing = 0

    for image_info in data.get("images", []):
        file_name = image_info.get("file_name")
        if not file_name:
            continue
        image_path = base_dir / file_name
        if not image_path.exists():
            # Some exports place images at the dataset root instead.
            parent_match = base_dir.parent / file_name
            image_path = parent_match if parent_match.exists() else image_path
        if not image_path.exists():
            missing += 1
            continue

        width = int(image_info.get("width") or 0)
        height = int(image_info.get("height") or 0)
        if width <= 0 or height <= 0:
            try:
                from PIL import Image

                with Image.open(image_path) as im:
                    width, height = im.size
            except Exception:
                continue

        boxes = []
        for ann in anns_by_image.get(int(image_info["id"]), []):
            bbox = _clamp_bbox(ann.get("bbox"), width, height)
            if bbox is None:
                continue
            src_cat = int(ann.get("category_id", -1))
            source_counts[source_categories.get(src_cat, str(src_cat))] += 1
            boxes.append(bbox)

        if not boxes:
            # Images without usable boxes are skipped: D-FINE fine-tuning here
            # expects at least one person box per image.
            continue

        image_id = next_image_id
        next_image_id += 1
        images_out.append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": width,
                "height": height,
                "image_path": str(image_path.resolve()),
            }
        )
        for bbox in boxes:
            annotations_out.append(
                {
                    "id": next_ann_id,
                    "image_id": image_id,
                    "category_id": 0,
                    "bbox": bbox,
                    "area": round(bbox[2] * bbox[3], 2),
                    "iscrowd": 0,
                }
            )
            next_ann_id += 1

    converted = {
        "info": {
            "description": "Single-class 'person' conversion of Roboflow export",
            "source_split": split,
            "source_json": str(json_path.resolve()),
        },
        "categories": [{"id": 0, "name": "person", "supercategory": "person"}],
        "images": images_out,
        "annotations": annotations_out,
    }
    if missing:
        log(f"WARNING[{split}]: {missing} listed images were not found on disk")
    return converted, source_counts


def subset_split(split: dict, image_ids: List[int]) -> dict:
    keep = set(image_ids)
    images = [im for im in split["images"] if im["id"] in keep]
    anns = [a for a in split["annotations"] if a["image_id"] in keep]
    return {**split, "images": images, "annotations": anns}


def reindex_split(split: dict) -> dict:
    id_map = {im["id"]: idx + 1 for idx, im in enumerate(split["images"])}
    images = [{**im, "id": id_map[im["id"]]} for im in split["images"]]
    annotations = []
    for idx, ann in enumerate(split["annotations"], start=1):
        annotations.append({**ann, "id": idx, "image_id": id_map[ann["image_id"]]})
    return {**split, "images": images, "annotations": annotations}


def fallback_split(converted: dict, seed: int) -> Dict[str, dict]:
    """Randomly split a single unsplit COCO file (train 80 / valid 10 / test 10)."""
    ids = [im["id"] for im in converted["images"]]
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_val = max(1, int(round(n * 0.10))) if n >= 3 else 0
    n_test = max(1, int(round(n * 0.10))) if n >= 3 else 0
    val_ids = ids[:n_val]
    test_ids = ids[n_val : n_val + n_test]
    train_ids = ids[n_val + n_test :]
    return {
        "train": reindex_split(subset_split(converted, train_ids)),
        "valid": reindex_split(subset_split(converted, val_ids)),
        "test": reindex_split(subset_split(converted, test_ids)),
    }


def summarize(split: dict) -> Tuple[int, int]:
    return len(split["images"]), len(split["annotations"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and convert a Roboflow COCO detection export to a single 'person' class.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--api-key", default=os.environ.get("ROBOFLOW_API_KEY", ""),
                        help="Roboflow API key (default: env ROBOFLOW_API_KEY)")
    parser.add_argument("--workspace", default=DEFAULT_WORKSPACE)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--version", type=int, default=DEFAULT_VERSION)
    parser.add_argument("--format", default="coco",
                        help="Roboflow export format (default: coco)")
    parser.add_argument("--data-dir", help="Use an existing extracted dataset folder "
                                           "(skips Roboflow download)")
    parser.add_argument("--zip", dest="zip_path",
                        help="Extract this dataset zip and convert it (skips download)")
    parser.add_argument("--raw-dir", help="Where Roboflow downloads the raw dataset "
                                          "(default: <out>/roboflow_raw)")
    parser.add_argument("--out", default="datasets/water_person",
                        help="Output folder for train.json / valid.json / test.json")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed used only if the export has no train/valid/test split")
    args = parser.parse_args()

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(args.raw_dir).expanduser().resolve() if args.raw_dir else out_dir / "roboflow_raw"

    if args.data_dir:
        dataset_root = find_dataset_root(Path(args.data_dir).expanduser().resolve())
    elif args.zip_path:
        extracted = extract_zip(Path(args.zip_path).expanduser().resolve(), raw_dir)
        dataset_root = find_dataset_root(extracted)
    else:
        if not args.api_key:
            raise SystemExit(
                "No Roboflow API key. Set ROBOFLOW_API_KEY / pass --api-key, "
                "or use --data-dir / --zip with a dataset downloaded from Roboflow.\n"
                "Get a free API key at https://app.roboflow.com/settings/api"
            )
        downloaded = download_roboflow(
            args.api_key, args.workspace, args.project, args.version,
            args.format, raw_dir,
        )
        dataset_root = find_dataset_root(downloaded)

    log(f"Dataset root: {dataset_root}")
    split_files = _find_coco_split_files(dataset_root)
    if not split_files:
        raise SystemExit(f"No _annotations.coco.json files found under {dataset_root}")
    log(f"Found COCO files: { {k: str(v) for k, v in split_files.items()} }")

    converted: Dict[str, dict] = {}
    source_counts: Counter = Counter()
    for split_name in ("train", "valid", "test", "all"):
        if split_name not in split_files:
            continue
        data, counts = convert_split(split_files[split_name], split_name)
        converted[split_name] = data
        source_counts.update(counts)

    if "all" in converted and "train" not in converted:
        log("No Roboflow split folders found; creating 80/10/10 split with seed=%d" % args.seed)
        converted = fallback_split(converted.pop("all"), args.seed)
    else:
        converted.pop("all", None)

    if "train" not in converted or not converted["train"]["images"]:
        raise SystemExit("No usable training images were converted.")

    # If valid is missing, carve 10% of train deterministically as validation.
    if "valid" not in converted or not converted["valid"]["images"]:
        train = converted["train"]
        ids = [im["id"] for im in train["images"]]
        rng = random.Random(args.seed)
        rng.shuffle(ids)
        n_val = max(1, int(round(len(ids) * 0.10))) if len(ids) > 1 else 1
        val_ids = ids[:n_val]
        decoded_train = subset_split(train, ids[n_val:])
        converted["valid"] = reindex_split(subset_split(train, val_ids))
        converted["train"] = reindex_split(decoded_train)
        log(f"Valid split missing; carved {len(val_ids)} images from train as validation")

    if "test" not in converted or not converted["test"]["images"]:
        log("WARNING: no test split in this export; only train/valid will be written")

    info = {
        "source": {
            "workspace": args.workspace,
            "project": args.project,
            "version": args.version,
            "url": f"https://universe.roboflow.com/{args.workspace}/{args.project}/dataset/{args.version}",
            "license": "CC BY 4.0 (as listed on Roboflow Universe at preparation time)",
            "dataset_root": str(dataset_root),
        },
        "classes": [{"id": 0, "name": "person"}],
        "source_box_counts": dict(source_counts),
        "splits": {},
    }

    for split_name in ("train", "valid", "test"):
        if split_name not in converted:
            continue
        data = converted[split_name]
        images_n, boxes_n = summarize(data)
        (out_dir / f"{split_name}.json").write_text(
            json.dumps(data, indent=2), encoding="utf-8"
        )
        info["splits"][split_name] = {"images": images_n, "boxes": boxes_n}
        log(f"{split_name}: {images_n} images, {boxes_n} boxes -> {out_dir / (split_name + '.json')}")
    (out_dir / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(f"Source classes merged into 'person': {dict(source_counts)}")
    log(f"Done. Next step: python tools/colab/finetune_dfine_hf.py --data-dir {out_dir}")


if __name__ == "__main__":
    main()
