"""Prepare a 7-class scene-parsing dataset for semantic segmentation.

The target classes are:

    0 Sea, 1 Sand, 2 Sky, 3 Rocks, 4 People, 5 Boats, 6 Foam

Base labels come from **ADE20K** (150-class pixel masks), remapped to the
seven classes; every other ADE20K class becomes the ignore label (255).
ADE20K has no ``Foam`` class, so foam must be added as a supplementary
annotation directory (binary masks, non-zero pixels = Foam).  Without foam
masks the Foam class will have zero training pixels.

Expected ADE20K layout::

    datasets/ADEChallengeData2016/
        images/training/*.jpg
        images/validation/*.jpg
        annotations/training/*.png
        annotations/validation/*.png

Optional foam masks (same stem as the image, PNG)::

    datasets/scene7_foam/training/<stem>.png
    datasets/scene7_foam/validation/<stem>.png

Output layout (ready for ``yolo26*-sem-ade20k.pt`` training in Ultralytics)::

    datasets/scene7/
        images/train/*
        images/val/*
        masks/train/*.png
        masks/val/*.png
        scene7.yaml
        dataset_meta.json

Usage::

    python tools/prepare_scene_dataset.py \
        --ade-root datasets/ADEChallengeData2016 \
        --foam-dir datasets/scene7_foam \
        --out datasets/scene7
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "datasets"

SCENE_CLASSES: Dict[int, str] = {
    0: "Sea",
    1: "Sand",
    2: "Sky",
    3: "Rocks",
    4: "People",
    5: "Boats",
    6: "Foam",
}

# ADE20K source label IDs (see ade20k.yaml) -> target scene class id.
# 0 is "ignore_label" in ADE20K annotations.
ADE20K_TO_SCENE: Dict[int, int] = {
    # Sea: water bodies (ADE20K: water, sea, river, waterfall, lake)
    21: 0,
    26: 0,
    60: 0,
    113: 0,
    128: 0,
    # Sand
    46: 1,
    # Sky
    2: 2,
    # Rocks ("rock, stone")
    34: 3,
    # People
    12: 4,
    # Boats (boat, ship)
    76: 5,
    103: 5,
    # Foam has no ADE20K class; supplied by --foam-dir masks.
}

IGNORE_ID = 255
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def log(message: str):
    print(f"[scene] {message}")


def build_label_lut(mapping: Dict[int, int] = ADE20K_TO_SCENE) -> np.ndarray:
    lut = np.full(256, IGNORE_ID, dtype=np.uint8)
    for source_id, target_id in mapping.items():
        if 0 <= int(source_id) < 256 and 0 <= int(target_id) <= 6:
            lut[int(source_id)] = int(target_id)
    return lut


def read_label_mask(path: Path) -> np.ndarray:
    """Read an ADE20K-style mask as a 2-D array of source class IDs."""
    with Image.open(path) as image:
        if image.mode == "P":
            # Indexed PNG: array values are palette indices (class IDs).
            return np.asarray(image)
        if image.mode in ("L", "I", "I;16"):
            return np.asarray(image)
        array = np.asarray(image)
        if array.ndim == 3:
            # If the image is an RGB rendering of the class ids, use one
            # channel only when all channels are identical.
            if np.array_equal(array[..., 0], array[..., 1]) and np.array_equal(
                array[..., 0], array[..., 2]
            ):
                return array[..., 0]
            return np.asarray(image.convert("L"))
        return array


def find_split_images(ade_root: Path, split: str) -> List[Path]:
    image_dir = ade_root / "images" / split
    if not image_dir.is_dir():
        return []
    return sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def find_ade_mask(ade_root: Path, split: str, image_path: Path) -> Optional[Path]:
    mask_dir = ade_root / "annotations" / split
    for suffix in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        candidate = mask_dir / (image_path.stem + suffix)
        if candidate.is_file():
            return candidate
    return None


def find_foam_mask(
    foam_dir: Optional[Path], source_split: str, output_split: str, stem: str
) -> Optional[Path]:
    if foam_dir is None or not foam_dir.is_dir():
        return None
    for candidate in (
        foam_dir / source_split / f"{stem}.png",
        foam_dir / output_split / f"{stem}.png",
        foam_dir / f"{stem}.png",
    ):
        if candidate.is_file():
            return candidate
    return None


def link_or_copy(source: Path, destination: Path) -> None:
    """Hard-link when possible (same volume), otherwise copy."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def convert_mask(
    source_mask: np.ndarray,
    lut: np.ndarray,
    foam_path: Optional[Path] = None,
) -> Tuple[np.ndarray, int]:
    """Map a source mask to 7-class IDs; optionally overlay a binary foam mask."""
    if source_mask.ndim != 2:
        raise ValueError(f"Expected 2-D mask, got shape {source_mask.shape}")
    mapped = lut[source_mask.astype(np.uint8)]
    foam_pixels = 0
    if foam_path is not None:
        with Image.open(foam_path) as image:
            foam = np.asarray(image.convert("L"))
        if foam.shape[:2] != mapped.shape[:2]:
            foam = cv2.resize(
                foam,
                (mapped.shape[1], mapped.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        foam_binary = foam > 0
        foam_pixels = int(foam_binary.sum())
        mapped[foam_binary] = 6
    return mapped.astype(np.uint8), foam_pixels


def write_dataset_yaml(output: Path) -> Path:
    lines = [
        "# 7-class shore/pole scene parsing dataset (generated by",
        "# tools/prepare_scene_dataset.py).",
        f"path: {output.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "masks_dir: masks",
        "names:",
    ]
    for class_id, name in SCENE_CLASSES.items():
        lines.append(f"  {class_id}: {name}")
    yaml_path = output / "scene7.yaml"
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def prepare_scene_dataset(
    ade_root: Path,
    output: Path,
    foam_dir: Optional[Path] = None,
    limit: int = 0,
    include_splits: Sequence[Tuple[str, str]] = (
        ("training", "train"),
        ("validation", "val"),
    ),
) -> Dict:
    if not ade_root.is_dir():
        raise FileNotFoundError(f"ADE20K root not found: {ade_root}")

    lut = build_label_lut()
    output.mkdir(parents=True, exist_ok=True)
    meta: Dict = {
        "source": "ADE20K + optional custom foam masks",
        "classes": SCENE_CLASSES,
        "ade20k_mapping": {str(k): v for k, v in ADE20K_TO_SCENE.items()},
        "ignore_id": IGNORE_ID,
        "splits": {},
    }

    for source_split, output_split in include_splits:
        images = find_split_images(ade_root, source_split)
        if limit > 0:
            images = images[:limit]
        if not images:
            log(f"WARNING: no images found for {source_split}; skipping split")
            continue

        image_dir = output / "images" / output_split
        mask_dir = output / "masks" / output_split
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        # Remove stale generated masks/images from a previous run of this split
        # so that limiting or changing the source does not leave mismatches.
        for stale in mask_dir.glob("*.png"):
            stale.unlink()

        converted = 0
        skipped = 0
        foam_images = 0
        foam_pixels_total = 0
        class_pixels = [0] * len(SCENE_CLASSES)

        for image_path in images:
            ade_mask_path = find_ade_mask(ade_root, source_split, image_path)
            if ade_mask_path is None:
                skipped += 1
                continue
            foam_path = find_foam_mask(
                foam_dir, source_split, output_split, image_path.stem
            )
            source_mask = read_label_mask(ade_mask_path)
            mask, foam_pixels = convert_mask(source_mask, lut, foam_path)
            if foam_pixels > 0:
                foam_images += 1
                foam_pixels_total += foam_pixels

            link_or_copy(image_path, image_dir / image_path.name)
            out_mask_path = mask_dir / f"{image_path.stem}.png"
            ok = cv2.imwrite(str(out_mask_path), mask)
            if not ok:
                raise RuntimeError(f"Could not write mask: {out_mask_path}")

            counts = np.bincount(mask.ravel(), minlength=256)
            for class_id in range(len(SCENE_CLASSES)):
                class_pixels[class_id] += int(counts[class_id])
            converted += 1

        meta["splits"][output_split] = {
            "source_split": source_split,
            "images": converted,
            "skipped_missing_mask": skipped,
            "foam_mask_images": foam_images,
            "foam_pixels": foam_pixels_total,
            "class_pixels": {
                SCENE_CLASSES[i]: class_pixels[i]
                for i in range(len(SCENE_CLASSES))
            },
        }
        log(
            f"{output_split}: {converted} images "
            f"(skipped {skipped}, foam masks {foam_images}, "
            f"foam pixels {foam_pixels_total})"
        )

    if not meta["splits"].get("train"):
        raise RuntimeError("No training images converted; check --ade-root layout.")
    if meta["splits"].get("train", {}).get("foam_pixels", 0) == 0:
        log(
            "WARNING: no Foam pixels found in train. "
            "Provide --foam-dir with binary foam masks or class 6 cannot be learned."
        )

    yaml_path = write_dataset_yaml(output)
    meta["yaml"] = str(yaml_path)
    meta_path = output / "dataset_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"Wrote {yaml_path}")
    log(f"Wrote {meta_path}")
    return meta


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert ADE20K pixel masks into a 7-class scene-parsing dataset "
            "(Sea, Sand, Sky, Rocks, People, Boats, Foam)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--ade-root",
        default=str(DATASET_DIR / "ADEChallengeData2016"),
        help="Extracted ADEChallengeData2016 directory",
    )
    parser.add_argument(
        "--foam-dir",
        default=None,
        help=(
            "Optional directory of binary foam masks (non-zero = Foam), "
            "mirroring the ADE split folders (training/, validation/) or flat"
        ),
    )
    parser.add_argument(
        "--out",
        default=str(DATASET_DIR / "scene7"),
        help="Output dataset directory",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Debug: convert only the first N images per split",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        prepare_scene_dataset(
            ade_root=Path(args.ade_root),
            output=Path(args.out),
            foam_dir=Path(args.foam_dir) if args.foam_dir else None,
            limit=args.limit,
        )
    except Exception as exc:
        log(f"ERROR: {exc}")
        return 1
    log("Next step: python tools/train_scene_seg.py --data " +
        str(Path(args.out) / "scene7.yaml"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
