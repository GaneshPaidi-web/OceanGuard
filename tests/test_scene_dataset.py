"""Tests for the 7-class scene-parsing dataset preparation tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.prepare_scene_dataset import (  # noqa: E402
    ADE20K_TO_SCENE,
    SCENE_CLASSES,
    build_label_lut,
    convert_mask,
    main as prepare_main,
)


def _write_image(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image[:] = (40, 120, 200)
    cv2.imwrite(str(path), image)


def _write_mask(path: Path, values: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), values.astype(np.uint8))


def test_scene_classes_and_ade_mapping():
    assert SCENE_CLASSES == {
        0: "Sea",
        1: "Sand",
        2: "Sky",
        3: "Rocks",
        4: "People",
        5: "Boats",
        6: "Foam",
    }
    assert ADE20K_TO_SCENE[2] == 2   # sky
    assert ADE20K_TO_SCENE[26] == 0  # sea
    assert ADE20K_TO_SCENE[21] == 0  # water
    assert ADE20K_TO_SCENE[46] == 1  # sand
    assert ADE20K_TO_SCENE[34] == 3  # rock/stone
    assert ADE20K_TO_SCENE[12] == 4  # person
    assert ADE20K_TO_SCENE[76] == 5  # boat
    assert ADE20K_TO_SCENE[103] == 5  # ship


def test_convert_mask_maps_known_classes_and_ignores_rest(tmp_path):
    mask = np.array(
        [
            [2, 26, 46, 34],
            [12, 76, 103, 9],
            [0, 21, 60, 128],
            [15, 25, 113, 100],
        ],
        dtype=np.uint8,
    )
    converted, foam_pixels = convert_mask(mask, build_label_lut())
    assert foam_pixels == 0
    assert converted.tolist() == [
        [2, 0, 1, 3],
        [4, 5, 5, 255],
        [255, 0, 0, 0],
        [255, 255, 0, 255],
    ]

    foam_mask_path = tmp_path / "foam.png"
    foam = np.zeros((4, 4), dtype=np.uint8)
    foam[0, 0] = 255
    foam[0, 1] = 128
    cv2.imwrite(str(foam_mask_path), foam)
    converted, foam_pixels = convert_mask(mask, build_label_lut(), foam_mask_path)
    assert foam_pixels == 2
    assert converted[0, 0] == 6
    assert converted[0, 1] == 6
    assert converted[0, 2] == 1


def test_prepare_scene_dataset_end_to_end(tmp_path):
    ade_root = tmp_path / "ADEChallengeData2016"
    out_dir = tmp_path / "scene7"
    foam_dir = tmp_path / "foam"

    # Two training images and one validation image with raw ADE masks.
    for i, (stem, source_mask) in enumerate(
        [
            (
                "train_a",
                np.array(
                    [
                        [2, 2, 26, 26],
                        [46, 46, 26, 26],
                        [12, 12, 76, 34],
                        [9, 9, 0, 255],
                    ],
                    dtype=np.uint8,
                ),
            ),
            (
                "train_b",
                np.array([[26, 46], [12, 103]], dtype=np.uint8),
            ),
        ]
    ):
        _write_image(ade_root / "images" / "training" / f"{stem}.jpg")
        _write_mask(
            ade_root / "annotations" / "training" / f"{stem}.png",
            source_mask,
        )

    _write_image(ade_root / "images" / "validation" / "val_a.jpg")
    _write_mask(
        ade_root / "annotations" / "validation" / "val_a.png",
        np.array([[2, 26], [46, 12]], dtype=np.uint8),
    )

    # Foam overlay on train_a only (top-left and one sea pixel).
    foam = np.zeros((4, 4), dtype=np.uint8)
    foam[3, 0] = 1
    foam[0, 0] = 255
    _write_mask(foam_dir / "training" / "train_a.png", foam)

    rc = prepare_main(
        [
            "--ade-root",
            str(ade_root),
            "--foam-dir",
            str(foam_dir),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0

    yaml_path = out_dir / "scene7.yaml"
    assert yaml_path.is_file()
    yaml_text = yaml_path.read_text(encoding="utf-8")
    for name in SCENE_CLASSES.values():
        assert name in yaml_text
    assert "masks_dir: masks" in yaml_text

    train_a = cv2.imread(str(out_dir / "masks" / "train" / "train_a.png"), cv2.IMREAD_UNCHANGED)
    assert train_a.shape == (4, 4)
    assert train_a[0, 0] == 6  # foam overrides sky
    assert train_a[3, 0] == 6  # foam overrides ignored grass
    assert train_a[0, 2] == 0  # sea
    assert train_a[1, 0] == 1  # sand
    assert train_a[2, 0] == 4  # person
    assert train_a[2, 2] == 5  # boat
    assert train_a[2, 3] == 3  # rock
    assert train_a[3, 3] == 255  # unmapped source class 255 -> ignore

    # Linked/copied images exist with matching names.
    assert (out_dir / "images" / "train" / "train_a.jpg").is_file()
    assert (out_dir / "images" / "val" / "val_a.jpg").is_file()
    assert (out_dir / "masks" / "val" / "val_a.png").is_file()

    meta = json.loads((out_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    assert meta["splits"]["train"]["images"] == 2
    assert meta["splits"]["val"]["images"] == 1
    assert meta["splits"]["train"]["foam_mask_images"] == 1
    assert meta["splits"]["train"]["foam_pixels"] == 2
    assert meta["splits"]["val"]["foam_pixels"] == 0
    assert list(meta["classes"].values()) == [
        "Sea",
        "Sand",
        "Sky",
        "Rocks",
        "People",
        "Boats",
        "Foam",
    ]
