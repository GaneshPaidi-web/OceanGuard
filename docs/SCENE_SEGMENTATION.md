# 7-Class Scene Parsing (Sea, Sand, Sky, Rocks, People, Boats, Foam)

## Short answer: does D-FINE know these classes?

**No.** The bundled stock `models/dfine_s_coco.onnx` is an **object detector**
trained on the 80 COCO *thing* classes. From this list it only knows:

| Requested class | COCO / stock D-FINE | Notes |
|---|---|---|
| Sea | No | COCO detection has no water/sea class; sea is regional "stuff" |
| Sand | No | regional "stuff" |
| Sky | No | regional "stuff" |
| Rocks | No | regional "stuff" |
| People | Yes | COCO class 0 `person` (box only) |
| Boats | Yes | COCO class 8 `boat` (box only; no ship class) |
| Foam | No | not in COCO; overlaps with water/waves |

D-FINE also has no segmentation masks and no background region reasoning, so
it cannot produce pixel labels for Sea/Sand/Sky/Rocks/Foam. Its role in the
current pipeline should stay platform-only detection (boats/surfboards).

## Recommended model and dataset

**Model:** Ultralytics **YOLO26-sem** (`yolo26s-sem-ade20k.pt`) fine-tuned for
7-class **semantic segmentation** (one label per pixel).

Why this model:

- Already uses the project's `ultralytics` dependency and ONNX export path.
- ADE20K-pretrained weights already put the bulk of the requested classes in
  the same feature space; fine-tuning remaps the head from 150 to 7 classes
  and Ultralytics matches compatible class rows by name.
- Semantic segmentation is the right formulation for regional/stuff classes
  (Sea, Sand, Sky, Rocks, Foam) mixed with object classes (People, Boats).
  A pure detector (D-FINE/YOLO detect) cannot represent Sea/Sky/Sand/Foam.
- Alternative: SegFormer-B2 (`nvidia/segformer-b2-finetuned-ade-512-512`,
  `transformers` is installed) is a strong scene-parsing baseline and easy
  to swap in later if YOLO26-sem mIoU is insufficient.

**Dataset:** **ADE20K** (`ADEChallengeData2016`, 20,210 train / 2,000 val
images with dense pixel masks) remapped to the 7 classes, **plus custom Foam
masks**.

ADE20K classes available for the remap:

| Target class | ADE20K source classes (IDs) |
|---|---|
| 0 Sea | `sea` (26), `water` (21), `river` (60), `waterfall` (113), `lake` (128) |
| 1 Sand | `sand` (46) |
| 2 Sky | `sky` (2) |
| 3 Rocks | `rock` (34) |
| 4 People | `person` (12) |
| 5 Boats | `boat` (76), `ship` (103) |
| 6 Foam | **Not in ADE20K** — needs custom annotation |

All other ADE20K pixels are mapped to the ignore label (`255`) so they do not
contribute to loss/metrics.

Why ADE20K over COCO-Stuff: both contain `sea`, `sand`, `sky`, `person`,
`boat`, `rock`/`stone` (COCO-Stuff also has `water-other`, `clouds`, etc.),
but ADE20K has explicit `sand`/`sea`/`sky` masks and is the standard scene
parsing benchmark. Neither dataset contains a `Foam` class.

**Foam is the one class that must be labelled by us.** Options in order of
practicality:

1. Extract frames from our shore/pole/test clips where white water/breakers
   are visible; annotate foam polygons/masks (CVAT, LabelMe, or a SAM-assisted
   pass followed by human correction).
2. Seed labels with a simple brightness + low-saturation pixel rule restricted
   to ADE20K `Sea` regions, then manually correct (bootstrap only, not final
   labels).
3. Aim for a first pass of ~300–1,000 foam-annotated frames; keep pixel
   balance in mind (foam lines are thin and often <5% of pixels).

Note on ADE20K license: images are provided for **non-commercial research /
educational use**; commercial use requires permission from MIT CSAIL. If the
project is commercial, use a permissively licensed dataset (e.g. COCO-Stuff
for the five base classes) plus self-collected/annotated shore imagery for
all seven classes.

## What is implemented in this repo

- `tools/prepare_scene_dataset.py` — converts ADE20K masks to 7-class masks
  and writes the Ultralytics semantic dataset YAML
  (`datasets/scene7/scene7.yaml`) plus `dataset_meta.json` (class pixel counts,
  foam counts, mapping). Also overlays optional custom foam masks.
- `tools/train_scene_seg.py` — thin launcher for Ultralytics YOLO26-sem
  fine-tuning and ONNX export.
- `tests/test_scene_dataset.py` — tests for mask remapping and the end-to-end
  conversion.

## Workflow

1. Download and extract **ADEChallengeData2016.zip** (about 1 GB) into
   `datasets/`:
   `datasets/ADEChallengeData2016/{images,annotations}/{training,validation}`.
2. Collect foam masks with the same image stems:
   `datasets/scene7_foam/training/<stem>.png` and
   `validation/<stem>.png` (binary PNG, non-zero = Foam).
3. Convert:
   ```powershell
   python tools/prepare_scene_dataset.py `
     --ade-root datasets/ADEChallengeData2016 `
     --foam-dir datasets/scene7_foam `
     --out datasets/scene7
   ```
4. Train on a **GPU** (Colab/Kaggle/local CUDA — this machine is CPU-only):
   ```powershell
   python tools/train_scene_seg.py `
     --data datasets/scene7/scene7.yaml `
     --model yolo26s-sem-ade20k.pt `
     --epochs 100 --imgsz 640 --batch 16 --device 0 `
     --export-onnx --onnx-output models/scene7_sem.onnx
   ```
5. Validate per-class IoU on held-out shore/pole frames. Do not deploy the
   model until Foam and Sea IoU are separately reported and foam annotation
   has been checked.

## Current limitations / integration status

- No training has been run in this workspace: there is **no GPU**
  (`torch 2.10.0+cpu`) and the ADE20K/foam datasets are not downloaded.
- The exported ONNX is **not yet wired into** `detection_pipeline.py` /
  `water_mask.py`. A future integration would use the Sea/Foam masks to
  improve water masking and could feed People/Boats context into the existing
  detector/tracker pipeline.
- The training launcher was smoke-tested on a tiny synthetic dataset
  (1 epoch CPU, ONNX export succeeded); those are pipeline checks, not model
  performance results.
