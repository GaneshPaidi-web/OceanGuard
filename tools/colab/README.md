# Colab fine-tuning: D-FINE + Roboflow "Person Detection in Water"

Scripts and a ready-to-run Colab notebook for fine-tuning HuggingFace D-FINE
(`ustc-community/dfine-small-coco`) on the labelled Roboflow Universe dataset
[`drowning-detection/person-detection-in-water` v1](https://universe.roboflow.com/drowning-detection/person-detection-in-water/dataset/1)
(single class `human`, CC BY 4.0).

| File | Purpose |
| --- | --- |
| `prepare_roboflow_dataset.py` | Downloads the Roboflow version (needs a free API key) or reads a manual zip/folder, merges all classes into `person`, and writes `train.json` / `valid.json` / `test.json`. |
| `finetune_dfine_hf.py` | Fine-tunes `DFineForObjectDetection` from Transformers, saves checkpoints, evaluates (AP / precision / recall / F1), resumes after disconnects. |
| `OceanGuard_DFine_Finetune_Colab.ipynb` | End-to-end Colab notebook: install -> download -> train -> evaluate -> zip `best/` for download. |

## Quick start (Colab)

1. Open the notebook in Colab (after this file is pushed to GitHub):
   `https://colab.research.google.com/github/GaneshPaidi-web/OceanGuard/blob/master/tools/colab/OceanGuard_DFine_Finetune_Colab.ipynb`
2. `Runtime -> Change runtime type -> T4 GPU` (or L4 / A100).
3. Run the cells top to bottom. You need:
   - a free Roboflow API key (`roboflow.com -> Settings -> API Keys`) or a manually
     downloaded dataset zip uploaded to `/content`,
   - optionally `pose_test.zip` (the local `models/pose/test` folder) to compare on
     the same test split as `docs/MODEL_REPORT.md`.
4. Training writes to Google Drive (`/content/drive/MyDrive/OceanGuard/dfine_water`),
   so a disconnected session can resume by re-running the prepare and train cells.

## Manual commands

```bash
# 1. Download (or --zip /content/person-detection-in-water.zip) and convert
export ROBOFLOW_API_KEY="..."
python tools/colab/prepare_roboflow_dataset.py \
    --workspace drowning-detection \
    --project person-detection-in-water \
    --version 1 \
    --out /content/water_person

# 2. Fine-tune (resumes automatically if checkpoint_last.pt exists; use --fresh to restart)
python tools/colab/finetune_dfine_hf.py \
    --data-dir /content/water_person \
    --output-dir /content/drive/MyDrive/OceanGuard/dfine_water \
    --epochs 15 --batch-size 8 --img-size 640 \
    --lr 1e-4 --backbone-lr 5e-5 --workers 2 \
    --eval-baseline --patience 5

# 3. Evaluate-only later (works on CPU too; add --workers 0 on Windows if worker spawning fails)
python tools/colab/finetune_dfine_hf.py \
    --data-dir /content/water_person \
    --output-dir /content/drive/MyDrive/OceanGuard/dfine_water_eval \
    --model-dir /content/drive/MyDrive/OceanGuard/dfine_water/best \
    --eval-only --workers 0 \
    --extra-test-dir /content/pose_test/test --extra-test-name pose_test
```

## What is trained

- **Base model:** `ustc-community/dfine-small-coco` (D-FINE-S, COCO-pretrained,
  ~41 MB weights). The 80-class head is replaced with a 1-class `person` head;
  backbone, encoder and decoder keep the COCO weights (only the class embedding
  and score head are reinitialised by `ignore_mismatched_sizes=True`).
- **Data:** all Roboflow classes merged to `person`; official train/valid/test
  split preserved. Version 1 contains ~3,579 unique train images (`~10,737`
  augmented copies with the version's 3x augmentation), 448 valid and 447 test.
- **Loss / schedule:** HuggingFace `DFineLoss` (D-FINE's own Hungarian matching +
  VFL/box/GIoU/FGL/DDF loss), AdamW (head lr `1e-4`, backbone lr `5e-5`),
  5% warmup + cosine decay, gradient clipping 0.1, AMP (bf16 on L4/A100,
  fp16 on T4), early stopping on validation mAP.
- **Input size:** 640x640 by default (`--img-size 512` is faster; the Roboflow
  images are stored at 416x416 stretched).

## Outputs

```
<output-dir>/
    best/                     HuggingFace model + processor (selected on validation metric)
    last/                     final epoch model
    checkpoint_last.pt        resume checkpoint (model + optimizer + scheduler)
    history.json              per-epoch train loss and validation metrics
    baseline_test.json        COCO baseline on the Roboflow test split (with --baseline)
    metrics_test.json         best model on the Roboflow test split
    metrics_pose_test.json    best model on models/pose/test (with --extra-test-dir)
```

`best/` can be used directly by OceanGuard: `detection_pipeline.py` checks
`Path(onnx_path).is_dir()` and loads it with Transformers, so set
`DFINE_ONNX=models/dfine_water_hf` (folder containing `config.json`,
`model.safetensors`, `preprocessor_config.json`).

## How long does it take?

Approximate wall-clock for D-FINE-S, batch 8, 640x640, 10,737 train images
(test-time is ~1-2 min per evaluation on 448 valid / 447 test images):

| Hardware | Time per epoch | 15 epochs | 20 epochs |
| --- | --- | --- | --- |
| Colab free T4 (16 GB) | ~6-12 min | ~1.5-3 h | ~2-4 h |
| Colab Pro L4 (24 GB) | ~3-6 min | ~45-90 min | ~1-2 h |
| Colab Pro+ A100 (40 GB) | ~1.5-3 min | ~25-45 min | ~35-60 min |

- `--img-size 512` reduces compute by ~35%; `--img-size 416` by ~55% (matching
  the dataset's native 416 resolution).
- Batch 16 can be faster on T4/L4 if it does not OOM.
- Add `--epochs 8` for a quick first attempt (~30-50 min on T4); the script
  prints the real per-epoch time and remaining ETA after every epoch.
- Setup (pip install, clone, Roboflow download, HF model download) takes
  roughly 5-15 minutes once.
- The default 15 epochs + early stopping (patience 5) usually needs 1.5-3 hours
  on a free T4, fitting inside one Colab session, and is resumable if the
  session ends early.

## Caveats

- **Single class only:** the fine-tuned model detects `person`; it does not
  distinguish drowning from swimming (the temporal behaviour model still does
  that). It also loses COCO `boat` / `jetski` / `surfboard` output that the app
  uses for geofence platform exclusion (`exclude_platforms`).
- **Test score is optimistic if source videos repeat across splits:** Roboflow
  splits are frame-level. Always also check `models/pose/test` (different
  dataset) with the default detector's baseline `AP@0.50 = 0.2841`,
  `best F1 = 0.4079` from `docs/MODEL_REPORT.md`.
- **Roboflow licence:** CC BY 4.0 - cite the dataset page in your report.
- **Model weights / checkpoints stay out of git** (`*.safetensors`,
  `*.pt` are ignored); download `best/` from Drive and place it under `models/`
  locally.

---

## YOLO drowning fine-tune (for the required D-FINE + YOLO ensemble)

The production pipeline always runs D-FINE + YOLO together. Stock
`yolo11s.pt` is COCO-pretrained only (no `drowning` class). These two scripts
fine-tune YOLO11 on the labelled `models/pose` set so the YOLO member can also
output a direct `drowning` class.

| File | Purpose |
| --- | --- |
| `prepare_yolo_drowning_dataset.py` | Converts `models/pose/{train,valid,test}/_annotations.coco.json` into Ultralytics YOLO layout (`drowning` ids 0 and 1 -> class 0, `swimming` -> class 1; writes `dataset.yaml` + summary). |
| `finetune_yolo_drowning.py` | Fine-tunes an Ultralytics checkpoint (default `yolo11s.pt`), validates `best.pt` on the test split, and writes only the measured metrics JSON. |

### Local / Colab commands

```bash
# 1. Convert COCO splits to YOLO format
python tools/colab/prepare_yolo_drowning_dataset.py \
    --data-dir models/pose --out datasets/yolo_drowning

# 2. Train (use a GPU on Colab: Runtime -> T4/L4/A100)
python tools/colab/finetune_yolo_drowning.py \
    --data-dir models/pose --out /content/yolo_drowning \
    --model yolo11s.pt --epochs 60 --imgsz 640 --batch 16 \
    --project /content/drive/MyDrive/OceanGuard/runs \
    --name yolo_drowning

# 3. Evaluate an existing checkpoint only
python tools/colab/finetune_yolo_drowning.py \
    --weights /content/drive/MyDrive/OceanGuard/runs/yolo_drowning/weights/best.pt \
    --data-yaml /content/yolo_drowning/dataset.yaml --imgsz 640
```

Dataset counts in `models/pose`: train 809 images / 3504 boxes (783 drowning,
2721 swimming), valid 157 / 211 (134 / 77), test 156 / 477 (151 / 326). The
duplicate `drowning` category ids 0 and 1 in the COCO JSONs are both mapped to
YOLO class 0.

### Using the trained checkpoint in OceanGuard

```powershell
$env:YOLO_MODEL = "path/to/best.pt"
# or: python video_processor.py clip.mp4 --yolo path/to/best.pt
```

`detection_pipeline.py` maps classes by name:

- `drowning` / `struggling` / `distress` -> person box with `drowning_score`;
  when confidence >= `yolo_drowning_alert_conf` (default 0.30) the track risk
  level is escalated to `DROWNING`.
- `swimming` / `person` / `swimmer` -> normal person box.
- `boat` / `ship` / `vessel` / `surfboard` / `platform` / ... -> platform box.

A drowning/swimming-only fine-tune loses COCO platform classes from the YOLO
member, but D-FINE-S still supplies `boat` / `surfboard` platform boxes for
geofence exclusion. Add platform classes to the training set if you need them
from YOLO too.

Ultralytics is **AGPL-3.0** licensed; review its terms before redistribution.
No YOLO drowning training run has been executed in this repository yet, so no
drowning-class metrics are reported here.
