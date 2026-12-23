# OceanGuard AI - Model and Dataset Report

Measured on 2026-12-20 on the local Windows CPU environment (Python 3.12,
ONNX Runtime 1.26.0, PyTorch 2.10.0+cpu, Transformers 5.12.0; no CUDA).
Raw evaluation output is saved in
[`model_metrics_coco.json`](model_metrics_coco.json),
[`model_metrics_dfine_swimmer.json`](model_metrics_dfine_swimmer.json),
[`model_metrics_dfine_water.json`](model_metrics_dfine_water.json) and
[`model_metrics_ensemble_yolo11s.json`](model_metrics_ensemble_yolo11s.json).

> **Important:** no training logs, training curves, or training-set metrics
> were shipped with this project. The numbers below are **independent test-set
> measurements**, not training accuracy.

> **Current runtime routing (hybrid):** `best.pt` (YOLO26x, classes
> `drowning`/`swimming`) supplies person/drowning boxes on raw frames, while
> stock COCO `models/dfine_s_coco.onnx` runs in platform-only mode at
> `dfine_platform_conf: 0.40` to supply COCO `boat`/`surfboard` boxes for
> passenger risk suppression (`DROWNING`/`DISTRESS` downgraded to `NORMAL`).
> Persons on a detected platform are not shown as drowning or distress even
> when the geofence is disabled. The measured tables below are detector
> baselines on the labelled drowning/swimming pose split or synthetic checks;
> the repository contains no labelled platform-class test set, so
> platform-class precision/recall is not measured here. Stock D-FINE has no
> literal `ship`/`tube` classes. The optional `models/dfine_swimmer` has
> `boat`, `buoy` and `life_saving_appliances` proxies, but on bundled frames
> at confidence 0.20 it emitted 44-257 platform boxes per frame (covering sky,
> sand and people) and suppressed genuine drownings, so it is not the default
> and must be validated before use. At `dfine_platform_conf: 0.40`, stock COCO
> D-FINE produced 0-3 platform boxes per frame on six sampled bundled frames
> (beach x2, cartoon, WhatsApp, pole x2), with zero overlaps against YOLO
> person boxes; this is an unlabelled sanity check, not precision/recall.
> Runtime false-alarm controls (water-gated multi-hit YOLO escalation with
> EMA/hysteresis, persistent platform boxes, two-hit risk alert confirmation,
> and a reduced temporal-behaviour weight of 0.35) are documented in the
> README and Configuration sections; they are heuristics, not a labelled
> false-alarm validation split.
> **Optional tube/flotation detector (not validated, disabled by default):**
> a separate Ultralytics checkpoint can be configured via
> `detector.tube_model_path` / `TUBE_MODEL_PATH`. Its tube-like classes are
> mapped by alias (`flotation_device`, `swim_tube`, `floatie`, `swim ring`,
> `tube`, ...). A tube box must persist for `tube_confirm_hits` consecutive
> frames and overlap a confirmed person for `tube_overlap_hits` consecutive
> confirmed observations; even then `DROWNING`/`DISTRESS` is downgraded only
> for visible calm/upright posture with no active distress or face-down cue.
> Tube boxes are not added to platform/geofence exclusion, so this is not a
> blanket suppression path. No tube checkpoint was trained/validated and no
> labelled close-range tube/child/sleeping-on-tube test set exists locally;
> public candidates inspected (aerial SeaDronesSee, IALA navigation buoys) were
> the wrong domain. Therefore no real-world tube suppression metric is
> claimed; only synthetic regression tests cover the logic.
> Standard `yolo26x.pt` is COCO-only as well (`boat` = 8, `surfboard` = 37;
> no `ship`/`tube`).

## At a glance: overall detector metrics

Default working detector (`models/dfine_s_coco.onnx`) on the 156-image /
477-box test split (drowning + swimming boxes combined, confidence 0.35):

```
+-----------------------------------------------------------------+
|  OVERALL TEST METRICS - DEFAULT DETECTOR (conf = 0.35)           |
|  156 images | 477 true boxes (drowning + swimming)               |
+----------------------+------------------------------------------+
|  Accuracy            |  25.61 %   (TP=188, FP=257, FN=289)      |
|  Precision           |  42.25 %   (of its boxes, how many are real) |
|  Recall              |  39.41 %   (how many real boxes it found) |
|  F1-score            |  40.78 %   (balance of precision & recall) |
|  Image accuracy      |  31.41 %   (49 / 156 images fully correct) |
+----------------------+------------------------------------------+
```

Per labelled class (how many true boxes were found at confidence 0.35):
`drowning` 53 / 151 = 35.10 %, `swimming` 135 / 326 = 41.41 %.

At confidence 0.25 the same model gives Precision 28.80 %, Recall 45.28 %,
F1 35.21 %, Accuracy 21.36 %.

**Important limitation:** the default D-FINE model only detects the COCO
class **person**; it does not classify a person as `drowning` or `swimming`.
The per-class numbers above are detection recall per labelled class, not a
drowning-vs-swimming classification accuracy. `models/dfine_swimmer` does
not solve this either: its classes are `boat`, `swimmer`, `buoy`, `jetski`,
`life_saving_appliances` (no `drowning` class), and it performs poorly on
this split (overall F1 0.072 at confidence 0.25). A drowning-vs-swimming
classification metric requires a model trained on those labels plus a
matching labelled test set.

## 1. Runtime models

| Role | Path | Details | Size |
| --- | --- | --- | --- |
| **Current YOLO person / drowning detector** | `best.pt` | Ultralytics YOLO26x fine-tune, 2 classes: `drowning`, `swimming` | raw weights untracked |
| **Current D-FINE platform detector** | `models/dfine_s_coco.onnx` (+ `.onnx.data`) | D-FINE-S, COCO-pretrained, 10.35M initializer parameters, input 640x640, 300 queries; used in platform-only mode with COCO `boat` (8) / `surfboard` (37) | 82.96 MB total |
| Legacy D-FINE person detector | `models/dfine_s_coco.onnx` (+ `.onnx.data`) | Same COCO checkpoint, now with `dfine_platform_only: false` and YOLO for the legacy ensemble | 82.96 MB total |
| Optional `dfine_swimmer` detector | `models/dfine_swimmer/` | D-FINE (HGNetv2 backbone), 10.25M parameters, 5 classes: boat, swimmer, buoy, jetski, life_saving_appliances; not default because measured platform false positives are high and swimmer AP is 0.0125 | 39.21 MB |
| **Optional separate tube detector** | `detector.tube_model_path` / `TUBE_MODEL_PATH` | Ultralytics YOLO checkpoint with tube/flotation class aliases; disabled by default, no validated checkpoint shipped or benchmarked. Contributes context only for guarded calm-posture suppression (`on_tube`, `tube_overlap`, `tube_suppressed`) | n/a |
| Pose | `models/pose_landmarker_lite.task` | MediaPipe pose landmarker | 5.51 MB |
| Box super-resolution | `models/superres/ESPCN_x2.pb` | 2x ESPCN upscaler | 0.08 MB |
| Temporal behaviour | `models/drowningpackage/behavior_gru.pt` / `behavior_gru.onnx` (+ `.data`) | 4 behaviour classes: normal_swimming, treading_floating, playing_wading, distress_drowning | ~0.9 MB total |
| Optional learned risk calibration | `models/risk_model.pkl` | Small gradient-boosted track-risk calibrator | 0.05 MB |

Stock COCO `models/dfine_s_coco.onnx` is the active **platform** detector in
the hybrid default (`configs/pipeline.yaml`, `configs/cameras/shore.yaml`,
`configs/cameras/pole.yaml`) and is also kept for the legacy D-FINE + YOLO
person ensemble. `models/drowningpackage/dfine_swimmer/model.safetensors` is a
byte-identical copy of `models/dfine_swimmer/model.safetensors` (same
SHA-256).

### Training data provenance

- **Production detector (`models/dfine_s_coco.onnx`)**: standard COCO-pretrained
  D-FINE-S checkpoint. Its upstream training data is the public COCO dataset
  (about 118k train / 5k val images, 80 object classes). That dataset is not
  bundled here and was not re-downloaded for this report.
- **Optional `dfine_swimmer` checkpoint**: the repository contains **no dataset
  card, training split, annotation file, or validation report** for these
  weights. Its class names (boat/swimmer/buoy/jetski/life_saving_appliances)
  do not match the local `drowning`/`swimming` pose dataset, so its actual
  training set and training accuracy cannot be verified from this repository.
- **Temporal behaviour/risk models**: no labelled track-level evaluation set
  was present either, so no verified end-to-end drowning accuracy can be
  reported from existing artifacts.

## 2. Available labelled dataset (`models/pose`)

This is the only labelled image dataset present locally. It is in Roboflow
COCO format and is excluded by `.gitignore` (`models/pose/`), so raw images
are **not** on GitHub. Local size: 40.36 MB (1,127 files).

- **Source:** Roboflow Universe, "Lifeguarding w/ Yolov10 - v46 Current No
  Augmentation 08-13", exported 2024-10-20.
- **URL:** https://universe.roboflow.com/lifeguarding-project/lifeguarding-w-yolov10
- **License:** CC BY 4.0
- **Pre-processing:** auto-orientation, EXIF stripping, resized to fit 640x640.
- **Effective classes:** 2 annotated classes - `drowning` (category id 1) and
  `swimming` (category id 2). Category id 0 is also named `drowning` in the
  JSON but has no annotations.

### Splits and class distribution

| Split | Images | Images % | Boxes | Boxes % | drowning boxes | swimming boxes | Mean boxes/image | Max boxes/image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 809 | 72.1% | 3,504 | 83.6% | 783 | 2,721 | 4.33 | 48 |
| valid | 157 | 14.0% | 211 | 5.0% | 134 | 77 | 1.34 | 18 |
| test | 156 | 13.9% | 477 | 11.4% | 151 | 326 | 3.06 | 37 |
| **Total** | **1,122** | **100%** | **4,192** | **100%** | **1,068 (25.5%)** | **3,124 (74.5%)** | **3.74** | **48** |

Every image in all three splits has at least one bounding box. Median
boxes/image is 1 in each split; the mean is pulled up by crowded images.

### Box statistics (all 4,192 boxes)

| Statistic | Value |
| --- | ---: |
| Mean box area | 16,591.7 px2 |
| Median box area | 837.0 px2 |
| Min / max box area | 56 / 343,940 px2 |
| Small boxes (< 32x32 px) | 2,260 (53.9%) |
| Medium boxes (32x32 to 96x96 px) | 1,057 (25.2%) |
| Large boxes (>= 96x96 px) | 875 (20.9%) |

Most objects are small (roughly head/person-at-distance scale), which matches
the long-distance, small-person challenge described in the README.

### Image resolutions

- 640x640: 664 images (59.2%)
- 640x360: 211 images (18.8%)
- 362x640: 49 images (4.4%)
- Other fitted resolutions: 198 images (17.6%)

### Data-quality notes

- Two pairs of byte-identical images exist **within** splits (one pair in
  train, one in valid; 4 files total). No duplicate was found across train,
  valid, and test.
  - `train/test1-2-_mp4-9_jpg.rf.bcc09cdb6a96e663e12e266077e22d61.jpg` =
    `train/video6_mp4-9_jpg.rf.c40defbdabb69b93cfc7b938f6d1ea7e.jpg`
  - `valid/ddd_png_jpg.rf.c8061cfd34b2da3f90e9dd9c22777e3a.jpg` =
    `valid/ddd_png_jpg.rf.e64dd1343ebfb2c3f7465eddf2a6e83a.jpg`
- The valid split is class-imbalanced toward drowning (134 vs 77); train and
  test are majority swimming.

## 3. Test methodology

- Evaluation set: `models/pose/test` - 156 images, 477 ground-truth boxes.
- Both `drowning` and `swimming` boxes are treated as "person" for detector
  evaluation (the detector is class-agnostic for person detection).
- Inference uses the project's real `DetectionPipeline` up to the detection
  step: scene preprocessing, tiled D-FINE inference, NMS, no TTA, no water
  mask, distance-adaptive thresholds disabled. Detections down to confidence
  0.05 were retained for threshold-independent AP.
- Matching: confidence-ranked greedy matching at IoU >= 0.50 (0.50:0.95 for
  mAP). AP uses 101-point recall interpolation.
- `Precision = TP/(TP+FP)`, `Recall = TP/(TP+FN)`,
  `F1 = 2PR/(P+R)`, `Accuracy = TP/(TP+FP+FN)` (not a standard detection
  metric, included for readability), and `Image accuracy` = fraction of images
  with neither a false positive nor a false negative at the given threshold.
- Latency is measured per image around preprocessing + detection on CPU and
  excludes model load time.

### Reproducing these measurements

The exact script used for the numbers below is
`tools/evaluate_pose_models.py`. It uses the project's real detection pipeline
and accepts either an ONNX file or a HuggingFace D-FINE directory:

```bash
python tools/evaluate_pose_models.py \
    --model models/dfine_s_coco.onnx --name coco \
    --out docs/model_metrics_coco.json

python tools/evaluate_pose_models.py \
    --model models/dfine_swimmer --name dfine_swimmer \
    --out docs/model_metrics_dfine_swimmer.json
```

Add `--limit 10` for a quick smoke test. Predictions are also written next to
the metrics file as `*.preds.json`. Set `--min-conf` to change the lowest
confidence kept for threshold-independent AP.

## 4. Measured accuracy - default production detector (COCO D-FINE-S)

### Threshold-independent metrics

| Metric | Value |
| --- | ---: |
| AP@0.50 | **0.2841** |
| AP@0.75 | 0.0436 |
| mAP@0.50:0.95 | **0.0944** |
| Best F1 | **0.4079 at confidence 0.3518** |

### Operating points (IoU 0.50)

| Confidence rule | TP | FP | FN | Precision | Recall | F1 | Accuracy | Image accuracy | Perfect images |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed 0.25 | 216 | 534 | 261 | 0.2880 | 0.4528 | 0.3521 | 0.2136 | 0.3013 | 47 / 156 |
| **fixed 0.35** | **188** | **257** | **289** | **0.4225** | **0.3941** | **0.4078** | **0.2561** | **0.3141** | **49 / 156** |
| fixed 0.45 | 148 | 145 | 329 | 0.5051 | 0.3103 | 0.3844 | 0.2379 | 0.3013 | 47 / 156 |
| fixed 0.50 | 130 | 105 | 347 | 0.5532 | 0.2725 | 0.3652 | 0.2234 | 0.2628 | 41 / 156 |
| app default adaptive* | 211 | 728 | 266 | 0.2247 | 0.4423 | 0.2980 | 0.1751 | 0.2628 | 41 / 156 |

\* Adaptive rule from `configs/pipeline.yaml`: near threshold 0.45, far
threshold 0.20, with box-height/frame-height breakpoints 0.12 and 0.28.
The adaptive rule raises recall slightly but produces many low-confidence
false positives before downstream pose/risk filtering.

### Recall by labelled class

| Ground-truth class | Boxes | Recall @ 0.25 | Recall @ 0.35 |
| --- | ---: | ---: | ---: |
| drowning | 151 | 0.3907 | 0.3510 |
| swimming | 326 | 0.4816 | 0.4141 |

### Speed / size

| Metric | Value |
| --- | ---: |
| Model load time | 5.41 s |
| Mean latency per image | 0.861 s |
| Median latency | 0.770 s |
| 95th percentile latency | 1.430 s |
| Max latency (includes warm-up outlier) | 7.420 s |
| Throughput | 1.16 images/s (CPU) |

## 5. Measured accuracy - optional `dfine_swimmer` checkpoint

Evaluated with the identical 156-image / 477-box test split, preprocessing,
and matching method. This checkpoint is **not** wire-compatible with the
COCO class layout without remapping, and its person label is `swimmer`.

| Metric | Value |
| --- | ---: |
| AP@0.50 | 0.0125 |
| AP@0.75 | 0.0011 |
| mAP@0.50:0.95 | 0.0041 |
| Best F1 | 0.0747 at confidence 0.2623 |
| At 0.25: TP / FP / FN | 36 / 487 / 441 |
| At 0.25: Precision / Recall / F1 | 0.0688 / 0.0755 / 0.0720 |
| At 0.25: Accuracy / image accuracy | 0.0373 / 0.0321 |
| Recall @ 0.25: drowning / swimming | 0.0795 / 0.0736 |

Speed: model load 39.10 s; mean latency 1.316 s/image (median 1.272 s, p95
1.514 s, throughput 0.76 images/s on CPU).

**Conclusion:** the optional `dfine_swimmer` weights should not be treated as
a validated replacement for the default detector. They perform poorly on this
independent labelled test set, and their training provenance/metrics are
missing. If they are intended for production, retrain/re-validate them on a
matching labelled dataset and record a proper model card.

## 6. Optional models vs the default: `dfine_swimmer` and `drowningpackage`

### Detector comparison on the same labelled pose test split

| Model | AP@0.50 | AP@0.75 | mAP@0.50:0.95 | Best F1 | P / R / F1 @ 0.25 |
| --- | ---: | ---: | ---: | ---: | --- |
| **Default `models/dfine_s_coco.onnx`** | **0.2841** | **0.0436** | **0.0944** | **0.4079** | **0.2880 / 0.4528 / 0.3521** |
| `models/dfine_swimmer` | 0.0125 | 0.0011 | 0.0041 | 0.0747 | 0.0688 / 0.0755 / 0.0720 |
| `models/drowningpackage` detector | 0.0125 | 0.0011 | 0.0041 | 0.0747 | 0.0688 / 0.0755 / 0.0720 |

The `drowningpackage` detector row is the package's bundled
`models/drowningpackage/dfine_swimmer/model.safetensors`; its SHA-256 is
identical to `models/dfine_swimmer/model.safetensors`, same 5-class config
and preprocessing, so it inherits the same measured detector accuracy. It is
**much worse than the default detector** on the test split (about 22.7x lower
AP@0.50, 5.5x lower best F1, 6.0x lower recall at confidence 0.25).

### `drowningpackage` temporal behaviour scorer

The package also contains the 4-class behaviour GRU (`behavior_gru.onnx` /
`behavior_gru.pt`) and temporal rules used by the app. **There is no labelled
video/track-level evaluation set in the repository**, so accuracy, precision,
recall and F1 for "drowning behaviour" cannot be measured. Any end-to-end
"is it better?" claim would be unverifiable.

What was verified:

- `python -m pytest tests/test_models_integration.py -q` -> **8 passed**.
- Deterministic synthetic scenario checks with
  `DrowningPackageClassifier(mode=...)`, 6 s windows at 5 FPS (package alert
  threshold `thr = 0.6`, `persist = 4`):

| Synthetic scenario | GRU distress prob | Rule score | Fused score |
| --- | ---: | ---: | ---: |
| Steady swimmer moving across frame | 0.001 | 0.000 | 0.000 |
| Fast swimmer | 0.003 | 0.000 | 0.001 |
| Treading with small drift | 0.003 | 0.580 | 0.291 |
| Passive float, nearly still | 0.001 | 0.396 | 0.198 |
| Stationary thrashing with missed frames | 0.237 | 0.987 | 0.612 |
| Stationary thrashing next to an object | 0.155 | 0.000 | 0.000 |

This is a sanity/behaviour check, not accuracy on real footage. On the
stationary-thrashing case the fused score crosses 0.6 only because of the
rule term; the GRU probability alone (0.237) is below the 0.6 alert threshold.
Near-object gating suppresses the score as designed.

Important: the app's default config already runs this same temporal package
in `fused` mode (`use_drowning_package: true`,
`drowning_package_mode: fused`) with the production COCO detector. Therefore
"default model vs drowning package" is not a clean either/or comparison:
the temporal package is already part of the default pipeline, while switching
to the package's bundled detector would make person detection far worse.

## 7. Fine-tuned water-scene detector (`models/best`)

`models/best` is the HuggingFace D-FINE-S (`DFineForObjectDetection`) model
produced by the Colab pipeline in `tools/colab/finetune_dfine_hf.py`: one
class `person` (`id2label {"0": "person"}`), 640x640 input, 41 MB
`model.safetensors`, trained on the Roboflow
`drowning-detection/person-detection-in-water` dataset. It was evaluated on
the same labelled splits (156-image / 477-box test split and the 157-image /
211-box validation split) against the default detector, using
`tools/evaluate_pose_models.py`. Raw test metrics are in
[`model_metrics_dfine_water.json`](model_metrics_dfine_water.json).

Held-out `models/pose/test` (156 images, 477 boxes):

| Metric | Default `dfine_s_coco.onnx` | Fine-tuned `models/best` |
| --- | ---: | ---: |
| AP@0.50 | 0.2841 | **0.2873** |
| AP@0.75 | 0.0436 | **0.0446** |
| mAP@0.50:0.95 | 0.0944 | **0.0977** |
| Best F1 (at its threshold) | 0.4079 @ 0.3518 | **0.4334 @ 0.3766** |
| Accuracy @ conf 0.35 | 0.2561 | **0.2678** |
| Precision / Recall / F1 @ conf 0.35 | 0.4225 / 0.3941 / 0.4078 | **0.4444 / 0.4025 / 0.4224** |
| Image accuracy @ conf 0.35 | **0.3141** (49/156) | 0.2628 (41/156) |
| `drowning` recall @ conf 0.35 | 0.3510 (53/151) | **0.4570 (69/151)** |
| `swimming` recall @ conf 0.35 | **0.4141 (135/326)** | 0.3773 (123/326) |

Held-out `models/pose/valid` (157 images, 211 boxes):

| Metric | Default `dfine_s_coco.onnx` | Fine-tuned `models/best` |
| --- | ---: | ---: |
| AP@0.50 | 0.2863 | **0.2910** |
| AP@0.75 | 0.0645 | **0.0702** |
| mAP@0.50:0.95 | 0.1036 | **0.1170** |
| Best F1 | **0.4423** | 0.4377 |
| Precision / Recall / F1 @ conf 0.35 | **0.4260** / 0.4502 / **0.4378** | 0.3266 / **0.4597** / 0.3819 |

**Verdict: do not switch the default detector.** The fine-tuned model is
only marginally ahead on average precision (+0.003 AP@0.50 on test, +0.005 on
valid) and its F1 is mixed: it wins on the test split (+0.025 best F1) but
loses on the validation split, where precision drops from 0.426 to 0.327 at
confidence 0.35 and F1 falls from 0.438 to 0.382. On the test split it also
gets fewer images fully correct (41/156 vs 49/156) while recovering more
`drowning` boxes (69/151 vs 53/151) but fewer `swimming` boxes (123/326 vs
135/326). With only 156/157
images the differences are within plausible run-to-run noise and do not
establish a clear win. In addition, the fine-tune predicts only `person`,
so it loses the COCO `boat` / `jetski` / `surfboard` outputs the app uses for
platform exclusion and geofence filtering. It can be tried experimentally
with `DFINE_ONNX=models/best`; the production default stays
`models/dfine_s_coco.onnx`.

## 8. D-FINE-S + YOLO11s ensemble experiment

Measured on both local labelled splits using the same ground truth, min
confidence 0.05 and IoU 0.50. D-FINE-S runs through the app's tiled pipeline;
YOLO11s (`yolo11s.pt`) is run via Ultralytics at 640px on CPU and filtered to
`person`. Two merges were tested: `union+NMS` (concatenate boxes, class-agnostic
NMS at IoU 0.50) and `agreement_prob` (matched pairs IoU >= 0.50 combined with
score `1-(1-sd)(1-sy)` and confidence-weighted box averaging; unmatched YOLO
boxes kept at `0.8 * score`; then NMS).

`models/pose/test` (156 images, 477 boxes):

| Detector | AP@0.50 | mAP@0.50:0.95 | Best F1 | P / R / F1 @ conf 0.35 |
| --- | ---: | ---: | ---: | --- |
| D-FINE-S (`dfine_s_coco.onnx`) | 0.2841 | 0.0944 | 0.4079 @ 0.35 | 0.4225 / 0.3941 / 0.4078 |
| YOLO11s alone | 0.3163 | 0.1131 | 0.4386 @ 0.23 | 0.5582 / 0.2914 / 0.3829 |
| Union + NMS (IoU 0.5) | 0.3300 | 0.1099 | 0.4474 @ 0.35 | 0.4256 / 0.4675 / 0.4456 |
| Agreement-prob + YOLO-only x0.8 | **0.3691** | **0.1206** | **0.4681 @ 0.46** | 0.3990 / **0.4885** / 0.4392 |

`models/pose/valid` (157 images, 211 boxes):

| Detector | AP@0.50 | mAP@0.50:0.95 | Best F1 | P / R / F1 @ conf 0.35 |
| --- | ---: | ---: | ---: | --- |
| D-FINE-S (`dfine_s_coco.onnx`) | 0.2863 | 0.1036 | 0.4423 @ 0.38 | 0.4260 / 0.4502 / 0.4378 |
| YOLO11s alone | **0.3566** | **0.1639** | 0.4566 @ 0.27 | 0.5195 / 0.3791 / 0.4384 |
| Union + NMS (IoU 0.5) | 0.3477 | 0.1313 | **0.4866 @ 0.39** | 0.4232 / **0.5355** / **0.4728** |
| Agreement-prob + YOLO-only x0.8 | 0.3287 | 0.1358 | 0.4757 @ 0.47 | 0.3964 / 0.5261 / 0.4521 |

Observations:

- **On these water-scene splits, YOLO11s alone beats D-FINE-S** in AP/mAP on
  both test and valid (AP@0.50 0.316 vs 0.284; 0.357 vs 0.286), despite scoring
  lower on COCO benchmarks. Its precision is higher at 0.35 but recall lower.
- **Combining the two improves over either alone in best F1 and over D-FINE-S
  in AP on both splits.** `agreement_prob` is the most consistent (test AP@0.50
  +0.085, valid +0.042 vs D-FINE-S; best F1 +0.060 / +0.033), while
  `union+NMS` wins best F1 on valid and is simpler.
- The best operating confidence shifts upward for the merged output
  (~0.46–0.47 for agreement-prob), so production threshold should be
  re-calibrated rather than kept at 0.35.
- Cost: on this CPU, a single YOLO11s 640px pass measured ~103 ms versus
  ~0.86 s/image for the full tiled D-FINE-S pipeline, so adding YOLO11s is
  roughly a 10–15% latency increase instead of doubling runtime.
- Caveats: only 156/157 labelled images; several merge variants were tried on
  test and the best was confirmed on valid, so treat the size of the gain as
  preliminary. Ultralytics YOLO is AGPL-3.0 licensed.
- **Production integration (implemented):** `DetectionPipeline` now always
  runs D-FINE + YOLO (no optional mode), uses the `agreement_prob` merge for
  person boxes (IoU >= 0.50 match, `1-(1-sd)(1-sy)` confidence, weighted box
  average, unmatched YOLO x0.8, NMS 0.50), and unions platform boxes
  (`boat`/`ship`/`surfboard`/...) from both detectors for geofence exclusion.
  Both members run at the low raw floor `yolo_conf=0.02`; final person boxes
  must clear the configured fixed/adaptive threshold. The hybrid default now
  uses near `0.15` (shore/pipeline) and far `0.10` because `best.pt` emits many
  real people at 0.15-0.40; the pole profile uses a fixed `0.15`. Tune
  `detector.conf` using the end-to-end validation if needed.
- **YOLO drowning class:** the merge logic maps Ultralytics class names, not
  fixed COCO ids. A custom checkpoint with `drowning` / `struggling` /
  `distress` produces person boxes with a direct `drowning_score`; the raw
  per-frame score is EMA-smoothed per track (`yolo_drowning_ema_alpha`,
  default 0.50). Direct escalation to `DROWNING` requires the smoothed score
  to stay at or above `yolo_drowning_alert_conf` (default 0.30) across
  `yolo_drowning_confirm_hits` (default 2) confirmed observations, water
  context (`yolo_drowning_min_water_ratio`, default 0.20, bypassed for
  underwater/sonar or an unknown mask), and on surface scenes corroboration
  from the temporal risk model (`yolo_drowning_min_risk_score`, default
  0.20). Hysteresis keeps an active direct escalation until the smoothed
  score falls below `yolo_drowning_exit_conf` (default 0.20). This is a
  heuristic false-alarm controller, not a calibrated classifier. No labelled
  false-alarm validation split exists locally, so precision/recall of these
  thresholds is not claimed. Stock `yolo11s.pt` has no such class, so no
  measured drowning-class accuracy exists until a checkpoint is trained with
  `tools/colab/prepare_yolo_drowning_dataset.py` and
  `tools/colab/finetune_yolo_drowning.py` on `models/pose` (drowning 783 /
  swimming 2721 train boxes; test 151 / 326). The fine-tuned `best.pt`
  checkpoint supplies the drowning/swimming classes at runtime; raw weights
  remain untracked (`models/best/` is ignored).
- **Optional tube/flotation suppression:** implemented as a separate optional
  detector hook (`detector.tube_model_path`, empty by default) rather than a
  blanket platform rule. Matched tube boxes must persist for
  `tube_confirm_hits` consecutive frames and overlap the person for
  `tube_overlap_hits` consecutive confirmed observations (`tube_min_overlap`,
  default 0.20). Suppression additionally requires visible calm/upright pose
  and no active distress/face-down/slipping cue; calm-float cues and the weak
  temporal model do not block it, while active distress cues preserve alerts.
  Results and detection CSV expose `on_tube`, `tube_overlap`, and
  `tube_suppressed`. No labelled tube/child/sleeping-on-tube dataset,
  validated tube checkpoint, or real suppressed/true-alert measurement exists
  in the repository, so this is covered only by synthetic tests and must not
  be reported as an accuracy or false-alarm improvement yet.

**Verdict:** yes, D-FINE-S + YOLO11s gives a better detector on these water
splits than D-FINE-S alone (and YOLO11s alone beats it here). The ensemble is
now the required production path; platform output is preserved and a
fine-tuned YOLO checkpoint with a `drowning` class enables direct YOLO
drowning detection without further pipeline changes.

## 9. Overall interpretation and missing evidence

1. The working default detector is usable as a person-proposal stage, but its
   standalone accuracy on the only local labelled test set is modest:
   AP@0.50 = 0.284, best F1 = 0.408. Downstream water/pose/risk filters are
   therefore essential and should be evaluated separately.
2. The large share of small boxes (53.9%) is a likely contributor to missed
   detections; tiled inference helps but does not eliminate the gap.
3. No quantitative training accuracy, validation curves, confusion matrices
   for the temporal behaviour model, or end-to-end drown-event precision/recall
   are available in the repository. Adding a labelled track-level dataset and
   training logs is required to report those numbers honestly. The optional
   tube/flotation suppression path likewise has no labelled validation split
   or trained checkpoint, so its real-world false-alarm reduction is unmeasured
   and must be evaluated after collecting tube/child/sleeping-on-tube positives
   and hard negatives.
