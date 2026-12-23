# OceanGuard AI — Drowning Detection

Temporal drowning-risk detection for **beach / surface cameras**, **underwater
cameras** and **sonar or monochrome feeds**.

The system detects people and drowning with the fine-tuned YOLO26x checkpoint
`best.pt`, detects boats/surfboards with stock COCO D-FINE in platform-only
mode, measures pose with MediaPipe, and decides whether someone is drowning
with a **water-gated, temporal risk engine**. It is deliberately *not* a
per-frame "is this person horizontal?" classifier — that approach produces
constant false alarms on swimmers.

> **Current detector mode:** `best.pt` (classes `drowning`, `swimming`)
> supplies person/drowning boxes; D-FINE (`models/dfine_s_coco.onnx`, COCO
> classes `boat`, `surfboard`) runs alongside it in **platform-only** mode at
> `dfine_platform_conf: 0.40`. People on detected platforms are suppressed
> from `DROWNING` / `DISTRESS`. Stock `yolo11s.pt` remains available for the
> legacy ensemble; set `dfine_platform_only: false` to restore it.
> Recent false-alarm controls: persistent platform boxes, water/risk-gated
> multi-hit direct YOLO escalation, two-hit alert confirmation, and reduced
> temporal-cue weight. An optional separate **tube/flotation detector**
> (`detector.tube_model_path`, disabled by default) adds narrow suppression for
> calm/upright, visible people on persistent overlapping tube boxes with no
> active distress cue. It is not a blanket platform suppression, and no
> validated tube checkpoint is shipped; train one before enabling it.
> Floating tubes are **not** a class in the shipped accurate checkpoints; see
> the class-coverage note below.

---

## What changed vs. the original code

| Area | Before | Now |
| --- | --- | --- |
| Decision logic | Per-frame angle thresholds | 9-second motion history + pose, noisy-OR cue fusion, EMA + hysteresis |
| Posture convention | Upright people reported as ~0° (horizontal) → false alarms | 0° = horizontal, 90° = upright, verified by tests |
| False alarms on sand | No water context | HSV water mask + per-person in-water ratio gates aquatic cues |
| Sonar / grayscale | COCO detector only (poor recall) | Classical blob detector fused with D-FINE |
| Underwater footage | One global colour cast correction | Scene classification (`surface` / `underwater` / `grayscale` / `sonar`) + dark-channel dehazing |
| Tracking | Nearest box / none | ByteTrack (Kalman + global association) with track confirmation, pose caching; legacy IoU tracker selectable |
| Large 4K frames | Missed small people | Automatic tiled inference + optional flip TTA |
| Web app | Drew a frame counter only | Background jobs, progress polling, annotated MP4, alert CSV, live MJPEG dashboard |
| Evaluation | None | Detector AP@0.5 and risk precision/recall/F1 tools |
| Camera motion | Not compensated | Per-frame phase-correlation compensation subtracted from track speed/sink/horizontal cues; eliminates false alerts on panning/zooming cameras |
| Rip-current geofence | None | Pole-camera safe/danger polygons; person-only crossing alerts, boat/surfboard passengers excluded. Shore videos keep geofence off. |
| Camera locations & reports | None | Persistent shore/pole camera coordinates, approximate event pins derived from footage, and downloadable PDF reports. |

---

## Architecture

```
video / camera
      │
      ▼
underwater_preprocessor.py     scene detection + enhancement + sonar flag
      │
      ├──────────────► water_mask.py        per-person in-water ratio
      ▼
detection_pipeline.py
  ├─ YOLO26x best.pt  +  D-FINE platform detector (platform-only mode)
  ├─ sonar_detector.py (blob detection + fusion on sonar frames)
  ├─ ByteTrackPersonTracker (Kalman/ByteTrack IDs, confirmation, motion features;
  │                          custom = legacy constant-velocity PersonTracker)
  └─ pose scheduling (largest in-water tracks only)
      │
      ▼
drowning_classifier.py ── PoseAnalyzer (MediaPipe torso angle, head/hip,
      │                    visibility, arm asymmetry)
      ▼
risk_engine.py ── scale-invariant motion + pose cues, noisy-OR, EMA,
      │            hysteresis, water gating, optional learned calibration
      ▼
NORMAL / DISTRESS / DROWNING + reasons
      │
      ├─ result CSV + alert CSV + annotated MP4 (video_processor.py)
      └─ Flask dashboard (app.py)
```

### Why the risk engine is more accurate

1. **Scale invariance** — speeds are measured in body lengths per second, so
   one threshold works for a 20 px swimmer and a 400 px swimmer.
2. **Multiple weak cues** — inactivity, thrashing without progress, vertical
   bobbing, sinking, head submersion, pose loss, arm asymmetry and
   horizontal posture without forward progress are combined, not OR-ed from a
   single angle.
3. **Water gating** — aquatic cues are near-disabled on land (`0.12×`), while
   underwater/sonar scenes force `water_ratio = 1.0`.
4. **Temporal smoothing + hysteresis** — a level must be sustained
   (1.1 s for DROWNING) and must clear for 2.2 s before it is dropped, so
   single-frame pose noise cannot raise or clear an alert.
5. **Optional learned calibration** — `models/risk_model.pkl` can blend a
   gradient-boosted model trained on labelled tracks (see below).

### 18 visible drowning indicators — implemented cues

The pose layer now extracts head pitch, face visibility, wrist push/flail,
knee/ankle motion and body-angle stability in addition to the original body
angle and arm asymmetry. The risk engine maps them to these cues:

| Indicator | Cue(s) |
|---|---|
| Repeated submerging / resurfacing | `submerge_resurface`, `bobbing`, `sinking`, `head_submerged` |
| Uncontrolled arm movements | `arm_flail`, `arm_asymmetry`, `struggle`, `arm_raised` |
| Vertical body position | `vertical_posture` |
| Mouth/head repeatedly underwater | `head_submerged`, `head_below`, `mouth_at_water`, `submerge_resurface` |
| Face-down or motionless | `face_down`, `inactivity`, `horizontal_no_progress` |
| No forward progress | `no_forward_progress`, `struggle`, `horizontal_no_progress` |
| Head tilted backward | `head_tilt_back` |
| Mouth at water level | `mouth_at_water` |
| Repeated vertical bobbing | `bobbing` |
| Weak/ineffective strokes | `weak_strokes`, `struggle` |
| Uncoordinated leg movements | `leg_uncoordinated` |
| Grabbing/pushing at water | `arm_push_down`, `arm_flail` |
| Sudden loss of movement | `movement_stop`, `inactivity` |
| Unusual body posture | `unusual_posture`, `face_down`, `vertical_posture` |
| Uncontrolled drifting | `uncontrolled_drift`, `struggle` |
| Repeated attempts to reach surface | `submerge_resurface`, `bobbing`, `pose_lost` |
| Difficulty maintaining position | `balance_loss`, `bobbing`, `stationary` |
| Visible distress gestures | `distress_gesture`, `arm_raised`, `appearance_drowning` |

`mouth_at_water` and `head_tilt_back` are 2-D MediaPipe proxies: the mouth has
no landmark, so the detector uses nose visibility together with eye/ear
visibility, and uses nose-versus-ear geometry for backward head tilt. The
per-frame CSV and `--dump-features` output include all new pose features.

---

## Geofencing — pole-camera rip-current early warning

Geofencing is a **pole-camera** feature. Sea-shore videos use the shore profile,
where `geofence.enabled` is `false`, so they are assessed for drowning risk only
and do not emit geofence breaches or crossing alerts.

A rip current pulls swimmers away from the beach. Waiting for thrashing or
submersion is late; the pole geofence warns as soon as a **person** leaves the
guarded area.

Draw the safe swimming area (or an explicit danger / rip-current channel) once
for the pole-camera view on the **Live Stream** page, using the pole profile:

1. Start the stream so the camera view is visible.
2. Click **🟢 Draw safe zone** (or **🔴 Draw danger zone**) and click points
   around the area. **Undo point** removes the last click.
3. Tick **Enabled** and press **💾 Save geofence**.

Points are stored as **normalised coordinates** in `configs/geofence.json`, so
the same polygon works on a 720p preview and a 4K analysed frame. You can also
edit that file by hand:

```json
{
  "enabled": true,
  "anchor": "feet",
  "hold_seconds": 1.5,
  "clear_seconds": 2.5,
  "require_in_water": true,
  "exclude_platforms": true,
  "zones": [
    {"name": "guarded-beach", "mode": "safe",
     "points": [[0.03, 0.42], [0.97, 0.42], [0.97, 0.62], [0.03, 0.62]]},
    {"name": "rip-channel", "mode": "danger",
     "points": [[0.42, 0.20], [0.58, 0.20], [0.62, 0.45], [0.38, 0.45]]}
  ]
}
```

Behaviour:

| Rule | Meaning |
| --- | --- |
| `mode: safe` | Breach when the person is **outside every safe polygon** |
| `mode: danger` | Breach when the person is **inside the danger polygon** (always wins) |
| `anchor: feet` | Uses the bottom-centre (waterline) of the box; `center` uses the box centre |
| `hold_seconds` | Must stay outside/inside this long before alerting (default 1.5 s) |
| `clear_seconds` | Alert stays up this long after the person returns (hysteresis) |
| `require_in_water` | People on dry sand are ignored; `water_ratio` must pass `min_water_ratio` |
| `exclude_platforms` | People on boats / ships / floating objects are ignored, with a short grace period |

**Platform suppression is separate from geofencing.** Platform boxes (boats
and surfboards from stock COCO D-FINE by default; or whatever platform /
`ship` / `tube` classes a custom checkpoint has) are supplied by D-FINE in
platform-only mode. They are never tracked as people. A person overlapping a
platform has `DROWNING` / `DISTRESS` downgraded to `NORMAL` (with
`platform_suppressed: true`, `platform_reason` and a reason entry), and this
suppression works even when the geofence itself is disabled (shore profiles).
Someone who steps off a boat into the water becomes a normal candidate again
after the platform grace period.

Geofence alerts are independent of the drowning risk level: `risk_level` stays
`NORMAL / DISTRESS / DROWNING`, while the result entry gains
`geofence_breach`, `geofence_event`, `geofence_zone` and `on_platform`. The
annotated video draws the polygons, a waterline marker and a
`GEOFENCE BREACH — possible rip current` banner. Alerts appear in the alert
CSV with `alert_type = GEOFENCE`.

API endpoints:

| Route | Purpose |
| --- | --- |
| `GET /geofence` | current zones and settings |
| `POST /geofence` | save zones (`{"enabled": true, "zones": [...]}`) and reload both pipelines |

> Camera must be fixed (or motion-compensated). A geofence drawn for one camera
> angle does not transfer to another. Boat/surfboard exclusion is best-effort
> and depends on the detector seeing the platform; mark marinas or moored boats
> with a `danger`/ignore area if they cause repeated alerts.

---

## Requirements

- Python 3.10+ (developed on 3.12)
- ~1 GB RAM for CPU inference (more for 4K tiled inference)
- Optional NVIDIA GPU for D-FINE fine-tuning; inference runs on CPU

Runtime models expected in `models/`:

| File | Purpose |
| --- | --- |
| `best.pt` (project root or `YOLO_MODEL` path) | **Default** fine-tuned YOLO26x detector (classes `drowning`, `swimming`) |
| `models/dfine_s_coco.onnx` (+ `.onnx.data`) | **Default** stock COCO D-FINE-S platform detector (COCO `boat`, `surfboard`; all classes loaded but only platform IDs used in platform-only mode) |
| `models/dfine_swimmer/` | *Optional* D-FINE checkpoint with `boat`, `swimmer`, `buoy`, `jetski`, `life_saving_appliances` classes; not default because measured false platform positives are high |
| `detector.tube_model_path` (`TUBE_MODEL_PATH`) | *Optional* separate Ultralytics YOLO tube/flotation detector (classes such as `flotation_device`, `swim_tube`, `floatie`, `swim ring`, `tube`); disabled by default, no validated checkpoint shipped |
| `yolo11s.pt` | *Legacy* COCO YOLO ensemble member (used only when `YOLO_MODEL=yolo11s.pt`) |
| `models/pose_landmarker_lite.task` | MediaPipe pose |
| `models/risk_model.pkl` | *optional* learned risk calibration |

The default pipeline runs `best.pt` on raw colour frames for person/drowning
detection and D-FINE (`models/dfine_s_coco.onnx`) on the preprocessed frame for
platform boxes. `drowning` and `swimming` YOLO boxes both become person tracks;
`drowning` also carries a direct `drowning_score` that can escalate risk to
`DROWNING`. Platform boxes suppress `DROWNING` / `DISTRESS` for passengers.
The heuristic `WaterMaskEstimator` supplies water context.

Class coverage caveat: stock COCO D-FINE has `boat` (covers boats/ships) and
`surfboard`, **not** a literal `ship` or floating-tube class. Standard
`yolo26x.pt` is also COCO-pretrained, so it has the same limitation (`boat` =
class 8 and `surfboard` = class 37; no `ship`/`tube`); on the bundled beach
frame it emitted 9 low-confidence `boat` boxes at confidence floor 0.05
(0.06–0.29) and none at >= 0.30. The optional `models/dfine_swimmer` nominally
has `buoy` and `life_saving_appliances` proxies for tubes, but at confidence
0.20 it emitted 44–257 platform boxes per frame across the bundled clips
(covering sky, sand and people) and suppressed genuine drownings, so it is not
used by default. At the default `dfine_platform_conf: 0.40`, stock COCO D-FINE
was sanity-checked on six sampled bundled frames (beach x2, cartoon, WhatsApp,
pole x2): it produced 0-3 platform boxes per frame and none overlapped a YOLO
person box, so no genuine drowning was suppressed on those frames. To get
reliable ship/platform detection, fine-tune and validate a checkpoint with
explicit `ship`/platform labels; the platform label mapper already treats those
names as platforms. For calm people/children/sleeping people on flotation
tubes, prefer the optional separate tube detector described below instead of
blanket platform exclusion: train a small checkpoint with explicit tube labels
and set `detector.tube_model_path` (empty/disabled by default; no validated
tube checkpoint is shipped). To restore the legacy COCO D-FINE + YOLO11s person
ensemble, set `dfine_platform_only: false` and `yolo_model: yolo11s.pt` (or
`DFINE_PLATFORM_ONLY=0 YOLO_MODEL=yolo11s.pt`). To run YOLO only, set
`use_dfine: false`.

Install:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For NVIDIA inference, replace `onnxruntime` with `onnxruntime-gpu`.
`ffmpeg` is optional but strongly recommended for H.264 output; the processor
falls back to `mp4v`. Set `FFMPEG_PATH` if it is not on `PATH`.

---

## Quick start

### Web dashboard

```powershell
python app.py
# open http://127.0.0.1:5000
```

The first start takes ~30–45 s because MediaPipe/TensorFlow and ONNX Runtime are
imported eagerly; the pipeline itself loads on the first job. (Pass `-u` to
Python if you want unbuffered startup logs.)

Upload an image or video, pick the sampling rate, and watch the job progress.
The result page shows the annotated video, alerts, detection CSV, alert CSV
and a per-track summary.

Routes:

| Route | Purpose |
| --- | --- |
| `/` | upload / analysis |
| `/results/<job_id>` | job dashboard |
| `/job/<job_id>` | JSON progress |
| `/stream` | live camera dashboard |
| `/video_feed` | MJPEG stream |
| `/stream_alerts` | JSON live alerts |
| `/stream_control` | start/stop the streamer |
| `/locations` | persistent camera map / location setup |
| `/api/camera-locations` | read or update saved camera coordinates |
| `/results/<job_id>/report.pdf` | downloadable PDF report |
| `/health` | liveness + loaded model paths |

### Camera map and PDF reports

Open **Camera Map** in the navigation bar (or `/locations`) to set the shore
and pole camera positions on an interactive MapLibre GL map. Search for a place,
switch between street and satellite imagery, tilt into 3D terrain, then click
the map or drag the camera marker and save. Coordinates, camera heading,
horizontal field of view and the map zoom are written permanently to
`configs/camera_locations.json`.

When an analysis produces a **DROWNING**, **DISTRESS** or **GEOFENCE** event, the
result page plots the camera and the flagged people on an event map. Person pins
are approximate: they combine the saved camera position, heading, field of view,
and the person's normalised position and bounding-box height in the footage. If
no heading is configured, event pins stay at the camera location rather than
inventing a direction.

Every completed result page also has a **Download PDF report** button. The PDF
contains the run summary, saved camera metadata, captured person/event
snapshots, and an event log with footage positions and approximate coordinates.

> MapLibre GL itself is bundled locally in `static/vendor/maplibre/`, so the
> map page and the offline fallback work without loading any script from a CDN.
> The detailed basemaps still need network access: OpenFreeMap vector tiles,
> Esri satellite imagery, AWS terrain tiles and Photon place search are fetched
> from public services. If the network is unavailable (or the online style fails
> to load), the map automatically switches to a bundled Natural Earth fallback
> stored in `static/maps/`. The fallback shows coastlines, land, lakes, rivers
> and national borders, and needs no remote requests. Camera coordinates can
> still be typed and saved while offline; satellite imagery, 3D terrain and
> place search remain online-only.

### Command line

```powershell
# Video -> annotated MP4 + CSVs
python video_processor.py test_images/beach.mp4 --output-dir outputs --sample-fps 2

# Single image
python video_processor.py path\to\image.jpg --output-dir outputs

# Underwater / sonar footage
python video_processor.py sonar.mp4 --force-underwater --sample-fps 2

# Collect features for risk-model training
python video_processor.py beach.mp4 --dump-features outputs/features/beach.csv
```

| Flag | Meaning |
| --- | --- |
| `--config` | YAML config (default `configs/pipeline.yaml`) |
| `--conf` | Near/large-person confidence; a bare `--conf` switches to fixed-threshold mode |
| `--conf-far` | Far/small-person confidence (keeps distance-adaptive mode on) |
| `--no-distance-adaptive` | Use one fixed `--conf` for every box |
| `--far-box-ratio` / `--near-box-ratio` | Box-height/frame-height cutoffs for "far" / "near" |
| `--sample-fps` | Frames analysed per second (2 is usually enough) |
| `--max-frames` | Stop after N analysed frames |
| `--tta` | Horizontal-flip test-time augmentation (slower, more recall) |
| `--batch-size` | Tiles per ONNX call |
| `--force-underwater` | Skip scene detection |
| `--dump-features` | Per-detection features for calibration/training |

Outputs are written to `outputs/`:

- `<id>_<name>_processed.mp4` — annotated video
- `<id>_<name>_preview.jpg` — first frame
- `<id>_<name>_detections.csv` - every detection, every feature (including `on_platform`, `on_tube`, `tube_overlap`, `tube_suppressed`)
- `<id>_<name>_alerts.csv` — de-duplicated risk transitions

---

## Configuration

Defaults live in `configs/pipeline.yaml` and are loaded by `config.py`.
Environment variables override the file:

| Variable | Default | Meaning |
| --- | --- | --- |
| `DFINE_ONNX` | `models/dfine_s_coco.onnx` | D-FINE path (`.onnx` file, or a Hugging Face directory such as `models/dfine_swimmer`) |
| `DFINE_CONF` | `0.15` | final person threshold in hybrid/legacy mode; in adaptive mode this is the near/large-box threshold. `best.pt` emits many real people at 0.15-0.40. `models/dfine_swimmer` scores even lower on people (~0.25) |
| `DFINE_CONF_FAR` | `0.10` | far/small-person threshold used by distance-adaptive mode |
| `DISTANCE_ADAPTIVE` | `1` (YAML) | enable size-based per-box confidence thresholds |
| `FAR_BOX_RATIO` | `0.12` | box height / frame height at or below which a person is "far" |
| `NEAR_BOX_RATIO` | `0.28` | box height / frame height at or above which a person is "near" |
| `CAMERA_ROLE` | `shore` | `shore` = full drowning pipeline; `pole` = geofence crossings only |
| `ENABLE_POSE` | `1` | disable MediaPipe pose for pole/geofence-only profiles |
| `CLASSIFY_RISK` | `1` | disable drowning risk classification (pole profiles) |
| `DROWNING_ALERTS` | `1` | emit DROWNING/DISTRESS alerts (pole profiles set `0`) |
| `CROSSING_CONFIRM_HITS` | `3` | consecutive track hits before a geofence crossing can fire (pole uses `5`) |
| `POSE_MODEL` | `models/pose_landmarker_lite.task` | pose model |
| `SUPERRES` | `1` (YAML) | box-focused super-resolution for pose/behaviour crops |
| `SUPERRES_MODEL` | `models/superres/ESPCN_x2.pb` | SR model (ESPCN/EDSR/FSRCNN/LapSRN) |
| `SUPERRES_SCALE` | `2` | SR upscale factor |
| `SAMPLE_FPS` | `2` | analysis frame rate |
| `BATCH_SIZE` | `8` | ONNX tile batch |
| `ENABLE_TTA` | `0` | flip TTA |
| `USE_DFINE` | `1` | load D-FINE (platform-only mode by default; set `0` for YOLO-only) |
| `USE_YOLO` | `1` | set `0` to disable YOLO (loads D-FINE as sole detector) |
| `DFINE_PLATFORM_ONLY` | `1` | D-FINE supplies only platform boxes; YOLO supplies persons. Set `0` for the legacy D-FINE + YOLO person ensemble |
| `DFINE_PLATFORM_CONF` | `0.40` | D-FINE platform-box confidence floor in platform-only mode (conservative default; at 0.20–0.35 stock COCO emitted false platform boxes overlapping a person on a sample clip) |
| `YOLO_MODEL` | `best.pt` | Ultralytics checkpoint; fine-tuned `best.pt` has `drowning`/`swimming` classes |
| `YOLO_CONF` | `0.02` | raw YOLO detection confidence floor before person/adaptive filtering (lowered because `best.pt` outputs real people at low scores; final boxes still need to clear `conf` / `conf_far`) |
| `YOLO_IMGSZ` | `640` | YOLO inference image size |
| `YOLO_DEVICE` | auto | `cpu`, `0`, `cuda:0`, ... (empty = CUDA if available, else CPU) |
| `YOLO_DROWNING_ALERT_CONF` | `0.30` | smoothed confidence at which a custom YOLO `drowning`/`struggling`/`distress` class can directly escalate risk to `DROWNING` (`0` disables escalation, cue is still logged) |
| `YOLO_DROWNING_CONFIRM_HITS` | `2` | consecutive confirmed observations above the alert confidence required before direct YOLO escalation |
| `YOLO_DROWNING_MIN_WATER_RATIO` | `0.20` | minimum per-person in-water ratio for direct YOLO escalation on surface scenes (`underwater`/`sonar` bypass; unknown mask is allowed) |
| `YOLO_DROWNING_MIN_RISK_SCORE` | `0.20` | minimum temporal risk-model score needed for direct YOLO escalation on surface scenes (underwater/sonar bypass) |
| `YOLO_DROWNING_EMA_ALPHA` | `0.50` | per-track EMA smoothing factor for the YOLO drowning score; damps single-frame spikes |
| `YOLO_DROWNING_EXIT_CONF` | `0.20` | hysteresis exit threshold: an active direct-YOLO `DROWNING` stays until the smoothed score drops below this |
| `SWIMMING_TRACK_OVERRIDE` | `1` | track-level observe-then-decide: keep the model's `DROWNING`/`DISTRESS` judgement while observing a track without alerting yet; confirm swimmer only after a camera-compensated location change, otherwise let the deferred drowning alert fire; acute distress cues still win |
| `SWIMMING_MOVE_MIN_BODY_LENGTHS` | `1.0` | camera-compensated start-to-current displacement (in body lengths) that confirms the tracked person moved to another location (swimmer) |
| `SWIMMING_MOVE_MIN_OBSERVATIONS` | `2` | minimum track observations before location movement can confirm a swimmer |
| `SWIMMING_OBSERVE_SECONDS` | `1.5` | observation window before a track with no location change is judged stationary and its deferred drowning/distress alert is allowed |
| `SWIMMING_OBSERVE_MIN_OBSERVATIONS` | `3` | minimum track observations in the observation window |
| `SWIMMING_FORWARD_MIN_OBSERVATIONS` | `4` | minimum track observations in the forward-motion diagnostic window |
| `SWIMMING_FORWARD_MIN_NET_BODY_LENGTHS` | `0.75` | camera-compensated net displacement (in body lengths) for the forward-motion diagnostic |
| `SWIMMING_HORIZONTAL_MAX_ANGLE_DEG` | `40` | torso angle from horizontal (0 = horizontal) counted in the horizontal-posture diagnostic |
| `SWIMMING_HORIZONTAL_ASPECT_RATIO` | `1.35` | box width/height fallback threshold for the horizontal-posture diagnostic when pose is unavailable |
| `TRACKER` | `bytetrack` | person tracker backend: `bytetrack` (Kalman + global association, keeps one ID for the same person) or `custom` (legacy constant-velocity IoU/distance `PersonTracker`) |
| `BYTETRACK_HIGH_THRESH` | `0.10` | ByteTrack high-confidence association threshold (lowered from stock `0.25` for `best.pt`'s low person scores) |
| `BYTETRACK_LOW_THRESH` | `0.05` | ByteTrack low-confidence second-stage threshold |
| `BYTETRACK_NEW_TRACK_THRESH` | `0.10` | minimum score for a new ByteTrack track |
| `BYTETRACK_MATCH_THRESH` | `0.8` | ByteTrack association distance threshold |
| `BYTETRACK_TRACK_BUFFER` | `3` | sampled frames a lost track is kept for re-association (3 at 2 FPS = 1.5 s) |
| `BYTETRACK_FUSE_SCORE` | `0` | multiply association IoU by detector score (disabled so low-confidence person boxes can match) |
| `ALERT_CONFIRM_HITS` | `2` | consecutive confirmed `DISTRESS`/`DROWNING` observations required before a risk alert and snapshot are emitted |
| `DROWNING_PACKAGE_WEIGHT` | `0.35` | maximum contribution of the temporal behaviour cue; kept below `DISTRESS_ENTER` so motion/pose cues must corroborate it |
| `PLATFORM_BOX_CONFIRM_HITS` | `2` | consecutive frames a platform box must persist before it can suppress a person |
| `TUBE_MODEL_PATH` | `""` (disabled) | optional separate tube/flotation YOLO checkpoint; `TUBE_MODEL` is accepted as an alias. Empty disables the detector |
| `TUBE_CONF` | `0.25` | tube detector confidence threshold |
| `TUBE_IMGSZ` | `640` | tube detector inference image size |
| `TUBE_DEVICE` | auto | `cpu`, `0`, `cuda:0`, ... for the tube detector |
| `TUBE_CONFIRM_HITS` | `2` | consecutive frames a tube box must persist before it can be matched to a person |
| `TUBE_OVERLAP_HITS` | `2` | consecutive confirmed person observations overlapping a confirmed tube box before `on_tube` is true |
| `TUBE_MIN_OVERLAP` | `0.20` | minimum intersection-over-smaller-box overlap between a person and a confirmed tube box |
| `STREAM_SOURCE` | `""` | RTSP URL, video path or camera index |
| `MAX_UPLOAD_MB` | `500` | upload limit |
| `HOST` / `PORT` | `127.0.0.1` / `5000` | server bind |
| `FFMPEG_PATH` | auto | explicit ffmpeg binary |
| `AQUAGUARD_CONFIG` | `configs/pipeline.yaml` | alternate config file (e.g. `configs/cameras/pole.yaml` or `configs/cameras/shore.yaml`) |

Example: point the live dashboard at a beach camera:

```powershell
$env:STREAM_SOURCE = "rtsp://user:pass@192.168.1.20:554/stream1"
python app.py
```

> **Detector choice:** the default hybrid stack is `best.pt` for persons /
> drowning plus stock `models/dfine_s_coco.onnx` in platform-only mode for
> boats/surfboards (`dfine_platform_conf: 0.40`). `models/dfine_swimmer` has
> nominal `buoy`/`life_saving_appliances` classes, but on the bundled clips it
> emitted 44–257 false platform boxes per frame at 0.20 and suppressed genuine
> drownings; do not use it at 0.20 or treat it as validated. For the legacy
> COCO D-FINE + YOLO person ensemble keep `models/dfine_s_coco.onnx` and set
> `dfine_platform_only: false`; that COCO model is well calibrated on
> beach/surface people (often `0.7`–`0.9`).

### Detector modes: hybrid default, YOLO-only, legacy ensemble

**Current default (`use_dfine: true`, `use_yolo: true`,
`dfine_platform_only: true`, `dfine_platform_conf: 0.40`,
`yolo_model: best.pt`, `onnx: models/dfine_s_coco.onnx`)** runs two detectors
per frame:

- **YOLO (`best.pt`)** runs on the raw colour frame (bypassing underwater
  dehazing/CLAHE, which can erase fine-tuned detections). `drowning` and
  `swimming` boxes are both normalised to person tracks for tracking and
  classification; `drowning` carries `drowning_score = confidence` and can
  escalate risk directly, while `swimming` has `drowning_score = 0`. The
  fixed (`detector.conf`) or distance-adaptive (`conf_far` / `conf`) person
  threshold is applied after YOLO detection. YOLO platform classes are also
  accepted by name if the checkpoint has them. Annotated boxes show the
  temporal risk level (`NORMAL` / `DISTRESS` / `DROWNING`) plus
  `YOLO:<label>` (for example `YOLO:swimming` or `YOLO:drowning`) and the
  CSV has `source`/`yolo_label` columns, so the detector label is visible
  separately from the risk judgement.
- **D-FINE (`models/dfine_s_coco.onnx`)** runs on the preprocessed frame in
  **platform-only** mode. Its person boxes are ignored; only platform classes
  (`boat` = COCO 8, `surfboard` = COCO 37, plus any custom `ship` / `tube` /
  `vessel` / `platform` / ... labels) become platform boxes above
  `dfine_platform_conf` (`0.40`).
- **Person on a platform** (YOLO person box overlapping a D-FINE platform box
  for `platform_box_confirm_hits: 2` consecutive frames, then overlapping the
  person for `geofence.platform_confirm_hits: 2` consecutive observations, or
  still inside `platform_grace_seconds`) has `DROWNING` / `DISTRESS`
  downgraded to `NORMAL`. Transient one-frame boxes do not suppress a
  swimmer. The suppression runs even when the geofence is disabled (shore
  profile) and is reflected in `on_platform`, `platform_suppressed` and
  `platform_reason`.
- **Optional tube/flotation detector (separate from platform suppression).**
  When `detector.tube_model_path` (or `TUBE_MODEL_PATH`) is set, that
  checkpoint runs on the raw frame at `tube_conf` / `tube_imgsz` and its
  class names are mapped with the aliases `flotation_device`, `swim_tube`,
  `floatie`, `floaty`, `swim ring`, `lifebuoy`, `pool float`, `inner tube`,
  `floating tube`, `inflatable`, `tube`, ... (empty path disables the whole
  path). Tube boxes are **not** added to platform/geofence exclusion and are
  **not** a blanket suppression: a box must persist for `tube_confirm_hits`
  consecutive frames, and a confirmed track must overlap a confirmed tube box
  (overlap >= `tube_min_overlap`) for `tube_overlap_hits` consecutive confirmed
  observations. Even then, `DROWNING` / `DISTRESS` is downgraded to `NORMAL`
  only for calm/upright posture with visible pose (>= 0.20), not head-below-hip
  or face-down, and with no active struggle/submersion/strike/slipping cue
  (`struggle`, `sinking`, `head_submerged`, `head_below`, `pose_lost`,
  `mouth_at_water`, `face_down`, `arm_*`, `submerge_resurface`,
  `movement_stop`, `balance_loss`, `sudden_movement`, `appearance_drowning`).
  Calm-float cues such as `inactivity`, `horizontal_no_progress`,
  `bobbing`, `learned_model` and `drowning_package` deliberately do not block
  suppression. Active distress or unsafe posture keeps the alert and records
  why tube suppression was skipped. Each result and detection CSV row carries
  `on_tube`, `tube_overlap` and `tube_suppressed`; annotated boxes show
  `| TUBE:calm` when suppressed.
  No tube checkpoint has been trained or validated in this repository yet, and
  no labelled close-range/overhead tube/child/sleeping-on-tube test set exists
  locally. Candidate public datasets inspected earlier (aerial SeaDronesSee,
  navigation-light IALA buoys) are not the right domain, so tube suppression
  has **no measured real-world false-alarm/suppression metric** until a
  dedicated checkpoint and labelled split are collected. Do not enable it with
  an unvalidated model.
- **Water** is still estimated heuristically by `WaterMaskEstimator`
  (`enable_water_mask: true`), independent of the detectors.

**YOLO-only (`use_dfine: false`, `use_yolo: true`, `yolo_model: best.pt`)**
runs `best.pt` alone on the raw frame. It has no platform detector because
`best.pt` only predicts `drowning` and `swimming`; passenger suppression is
inactive unless you supply a YOLO checkpoint that also has platform classes.

**Legacy D-FINE + YOLO person ensemble (`use_dfine: true`,
`dfine_platform_only: false`)** runs D-FINE-S and Ultralytics YOLO on each
preprocessed frame and merges the results:

- **Person boxes** are fused by agreement probability: pairs with IoU >= 0.50
  get `1 - (1 - s_dfine) * (1 - s_yolo)` and a confidence-weighted box;
  unmatched YOLO boxes are kept at `0.8x` their score (or `1.0x` for a custom
  `drowning` class). The merged boxes then pass the normal fixed
  (`detector.conf`) or distance-adaptive (`conf_far` / `conf` / ratios)
  threshold. Both members run at the low raw floor (`YOLO_CONF`, default
  `0.02`) before the merge.
- **Ships / boats / platforms** (`boat`, `ship`, `vessel`, `surfboard`,
  `jetski`, `kayak`, `raft`, `platform`, ...) are unioned from both detectors
  (NMS IoU 0.50) and used for geofence passenger exclusion and near-object
  context. YOLO classes are mapped by name, so custom checkpoints work.
- **YOLO drowning class**: a custom-trained YOLO checkpoint whose class names
  contain `drowning`, `struggling`, or `distress` is treated as a person box
  carrying a direct drowning score. The raw per-frame score is EMA-smoothed
  per track (`yolo_drowning_ema_alpha: 0.50`); it must reach
  `yolo_drowning_alert_conf` (default `0.30`) across
  `yolo_drowning_confirm_hits` (default `2`) confirmed observations, have
  water context (`yolo_drowning_min_water_ratio: 0.20`, bypassed for
  `underwater`/`sonar` or an unknown mask), and on surface scenes agree with
  the temporal risk model (`yolo_drowning_min_risk_score: 0.20`). Once
  escalated, hysteresis keeps `DROWNING` until the smoothed score drops
  below `yolo_drowning_exit_conf` (default `0.20`). The reason/cue is logged
  in results and CSV (`yolo_drowning_smoothed` and `alert_hits` fields are
  also included in each detection entry).
- **Track-level observe-then-decide**: a swimmer who looks like `drowning`
  frame-by-frame is tracked across the clip. While the track is still being
  observed (default `1.5 s`, at least `3` observations) and has not changed
  location, the model's `DROWNING`/`DISTRESS` judgement is kept, `risk_level`
  stays `DROWNING`/`DISTRESS`, and **no risk alert is emitted yet**
  (`alert_pending: true`, `movement_verdict: "observing"`). If the tracked
  person moves from one location to another — camera-compensated start-to-
  current displacement >= `1.0` box height — the track is latched as a
  `swimming`/`NORMAL` swimmer, false drowning escalation/alerts for that
  track are withdrawn, and acute distress cues (`inactivity`, `sinking`,
  `head_submerged`, `movement_stop`, `pose_lost`) can still take over. If the
  observation window ends with no location change (`movement_verdict:
  "stationary"`), the deferred `DROWNING`/`DISTRESS` alert fires; in batch
  video processing any still-pending alert for a non-moving track is emitted
  at the end of the clip. Forward-motion and horizontal-posture measurements
  remain in `swimming_evidence` as diagnostics, but do **not** clear a person
  who stays at one location. Results include `location_moved`,
  `movement_verdict`, `alert_pending`, `swimming_track`, `swimming_override`,
  `swimming_suppressed`, `swimming_evidence`, and `activity_label`;
  annotated boxes show `| OBSERVING` while deferred and `| SWIM:track` once
  confirmed. Disable with `swimming_track_override: false` /
  `SWIMMING_TRACK_OVERRIDE=0`.
- **Stock `yolo11s.pt` is COCO-pretrained only**: it has no `drowning` class,
  so it contributes person/boat/surfboard detections and fusion only. To let
  YOLO itself detect drowning, fine-tune it on the labelled `models/pose`
  data (`drowning` 783 train boxes, `swimming` 2721) with:

  ```powershell
  python tools/colab/prepare_yolo_drowning_dataset.py `
      --data-dir models/pose --out datasets/yolo_drowning
  python tools/colab/finetune_yolo_drowning.py `
      --data-dir models/pose --out datasets/yolo_drowning `
      --model yolo11s.pt --epochs 60 --imgsz 640 --batch 16
  # then use the trained checkpoint:
  $env:YOLO_MODEL = "runs/yolo_drowning/train/weights/best.pt"
  ```

  A drowning/swimming-only fine-tune keeps platform boxes from the D-FINE
  platform detector; add `boat`/`ship` classes to the training data if you
  want platform boxes from the YOLO member too. Ultralytics is AGPL-3.0
  licensed; review its license before redistribution.

### False-alarm and snapshot controls

The default configuration applies practical guards against single-frame and
off-water false alarms:

- **Direct YOLO escalation is gated.** The per-track `drowning` score is
  EMA-smoothed (`yolo_drowning_ema_alpha: 0.50`), must exceed
  `yolo_drowning_alert_conf` (`0.30`) for `yolo_drowning_confirm_hits` (`2`)
  confirmed observations, must have water context
  (`yolo_drowning_min_water_ratio: 0.20`; bypassed for `underwater`/`sonar`
  or unknown water mask), and on surface scenes must be corroborated by the
  temporal risk model (`yolo_drowning_min_risk_score: 0.20`). Hysteresis
  keeps an active escalation until the smoothed score falls below
  `yolo_drowning_exit_conf` (`0.20`).
- **Risk alerts require sustained confirmed evidence.** A `DISTRESS` /
  `DROWNING` alert and its snapshot require `alert_confirm_hits` (`2`)
  consecutive confirmed alert-worthy observations. Only confirmed
  observations advance alert transition state.
- **Platform suppression needs persistent boxes.** A platform box must be
  seen for `platform_box_confirm_hits` (`2`) consecutive frames and overlap a
  person for `geofence.platform_confirm_hits` (`2`) observations before that
  person is downgraded to `NORMAL`; one-frame stray boxes do not hide a
  swimmer. The grace-period exclusion still applies after confirmation.
- **Tube suppression is optional, guarded and non-blanket.** The separate tube
  detector is disabled unless `tube_model_path` is configured. Persistent tube
  boxes (`tube_confirm_hits: 2`) plus consecutive person overlap
  (`tube_overlap_hits: 2`, `tube_min_overlap: 0.20`) are required, and only
  calm/upright visible posture without active distress/face-down cues is
  suppressed; active distress on a tube still alerts. Skipped/suppressed
  decisions are recorded in reasons and CSV (`on_tube`, `tube_overlap`,
  `tube_suppressed`). This path has only synthetic regression tests so far,
  not a labelled tube benchmark.
- **Temporal behaviour must be corroborated.** `drowning_package_weight` is
  reduced from `0.70` to `0.35` (below `DISTRESS_ENTER = 0.36`), so the GRU
  cue alone cannot raise `DISTRESS`/`DROWNING`.

Measured unlabelled smoke tests on the bundled clips (not a labelled
false-alarm validation split; no precision/recall claim):

| Clip | Run | Measured result |
| --- | --- | --- |
| `test_images/shore/vecteezy_cartoon-character-drowning-in-ocean-waving-for-help_79019170.mp4` | New defaults | 10 sampled frames / 10 detections / 1 track; 1 confirmed `DROWNING`; 1 alert at `3.048s` (frame 192, confirmed 2-hit) with snapshot `*_alert_1_drowning_192.jpg` |
| `test_images/beach.mp4` (`--max-frames 160`) | Before controls (lowered YOLO thresholds, single-frame escalation) | 24 sampled frames / 139 detections / 13 tracks; 7 `DROWNING`, 2 `DISTRESS`, 4 `NORMAL`; 13 alerts including on-land tracks `#2`/`#15` and several temporal-cue-driven alerts |
| `test_images/beach.mp4` (`--max-frames 160`) | With controls | 24 sampled frames / 139 detections / 13 tracks; 0 `DROWNING`, 5 `DISTRESS`, 8 `NORMAL`; 5 alerts (all `DISTRESS`, one each for tracks `#1`, `#6`, `#7`, `#8`, `#17`). On-land tracks `#2` and `#15` stayed `NORMAL` with `water_ratio <= 0.023` even when raw YOLO drowning confidence reached `0.54`/`0.61` |

The beach results are still all `DISTRESS` alerts on busy footage and include
temporal-cue contributions; they are unlabelled smoke measurements, so
validate thresholds on your own labelled footage before relying on them. Tube
suppression was not benchmarked: no validated tube checkpoint or labelled
tube/child/sleeping-on-tube test split exists locally. Its unit/regression
tests are synthetic and make no real-world accuracy claim.

### Long-distance vs short-distance cameras

A wide/far camera produces small person boxes; their detector confidence is
naturally lower, so a high threshold drops real people. A close camera produces
large boxes; a lower threshold lets in large false objects (umbrellas, rocks,
boats). OceanGuard supports both fixed per-video thresholds and automatic
size-based thresholds.

**Automatic (default in `configs/pipeline.yaml`)** — one config handles both:

```yaml
detector:
  conf: 0.15          # near/large boxes (short-distance camera)
  distance_adaptive: true
  conf_far: 0.10      # far/small boxes (long-distance camera)
  far_box_ratio: 0.12 # box height / frame height below this = far
  near_box_ratio: 0.28# box height / frame height above this = near
```

Boxes between the two ratios get a linearly blended threshold. The detector is
run at a lower internal floor so small people are not discarded before this
per-box filter, then each person box must clear its own threshold.

**Fixed per-video thresholds** — pass `--conf` without `--conf-far`:

```powershell
# Long-distance camera: lower threshold to keep small swimmers
python video_processor.py long_distance.mp4 --conf 0.30 --no-distance-adaptive

# Short-distance camera: higher threshold to reject large false objects
python video_processor.py short_distance.mp4 --conf 0.55 --no-distance-adaptive
```

**Tune adaptive mode per video** — `--conf` is the near threshold:

```powershell
python video_processor.py long_distance.mp4  --conf 0.15 --conf-far 0.08
python video_processor.py short_distance.mp4 --conf 0.25 --conf-far 0.15
```

Environment equivalents:

```powershell
$env:DISTANCE_ADAPTIVE = "1"
$env:DFINE_CONF       = "0.15"   # near/large boxes
$env:DFINE_CONF_FAR   = "0.10"   # far/small boxes
$env:FAR_BOX_RATIO    = "0.12"
$env:NEAR_BOX_RATIO   = "0.28"
python app.py
```

The web dashboard uses the YAML/env configuration (automatic mode by default),
so one app instance handles both camera distances. For different settings per
camera, start separate instances with `AQUAGUARD_CONFIG` pointing at different
YAML files.

How to calibrate: run the long-distance clip once at a low fixed threshold
(e.g. `--conf 0.15 --no-distance-adaptive`), inspect the annotated output, then
raise `conf_far` until false objects disappear while swimmers remain. Do the
same for the short-distance clip with `conf` (start at `0.25`). The per-box
ratios default to `0.12`/`0.28`; raise them if your far camera still shows
large false objects.

### Camera profiles: pole (geofence) vs shore (drowning)

The two camera roles are separate profiles:

| | `configs/cameras/pole.yaml` | `configs/cameras/shore.yaml` |
|---|---|---|
| Job | Geofence crossing only | Drowning / distress risk |
| Detector | `best.pt` persons + `dfine_s_coco.onnx` platform-only, YOLO `conf 0.25`, flip TTA on D-FINE | `best.pt` persons + `dfine_s_coco.onnx` platform-only, YOLO adaptive far/near thresholds |
| Pose / behaviour | **Off** | **On** |
| Super-resolution | **Off** | **On** |
| Risk / drowning alerts | **Off** | **On** |
| Geofence | **On** — danger polygon (sample in `configs/geofence_pole.json`) | **Off** — drowning risk only |
| Crossing gate | **5 consecutive track hits** | Not used (geofence disabled) |

```powershell
# Pole camera: detect small people and emit geofence crossings only
python video_processor.py pole.mp4 --config configs/cameras/pole.yaml

# Shore camera: full pose + behaviour + SR drowning pipeline
python video_processor.py shore.mp4 --config configs/cameras/shore.yaml
```

The home page has **two separate upload cards**: *Sea Shore* and *Pole Camera*.
Drop a file into the matching card; the hidden form field sets the camera role
for that job. One running app keeps a cached pipeline per role, so shore and
pole videos can be analysed from the same page. The results page shows the
selected profile, and pole results replace the drowning cards with crossing /
breached-track / people-tracked statistics. The pole pipeline is loaded lazily
on the first pole upload.

For the pole camera, replace the sample danger polygon in
`configs/geofence_pole.json` with the real shoreline/water boundary. The sample
marks the top half of the frame as the forbidden water zone; it is only a
placeholder. The pole profile sets `require_in_water: false`, so people are
tracked on sand and at the waterline; a crossing is emitted only after five
consecutive hits, which suppresses single-frame flicker. When the app runs with
`AQUAGUARD_CONFIG=configs/cameras/pole.yaml`, the Live Stream geofence editor
saves to `configs/geofence_pole.json`. Shore videos ignore geofence entirely;
`configs/cameras/shore.yaml` and the default `configs/pipeline.yaml` both set
`geofence.enabled: false`.

The profiles use the same detector weights initially. If small-person recall on
the pole camera is still poor, fine-tune a person-only detector on pole frames
and point `detector.onnx` in `pole.yaml` at `models/pole_person.onnx`. Keep that
checkpoint separate from the shore detector.

To run both cameras as separate services instead (optional), start two app
instances with different configs and ports:

```powershell
$env:AQUAGUARD_CONFIG = "configs/cameras/pole.yaml";  $env:PORT = "5001"; python app.py
$env:AQUAGUARD_CONFIG = "configs/cameras/shore.yaml"; $env:PORT = "5002"; python app.py
```

### Box-focused super-resolution

When `detector.superres` is enabled, each **person crop** is upscaled and
sharpened before MediaPipe pose and the behaviour CNN see it. The detector
still runs on the full frame / tiles, so SR does **not** move boxes or change
detector confidence — it only gives small/distant people more pixels for the
downstream crop models.

| Setting | Default | Meaning |
| --- | --- | --- |
| `superres` | `true` | enable crop SR |
| `superres_model` | `models/superres/ESPCN_x2.pb` | ESPCN / EDSR / FSRCNN / LapSRN model |
| `superres_scale` | `2` | upscale factor |
| `superres_min_box` | `24` | skip crops smaller than this (px) |
| `superres_max_box` | `160` | skip crops larger than this (px) |
| `superres_max_side` | `640` | hard cap on the SR output side |
| `superres_sharpen` | `true` | unsharp mask after SR |
| `superres_clahe` | `false` | optional CLAHE on the SR crop |

The included ESPCN x2 model is ~86 KB. If it is missing, the pipeline falls
back to Lanczos upscale + unsharp so nothing breaks. To keep training crops
consistent with runtime:

```powershell
python tools/make_behavior_crops.py --dataset datasets/drowning_behavior `
  --out crops --sr
```

---

## Improving accuracy with your own data

### 1. Get a dataset

```powershell
python tools/download_datasets.py --list
python tools/download_datasets.py --figshare-underwater
```

The Figshare set is 5,613 underwater images (Swimming / Struggling / Drowning,
CC BY 4.0). Kaggle and Roboflow sources are also supported; API keys are read
from the environment.

To show a reviewer what data was used, generate a provenance + statistics +
sample-grid report (raw images stay out of git):

```powershell
python tools/dataset_report.py --dataset datasets/underwater_drowning --source figshare
```

This writes `docs/dataset_report.md`, `docs/dataset_stats.json` and
`docs/dataset_samples.jpg`. See `docs/DATASET.md` for sources and licensing.

### 2. Convert annotations to COCO and generate a D-FINE config

```powershell
python tools/prepare_dataset.py `
  --format yolo `
  --source datasets/underwater_drowning `
  --out datasets/drowning `
  --data-yaml datasets/underwater_drowning/data.yaml
```

This writes `datasets/drowning/` plus:

- `D-FINE/configs/dataset/drowning_detection.yml`
- `D-FINE/configs/dfine/custom/dfine_hgnetv2_s_drowning.yml`

By default all classes are merged into a single `person` class, which is what
the runtime needs. Use `--class-mode keep` to preserve source classes.

### 3. Fine-tune D-FINE (GPU strongly recommended)

```powershell
python tools/train_dfine.py `
  --config D-FINE/configs/dfine/custom/dfine_hgnetv2_s_drowning.yml `
  --tuning D-FINE/dfine_s_coco.pth `
  --epochs 60 --batch-size 16
```

Then export ONNX and use it:

```powershell
python tools/train_dfine.py `
  --config D-FINE/configs/dfine/custom/dfine_hgnetv2_s_drowning.yml `
  --resume output/dfine_hgnetv2_s_drowning/best.pth `
  --export

$env:DFINE_ONNX = "models\best_drowning.onnx"
python app.py
```

CPU fine-tuning is possible but impractical (hours per epoch). Use a CUDA GPU,
Colab or Kaggle. D-FINE's own dependencies are listed in
`D-FINE/requirements.txt`.

### 4. Calibrate the risk engine (optional)

The rule engine works out of the box. To blend in a learned model:

1. Run videos with `--dump-features`.
2. Fill the `label` column: `1` = drowning/struggling, `0` = safe.
   Leave rows blank to skip them.
3. Train:

```powershell
python tools/train_risk_model.py --features outputs/features/
```

The script groups rows by video+track, reports a grouped hold-out and grouped
cross-validation, and writes `models/risk_model.pkl`. `RiskEngine` loads it on
the next start and blends `0.6 × rules + 0.4 × model`.

If you have no labels yet, `--pseudo-labels` bootstraps from the rule engine's
own levels. That is self-distillation (it smooths the rules) and is a sanity
check, not a substitute for annotations.

### 5. Train the appearance classifier (optional)

The rule engine is the decision maker; a small CNN can add a *learned* cue
from cropped persons (Swimming vs Distress). This is not a replacement for the
temporal engine — a single frame is ambiguous — but it improves the
drowning/not-drowning signal.

```powershell
# 1. Convert the dataset keeping the behaviour classes.
python tools/prepare_dataset.py --format yolo `
  --source datasets/underwater_drowning `
  --out datasets/drowning_behavior `
  --data-yaml datasets/underwater_drowning/data.yaml `
  --class-mode keep

# 2. Crop each annotated person into safe/ and distress/ folders.
python tools/make_behavior_crops.py `
  --dataset datasets/drowning_behavior --out crops --max-per-class 1500

# 3. Train and export ONNX (+ sidecar JSON with class names).
python tools/train_behavior_classifier.py `
  --crops crops --epochs 20 --export models/behavior_clf.onnx
```

Then enable it in `configs/pipeline.yaml`:

```yaml
detector:
  use_behavior_model: true
  behavior_onnx: models/behavior_clf.onnx
  behavior_weight: 0.55     # max contribution of the appearance cue
  behavior_interval: 0.5    # classifier runs per track (seconds)
  behavior_min_box: 48      # skip crops smaller than this
```

The score enters `RiskEngine` as the `appearance_drowning` cue, below the
critical cues, and is still smoothed by the EMA + hysteresis. Disabled by
default, so existing behaviour is unchanged until you opt in.

`tools/colab_finetune.ipynb` runs the whole flow (download → prepare → crop →
train → export → save to Drive) on a free Colab GPU.

> A detector fine-tune and an appearance classifier are **two different
> models**. Detection stays with D-FINE; the classifier only judges the crop.

---

## Evaluation

Measured dataset statistics and detector accuracy on the local pose test split
are in [`docs/MODEL_REPORT.md`](docs/MODEL_REPORT.md) (raw JSON in
`docs/model_metrics_coco.json` and `docs/model_metrics_dfine_swimmer.json`).

Reproduce the detector accuracy numbers from `docs/MODEL_REPORT.md` on the
local pose test split (both ONNX files and fine-tuned `dfine_swimmer` dirs):

```powershell
python tools/evaluate_pose_models.py `
  --model models/dfine_s_coco.onnx --name coco `
  --out docs/model_metrics_coco.json

python tools/evaluate_pose_models.py `
  --model models/dfine_swimmer --name dfine_swimmer `
  --out docs/model_metrics_dfine_swimmer.json
```

Reports AP@0.5, AP@0.75, mAP@0.5:0.95, best F1, per-threshold
precision/recall/F1/accuracy, per-class recall, and CPU latency. Add
`--limit 10` for a quick run.

Detector (COCO JSON or YOLO-format labels):

```powershell
python tools/evaluate.py detector `
  --images datasets/drowning/images/val `
  --annotations datasets/drowning/annotations/instances_val.json `
  --onnx models/dfine_s_drowning.onnx `
  --conf-threshold 0.35
```

Reports precision, recall, F1, AP@0.5 and TP/FP/FN. Add `--export metrics.json`
to save the numbers.

Compare **D-FINE vs YOLO** on the same images and ground truth:

```powershell
python tools/compare_models.py `
  --images datasets/drowning/images/val `
  --annotations datasets/drowning/annotations/instances_val.json `
  --dfine models/dfine_s_coco.onnx `
  --yolo yolo11n.pt `
  --conf-threshold 0.35 `
  --out docs/model_comparison
```

Both models use the same matching code, IoU and confidence threshold. It
reports precision, recall, F1, accuracy (TP/(TP+FP+FN)), image accuracy,
AP@0.5 and mAP@0.5:0.95, and writes
`docs/model_comparison.{md,json,csv}`.

> "Accuracy" is not a standard detection metric; the table includes it for
> completeness alongside precision/recall/F1/AP. Compare models of similar
> size (e.g. D-FINE-S vs YOLO11s/m), not D-FINE-S vs YOLO11n.

Risk engine (labelled feature dumps):

```powershell
python tools/evaluate.py risk --features outputs/features/ --export risk.json
```

Reports per-track precision/recall/F1, frame-level metrics and mean/median
alert latency (time from first labelled positive frame to first DROWNING).

---

## Tests

```powershell
python -m unittest discover -s tests -v
```

Covers the risk-engine behaviours (swimmer, drowning, sunbather, underwater,
event de-duplication, reset), geofence geometry / water gating / boat
exclusion / hold-clear timing, water segmentation, sonar blob detection and
detection fusion.

---

## Scene handling

| Scene | Detection | Water handling | Pose |
| --- | --- | --- | --- |
| Beach / surface | D-FINE on enhanced frame | HSV water mask, per-person lower-body ratio | MediaPipe on largest in-water tracks |
| Underwater | D-FINE + dark-channel dehazing | forced `water_ratio = 1.0` | MediaPipe |
| Grayscale / low colour | D-FINE + sonar detector | unknown → generic cues only | MediaPipe when pose is found |
| Sonar / scan converter | sonar blob detector fused with D-FINE | forced `water_ratio = 1.0` | skipped for sonar boxes |

The preprocessor uses a bottom-band water check so aerial beach footage with a
blue sky is not mistaken for underwater footage.

---

## Performance notes

- `sample_fps=2` is the main speed knob; drowning unfolds over seconds.
- 1080p on CPU: roughly 1–2 s per analysed frame depending on tiling.
- 4K frames are tiled automatically; expect ~10–12 tiles per frame.
- `--batch-size` trades memory for throughput.
- Flip TTA roughly doubles inference cost.
- Pose runs only on the largest in-water tracks (`max_pose_tracks`, default 8).
- MediaPipe may print a harmless `TypeError: 'NoneType' object is not callable`
  at interpreter shutdown on Windows; processing is unaffected.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `D-FINE model not found` | Place the checkpoint at the configured `detector.onnx` path (default `models/dfine_s_coco.onnx`) or set `DFINE_ONNX` |
| `YOLO model not found` / `YOLO model could not be loaded` | Place `best.pt` in the project root, set `YOLO_MODEL` to a local checkpoint, or allow Ultralytics to download a bare checkpoint name |
| `ultralytics is required` | `pip install ultralytics` (listed in `requirements.txt`); YOLO is the default person detector |
| YOLO never reports `drowning` | `best.pt` is the fine-tuned drowning/swimming checkpoint; stock `yolo11s.pt` / `yolo26x.pt` are COCO-only. Train another with `tools/colab/prepare_yolo_drowning_dataset.py` + `tools/colab/finetune_yolo_drowning.py` and set `YOLO_MODEL` to its `best.pt` |
| No platform boxes / passenger suppression inactive | Confirm `use_dfine: true`, `dfine_platform_only: true`, and `detector.onnx` points at `models/dfine_s_coco.onnx` (COCO `boat`/`surfboard`). `best.pt` alone has no platform classes. Stock D-FINE has no literal ship/tube class; the optional `models/dfine_swimmer` has buoy/tube proxies but was measured to emit hundreds of false platform boxes at 0.20 |
| No ship / floating-tube detections | COCO `boat` covers boats/ships imperfectly; standard `yolo26x.pt` has the same COCO classes (`boat`, `surfboard`) and similarly lacks `ship`/`tube`. For dedicated ship classes fine-tune a checkpoint with explicit labels and use `DFINE_ONNX` or `YOLO_MODEL`; for flotation tubes train a small separate checkpoint with tube labels and set `detector.tube_model_path` / `TUBE_MODEL_PATH` (disabled by default; no validated tube checkpoint is shipped) |
| Tube detector fails to load | `tube_model_path` must point to an existing Ultralytics `.pt` checkpoint whose class names include tube/flotation aliases (`flotation_device`, `swim_tube`, `floatie`, `swim ring`, `tube`, ...). Leave `tube_model_path: ""` to disable the optional path |
| Calm person/child on tube still alerts, or tube fields are all false | The tube path is disabled by default; configure a trained tube checkpoint and check `on_tube` / `tube_overlap` / `tube_suppressed` in the detection CSV. Suppression intentionally requires persistent tube+person overlap, visible calm/upright posture, and no active distress or face-down cue; diagonal/low-visibility poses and active distress keep the alert. There is no real labelled tube benchmark yet |
| MediaPipe model error | Place `pose_landmarker_lite.task` in `models/` or set `POSE_MODEL` |
| Video has no audio | Expected: annotated output is video-only |
| H.264 encode fails | Install ffmpeg or set `FFMPEG_PATH`; mp4v fallback is automatic |
| Too many false alerts on land | Check `water_ratio` in the detection CSV; raise `IN_WATER_THRESHOLD` in `risk_engine.py` or fix water mask thresholds. Direct YOLO escalation on surface scenes is already gated by `yolo_drowning_min_water_ratio` (`0.20`) and risk-model corroboration. | If alerts persist on beach footage, verify camera-motion compensation is working (the pipeline estimates global panning/zooming motion via `cv2.phaseCorrelate` and subtracts it from track features). Set `AQUAGUARD_DEBUG=1` to dump per-track features CSV for inspection. |
| Too many risk alerts on busy footage | Require more sustained evidence: raise `alert_confirm_hits` (risk alert + snapshot), `yolo_drowning_confirm_hits` (direct YOLO escalation), and/or `alert_cooldown`. Lower `drowning_package_weight` if alerts are driven by the temporal behaviour cue alone. |
| False persons detected | Raise the YOLO person threshold (`conf` / `conf_far`, or `--conf`). In legacy D-FINE person mode, raise `detector.conf` / `DFINE_CONF` toward `0.65` with the COCO model, or ~`0.25` if using `models/dfine_swimmer` for people. |
| Two boxes on one close-up person | The person straddles a tile boundary and each tile returns a partial box. The shore detector's full-frame consolidation pass merges those fragments automatically. Raising confidence will not help because both fragments score >0.9; lower `tile_w`/`tile_h` or use a frame-sized tile only if you do not need small-person recall. |
| No persons detected | Lower the YOLO person threshold (`conf` / `conf_far`, or `DFINE_CONF` / `DFINE_CONF_FAR` only when the legacy D-FINE person path is active). If legacy mode uses `models/dfine_swimmer` for people, use ~`0.25`; never use `0.55`. |
| Missed small swimmers | Lower `conf_far` (YOLO adaptive mode) or `DFINE_CONF_FAR` (legacy), enable `detector.superres` (box-focused SR), increase `--tta`, raise input resolution/tiling, or fine-tune on in-water people. |
| Two cameras need different thresholds | Keep `distance_adaptive: true` (`conf` = near/short-distance, `conf_far` = far/long-distance), or run each video with a fixed `--conf` plus `--no-distance-adaptive`. |
| Pole camera misses small people | Raise `tile_w`/`tile_h` (1280 or 1536), enable `tta: true`, lower `conf` toward `0.20`, and check `sample_fps`. Fine-tune `models/pole_person.onnx` if recall is still poor. |
| Pole camera emits no crossing events | Confirm the danger polygon in `configs/geofence_pole.json`, and keep `crossing_confirm_hits: 5`, `hold_seconds: 0`, `min_track_age: 0`, `require_in_water: false`. A track must survive 5 consecutive frames. |
| Pole camera emits too many crossings | Raise `crossing_confirm_hits`, require a larger `min_box`/track age, raise `conf`, or make the danger polygon smaller. The sample polygon is only a placeholder. |
| Shore profile emits no drowning alerts | Check `camera_role: shore`, `classify_risk: true`, `drowning_alerts: true`, and `use_drowning_package: true` in `configs/cameras/shore.yaml`. Remember that risk alerts now need `alert_confirm_hits` (`2`) consecutive confirmed `DISTRESS`/`DROWNING` observations, and direct YOLO escalation additionally needs `yolo_drowning_confirm_hits` (`2`). |
| Shore video still shows geofence alerts | Use the **Sea Shore** upload card and keep `geofence.enabled: false` in `configs/cameras/shore.yaml` / `configs/pipeline.yaml`. Geofence crossings belong to the pole profile. |
| Slow 4K processing | Lower `--sample-fps`, reduce `--batch-size` if RAM-bound, process 1080p proxies |

---

## Project layout

```
app.py                      Flask app, jobs, live stream
config.py                   YAML + env configuration
detection_pipeline.py       detector + tracker + pose scheduling + fusion
drowning_classifier.py      MediaPipe pose features + classifier wrapper
risk_engine.py              temporal risk scoring
geofence.py                 safe/danger polygons, boat exclusion, rip-current alerts
behavior_classifier.py      optional ONNX crop classifier (Swimming vs Distress)
water_mask.py               water segmentation / in-water ratio
sonar_detector.py           classical sonar blobs + fusion
underwater_preprocessor.py  scene detection and enhancement
video_processor.py          end-to-end video/image processing + CLI
configs/pipeline.yaml       runtime configuration
configs/geofence.json       geofence polygons/settings for the current camera
configs/camera_locations.json  persistent shore/pole camera coordinates
models/                     ONNX, pose and optional risk models
templates/, static/         dashboard UI
tools/download_datasets.py  dataset downloaders
tools/prepare_dataset.py    YOLO/VOC/COCO -> COCO + D-FINE configs
tools/make_behavior_crops.py       crop persons into safe/distress folders
tools/train_behavior_classifier.py train + export the appearance CNN
tools/colab_finetune.ipynb         end-to-end Colab training notebook
tools/dataset_report.py     provenance + stats + sample grid for reviewers
tools/compare_models.py     D-FINE vs YOLO metrics on the same data
docs/DATASET.md             dataset sources, licensing, reproduction
tools/train_dfine.py        D-FINE training / export launcher
tools/train_risk_model.py   learned risk calibration
tools/evaluate.py           detector and risk metrics
tests/                      unit tests
```

Legacy scripts (`long_range_detection_fixed.py`, `tiled_video_detection*.py`,
`video_detection_sampled.py`, `person_detection.py`, `mediapipe_pose_test.py`)
are kept for reference and are not used by the app.

---

## Limitations and safety

This is a decision-support tool, not a replacement for lifeguards. It can miss
drowning (occlusion, poor visibility, unusual behaviour), and it can produce
false alarms (splashing, playing, unusual camera angles). Always combine it
with human supervision, and validate on footage from your own camera before
relying on it operationally.
