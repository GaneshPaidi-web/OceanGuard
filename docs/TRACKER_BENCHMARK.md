# Tracker Benchmark: Custom vs ByteTrack vs BoT-SORT

This benchmark compares OceanGuard's custom `PersonTracker` with Ultralytics'
ByteTrack and BoT-SORT using **identical `best.pt` detections** on 9
representative shore and pole clips (519 detections total). The raw results
are in `outputs/tracker_benchmark.json` (regenerate with the command below;
the `outputs/` directory is not required for the application).

## How it was run

```powershell
python tools/benchmark_trackers.py
# or a subset:
python tools/benchmark_trackers.py --clips test_images/beach.mp4 --role shore
```

- Sampling: 2 FPS (pipeline default), CPU, `best.pt` (`yolo_conf=0.02`,
  `imgsz=640`), filtering thresholds taken from each role's camera profile
  (`configs/cameras/shore.yaml` = distance-adaptive; `configs/cameras/pole.yaml`
  = fixed `conf`).
- Ultralytics trackers use their packaged `bytetrack.yaml` / `botsort.yaml`
  configs. `*_default` uses the shipped defaults; `*_adapted` lowers
  `track_high_thresh`/`new_track_thresh` to 0.10, `track_low_thresh` to 0.05,
  `track_buffer` to 3, and disables `fuse_score` so low-confidence person
  detections (0.10–0.18) are accepted and matched.
- A detection is "covered" when the tracker outputs an ID for it. The custom
  tracker assigns an ID to every detection, so its coverage is 100% by design.

## Proxy metrics and caveats

There is **no human-labelled track ground truth** in this repository. Metrics
are measured against a pseudo-reference built from detection continuity:

- `adjacent` links: 1-1 matched detections in consecutive sampled frames with
  IoU >= 0.30.
- `short_gap` links: 1-1 matched detections separated by 1–3 empty sampled
  frames, with IoU >= 0.10 or centre distance <= max(40 px, 0.75 * box diagonal).
- `id_switches` counts pseudo-links where the two detections received
  different track IDs; `switch_rate` = switches / covered links.
- `short_track_ids_le2` counts output track IDs seen on at most 2 detections
  (fragmentation indicator); `distinct_track_ids` counts all IDs.
- `gap_sw` (short-gap re-association) is only measurable for trackers that
  produce IDs across gaps.

These are proxies, not ground-truth MOTA/IDF1. A missed detection link shows
up as `missing_id_links`, and default ByteTrack/BoT-SORT discard many
low-confidence detections, so their lower switch rates partly reflect lower
coverage rather than proven better identity preservation.

## Aggregate results (519 detections, 9 clips, 2 FPS)

| Tracker | Coverage | Covered dets | Distinct IDs | IDs with <=2 hits | Adjacent switches / covered links | Short-gap switches / covered links |
|---|---:|---:|---:|---:|---:|---:|
| custom | 1.000 | 519 | 90 | 33 | 25 / 259 (9.65%) | 0 / 11 |
| bytetrack_default | 0.243 | 126 | 18 | 6 | 1 / 96 (1.04%) | 0 / 0 |
| botsort_default | 0.262 | 136 | 25 | 11 | 0 / 95 (0.00%) | 0 / 0 |
| bytetrack_adapted | 0.642 | 333 | 47 | 16 | 12 / 220 (5.45%) | 0 / 11 |
| botsort_adapted | 0.763 | 396 | 59 | 13 | 13 / 228 (5.70%) | 0 / 10 |

Proxy link totals: 259 adjacent links, 11 short-gap re-association links.

## Per-clip measurements

Abbreviations: `cov` = coverage, `ids` = distinct track IDs, `s<=2` = IDs seen
on <=2 detections, `adj_sw` = adjacent-frame ID switches / covered links,
`gap_sw` = short-gap re-association ID switches / covered links.

### Shore clips (distance-adaptive thresholds)

| Clip (detections) | Tracker | cov | ids | s<=2 | adj_sw | gap_sw |
|---|---|---:|---:|---:|---:|---:|
| beach.mp4 (139) | custom | 1.00 | 20 | 7 | 7/95 | 0/0 |
| | bytetrack_default | 0.24 | 3 | 1 | 0/28 | 0/0 |
| | botsort_default | 0.21 | 3 | 1 | 0/25 | 0/0 |
| | bytetrack_adapted | 0.84 | 14 | 4 | 2/85 | 0/0 |
| | botsort_adapted | 0.85 | 15 | 5 | 2/87 | 0/0 |
| multi_person.mp4 (59) | custom | 1.00 | 10 | 3 | 3/42 | 0/0 |
| | bytetrack_default | 0.54 | 3 | 1 | 0/28 | 0/0 |
| | botsort_default | 0.54 | 3 | 1 | 0/27 | 0/0 |
| | bytetrack_adapted | 0.83 | 5 | 1 | 0/38 | 0/0 |
| | botsort_adapted | 0.86 | 5 | 0 | 0/39 | 0/0 |
| multi_person_test.mp4 (152) | custom | 1.00 | 42 | 20 | 1/20 | 0/0 |
| | bytetrack_default | 0.04 | 1 | 0 | 0/5 | 0/0 |
| | botsort_default | 0.14 | 7 | 3 | 0/5 | 0/0 |
| | bytetrack_adapted | 0.18 | 11 | 8 | 0/10 | 0/0 |
| | botsort_adapted | 0.57 | 22 | 5 | 3/14 | 0/0 |
| gemini-omni-1.1-flash_a_CAMERA_AND_SUBJECT_P.mp4 (44) | custom | 1.00 | 4 | 0 | 3/22 | 0/0 |
| | bytetrack_default | 0.34 | 4 | 1 | 1/6 | 0/0 |
| | botsort_default | 0.30 | 5 | 3 | 0/5 | 0/0 |
| | bytetrack_adapted | 0.75 | 5 | 1 | 1/18 | 0/0 |
| | botsort_adapted | 0.77 | 5 | 1 | 2/18 | 0/0 |
| minimax-h3_b_CAMERA_AND_SUBJECT_P.mp4 (61) | custom | 1.00 | 9 | 2 | 10/32 | 0/0 |
| | bytetrack_default | 0.11 | 3 | 2 | 0/2 | 0/0 |
| | botsort_default | 0.11 | 3 | 2 | 0/4 | 0/0 |
| | bytetrack_adapted | 0.70 | 7 | 1 | 9/22 | 0/0 |
| | botsort_adapted | 0.72 | 6 | 1 | 6/24 | 0/0 |
| vecteezy_cartoon-character-drowning-in-ocean-waving-for-help_79019170.mp4 (10) | custom | 1.00 | 1 | 0 | 0/9 | 0/0 |
| | bytetrack_default | 0.50 | 1 | 0 | 0/4 | 0/0 |
| | botsort_default | 0.70 | 1 | 0 | 0/6 | 0/0 |
| | bytetrack_adapted | 1.00 | 1 | 0 | 0/9 | 0/0 |
| | botsort_adapted | 1.00 | 1 | 0 | 0/9 | 0/0 |

### Pole clips (fixed `conf` threshold)

| Clip (detections) | Tracker | cov | ids | s<=2 | adj_sw | gap_sw |
|---|---|---:|---:|---:|---:|---:|
| dreamina-seedance-2.0-720p_a_Generate_a_highly_re.mp4 (21) | custom | 1.00 | 1 | 0 | 0/13 | 0/7 |
| | bytetrack_default | 0.33 | 2 | 1 | 0/3 | 0/0 |
| | botsort_default | 0.24 | 2 | 1 | 0/3 | 0/0 |
| | bytetrack_adapted | 1.00 | 1 | 0 | 0/13 | 0/7 |
| | botsort_adapted | 1.00 | 1 | 0 | 0/13 | 0/7 |
| dreamina-seedance-2.6_a_Generate_a_highly_re.mp4 (21) | custom | 1.00 | 1 | 0 | 0/20 | 0/0 |
| | bytetrack_default | 1.00 | 1 | 0 | 0/20 | 0/0 |
| | botsort_default | 1.00 | 1 | 0 | 0/20 | 0/0 |
| | bytetrack_adapted | 1.00 | 1 | 0 | 0/20 | 0/0 |
| | botsort_adapted | 1.00 | 1 | 0 | 0/20 | 0/0 |
| minimax-h3-max_b_Generate_a_highly_re.mp4 (12) | custom | 1.00 | 2 | 1 | 1/6 | 0/4 |
| | bytetrack_default | 0.00 | 0 | 0 | 0/0 | 0/0 |
| | botsort_default | 0.00 | 0 | 0 | 0/0 | 0/0 |
| | bytetrack_adapted | 0.92 | 2 | 1 | 0/5 | 0/4 |
| | botsort_adapted | 0.83 | 3 | 1 | 0/4 | 0/3 |

## What the measurements show

1. **Default Ultralytics trackers are unusable with this detector's low
   confidence scores at 2 FPS.** Shipped ByteTrack/BoT-SORT configs drop
   74–76% of detections, and in the hardest pole clip
   (`minimax-h3-max_b`) cover 0% because all detections are lost below
   `track_high_thresh=0.25`.
2. **After adapting thresholds/buffer/fuse_score, BoT-SORT gives the best
   coverage (76.3%)** among the packet trackers, with ByteTrack at 64.2%.
   Both remain below the custom tracker's 100% coverage, especially on
   crowded/low-confidence shore clips (`multi_person_test`: 57% / 18%).
3. **On covered links, adapted BoT-SORT/ByteTrack break identity less often
   than the custom tracker** (5.7% / 5.5% vs 9.7% adjacent switches), and
   produce fewer short-lived IDs (13 / 16 vs 33). However, they still miss
   31–39 of 259 adjacent links entirely, which the proxy counts separately
   as missing rather than switches.
4. **The custom tracker re-associates all 11 short-gap links** across
   flicker/occlusion (11/11 covered, 0 switches). Adapted ByteTrack also
   covers all 11 with 0 switches; adapted BoT-SORT covers 10 with 0 switches.
5. **Single-person pole clips are already solved by all adapted trackers**
   (`dreamina-seedance-2.6`: identical 1 ID, 20/20 links). The remaining
   pole issue in `minimax-h3-max_b` is detector flicker/confirmation, not
   obviously tracker choice.

## Integration status

ByteTrack is now the **default runtime person tracker** (`tracker: bytetrack`
in `configs/pipeline.yaml` and both camera profiles), with the adapted
thresholds from the benchmark. The integrated `ByteTrackPersonTracker` wraps
Ultralytics `BYTETracker` with the existing confirmation/motion-feature state
and guarantees every pipeline detection gets an assignment:

- ByteTrack's newly created (not-yet-activated) tracklets are exposed
  immediately, so an ID is available from a person's first detection instead
  of waiting for a second frame.
- Any detection ByteTrack does not cover (for example a score below a
  custom high threshold) is matched against existing wrapper tracks with the
  legacy IoU/distance rule, or gets a fallback ID in a separate high range.
- The legacy constant-velocity tracker remains available with `tracker: custom`.

The benchmark's `bytetrack_adapted` row above measures only **activated**
ByteTrack output, so its 64.2% coverage is not the runtime wrapper's coverage;
the wrapper closes that gap. The proxy ID-switch comparison still has no
human-labelled track ground truth, so do not report it as MOTA/IDF1. Validate
end-to-end alert/crossing outcomes on labelled clips before tuning tracker
thresholds further. The supported tuning knobs are the `bytetrack_*` keys in
`configs/pipeline.yaml`; the legacy `PersonTracker` remains as the fallback
backend and for comparison.
