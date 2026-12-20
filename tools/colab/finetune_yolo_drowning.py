"""Fine-tune an Ultralytics YOLO detector on the drowning/swimming dataset.

The stock COCO checkpoints (``yolo11s.pt`` etc.) have no ``drowning`` class.
This script fine-tunes one on the ``models/pose`` annotation set (or any COCO
folder with the same layout) and evaluates it on the held-out test split. The
resulting ``best.pt`` can be used directly by OceanGuard's required
D-FINE + YOLO ensemble::

    YOLO_MODEL=path/to/best.pt
    # or:
    python video_processor.py clip.mp4 --yolo path/to/best.pt

``detection_pipeline.py`` maps classes by name:

* ``drowning`` / ``struggling`` / ``distress`` -> person box with a direct
  drowning score (escalates risk when conf >= ``yolo_drowning_alert_conf``)
* ``swimming`` / ``person`` / ``swimmer`` -> normal person box
* ``boat`` / ``ship`` / ``platform`` / ``surfboard`` -> platform box used for
  geofence passenger exclusion

A model fine-tuned only on drowning/swimming still gets boat/ship/platform
boxes from the D-FINE-S member of the ensemble. To add platform classes to the
YOLO member too, include those classes in the training set.

Examples
--------
Local (CPU smoke test, 1 epoch)::

    python tools/colab/prepare_yolo_drowning_dataset.py \
        --data-dir models/pose --out datasets/yolo_drowning
    python tools/colab/finetune_yolo_drowning.py \
        --data-yaml datasets/yolo_drowning/dataset.yaml \
        --model yolo11s.pt --epochs 1 --imgsz 640 --batch 4 --device cpu

Colab (T4/L4/A100)::

    python tools/colab/finetune_yolo_drowning.py \
        --data-dir /content/pose --out /content/yolo_drowning \
        --model yolo11s.pt --epochs 60 --imgsz 640 --batch 16 \
        --project /content/drive/MyDrive/OceanGuard/runs \
        --name yolo_drowning

Ultralytics is AGPL-3.0 licensed; review its license before redistribution.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional


def _resolve_device(device: Optional[str]):
    """Return ``None`` (auto) or the requested Ultralytics device string."""
    if not device or str(device).strip().lower() == "auto":
        return None
    return str(device)


def _metrics_to_dict(metrics, names=None) -> dict:
    box = getattr(metrics, "box", None)
    out = {}
    for key in ("map", "map50", "map75", "mp", "mr"):
        value = getattr(box, key, None) if box is not None else None
        if value is not None:
            out[{"map": "mAP50-95", "map50": "mAP50", "map75": "mAP75",
                 "mp": "precision", "mr": "recall"}[key]] = round(float(value), 5)
    # Per-class mAP50-95 keyed by class name where names are available.
    maps = getattr(box, "maps", None) if box is not None else None
    if maps is not None:
        if isinstance(names, dict) and names:
            out["per_class_mAP50-95"] = {
                str(names.get(i, i)): round(float(v), 5)
                for i, v in enumerate(maps)
            }
        else:
            out["per_class_mAP50-95"] = [round(float(v), 5) for v in maps]
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune Ultralytics YOLO for drowning detection"
    )
    parser.add_argument(
        "--data-yaml", default=None,
        help="Existing Ultralytics dataset.yaml (skip conversion)",
    )
    parser.add_argument(
        "--data-dir", default="models/pose",
        help="COCO split folder used when --data-yaml is omitted",
    )
    parser.add_argument(
        "--out", default="datasets/yolo_drowning",
        help="Prepared YOLO dataset folder when --data-yaml is omitted",
    )
    parser.add_argument("--model", default="yolo11s.pt",
                        help="Base Ultralytics checkpoint or model yaml")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default=None,
                        help="auto | cpu | 0 | cuda:0 (default: auto)")
    parser.add_argument("--project", default="runs/yolo_drowning",
                        help="Ultralytics project/output root")
    parser.add_argument("--name", default="train", help="Run name")
    parser.add_argument("--patience", type=int, default=15,
                        help="Early-stopping patience in epochs (0 disables)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--lr0", type=float, default=None,
                        help="Initial learning rate (default: Ultralytics auto)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume the last run in the project/name folder")
    parser.add_argument("--weights", default=None,
                        help="Evaluate this checkpoint on the test split and exit")
    parser.add_argument("--eval-metrics-out", default=None,
                        help="Where to write test metrics JSON "
                             "(default: <run>/metrics_test.json)")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "ultralytics is not installed. Run: pip install ultralytics"
        ) from exc

    if args.data_yaml:
        data_yaml = Path(args.data_yaml)
        if not data_yaml.is_file():
            raise SystemExit(f"dataset.yaml not found: {data_yaml}")
    else:
        from prepare_yolo_drowning_dataset import prepare_dataset

        summary = prepare_dataset(Path(args.data_dir), Path(args.out))
        data_yaml = Path(summary["dataset_yaml"])

    device = _resolve_device(args.device)
    run_dir = Path(args.project) / args.name

    if args.weights:
        best_path = Path(args.weights)
        if not best_path.is_file():
            raise SystemExit(f"Checkpoint not found: {best_path}")
    else:
        model = YOLO(args.model)
        train_kwargs = {
            "data": str(data_yaml),
            "epochs": int(args.epochs),
            "imgsz": int(args.imgsz),
            "batch": int(args.batch),
            "workers": int(args.workers),
            "project": str(args.project),
            "name": args.name,
            "exist_ok": True,
            "patience": int(args.patience),
            "seed": int(args.seed),
            "optimizer": args.optimizer,
            "resume": bool(args.resume),
        }
        if device is not None:
            train_kwargs["device"] = device
        if args.lr0 is not None:
            train_kwargs["lr0"] = float(args.lr0)
        results = model.train(**train_kwargs)
        trainer = getattr(model, "trainer", None)
        best_candidate = getattr(trainer, "best", None)
        best_path = Path(best_candidate) if best_candidate else (
            run_dir / "weights" / "best.pt"
        )
        save_dir = getattr(trainer, "save_dir", run_dir)
        run_dir = Path(save_dir) if save_dir else run_dir
        print(f"[finetune_yolo] training finished ({type(results).__name__})")

    if not best_path.is_file():
        raise SystemExit(f"Trained best checkpoint not found: {best_path}")

    # Evaluate the best checkpoint on the held-out test split. Only measured
    # numbers are written to the metrics JSON.
    best_model = YOLO(str(best_path))
    eval_kwargs = {
        "data": str(data_yaml),
        "split": "test",
        "imgsz": int(args.imgsz),
    }
    if device is not None:
        eval_kwargs["device"] = device
    metrics = best_model.val(**eval_kwargs)
    model_names = getattr(best_model, "names", None)
    if isinstance(model_names, (list, tuple)):
        model_names = {i: str(v) for i, v in enumerate(model_names)}
    metrics_dict = _metrics_to_dict(metrics, model_names)
    metrics_dict["model_classes"] = (
        {str(k): str(v) for k, v in dict(model_names).items()}
        if model_names else {}
    )
    metrics_dict["checkpoint"] = str(best_path)
    metrics_dict["data_yaml"] = str(data_yaml)
    metrics_dict["split"] = "test"
    metrics_path = (
        Path(args.eval_metrics_out)
        if args.eval_metrics_out
        else run_dir / "metrics_test.json"
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_dict, indent=2), encoding="utf-8")

    print(f"[finetune_yolo] best checkpoint: {best_path}")
    print(f"[finetune_yolo] test metrics: {metrics_dict}")
    print(f"[finetune_yolo] wrote {metrics_path}")
    print(
        "[finetune_yolo] Use in OceanGuard with: "
        f"YOLO_MODEL={best_path}  (or --yolo {best_path})"
    )


if __name__ == "__main__":
    main()
