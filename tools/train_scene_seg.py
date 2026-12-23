"""Fine-tune an Ultralytics YOLO26 semantic-segmentation model on the 7-class
shore/pole scene dataset (Sea, Sand, Sky, Rocks, People, Boats, Foam).

The base checkpoint is ADE20K-pretrained (which already knows sea, sand, sky,
rock, person and boat/ship as distinct classes), so only the class head is
remapped and Foam is learned from the supplementary masks prepared by
``tools/prepare_scene_dataset.py``.

Requirements:
    * ``pip install ultralytics`` (already a project dependency)
    * a CUDA GPU is strongly recommended; CPU training is impractically slow
    * the dataset prepared by ``tools/prepare_scene_dataset.py``

Examples::

    python tools/train_scene_seg.py \
        --data datasets/scene7/scene7.yaml \
        --model yolo26s-sem-ade20k.pt \
        --epochs 100 --imgsz 640 --batch 16 --device 0

    # Resume / export an existing run
    python tools/train_scene_seg.py --data datasets/scene7/scene7.yaml \
        --resume runs/scene7/scene7_yolo26s/weights/last.pt --export-onnx

For Google Colab / Kaggle run the same command in a GPU runtime after
extracting ADE20K and foam masks into ``datasets/``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "scene7" / "scene7.yaml"
DEFAULT_ONNX = PROJECT_ROOT / "models" / "scene7_sem.onnx"


def log(message: str) -> None:
    print(f"[train-scene] {message}", flush=True)


def has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def find_best_weight(trainer_result, model) -> Optional[Path]:
    trainer = getattr(model, "trainer", None)
    candidates = []
    if trainer is not None:
        best = getattr(trainer, "best", None)
        if best:
            candidates.append(Path(best))
        save_dir = getattr(trainer, "save_dir", None)
        if save_dir:
            candidates.append(Path(save_dir) / "weights" / "best.pt")
    if trainer_result is not None:
        save_dir = getattr(trainer_result, "save_dir", None)
        if save_dir:
            candidates.append(Path(save_dir) / "weights" / "best.pt")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def export_onnx(
    checkpoint: Path,
    output: Path,
    imgsz: int,
    device: Optional[str] = None,
) -> Path:
    from ultralytics import YOLO

    log(f"Exporting ONNX from {checkpoint} ...")
    exported_model = YOLO(str(checkpoint))
    exported_path = exported_model.export(
        format="onnx",
        imgsz=imgsz,
        simplify=True,
        dynamic=False,
        device=device,
    )
    exported_path = Path(exported_path)
    if not exported_path.is_file():
        raise RuntimeError(f"ONNX export did not create a file: {exported_path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Copy the model and any external-data sidecars next to it.
    shutil.copy2(exported_path, output)
    for sidecar in exported_path.parent.glob(exported_path.name + ".*"):
        shutil.copy2(sidecar, output.parent / sidecar.name)
    log(f"ONNX model: {output}")
    return output


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune YOLO26-sem on the 7-class Sea/Sand/Sky/Rocks/People/"
            "Boats/Foam dataset."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Dataset YAML")
    parser.add_argument(
        "--model",
        default="yolo26s-sem-ade20k.pt",
        help="Base checkpoint (ADE20K-pretrained recommended)",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume from a checkpoint (e.g. weights/last.pt); skips training "
        "unless --train is also given",
    )
    parser.add_argument("--train", action="store_true",
                        help="Train even when --resume is supplied")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None,
                        help="cuda device index/id, e.g. 0; default auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", default=str(PROJECT_ROOT / "runs" / "scene7"))
    parser.add_argument("--name", default="scene7_yolo26s")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--onnx-output", default=str(DEFAULT_ONNX))
    parser.add_argument("--export-only", action="store_true",
                        help="With --resume: skip training and only export")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    data_path = Path(args.data)
    if not data_path.is_file():
        log(f"ERROR: dataset YAML not found: {data_path}")
        log("Run tools/prepare_scene_dataset.py first.")
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        log("ERROR: ultralytics is not installed (pip install ultralytics).")
        return 1

    device = args.device
    if device is None:
        device = "0" if has_cuda() else "cpu"
    if str(device).lower() == "cpu" and not args.export_only:
        log("WARNING: CUDA not available; CPU training is impractical for "
            "ADE20K-scale data. Use a GPU runtime (Colab/Kaggle).")
    else:
        log(f"CUDA available: {has_cuda()} | device={device}")

    best_checkpoint: Optional[Path] = None
    run_training = not args.export_only
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            log(f"ERROR: resume checkpoint not found: {resume_path}")
            return 1
        if args.train or not args.export_only:
            log(f"Resuming training from {resume_path}")
            model = YOLO(str(resume_path))
            model.train(
                data=str(data_path),
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=args.batch,
                device=device,
                workers=args.workers,
                project=args.project,
                name=args.name,
                seed=args.seed,
                exist_ok=True,
                resume=True,
            )
            best_checkpoint = find_best_weight(None, model) or resume_path
        else:
            best_checkpoint = resume_path
    elif run_training:
        if str(device).lower() == "cpu":
            log("Training on CPU requested; continuing (may be very slow).")
        model = YOLO(args.model)
        model.train(
            data=str(data_path),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            workers=args.workers,
            project=args.project,
            name=args.name,
            seed=args.seed,
            exist_ok=True,
        )
        best_checkpoint = find_best_weight(None, model)

    if args.export_onnx:
        if best_checkpoint is None or not best_checkpoint.is_file():
            log("ERROR: no trained checkpoint found for ONNX export.")
            return 1
        export_onnx(
            best_checkpoint,
            Path(args.onnx_output),
            args.imgsz,
            device=device if str(device).lower() != "cpu" else "cpu",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
