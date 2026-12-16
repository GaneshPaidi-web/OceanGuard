"""
tools/train_behavior_classifier.py
==================================
Train a small image classifier on cropped persons (Swimming vs Distress) and
export it to ONNX for the runtime ``behavior_classifier.BehaviorClassifier``.

The crops are produced by ``tools/make_behavior_crops.py``::

    crops/train/safe/*.jpg
    crops/train/distress/*.jpg
    crops/val/safe/*.jpg
    crops/val/distress/*.jpg

Example
-------
    python tools/train_behavior_classifier.py \
        --crops crops --epochs 20 --batch-size 32 \
        --export models/behavior_clf.onnx

Runs on CPU, but a GPU is much faster.  The exported model emits a probability
vector (softmax is applied inside the graph) and is accompanied by a sidecar
``models/behavior_clf.json`` describing the classes.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def log(message: str):
    print(f"[behavior] {message}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crops", default="crops", help="Crop root (train/ + val/)")
    parser.add_argument("--model", default="mobilenet_v3_small",
                        choices=["mobilenet_v3_small", "resnet18", "efficientnet_b0"])
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--val-split", type=float, default=0.15,
                        help="Used only when no val/ folder exists")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="cuda / cpu / auto")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--checkpoint", default="models/behavior_clf.pt")
    parser.add_argument("--export", default="models/behavior_clf.onnx")
    parser.add_argument("--patience", type=int, default=6,
                        help="Early-stop after N epochs without val improvement")
    return parser.parse_args(argv)


def build_transforms(size: int):
    from torchvision import transforms

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, val_tf


def build_model(name: str, num_classes: int, pretrained: bool):
    from torch import nn
    from torchvision import models

    weights = "DEFAULT" if pretrained else None
    if name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    elif name == "resnet18":
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    else:  # pragma: no cover - argparse restricts choices
        raise SystemExit(f"Unknown model: {name}")
    return model


def distress_indices(class_names: List[str]) -> List[int]:
    names = [n.lower() for n in class_names]
    indices = [
        i for i, name in enumerate(names)
        if any(k in name for k in ("distress", "drown", "struggl", "danger"))
    ]
    if indices:
        return indices
    return [len(class_names) - 1] if class_names else [1]


def evaluate(model, loader, device, distress_idx: List[int]) -> Tuple[float, float, float, float]:
    import torch

    model.eval()
    correct = 0
    total = 0
    tp = fp = fn = 0

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            predictions = probs.argmax(dim=1)
            correct += int((predictions == targets).sum().item())
            total += int(targets.numel())

            distress_mask = torch.zeros_like(probs, dtype=torch.bool)
            for index in distress_idx:
                distress_mask[:, index] = True
            predicted_distress = distress_mask.gather(1, predictions[:, None]).squeeze(1)
            actual_distress = distress_mask.gather(1, targets[:, None]).squeeze(1)
            tp += int((predicted_distress & actual_distress).sum().item())
            fp += int((predicted_distress & ~actual_distress).sum().item())
            fn += int((~predicted_distress & actual_distress).sum().item())

    accuracy = correct / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return accuracy, precision, recall, f1


def export_onnx(model, size: int, export_path: Path, class_names: List[str], distress_idx: List[int]):
    import torch
    from torch import nn

    export_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = nn.Sequential(model.cpu().eval(), nn.Softmax(dim=1))
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(
        wrapper,
        dummy,
        str(export_path),
        input_names=["input"],
        output_names=["probabilities"],
        dynamic_axes={"input": {0: "batch"}, "probabilities": {0: "batch"}},
        opset_version=17,
    )
    sidecar = export_path.with_suffix(".json")
    sidecar.write_text(json.dumps({
        "input_size": size,
        "class_names": class_names,
        "distress_indices": distress_idx,
        "model": "behavior_clf",
    }, indent=2), encoding="utf-8")
    log(f"Exported ONNX: {export_path}")
    log(f"Wrote sidecar: {sidecar}")


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Subset
        from torchvision import datasets
    except ImportError as exc:
        raise SystemExit(
            f"PyTorch/torchvision required: {exc}\n"
            "Install with: pip install torch torchvision"
        )

    crops = Path(args.crops)
    if not crops.is_absolute():
        crops = PROJECT_ROOT / crops
    train_dir = crops / "train"
    val_dir = crops / "val"
    if not train_dir.is_dir():
        raise SystemExit(f"Training crops not found: {train_dir}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    log(f"Device: {device}")

    train_tf, val_tf = build_transforms(args.size)
    base_train = datasets.ImageFolder(str(train_dir), transform=train_tf)
    class_names = list(base_train.classes)
    log(f"Classes: {class_names}")

    if val_dir.is_dir() and any(val_dir.iterdir()):
        base_val = datasets.ImageFolder(str(val_dir), transform=val_tf)
        if base_val.classes != class_names:
            raise SystemExit(
                f"Train/val classes differ: {class_names} vs {base_val.classes}"
            )
        train_ds = base_train
        val_ds = base_val
    else:
        log("No val/ folder — splitting train into train/val.")
        indices = list(range(len(base_train)))
        random.shuffle(indices)
        cut = max(1, int(len(indices) * args.val_split))
        val_indices = indices[:cut]
        train_indices = indices[cut:] or indices[:1]
        train_ds = Subset(base_train, train_indices)
        val_ds = Subset(
            datasets.ImageFolder(str(train_dir), transform=val_tf),
            val_indices,
        )

    num_classes = len(class_names)
    distress_idx = distress_indices(class_names)
    log(f"Distress indices: {distress_idx}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device == "cuda"),
    )

    counts = [0] * num_classes
    for _, label in train_ds:
        counts[int(label)] += 1
    log(f"Train counts: {dict(zip(class_names, counts))}")
    total = sum(counts) or 1
    weights = [
        total / (num_classes * count) if count else 0.0
        for count in counts
    ]
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    model = build_model(args.model, num_classes, not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_f1 = -1.0
    best_state = None
    stale = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = criterion(logits, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item()) * targets.numel()
            seen += int(targets.numel())

        scheduler.step()
        accuracy, precision, recall, f1 = evaluate(
            model, val_loader, device, distress_idx
        )
        log(
            f"epoch {epoch:02d}/{args.epochs} "
            f"loss={running_loss / max(1, seen):.4f} "
            f"val_acc={accuracy:.3f} P={precision:.3f} "
            f"R={recall:.3f} F1={f1:.3f}"
        )

        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                log(f"Early stop at epoch {epoch} (best F1={best_f1:.3f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    log(f"Best val F1 (distress): {best_f1:.3f}")

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = PROJECT_ROOT / checkpoint
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": args.model,
        "class_names": class_names,
        "distress_indices": distress_idx,
        "input_size": args.size,
        "state_dict": model.state_dict(),
    }, checkpoint)
    log(f"Saved checkpoint: {checkpoint}")

    if args.export:
        export = Path(args.export)
        if not export.is_absolute():
            export = PROJECT_ROOT / export
        export_onnx(model, args.size, export, class_names, distress_idx)

    return 0


if __name__ == "__main__":
    sys.exit(main())
