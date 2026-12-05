"""Safe-path remote-sensing adaptation: ResNet-18 multi-label BigEarthNet trainer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from training.prepare_subset import MultispectralNPZDataset, generate_synthetic_npz


def build_resnet18(
    n_bands: int = 5,
    n_classes: int = 19,
    pretrained: bool = True,
) -> nn.Module:
    """Create a ResNet-18 adapted for N-band multispectral inputs and multi-label output."""
    weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
    model = torchvision.models.resnet18(weights=weights)
    model.conv1 = nn.Conv2d(n_bands, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float]:
    """Run one training or evaluation epoch and return (loss, micro_f1, macro_f1)."""
    is_train = optimizer is not None
    model.train(is_train)
    ys, ps = [], []
    total_loss = 0.0

    for batch in loader:
        x = batch[0].to(device)
        y = batch[-1].float().to(device)
        with torch.set_grad_enabled(is_train):
            logits = model(x)
            loss = loss_fn(logits, y)
            if is_train and optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        total_loss += float(loss.item())
        ys.append(y.detach().cpu())
        ps.append((torch.sigmoid(logits).detach() > 0.5).cpu())

    y_np = torch.cat(ys, dim=0).numpy()
    p_np = torch.cat(ps, dim=0).numpy()
    micro = float(f1_score(y_np, p_np, average="micro", zero_division=0))
    macro = float(f1_score(y_np, p_np, average="macro", zero_division=0))
    return total_loss / max(len(loader), 1), micro, macro


def train_and_evaluate(
    npz_path: str | Path,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    n_bands: int = 5,
    n_classes: int = 19,
    checkpoint_out: str | Path = "checkpoints/resnet18_bigearthnet.pt",
    pretrained: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate unadapted baseline, fine-tune ResNet-18, and compare test F1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = MultispectralNPZDataset(npz_path, split="train")
    val_ds = MultispectralNPZDataset(npz_path, split="val")
    test_ds = MultispectralNPZDataset(npz_path, split="test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    loss_fn = nn.BCEWithLogitsLoss()

    # Unadapted baseline (ImageNet backbone with replaced conv1/fc, zero RS adaptation).
    model = build_resnet18(n_bands=n_bands, n_classes=n_classes, pretrained=pretrained).to(device)
    _, base_micro, base_macro = run_epoch(model, test_loader, loss_fn, device, optimizer=None)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val_micro = -1.0
    ckpt_path = Path(checkpoint_out)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        tr_loss, tr_micro, _ = run_epoch(model, train_loader, loss_fn, device, optimizer=optimizer)
        va_loss, va_micro, va_macro = run_epoch(model, val_loader, loss_fn, device, optimizer=None)
        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={tr_loss:.4f} "
            f"train_micro={tr_micro:.3f} | val_loss={va_loss:.4f} "
            f"val_micro={va_micro:.3f} val_macro={va_macro:.3f}"
        )
        if va_micro >= best_val_micro:
            best_val_micro = va_micro
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    _, adapted_micro, adapted_macro = run_epoch(model, test_loader, loss_fn, device, optimizer=None)

    metrics = {
        "device": str(device),
        "epochs": epochs,
        "seed": seed,
        "baseline_test_micro_f1": round(base_micro, 4),
        "baseline_test_macro_f1": round(base_macro, 4),
        "adapted_test_micro_f1": round(adapted_micro, 4),
        "adapted_test_macro_f1": round(adapted_macro, 4),
        "checkpoint": str(ckpt_path),
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ResNet-18 on BigEarthNet subset.")
    parser.add_argument("--data", type=str, default="data/bigearthnet_smoke.npz")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--out", type=str, default="checkpoints/resnet18_bigearthnet.pt")
    parser.add_argument("--metrics-out", type=str, default="eval/cnn_metrics.json")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"{data_path} not found; generating synthetic smoke dataset for verification...")
        generate_synthetic_npz(data_path)

    metrics = train_and_evaluate(
        npz_path=data_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_out=args.out,
        pretrained=not args.no_pretrained,
    )
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("CNN Adaptation Results:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
