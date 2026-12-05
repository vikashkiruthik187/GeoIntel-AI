"""Learned late-fusion trainer: optical-only vs SAR-only vs FusionNet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from satquery.tools.fusion import FusionNet
from training.prepare_subset import MultispectralNPZDataset, generate_synthetic_npz
from training.train_cnn import build_resnet18


def _eval_or_train_single_or_fused(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    mode: str,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    ys, ps = [], []
    total_loss = 0.0

    for opt_x, sar_x, y in loader:
        opt_x = opt_x.to(device)
        sar_x = sar_x.to(device)
        y = y.float().to(device)

        with torch.set_grad_enabled(is_train):
            if mode == "optical":
                logits = model(opt_x)
            elif mode == "sar":
                logits = model(sar_x)
            else:
                logits = model(opt_x, sar_x)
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
    return (
        total_loss / max(len(loader), 1),
        float(f1_score(y_np, p_np, average="micro", zero_division=0)),
        float(f1_score(y_np, p_np, average="macro", zero_division=0)),
    )


def _train_variant(
    model: nn.Module,
    mode: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    ckpt_path: Path,
) -> dict[str, float]:
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val = -1.0
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for _ in range(1, epochs + 1):
        _eval_or_train_single_or_fused(model, train_loader, loss_fn, device, mode, optimizer=opt)
        _, va_micro, _ = _eval_or_train_single_or_fused(model, val_loader, loss_fn, device, mode)
        if va_micro >= best_val:
            best_val = va_micro
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    _, te_micro, te_macro = _eval_or_train_single_or_fused(
        model, test_loader, loss_fn, device, mode
    )
    return {"micro_f1": round(te_micro, 4), "macro_f1": round(te_macro, 4)}


def train_fusion_benchmark(
    npz_path: str | Path,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 1e-3,
    pretrained: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Train optical-only, SAR-only, and FusionNet classifiers and compare test F1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(MultispectralNPZDataset(npz_path, "train"), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(MultispectralNPZDataset(npz_path, "val"), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(MultispectralNPZDataset(npz_path, "test"), batch_size=batch_size, shuffle=False)

    opt_model = build_resnet18(n_bands=5, n_classes=19, pretrained=pretrained).to(device)
    sar_model = build_resnet18(n_bands=2, n_classes=19, pretrained=pretrained).to(device)
    fused_model = FusionNet(n_opt=5, n_sar=2, n_classes=19, pretrained=pretrained).to(device)

    opt_res = _train_variant(
        opt_model, "optical", train_loader, val_loader, test_loader,
        device, epochs, lr, Path("checkpoints/fusion_opt_only.pt"),
    )
    sar_res = _train_variant(
        sar_model, "sar", train_loader, val_loader, test_loader,
        device, epochs, lr, Path("checkpoints/fusion_sar_only.pt"),
    )
    fused_res = _train_variant(
        fused_model, "fused", train_loader, val_loader, test_loader,
        device, epochs, lr, Path("checkpoints/fusion_net.pt"),
    )

    return {
        "device": str(device),
        "epochs": epochs,
        "seed": seed,
        "optical_only": opt_res,
        "sar_only": sar_res,
        "fused": fused_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train optical-only vs SAR-only vs FusionNet.")
    parser.add_argument("--data", type=str, default="data/bigearthnet_smoke.npz")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--metrics-out", type=str, default="eval/fusion_metrics.json")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        generate_synthetic_npz(data_path)

    metrics = train_fusion_benchmark(
        npz_path=data_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        pretrained=not args.no_pretrained,
    )
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Fusion Benchmark Results:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
