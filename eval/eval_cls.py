"""Evaluate classification checkpoints (CNN & FusionNet) and end-to-end query latency."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from satquery.agent.controller import run
from satquery.tools.fusion import FusionNet
from satquery.validator import infer_modalities, validate
from training.prepare_subset import MultispectralNPZDataset, generate_synthetic_npz
from training.train_cnn import build_resnet18, run_epoch
from training.train_fusion import _eval_or_train_single_or_fused


def evaluate_checkpoints(data_path: Path) -> dict[str, Any]:
    """Evaluate saved CNN and FusionNet checkpoints on the test split if present."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = MultispectralNPZDataset(data_path, split="test")
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    loss_fn = nn.BCEWithLogitsLoss()
    results: dict[str, Any] = {}

    cnn_ckpt = Path("checkpoints/resnet18_bigearthnet.pt")
    if cnn_ckpt.is_file():
        model = build_resnet18(n_bands=5, n_classes=19, pretrained=False).to(device)
        model.load_state_dict(torch.load(cnn_ckpt, map_location=device, weights_only=True))
        _, micro, macro = run_epoch(model, test_loader, loss_fn, device, optimizer=None)
        results["adapted_cnn"] = {"micro_f1": round(micro, 4), "macro_f1": round(macro, 4)}

    fusion_ckpt = Path("checkpoints/fusion_net.pt")
    if fusion_ckpt.is_file():
        f_model = FusionNet(n_opt=5, n_sar=2, n_classes=19, pretrained=False).to(device)
        f_model.load_state_dict(torch.load(fusion_ckpt, map_location=device, weights_only=True))
        _, micro, macro = _eval_or_train_single_or_fused(
            f_model, test_loader, loss_fn, device, mode="fused"
        )
        results["fusion_net"] = {"micro_f1": round(micro, 4), "macro_f1": round(macro, 4)}

    return results


def benchmark_latency(n_runs: int = 10) -> dict[str, Any]:
    """Measure end-to-end validation + routing + execution latency across sample tasks."""
    cases = [
        (["samples/single_scene.tif"], "Is there water in this scene?"),
        (["samples/single_scene.tif"], "Describe this satellite image."),
        (["samples/sentinel2_t1.tif", "samples/sentinel2_t2.tif"], "Has the built-up area increased?"),
        (["samples/sentinel2_t2.tif", "samples/sentinel1_sar.tif"], "Detect water using optical and SAR fusion."),
    ]
    latencies: list[float] = []
    for i in range(n_runs):
        paths, query = cases[i % len(cases)]
        t0 = time.perf_counter()
        ok, reasons, infos = validate(paths)
        modalities = infer_modalities(infos)
        run(query, paths, modalities, ok, reasons)
        latencies.append(time.perf_counter() - t0)

    return {
        "n_runs": n_runs,
        "mean_latency_s": round(sum(latencies) / len(latencies), 4),
        "max_latency_s": round(max(latencies), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate classification checkpoints & latency.")
    parser.add_argument("--data", type=str, default="data/bigearthnet_smoke.npz")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--out", type=str, default="eval/cls_and_speed_metrics.json")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        generate_synthetic_npz(data_path)

    report = {
        "checkpoints": evaluate_checkpoints(data_path),
        "speed": benchmark_latency(n_runs=args.runs),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Classification & Speed Evaluation:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
