"""Reproducible dataset subset builder and PyTorch Dataset for BigEarthNet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

BIGEARTHNET_19_CLASSES = [
    "Urban fabric",
    "Industrial or commercial units",
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub",
    "Beaches, dunes, sands",
    "Inland wetlands",
    "Coastal wetlands",
    "Inland waters",
    "Marine waters",
]


class MultispectralNPZDataset(Dataset):
    """PyTorch Dataset backed by a BigEarthNet-style .npz archive."""

    def __init__(self, npz_path: str | Path, split: str = "train") -> None:
        data = np.load(npz_path)
        self.x_opt = data[f"{split}_opt"].astype(np.float32)
        self.x_sar = data[f"{split}_sar"].astype(np.float32) if f"{split}_sar" in data else None
        self.y = data[f"{split}_y"].astype(np.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        opt = torch.from_numpy(self.x_opt[idx])
        label = torch.from_numpy(self.y[idx])
        if self.x_sar is not None:
            sar = torch.from_numpy(self.x_sar[idx])
            return opt, sar, label
        return opt, label


def sample_metadata_subset(
    metadata_csv: str | Path,
    output_json: str | Path,
    n_train: int = 5000,
    n_val: int = 1000,
    n_test: int = 1000,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Sample reproducible train/val/test patch IDs from a BigEarthNet metadata CSV."""
    import pandas as pd

    df = pd.read_csv(metadata_csv)
    id_col = "patch_id" if "patch_id" in df.columns else df.columns[0]
    ids = df[id_col].astype(str).tolist()

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    total_needed = min(len(ids), n_train + n_val + n_test)
    picked = [ids[i] for i in perm[:total_needed]]

    t_end = min(n_train, len(picked))
    v_end = min(t_end + n_val, len(picked))
    splits = {
        "seed": seed,
        "train": picked[:t_end],
        "val": picked[t_end:v_end],
        "test": picked[v_end:],
    }
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


def generate_synthetic_npz(
    output_npz: str | Path = "data/bigearthnet_smoke.npz",
    n_train: int = 128,
    n_val: int = 32,
    n_test: int = 32,
    img_size: int = 64,
    n_classes: int = 19,
    seed: int = 42,
) -> Path:
    """Create a small synthetic 5-band Sentinel-2 + 2-band Sentinel-1 NPZ for pipeline tests."""
    rng = np.random.default_rng(seed)

    def _make_split(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        opt = np.zeros((n, 5, img_size, img_size), dtype=np.float32)
        sar = np.zeros((n, 2, img_size, img_size), dtype=np.float32)
        y = np.zeros((n, n_classes), dtype=np.float32)

        for i in range(n):
            active = rng.choice(n_classes, size=int(rng.integers(1, 4)), replace=False)
            y[i, active] = 1.0
            # Class-correlated spectral & backscatter signatures so models learn real signal.
            base_opt = rng.uniform(0.05, 0.25, size=(5, 1, 1)).astype(np.float32)
            base_sar = rng.uniform(0.02, 0.12, size=(2, 1, 1)).astype(np.float32)
            if 0 in active or 1 in active:  # Urban
                base_opt[4] += 0.25
                base_sar[0] += 0.35
            if 8 in active or 9 in active or 10 in active:  # Forest
                base_opt[3] += 0.35
                base_sar[1] += 0.08
            if 17 in active or 18 in active:  # Water
                base_opt[1] += 0.15
                base_opt[3] = 0.03
                base_sar[0] = 0.006

            opt[i] = np.clip(
                base_opt + rng.normal(0.0, 0.03, size=(5, img_size, img_size)).astype(np.float32),
                0.0,
                1.0,
            )
            sar[i] = np.clip(
                base_sar + rng.normal(0.0, 0.015, size=(2, img_size, img_size)).astype(np.float32),
                0.001,
                1.0,
            )
        return opt, sar, y

    tr_opt, tr_sar, tr_y = _make_split(n_train)
    va_opt, va_sar, va_y = _make_split(n_val)
    te_opt, te_sar, te_y = _make_split(n_test)

    out = Path(output_npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        train_opt=tr_opt,
        train_sar=tr_sar,
        train_y=tr_y,
        val_opt=va_opt,
        val_sar=va_sar,
        val_y=va_y,
        test_opt=te_opt,
        test_sar=te_sar,
        test_y=te_y,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare BigEarthNet subset or smoke NPZ.")
    parser.add_argument("--metadata-csv", type=str, default=None)
    parser.add_argument("--output", type=str, default="data/bigearthnet_smoke.npz")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.metadata_csv:
        splits = sample_metadata_subset(args.metadata_csv, args.output, seed=args.seed)
        print(f"Saved subset manifest to {args.output}: train={len(splits['train'])}")
    else:
        path = generate_synthetic_npz(args.output, seed=args.seed)
        print(f"Generated synthetic multispectral NPZ at {path}")


if __name__ == "__main__":
    main()
