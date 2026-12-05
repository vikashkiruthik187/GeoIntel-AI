"""Optical + SAR fusion tool: rule-based physical fusion and learned FusionNet."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image

from satquery.agent.registry import register
from satquery.indices import (
    builtup_mask,
    load_optical_bands,
    load_sar_bands,
    to_rgb_array,
    water_mask,
)
from satquery.tools._visuals import add_legend_bar, blend_masks, to_grayscale_rgb


def to_db(x: np.ndarray) -> np.ndarray:
    """Convert linear-power SAR backscatter to decibels (dB)."""
    return 10.0 * np.log10(np.maximum(x.astype(np.float32), 1e-6))


def ensure_db(sar_vv: np.ndarray) -> np.ndarray:
    """Return SAR backscatter in dB, auto-detecting if input is already in dB."""
    if float(np.nanmin(sar_vv)) < 0.0:
        return sar_vv.astype(np.float32)
    return to_db(sar_vv)


def _combine_sensor_masks(m_opt: np.ndarray, m_sar: np.ndarray, key: str) -> dict[str, Any]:
    """Combine binary optical and SAR masks into a confidence map and agreement stats."""
    both = m_opt & m_sar
    only_opt = m_opt & ~m_sar
    only_sar = m_sar & ~m_opt
    union = both | only_opt | only_sar

    confidence_map = both.astype(np.float32) * 1.0 + (only_opt | only_sar).astype(np.float32) * 0.5
    union_px = int(union.sum())
    agreement_pct = round(100.0 * float(both.sum()) / max(union_px, 1), 1)
    return {
        key: union,
        "both": both,
        "only_opt": only_opt,
        "only_sar": only_sar,
        "confidence_map": confidence_map,
        "agreement_pct": agreement_pct,
        "union_px": union_px,
    }


def fuse_water(
    opt: dict[str, np.ndarray],
    sar_vv: np.ndarray,
    sar_thr_db: float = -18.0,
) -> dict[str, Any]:
    """Rule-based water fusion: high optical NDWI + dark SAR VV backscatter."""
    w_opt = water_mask(opt["green"], opt["nir"])
    w_sar = ensure_db(sar_vv) < sar_thr_db
    return _combine_sensor_masks(w_opt, w_sar, key="water")


def fuse_builtup(
    opt: dict[str, np.ndarray],
    sar_vv: np.ndarray,
    sar_thr_db: float = -6.0,
) -> dict[str, Any]:
    """Rule-based built-up fusion: high optical NDBI + strong SAR backscatter."""
    b_opt = builtup_mask(opt["swir"], opt["nir"], opt["red"])
    b_sar = ensure_db(sar_vv) > sar_thr_db
    return _combine_sensor_masks(b_opt, b_sar, key="builtup")


def _make_branch(n_in: int, pretrained: bool = True) -> nn.Module:
    weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
    model = torchvision.models.resnet18(weights=weights)
    model.conv1 = nn.Conv2d(n_in, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Identity()
    return model


class FusionNet(nn.Module):
    """Late-fusion two-branch ResNet-18 classifier for Sentinel-2 + Sentinel-1."""

    def __init__(
        self,
        n_opt: int = 5,
        n_sar: int = 2,
        n_classes: int = 19,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.opt = _make_branch(n_opt, pretrained=pretrained)
        self.sar = _make_branch(n_sar, pretrained=pretrained)
        self.head = nn.Linear(512 + 512, n_classes)

    def forward(self, x_opt: torch.Tensor, x_sar: torch.Tensor) -> torch.Tensor:
        """Fuse optical and SAR feature embeddings and return class logits."""
        feats = torch.cat([self.opt(x_opt), self.sar(x_sar)], dim=1)
        return self.head(feats)


def _render_fusion_evidence(
    opt_path: str,
    sar_vv: np.ndarray,
    res: dict[str, Any],
    target: str,
) -> Image.Image:
    rgb = to_rgb_array(opt_path)
    sar_rgb = to_grayscale_rgb(ensure_db(sar_vv))

    overlay = blend_masks(
        rgb,
        [
            (res["both"], (0, 210, 211), 0.60),
            (res["only_opt"], (255, 195, 0), 0.50),
            (res["only_sar"], (255, 107, 129), 0.50),
        ],
    )
    combined = np.concatenate([overlay, sar_rgb], axis=1)
    title = f"Optical + SAR Fusion ({target}) | Agreement: {res['agreement_pct']}%"
    return add_legend_bar(
        combined,
        title,
        [
            ("Both Agree (High)", (0, 210, 211)),
            ("Optical Only", (255, 195, 0)),
            ("SAR Only", (255, 107, 129)),
        ],
        min_width=1024,
    )


def _identify_pair(paths: list[str]) -> tuple[str, str]:
    """Identify which path is optical and which is SAR regardless of upload order."""
    from satquery.validator import infer_modality, inspect_raster

    m0 = infer_modality(inspect_raster(paths[0]))
    if m0 == "sar":
        return paths[1], paths[0]
    return paths[0], paths[1]


@register(
    name="fusion",
    needs_images=2,
    needs_modalities=["optical", "sar"],
    allowed_params={"query": str, "images": list},
)
def run_fusion_tool(query: str, images: list[str]) -> dict[str, Any]:
    """Registered optical + SAR fusion tool for water or built-up mapping."""
    opt_path, sar_path = _identify_pair(images)
    opt_bands = load_optical_bands(opt_path)
    h, w = opt_bands["green"].shape
    sar_bands = load_sar_bands(sar_path, target_shape=(h, w))

    q = query.lower()
    if any(k in q for k in ("built", "urban", "building", "structure", "city")):
        target = "built-up"
        res = fuse_builtup(opt_bands, sar_bands["vv"])
    else:
        target = "water"
        res = fuse_water(opt_bands, sar_bands["vv"])

    both_px = int(res["both"].sum())
    opt_only_px = int(res["only_opt"].sum())
    sar_only_px = int(res["only_sar"].sum())
    total_px = max(res["both"].size, 1)
    cov_pct = round(100.0 * res["union_px"] / total_px, 1)

    text = (
        f"Optical+SAR {target} fusion detected {cov_pct}% candidate area "
        f"({res['union_px']} px). Both sensors agree on {res['agreement_pct']}% of "
        f"detections ({both_px} high-confidence px; {opt_only_px} optical-only and "
        f"{sar_only_px} SAR-only uncertain px)."
    )
    confidence = round(max(0.5, min(0.98, 0.5 + 0.5 * (res["agreement_pct"] / 100.0))), 2)
    evidence = _render_fusion_evidence(opt_path, sar_bands["vv"], res, target)

    return {
        "text": text,
        "evidence_image": evidence,
        "confidence": confidence,
        "metadata": {
            "target": target,
            "agreement_pct": res["agreement_pct"],
            "high_confidence_px": both_px,
            "optical_only_px": opt_only_px,
            "sar_only_px": sar_only_px,
            "coverage_pct": cov_pct,
        },
    }
