"""Bi-temporal optical change detection and evidence rendering tool."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from satquery.agent.registry import register
from satquery.indices import builtup_mask, load_optical_bands, ndvi, to_rgb_array, water_mask
from satquery.tools._visuals import add_legend_bar, blend_masks

WATER_KEYWORDS = ("water", "river", "lake", "flood", "reservoir", "pond", "coast")
VEG_KEYWORDS = ("vegetation", "forest", "tree", "green", "crop", "deforestation", "canopy")


def _clean_mask(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Remove tiny speckles with morphological opening."""
    if kernel_size <= 1:
        return mask
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    return opened.astype(bool)


def _compute_target_mask(bands: dict[str, np.ndarray], target: str) -> np.ndarray:
    if target == "water":
        return water_mask(bands["green"], bands["nir"])
    if target == "vegetation":
        return (ndvi(bands["nir"], bands["red"]) > 0.3) & ~water_mask(bands["green"], bands["nir"])
    return builtup_mask(bands["swir"], bands["nir"], bands["red"])


def change_analysis(
    t1: dict[str, np.ndarray],
    t2: dict[str, np.ndarray],
    target: str = "built-up",
    tol_pct: float = 5.0,
    cleanup_kernel: int = 3,
) -> dict[str, Any]:
    """Compare aligned bi-temporal optical bands and measure gained/lost target area."""
    m1 = _clean_mask(_compute_target_mask(t1, target), kernel_size=cleanup_kernel)
    m2 = _clean_mask(_compute_target_mask(t2, target), kernel_size=cleanup_kernel)

    a1, a2 = int(m1.sum()), int(m2.sum())
    if a1 == 0 and a2 == 0:
        delta = 0.0
    elif a1 == 0:
        delta = 100.0
    else:
        delta = 100.0 * (a2 - a1) / a1

    if delta > tol_pct:
        verdict = "increased"
    elif delta < -tol_pct:
        verdict = "decreased"
    else:
        verdict = "unchanged"

    gained = _clean_mask(m2 & ~m1, kernel_size=cleanup_kernel)
    lost = _clean_mask(m1 & ~m2, kernel_size=cleanup_kernel)

    return {
        "target": target,
        "area_t1_px": a1,
        "area_t2_px": a2,
        "delta_pct": round(float(delta), 1),
        "verdict": verdict,
        "gained_mask": gained,
        "lost_mask": lost,
    }


def describe(result: dict[str, Any]) -> str:
    """Turn pixel-level change measurements into an explainable sentence."""
    if result["verdict"] == "unchanged":
        return (
            f"The {result['target']} area remained essentially unchanged "
            f"({result['delta_pct']:+.1f}%, from {result['area_t1_px']} to "
            f"{result['area_t2_px']} px) between the two dates."
        )
    return (
        f"The {result['target']} area {result['verdict']} by "
        f"{abs(result['delta_pct'])}% (from {result['area_t1_px']} to "
        f"{result['area_t2_px']} px) between the two dates."
    )


def infer_target(query: str) -> str:
    """Infer target land-cover class from the user's change question."""
    q = query.lower()
    if any(w in q for w in WATER_KEYWORDS):
        return "water"
    if any(w in q for w in VEG_KEYWORDS):
        return "vegetation"
    return "built-up"


def render_change_evidence(t2_path: str, result: dict[str, Any]) -> Image.Image:
    """Overlay gained (green) and lost (red) pixels over the later-date RGB image."""
    rgb_t2 = to_rgb_array(t2_path)
    gained = result["gained_mask"]
    lost = result["lost_mask"]

    overlay = blend_masks(
        rgb_t2,
        [
            (gained, (46, 204, 113), 0.55),
            (lost, (231, 76, 60), 0.55),
        ],
    )
    title = (
        f"Change ({result['target']}): {result['verdict']} "
        f"{result['delta_pct']:+.1f}% | +{int(gained.sum())} / -{int(lost.sum())} px"
    )
    return add_legend_bar(
        overlay,
        title,
        [("Gained", (46, 204, 113)), ("Lost", (231, 76, 60))],
    )


@register(
    name="change",
    needs_images=2,
    needs_modalities=["optical", "optical"],
    allowed_params={"query": str, "images": list},
)
def run_change_tool(query: str, images: list[str]) -> dict[str, Any]:
    """Registered bi-temporal change analysis tool."""
    t1_path, t2_path = images[0], images[1]
    t1_bands = load_optical_bands(t1_path)
    t2_bands = load_optical_bands(t2_path)

    target = infer_target(query)
    res = change_analysis(t1_bands, t2_bands, target=target)
    text = describe(res)
    evidence = render_change_evidence(t2_path, res)

    # Confidence scales with magnitude clarity above the 5% tolerance band.
    margin = abs(res["delta_pct"])
    confidence = round(min(0.95, 0.70 + 0.25 * min(margin / 25.0, 1.0)), 2)

    return {
        "text": text,
        "evidence_image": evidence,
        "confidence": confidence,
        "metadata": {
            "target": res["target"],
            "area_t1_px": res["area_t1_px"],
            "area_t2_px": res["area_t2_px"],
            "delta_pct": res["delta_pct"],
            "verdict": res["verdict"],
            "gained_px": int(res["gained_mask"].sum()),
            "lost_px": int(res["lost_mask"].sum()),
        },
    }
