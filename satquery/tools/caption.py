"""Single-image satellite scene captioning tool."""

from __future__ import annotations

from typing import Any

from PIL import Image

from satquery.agent.registry import register
from satquery.indices import to_rgb_pil
from satquery.tools.vqa import _spectral_summary, run_vlm_text

CAPTION_PROMPT = (
    "Describe this satellite image concisely, mentioning key land-cover features "
    "(water bodies, vegetation, urban/built-up areas, and spatial layout)."
)


def caption(image: Image.Image | str, max_new_tokens: int = 64) -> str:
    """Generate a concise caption for a single satellite image."""
    pil_img = to_rgb_pil(image) if isinstance(image, str) else image
    text, _ = run_vlm_text(pil_img, CAPTION_PROMPT, max_new_tokens=max_new_tokens)
    if text is not None:
        return text
    if isinstance(image, str):
        stats = _spectral_summary(image)
        return _build_fallback_caption(stats)
    return "VLM weights are not loaded in offline CPU mode."


def _build_fallback_caption(stats: dict[str, Any]) -> str:
    parts: list[str] = []
    if stats["veg_pct"] >= 5.0:
        parts.append(f"vegetation ({stats['veg_pct']}%)")
    if stats["built_pct"] >= 5.0:
        parts.append(f"built-up structures ({stats['built_pct']}%)")
    if stats["water_pct"] >= 3.0:
        parts.append(f"water bodies ({stats['water_pct']}%)")
    if not parts:
        parts.append("mixed bare or low-contrast terrain")

    return (
        f"Optical satellite scene containing {', '.join(parts)}. "
        f"[Spectral fallback — set SATQUERY_LOAD_VLM=1 for full VLM captioning]"
    )


@register(
    name="caption",
    needs_images=1,
    needs_modalities=["optical"],
    allowed_params={"query": str, "images": list},
)
def run_caption_tool(query: str, images: list[str]) -> dict[str, Any]:
    """Registered single-image captioning tool."""
    path = images[0]
    stats = _spectral_summary(path)
    pil_img = to_rgb_pil(path)

    text, conf = run_vlm_text(pil_img, CAPTION_PROMPT, max_new_tokens=64)
    mode = "vlm"
    if text is None:
        text = _build_fallback_caption(stats)
        conf = 0.74
        mode = "spectral_fallback"

    return {
        "text": text,
        "evidence_image": stats["evidence_image"],
        "confidence": conf,
        "metadata": {
            "mode": mode,
            "water_pct": stats["water_pct"],
            "veg_pct": stats["veg_pct"],
            "built_pct": stats["built_pct"],
        },
    }
