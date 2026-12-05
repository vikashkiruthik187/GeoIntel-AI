"""Shared visual evidence rendering helpers for SatQuery tools."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def blend_masks(
    base_rgb: np.ndarray,
    layers: list[tuple[np.ndarray, tuple[int, int, int], float]],
) -> np.ndarray:
    """Blend one or more boolean masks with RGB colors onto an RGB uint8 image."""
    canvas = base_rgb.astype(np.float32).copy()
    for mask, color, alpha in layers:
        if mask is None or not np.any(mask):
            continue
        col = np.array(color, dtype=np.float32)
        canvas[mask] = (1.0 - alpha) * canvas[mask] + alpha * col
    return np.clip(canvas, 0, 255).astype(np.uint8)


def add_legend_bar(
    image: np.ndarray,
    title: str,
    legend_items: list[tuple[str, tuple[int, int, int]]],
    min_width: int = 896,
) -> Image.Image:
    """Upscale small patches if needed and append a crisp header/legend bar."""
    h, w = image.shape[:2]
    scale = max(1, int(np.ceil(min_width / max(w, 1))))
    if scale > 1:
        image = cv2.resize(image, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    pil_img = Image.fromarray(image)
    bar_h = 62
    canvas = Image.new("RGB", (pil_img.width, pil_img.height + bar_h), color=(14, 16, 22))
    canvas.paste(pil_img, (0, bar_h))

    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=16)
    label_font = ImageFont.load_default(size=14)
    draw.text((14, 8), title, fill=(242, 245, 250), font=title_font)

    x_cursor = 14
    for label, color in legend_items:
        draw.rectangle([x_cursor, 34, x_cursor + 14, 48], fill=color, outline=(220, 224, 232))
        x_cursor += 20
        draw.text((x_cursor, 32), label, fill=(208, 214, 226), font=label_font)
        x_cursor += len(label) * 9 + 20

    return canvas


def to_grayscale_rgb(arr: np.ndarray) -> np.ndarray:
    """Stretch a 2D array to uint8 3-channel RGB for side-by-side visualization."""
    lo, hi = np.percentile(arr, [2.0, 98.0])
    if hi - lo < 1e-6:
        gray = np.zeros_like(arr, dtype=np.uint8)
    else:
        norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        gray = (norm * 255.0).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)
