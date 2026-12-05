"""Spectral indices, land-cover masks, and raster band loading utilities."""

from __future__ import annotations

from typing import Optional

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling

REFLECTANCE_SCALE = 10000.0


def scale_reflectance(arr: np.ndarray) -> np.ndarray:
    """Convert integer-scaled Sentinel-2 reflectance (x10,000) to [0, 1] float32."""
    data = arr.astype(np.float32)
    if np.nanmax(data) > 1.5:
        data = data / REFLECTANCE_SCALE
    return np.clip(np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def nd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute normalized difference (a - b) / (a + b + eps)."""
    a_f = a.astype(np.float32)
    b_f = b.astype(np.float32)
    return (a_f - b_f) / (a_f + b_f + 1e-6)


def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Normalized Difference Water Index (Sentinel-2: B03, B08)."""
    return nd(green, nir)


def ndbi(swir: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Normalized Difference Built-up Index (Sentinel-2: B11, B08)."""
    return nd(swir, nir)


def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """Normalized Difference Vegetation Index (Sentinel-2: B08, B04)."""
    return nd(nir, red)


def water_mask(green: np.ndarray, nir: np.ndarray, thr: float = 0.0) -> np.ndarray:
    """Boolean mask of water pixels where NDWI exceeds threshold."""
    return ndwi(green, nir) > thr


def builtup_mask(
    swir: np.ndarray,
    nir: np.ndarray,
    red: np.ndarray,
    thr: float = 0.0,
    veg_thr: float = 0.3,
) -> np.ndarray:
    """Boolean mask of built-up pixels where NDBI is high and NDVI is low."""
    return (ndbi(swir, nir) > thr) & (ndvi(nir, red) < veg_thr)


def _find_band_index(descriptions: tuple[Optional[str], ...], candidates: tuple[str, ...]) -> Optional[int]:
    for idx, desc in enumerate(descriptions):
        if desc and desc.strip().lower() in candidates:
            return idx
    return None


def load_optical_bands(
    path: str,
    target_shape: Optional[tuple[int, int]] = None,
) -> dict[str, np.ndarray]:
    """Load Sentinel-2 optical bands as scaled float32 arrays.

    Expected default band order for 5-band GeoTIFFs: (B02, B03, B04, B08, B11),
    i.e., blue, green, red, nir, swir. Also resolves band descriptions if set,
    and falls back gracefully for 3-band RGB or 4-band RGB+NIR rasters.
    """
    with rasterio.open(path) as src:
        if target_shape is not None and (src.height, src.width) != target_shape:
            data = src.read(
                out_shape=(src.count, target_shape[0], target_shape[1]),
                resampling=Resampling.bilinear,
            )
        else:
            data = src.read()
        descs = src.descriptions or ()

    scaled = scale_reflectance(data)
    n_bands = scaled.shape[0]

    b_blue = _find_band_index(descs, ("b02", "blue"))
    b_green = _find_band_index(descs, ("b03", "green"))
    b_red = _find_band_index(descs, ("b04", "red"))
    b_nir = _find_band_index(descs, ("b08", "nir"))
    b_swir = _find_band_index(descs, ("b11", "swir", "swir1"))

    if None not in (b_blue, b_green, b_red, b_nir, b_swir):
        return {
            "blue": scaled[b_blue],
            "green": scaled[b_green],
            "red": scaled[b_red],
            "nir": scaled[b_nir],
            "swir": scaled[b_swir],
        }

    if n_bands >= 5:
        return {
            "blue": scaled[0],
            "green": scaled[1],
            "red": scaled[2],
            "nir": scaled[3],
            "swir": scaled[4],
        }
    if n_bands == 4:
        return {
            "blue": scaled[0],
            "green": scaled[1],
            "red": scaled[2],
            "nir": scaled[3],
            "swir": scaled[3],
        }
    if n_bands == 3:
        return {
            "red": scaled[0],
            "green": scaled[1],
            "blue": scaled[2],
            "nir": scaled[1],
            "swir": scaled[0],
        }

    band0 = scaled[0]
    return {"blue": band0, "green": band0, "red": band0, "nir": band0, "swir": band0}


def load_sar_bands(
    path: str,
    target_shape: Optional[tuple[int, int]] = None,
) -> dict[str, np.ndarray]:
    """Load Sentinel-1 SAR bands (VV and optional VH) as float32 arrays."""
    with rasterio.open(path) as src:
        if target_shape is not None and (src.height, src.width) != target_shape:
            data = src.read(
                out_shape=(src.count, target_shape[0], target_shape[1]),
                resampling=Resampling.bilinear,
            ).astype(np.float32)
        else:
            data = src.read().astype(np.float32)
        descs = src.descriptions or ()

    vv_idx = _find_band_index(descs, ("vv", "sar_vv"))
    vh_idx = _find_band_index(descs, ("vh", "sar_vh"))

    vv = data[vv_idx] if vv_idx is not None else data[0]
    vh = data[vh_idx] if vh_idx is not None else (data[1] if data.shape[0] > 1 else vv)
    return {"vv": vv, "vh": vh}


def _stretch_channel(ch: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    lo, hi = np.percentile(ch, [p_low, p_high])
    if hi - lo < 1e-6:
        return np.zeros_like(ch, dtype=np.uint8)
    norm = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def to_rgb_array(path: str) -> np.ndarray:
    """Convert a multispectral or RGB GeoTIFF to an (H, W, 3) uint8 RGB array."""
    bands = load_optical_bands(path)
    rgb = np.stack(
        [
            _stretch_channel(bands["red"]),
            _stretch_channel(bands["green"]),
            _stretch_channel(bands["blue"]),
        ],
        axis=-1,
    )
    return rgb


def to_rgb_pil(path: str) -> Image.Image:
    """Convert a GeoTIFF to a displayable RGB PIL Image using percentile stretch."""
    return Image.fromarray(to_rgb_array(path))
