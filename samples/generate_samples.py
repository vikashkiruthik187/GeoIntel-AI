"""Generate lightweight, realistic Sentinel-2 and Sentinel-1 sample GeoTIFFs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin


def _write_geotiff(
    path: Path,
    bands: np.ndarray,
    descriptions: tuple[str, ...],
    modality: str,
    dtype: str,
    crs: str = "EPSG:32643",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _, height, width = bands.shape
    transform = from_origin(720000.0, 2100000.0, 10.0, 10.0)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=bands.shape[0],
        dtype=dtype,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(bands.astype(dtype))
        dst.descriptions = descriptions
        dst.update_tags(MODALITY=modality, SOURCE="SatQuery-Synthetic-Sample")


def _build_optical_scene(
    size: int = 128,
    urban_expand: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)

    # Base bare soil reflectance (B02, B03, B04, B08, B11) scaled by 10,000.
    b02 = np.full((size, size), 950.0, dtype=np.float32)
    b03 = np.full((size, size), 1200.0, dtype=np.float32)
    b04 = np.full((size, size), 1450.0, dtype=np.float32)
    b08 = np.full((size, size), 1900.0, dtype=np.float32)
    b11 = np.full((size, size), 1750.0, dtype=np.float32)

    yy, xx = np.mgrid[0:size, 0:size]

    # Winding river/lake across the upper-left / west quadrant.
    river_center = 24.0 + 8.0 * np.sin(yy / 18.0)
    water = np.abs(xx - river_center) < 12.0
    lake = ((xx - 34) ** 2 + (yy - 92) ** 2) < 18**2
    water_mask = water | lake

    # Vegetation zones (parks / agriculture in north-east & south).
    veg_mask = (((xx > 54) & (yy < 56)) | ((xx > 58) & (yy > 94))) & ~water_mask

    # Urban / built-up blocks in the center-east.
    built_mask = (xx >= 62) & (xx <= 98) & (yy >= 56) & (yy <= 86)
    if urban_expand:
        expansion = (xx >= 88) & (xx <= 118) & (yy >= 44) & (yy <= 90)
        built_mask = built_mask | expansion
        veg_mask = veg_mask & ~built_mask

    # Apply realistic spectral signatures (Sentinel-2 x10,000).
    b02[veg_mask], b03[veg_mask], b04[veg_mask], b08[veg_mask], b11[veg_mask] = (
        550, 900, 620, 3600, 1400
    )
    b02[built_mask], b03[built_mask], b04[built_mask], b08[built_mask], b11[built_mask] = (
        1300, 1450, 1700, 1650, 2650
    )
    b02[water_mask], b03[water_mask], b04[water_mask], b08[water_mask], b11[water_mask] = (
        950, 1100, 750, 280, 180
    )

    # Small sensor noise for realism.
    stack = np.stack([b02, b03, b04, b08, b11], axis=0)
    stack += rng.normal(0.0, 25.0, size=stack.shape).astype(np.float32)
    stack = np.clip(stack, 50, 9500).astype(np.uint16)
    masks = {"water": water_mask, "veg": veg_mask, "built": built_mask}
    return stack, masks


def _build_sar_scene(
    masks: dict[str, np.ndarray],
    size: int = 128,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed + 7)
    # Linear power values corresponding to realistic backscatter in dB.
    # Soil ~ -11 dB (0.079), Vegetation ~ -12 dB (0.063), Water ~ -22 dB (0.0063), Built-up ~ -3.5 dB (0.45)
    vv = np.full((size, size), 0.08, dtype=np.float32)
    vh = np.full((size, size), 0.025, dtype=np.float32)

    vv[masks["veg"]] = 0.06
    vh[masks["veg"]] = 0.03

    vv[masks["water"]] = 0.0055
    vh[masks["water"]] = 0.0020

    vv[masks["built"]] = 0.45
    vh[masks["built"]] = 0.14

    # Add a small optical/SAR discrepancy region (e.g., smooth wet pavement / shadow)
    # so fusion maps meaningfully show both high-confidence and uncertain regions.
    vv[102:114, 48:60] = 0.006
    vh[102:114, 48:60] = 0.002

    # Multiplicative speckle noise.
    vv *= rng.uniform(0.85, 1.15, size=vv.shape).astype(np.float32)
    vh *= rng.uniform(0.85, 1.15, size=vh.shape).astype(np.float32)
    return np.stack([vv, vh], axis=0).astype(np.float32)


def generate_all(output_dir: str | Path = "samples") -> list[Path]:
    """Create 4 sample GeoTIFFs for single-image, bi-temporal change, and fusion demos."""
    out = Path(output_dir)
    t1_stack, _ = _build_optical_scene(size=128, urban_expand=False, seed=42)
    t2_stack, t2_masks = _build_optical_scene(size=128, urban_expand=True, seed=43)
    sar_stack = _build_sar_scene(t2_masks, size=128, seed=43)

    opt_desc = ("B02", "B03", "B04", "B08", "B11")
    sar_desc = ("VV", "VH")

    files = [
        (out / "single_scene.tif", t2_stack, opt_desc, "optical", "uint16"),
        (out / "sentinel2_t1.tif", t1_stack, opt_desc, "optical", "uint16"),
        (out / "sentinel2_t2.tif", t2_stack, opt_desc, "optical", "uint16"),
        (out / "sentinel1_sar.tif", sar_stack, sar_desc, "sar", "float32"),
    ]
    created: list[Path] = []
    for path, arr, desc, mod, dtype in files:
        _write_geotiff(path, arr, desc, mod, dtype)
        created.append(path)
    return created


if __name__ == "__main__":
    paths = generate_all()
    print("Generated sample GeoTIFFs:", [str(p) for p in paths])
