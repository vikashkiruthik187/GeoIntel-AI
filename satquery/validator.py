"""GeoTIFF / TIFF input validation and metadata inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import rasterio

ALLOWED_EXTENSIONS = (".tif", ".tiff")
SAR_DESCRIPTIONS = {"vv", "vh", "hh", "hv", "sar"}
OPTICAL_DESCRIPTIONS = {"b02", "b03", "b04", "b08", "b11", "blue", "green", "red", "nir", "swir"}


def inspect_raster(path: str) -> dict[str, Any]:
    """Read geospatial and structural metadata from a GeoTIFF/TIFF file."""
    with rasterio.open(path) as src:
        tags = dict(src.tags())
        descriptions = [d for d in (src.descriptions or ()) if d]
        return {
            "path": path,
            "bands": src.count,
            "width": src.width,
            "height": src.height,
            "crs": str(src.crs) if src.crs else None,
            "dtype": src.dtypes[0],
            "res": tuple(src.res),
            "bounds": tuple(src.bounds),
            "descriptions": descriptions,
            "tags": tags,
        }


def infer_modality(info: dict[str, Any]) -> str:
    """Infer sensor modality ('sar' or 'optical') from tags, band names, or band count."""
    tag_modality = str(info.get("tags", {}).get("MODALITY", "")).strip().lower()
    if tag_modality in {"sar", "optical"}:
        return tag_modality

    descs = {str(d).strip().lower() for d in info.get("descriptions", [])}
    if descs & SAR_DESCRIPTIONS:
        return "sar"
    if descs & OPTICAL_DESCRIPTIONS:
        return "optical"

    return "sar" if info.get("bands", 0) <= 2 else "optical"


def infer_modalities(infos: list[dict[str, Any]]) -> list[str]:
    """Infer modalities for a list of inspected raster metadata dicts."""
    return [infer_modality(info) for info in infos]


def validate(paths: list[str]) -> tuple[bool, list[str], list[dict[str, Any]]]:
    """Validate 1 or 2 GeoTIFF/TIFF inputs for format, readability, size, and CRS match.

    Returns:
        (ok, reasons, infos) where ``ok`` is True when no fatal errors are found.
        Non-fatal warnings (e.g., differing spatial bounds on same-size/CRS pairs)
        are stored in each info dict under ``"warnings"``.
    """
    reasons: list[str] = []
    infos: list[dict[str, Any]] = []

    if len(paths) not in (1, 2):
        return False, ["Upload one image or one pair of images."], []

    for raw_path in paths:
        path = str(raw_path)
        if not path.lower().endswith(ALLOWED_EXTENSIONS):
            reasons.append(f"{Path(path).name}: not a GeoTIFF/TIFF file.")
            continue
        if not Path(path).is_file():
            reasons.append(f"{Path(path).name}: file does not exist.")
            continue
        try:
            info = inspect_raster(path)
            info["warnings"] = []
            infos.append(info)
        except Exception as exc:
            reasons.append(f"{Path(path).name}: cannot open ({exc}).")

    if len(infos) == 2 and not reasons:
        a, b = infos
        if (a["width"], a["height"]) != (b["width"], b["height"]):
            reasons.append(
                f"Pair images have different sizes ({a['width']}x{a['height']} vs "
                f"{b['width']}x{b['height']}); resample or co-register first."
            )
        if a["crs"] != b["crs"]:
            reasons.append(f"Pair images use different CRS ({a['crs']} vs {b['crs']}).")
        if a["bounds"] != b["bounds"]:
            warning = (
                "Pair images have differing spatial bounds; verify co-registration "
                "before interpreting pixel-level overlays."
            )
            a["warnings"].append(warning)
            b["warnings"].append(warning)

    return len(reasons) == 0, reasons, infos
