"""Unit tests for satquery.validator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from satquery.validator import infer_modalities, validate


def _create_tif(
    path: Path,
    bands: int = 5,
    size: tuple[int, int] = (32, 32),
    crs: str = "EPSG:32643",
    origin: tuple[float, float] = (720000.0, 2100000.0),
) -> str:
    arr = np.ones((bands, size[1], size[0]), dtype=np.uint16) * 1000
    transform = from_origin(origin[0], origin[1], 10.0, 10.0)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size[1],
        width=size[0],
        count=bands,
        dtype="uint16",
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(arr)
    return str(path)


def test_valid_single_file(tmp_path: Path) -> None:
    p = _create_tif(tmp_path / "single.tif", bands=5)
    ok, reasons, infos = validate([p])
    assert ok is True
    assert reasons == []
    assert len(infos) == 1
    assert infer_modalities(infos) == ["optical"]


def test_valid_pair(tmp_path: Path) -> None:
    p1 = _create_tif(tmp_path / "t1.tif", bands=5)
    p2 = _create_tif(tmp_path / "sar.tif", bands=2)
    ok, reasons, infos = validate([p1, p2])
    assert ok is True
    assert reasons == []
    assert infer_modalities(infos) == ["optical", "sar"]


def test_wrong_extension(tmp_path: Path) -> None:
    jpg = tmp_path / "image.jpg"
    jpg.write_bytes(b"not a tiff")
    ok, reasons, _ = validate([str(jpg)])
    assert ok is False
    assert any("not a GeoTIFF/TIFF" in r for r in reasons)


def test_size_mismatch(tmp_path: Path) -> None:
    p1 = _create_tif(tmp_path / "a.tif", size=(32, 32))
    p2 = _create_tif(tmp_path / "b.tif", size=(64, 64))
    ok, reasons, _ = validate([p1, p2])
    assert ok is False
    assert any("different sizes" in r for r in reasons)


def test_crs_mismatch(tmp_path: Path) -> None:
    p1 = _create_tif(tmp_path / "a.tif", crs="EPSG:32643")
    p2 = _create_tif(tmp_path / "b.tif", crs="EPSG:4326")
    ok, reasons, _ = validate([p1, p2])
    assert ok is False
    assert any("different CRS" in r for r in reasons)


def test_corrupted_file(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.tif"
    bad.write_bytes(b"corrupted bytes")
    ok, reasons, _ = validate([str(bad)])
    assert ok is False
    assert any("cannot open" in r for r in reasons)


def test_bounds_mismatch_warning(tmp_path: Path) -> None:
    p1 = _create_tif(tmp_path / "a.tif", origin=(720000.0, 2100000.0))
    p2 = _create_tif(tmp_path / "b.tif", origin=(725000.0, 2100000.0))
    ok, reasons, infos = validate([p1, p2])
    assert ok is True
    assert reasons == []
    assert len(infos[0]["warnings"]) == 1


def test_invalid_file_count(tmp_path: Path) -> None:
    ok, reasons, _ = validate([])
    assert ok is False
    assert "Upload one image or one pair of images." in reasons
