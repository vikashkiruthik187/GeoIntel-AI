"""Unit tests for satquery.indices."""

from __future__ import annotations

import numpy as np

from satquery.indices import builtup_mask, ndbi, ndvi, ndwi, scale_reflectance, water_mask


def test_scale_reflectance() -> None:
    arr = np.array([[0, 2500, 10000]], dtype=np.uint16)
    scaled = scale_reflectance(arr)
    assert np.allclose(scaled, [[0.0, 0.25, 1.0]])


def test_indices_and_masks() -> None:
    green = np.array([[0.30, 0.12, 0.10]], dtype=np.float32)
    red = np.array([[0.10, 0.20, 0.08]], dtype=np.float32)
    nir = np.array([[0.05, 0.15, 0.45]], dtype=np.float32)
    swir = np.array([[0.03, 0.32, 0.15]], dtype=np.float32)

    assert ndwi(green, nir)[0, 0] > 0.5
    assert ndbi(swir, nir)[0, 1] > 0.3
    assert ndvi(nir, red)[0, 2] > 0.6

    w = water_mask(green, nir)
    assert list(w[0]) == [True, False, False]

    b = builtup_mask(swir, nir, red)
    assert list(b[0]) == [False, True, False]
