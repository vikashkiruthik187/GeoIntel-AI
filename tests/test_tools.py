"""Unit and integration tests for SatQuery specialist tools."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from samples.generate_samples import generate_all
from satquery.tools.caption import run_caption_tool
from satquery.tools.change import change_analysis, describe, run_change_tool
from satquery.tools.fusion import FusionNet, fuse_water, run_fusion_tool, to_db
from satquery.tools.vqa import run_vqa_tool


def test_change_analysis_builtup() -> None:
    t1 = {
        "green": np.full((16, 16), 0.12, dtype=np.float32),
        "red": np.full((16, 16), 0.15, dtype=np.float32),
        "nir": np.full((16, 16), 0.14, dtype=np.float32),
        "swir": np.full((16, 16), 0.10, dtype=np.float32),
    }
    t1["swir"][2:6, 2:6] = 0.30

    t2 = {k: v.copy() for k, v in t1.items()}
    t2["swir"][2:12, 2:12] = 0.30

    res = change_analysis(t1, t2, target="built-up", cleanup_kernel=1)
    assert res["verdict"] == "increased"
    assert res["area_t2_px"] > res["area_t1_px"]
    assert int(res["gained_mask"].sum()) > 0
    assert "increased" in describe(res)


def test_fuse_water_agreement_and_confidence() -> None:
    opt = {
        "green": np.array([[0.30, 0.30], [0.10, 0.10]], dtype=np.float32),
        "nir": np.array([[0.05, 0.05], [0.40, 0.40]], dtype=np.float32),
    }
    sar_vv = np.array([[0.005, 0.20], [0.005, 0.20]], dtype=np.float32)
    res = fuse_water(opt, sar_vv)
    assert res["confidence_map"][0, 0] == 1.0
    assert res["confidence_map"][0, 1] == 0.5
    assert res["confidence_map"][1, 0] == 0.5
    assert res["confidence_map"][1, 1] == 0.0
    assert res["agreement_pct"] == 33.3
    assert to_db(np.array([0.01]))[0] < -19.0


def test_fusion_net_forward_shape() -> None:
    model = FusionNet(n_opt=5, n_sar=2, n_classes=19, pretrained=False)
    x_opt = torch.randn(2, 5, 64, 64)
    x_sar = torch.randn(2, 2, 64, 64)
    out = model(x_opt, x_sar)
    assert out.shape == (2, 19)


def test_tools_end_to_end_on_samples(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SATQUERY_VLM_OFFLINE", "1")
    generate_all(tmp_path)

    vqa_res = run_vqa_tool("Is there water here?", [str(tmp_path / "single_scene.tif")])
    assert "water" in vqa_res["text"].lower()
    assert vqa_res["evidence_image"] is not None
    assert 0.0 <= vqa_res["confidence"] <= 1.0

    cap_res = run_caption_tool("Describe this scene.", [str(tmp_path / "single_scene.tif")])
    assert len(cap_res["text"]) > 10
    assert cap_res["evidence_image"] is not None

    chg_res = run_change_tool(
        "Has built-up area increased?",
        [str(tmp_path / "sentinel2_t1.tif"), str(tmp_path / "sentinel2_t2.tif")],
    )
    assert chg_res["metadata"]["verdict"] == "increased"
    assert chg_res["evidence_image"] is not None

    fus_res = run_fusion_tool(
        "Detect water using optical and SAR.",
        [str(tmp_path / "sentinel2_t2.tif"), str(tmp_path / "sentinel1_sar.tif")],
    )
    assert fus_res["metadata"]["agreement_pct"] > 50.0
    assert fus_res["evidence_image"] is not None
