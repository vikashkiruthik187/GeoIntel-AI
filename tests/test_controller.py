"""Unit and integration tests for satquery.agent.controller and registry."""

from __future__ import annotations

from pathlib import Path

from eval.eval_router import evaluate_router
from samples.generate_samples import generate_all
from satquery.agent.controller import classify, run
from satquery.agent.registry import REGISTRY, check_compatibility, filter_params
from satquery.validator import infer_modalities, validate


def test_registry_has_all_four_tools() -> None:
    assert {"vqa", "caption", "change", "fusion"}.issubset(set(REGISTRY.keys()))


def test_router_25_queries() -> None:
    report = evaluate_router()
    assert report["total"] == 25
    assert report["correct"] == 25, f"Router failures: {report['failures']}"


def test_registry_compatibility_and_param_filtering() -> None:
    ok, _ = check_compatibility("change", 2, ["optical", "optical"])
    assert ok is True

    ok_bad, reason = check_compatibility("change", 1, ["optical"])
    assert ok_bad is False
    assert "requires 2 image" in (reason or "")

    filtered = filter_params("vqa", {"query": "hi", "images": ["a.tif"], "extra": 123})
    assert filtered == {"query": "hi", "images": ["a.tif"]}


def test_controller_rejects_invalid_validator() -> None:
    result, trace = run("Is there water?", [], [], validator_ok=False, reasons=["Bad input"])
    assert result is None
    assert trace["status"] == "rejected"
    assert trace["reasons"] == ["Bad input"]


def test_controller_rejects_change_query_with_single_image() -> None:
    assert classify("Did built-up area change?", 1, ["optical"]) == "unsupported"
    result, trace = run(
        "Did built-up area change?",
        ["samples/single_scene.tif"],
        ["optical"],
        validator_ok=True,
        reasons=[],
    )
    assert result is None
    assert trace["status"] == "unsupported"
    assert "2 optical GeoTIFFs" in trace["reasons"][0]


def test_controller_end_to_end_trace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SATQUERY_VLM_OFFLINE", "1")
    generate_all(tmp_path)

    paths = [str(tmp_path / "sentinel2_t1.tif"), str(tmp_path / "sentinel2_t2.tif")]
    ok, reasons, infos = validate(paths)
    modalities = infer_modalities(infos)

    result, trace = run("Did the built-up area increase?", paths, modalities, ok, reasons)
    assert result is not None
    assert trace["status"] == "ok"
    assert trace["task"] == "change"
    assert trace["tools"] == ["change"]
    assert "latency_s" in trace
    assert 0.0 <= trace["confidence"] <= 1.0
