"""Evaluate bi-temporal change-based VQA (CDVQA) and optional change-mask IoU/F1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from satquery.indices import load_optical_bands
from satquery.tools.change import change_analysis, infer_target, run_change_tool


def mask_iou_f1(pred_mask: np.ndarray, gold_mask: np.ndarray) -> tuple[float, float]:
    """Compute pixel-level IoU and F1 score between two boolean masks."""
    p = pred_mask.astype(bool)
    g = gold_mask.astype(bool)
    inter = int((p & g).sum())
    union = int((p | g).sum())
    denom = int(p.sum()) + int(g.sum())
    iou = inter / union if union > 0 else 1.0
    f1 = (2.0 * inter / denom) if denom > 0 else 1.0
    return round(iou, 4), round(f1, 4)


def evaluate_cdvqa_slice(items: list[dict[str, str]]) -> dict[str, Any]:
    """Evaluate bi-temporal change questions against expected verdict ('increased'/'decreased'/'unchanged')."""
    correct = 0
    for row in items:
        res = run_change_tool(row["question"], [row["t1_path"], row["t2_path"]])
        pred_verdict = res["metadata"]["verdict"]
        if pred_verdict.lower() == row["answer"].strip().lower():
            correct += 1
    return {
        "n_items": len(items),
        "exact_match": round(correct / max(len(items), 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate bi-temporal change detection.")
    parser.add_argument("--cdvqa-jsonl", type=str, default=None)
    parser.add_argument("--out", type=str, default="eval/change_metrics.json")
    args = parser.parse_args()

    results: dict[str, Any] = {}
    if args.cdvqa_jsonl and Path(args.cdvqa_jsonl).is_file():
        items = [json.loads(line) for line in Path(args.cdvqa_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
        results["cdvqa"] = evaluate_cdvqa_slice(items)
    else:
        t1_path = "samples/sentinel2_t1.tif"
        t2_path = "samples/sentinel2_t2.tif"
        demo_items = [
            {"t1_path": t1_path, "t2_path": t2_path, "question": "Did the built-up area increase?", "answer": "increased"},
            {"t1_path": t1_path, "t2_path": t2_path, "question": "Did the water area change?", "answer": "unchanged"},
        ]
        results["cdvqa_smoke"] = evaluate_cdvqa_slice(demo_items)

        b1 = load_optical_bands(t1_path)
        b2 = load_optical_bands(t2_path)
        out = change_analysis(b1, b2, target=infer_target("built-up"))
        results["sample_change_summary"] = {
            "target": out["target"],
            "area_t1_px": out["area_t1_px"],
            "area_t2_px": out["area_t2_px"],
            "delta_pct": out["delta_pct"],
            "verdict": out["verdict"],
        }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Change Evaluation:", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
