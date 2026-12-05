"""Evaluate agentic controller task-routing accuracy across 25 curated test queries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from satquery.agent.controller import classify

# 25 test queries: (query, n_images, modalities, expected_task)
ROUTER_TEST_CASES: list[tuple[str, int, list[str], str]] = [
    # --- Single-image VQA (7) ---
    ("Is there water in this image?", 1, ["optical"], "vqa"),
    ("How many buildings appear near the river?", 1, ["optical"], "vqa"),
    ("Are roads visible in the urban zone?", 1, ["optical"], "vqa"),
    ("What is the dominant land cover type?", 1, ["optical"], "vqa"),
    ("Is vegetation denser in the north or south?", 1, ["optical"], "vqa"),
    ("Does this patch contain agricultural fields?", 1, ["optical"], "vqa"),
    ("Are there any lakes or ponds present?", 1, ["optical"], "vqa"),
    # --- Single-image Captioning (5) ---
    ("Describe this satellite image.", 1, ["optical"], "caption"),
    ("Provide a caption for this scene.", 1, ["optical"], "caption"),
    ("What is in this satellite patch?", 1, ["optical"], "caption"),
    ("Give me a brief overview of the area.", 1, ["optical"], "caption"),
    ("Summarize the land cover in this image.", 1, ["optical"], "caption"),
    # --- Bi-temporal Change (5) ---
    ("Has the built-up area changed between the two dates?", 2, ["optical", "optical"], "change"),
    ("Did water coverage increase or decrease?", 2, ["optical", "optical"], "change"),
    ("Compare urban growth across these two images.", 2, ["optical", "optical"], "change"),
    ("Measure vegetation loss between t1 and t2.", 2, ["optical", "optical"], "change"),
    ("Show the difference in built-up structures.", 2, ["optical", "optical"], "change"),
    # --- Optical + SAR Fusion (4) ---
    ("Detect water using optical and SAR fusion.", 2, ["optical", "sar"], "fusion"),
    ("Combine radar and optical images to map urban buildings.", 2, ["sar", "optical"], "fusion"),
    ("Where do Sentinel-1 and Sentinel-2 agree on flooding?", 2, ["optical", "sar"], "fusion"),
    ("Identify built-up areas using both sensors.", 2, ["optical", "sar"], "fusion"),
    # --- Tricky / Unsupported Mismatches (4) ---
    ("Has the built-up area changed?", 1, ["optical"], "unsupported"),  # change query with 1 image
    ("Compare forest loss over time.", 1, ["optical"], "unsupported"),  # compare query with 1 image
    ("Is there water in this SAR image?", 1, ["sar"], "unsupported"),  # 1 SAR image alone
    ("Count the buildings in these images.", 2, ["optical", "optical"], "unsupported"),  # 2 optical without change intent
]


def evaluate_router() -> dict[str, Any]:
    """Run all 25 router test queries and report exact task-selection accuracy."""
    correct = 0
    failures: list[dict[str, Any]] = []

    for query, n_images, modalities, expected in ROUTER_TEST_CASES:
        pred = classify(query, n_images, modalities)
        if pred == expected:
            correct += 1
        else:
            failures.append(
                {
                    "query": query,
                    "n_images": n_images,
                    "modalities": modalities,
                    "expected": expected,
                    "predicted": pred,
                }
            )

    total = len(ROUTER_TEST_CASES)
    return {
        "correct": correct,
        "total": total,
        "accuracy": round(correct / total, 4),
        "failures": failures,
    }


def main() -> None:
    report = evaluate_router()
    out_path = Path("eval/router_metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Router correctness: {report['correct']} / {report['total']} ({report['accuracy']*100:.1f}%)")
    if report["failures"]:
        print("Failures:", json.dumps(report["failures"], indent=2))


if __name__ == "__main__":
    main()
