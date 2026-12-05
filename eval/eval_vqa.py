"""Evaluate single-image VQA exact-match and captioning overlap on RSVQA/VRSBench slices."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from satquery.tools.caption import caption
from satquery.tools.vqa import answer_vqa


def exact_match(pred: str, gold: str) -> bool:
    """Case-insensitive exact-match check."""
    return pred.strip().lower() == gold.strip().lower()


def normalized_match(pred: str, gold: str) -> bool:
    """Check exact match or leading token match (e.g. 'Yes: ...' vs 'yes')."""
    p = pred.strip().lower()
    g = gold.strip().lower()
    if p == g:
        return True
    first = p.split(":")[0].split(",")[0].strip()
    return first == g


def unigram_bleu(pred: str, ref: str) -> float:
    """Simple BLEU-1 precision with brevity penalty for quick caption checks."""
    p_toks = pred.lower().split()
    r_toks = ref.lower().split()
    if not p_toks or not r_toks:
        return 0.0
    p_counts = Counter(p_toks)
    r_counts = Counter(r_toks)
    overlap = sum(min(cnt, r_counts[tok]) for tok, cnt in p_counts.items())
    precision = overlap / len(p_toks)
    bp = 1.0 if len(p_toks) >= len(r_toks) else float(pow(2.7182818, 1 - len(r_toks) / len(p_toks)))
    return round(precision * bp, 4)


def evaluate_vqa_slice(items: list[dict[str, str]]) -> dict[str, Any]:
    """Run answer_vqa over a list of {image_path, question, answer} records."""
    exact_correct = 0
    prefix_correct = 0
    errors: list[dict[str, str]] = []
    for row in items:
        pred = answer_vqa(row["image_path"], row["question"])
        if exact_match(pred, row["answer"]):
            exact_correct += 1
        if normalized_match(pred, row["answer"]):
            prefix_correct += 1
        elif len(errors) < 20:
            errors.append({"question": row["question"], "gold": row["answer"], "pred": pred})

    total = max(len(items), 1)
    return {
        "n_items": len(items),
        "exact_match": round(exact_correct / total, 4),
        "prefix_match": round(prefix_correct / total, 4),
        "sample_errors": errors,
    }


def evaluate_caption_slice(items: list[dict[str, str]]) -> dict[str, Any]:
    """Run caption() over a list of {image_path, caption} records and compute mean BLEU-1."""
    scores = [unigram_bleu(caption(row["image_path"]), row["caption"]) for row in items]
    mean_bleu = round(sum(scores) / max(len(scores), 1), 4)
    return {"n_items": len(items), "mean_bleu1": mean_bleu}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VQA and captioning slices.")
    parser.add_argument("--vqa-jsonl", type=str, default=None, help="JSONL with image_path, question, answer")
    parser.add_argument("--caption-jsonl", type=str, default=None, help="JSONL with image_path, caption")
    parser.add_argument("--out", type=str, default="eval/vqa_metrics.json")
    args = parser.parse_args()

    results: dict[str, Any] = {}
    if args.vqa_jsonl and Path(args.vqa_jsonl).is_file():
        items = [json.loads(line) for line in Path(args.vqa_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
        results["vqa"] = evaluate_vqa_slice(items)
    else:
        demo_items = [
            {"image_path": "samples/single_scene.tif", "question": "Is there water in this scene?", "answer": "yes"},
            {"image_path": "samples/single_scene.tif", "question": "Is there built-up area in this scene?", "answer": "yes"},
            {"image_path": "samples/single_scene.tif", "question": "Is vegetation present?", "answer": "yes"},
        ]
        results["vqa_smoke"] = evaluate_vqa_slice(demo_items)

    if args.caption_jsonl and Path(args.caption_jsonl).is_file():
        cap_items = [json.loads(line) for line in Path(args.caption_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
        results["caption"] = evaluate_caption_slice(cap_items)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("VQA Evaluation:", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
