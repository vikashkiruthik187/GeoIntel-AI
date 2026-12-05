"""Agentic controller: task classification, registry validation, execution, and trace."""

from __future__ import annotations

import time
from typing import Any

import satquery.tools  # noqa: F401  # Populate REGISTRY on import.
from satquery.agent.registry import REGISTRY, check_compatibility, filter_params

CHANGE_WORDS = (
    "change",
    "changed",
    "changes",
    "increase",
    "increased",
    "decrease",
    "decreased",
    "between",
    "compare",
    "growth",
    "loss",
    "gain",
    "gained",
    "expanded",
    "expansion",
    "shrunk",
    "differ",
    "difference",
)
CAPTION_WORDS = (
    "describe",
    "caption",
    "what is in",
    "overview",
    "summarize",
    "summary",
)


def _has_keyword(query_lower: str, keywords: tuple[str, ...]) -> bool:
    return any(kw in query_lower for kw in keywords)


def classify(query: str, n_images: int, modalities: list[str]) -> str:
    """Classify the user request into a registered tool name or 'unsupported'."""
    q = (query or "").strip().lower()
    if not q:
        return "unsupported"

    mod_set = set(modalities)

    if n_images == 2 and mod_set == {"optical", "sar"}:
        return "fusion"

    if n_images == 2 and mod_set == {"optical"} and _has_keyword(q, CHANGE_WORDS):
        return "change"

    if n_images == 1:
        if _has_keyword(q, CHANGE_WORDS):
            # Reject bi-temporal change queries when only a single image is uploaded.
            return "unsupported"
        if modalities == ["optical"]:
            if _has_keyword(q, CAPTION_WORDS):
                return "caption"
            return "vqa"

    return "unsupported"


def _unsupported_reason(query: str, n_images: int, modalities: list[str]) -> str:
    q = (query or "").lower()
    if n_images == 1 and _has_keyword(q, CHANGE_WORDS):
        return (
            "Change analysis requires a bi-temporal pair of 2 optical GeoTIFFs, "
            "but only 1 image was uploaded."
        )
    if n_images == 1 and modalities == ["sar"]:
        return (
            "Single-image VQA/captioning requires an optical GeoTIFF. "
            "Pair this SAR image with an optical image to run optical+SAR fusion."
        )
    if n_images == 2 and set(modalities) == {"optical"} and not _has_keyword(q, CHANGE_WORDS):
        return (
            "Two optical images were uploaded, which maps to bi-temporal change analysis, "
            "but the query does not ask about change or comparison."
        )
    return "No registered tool supports this combination of query, image count, and modalities."


def run(
    query: str,
    images: list[str],
    modalities: list[str],
    validator_ok: bool,
    reasons: list[str],
    warnings: list[str] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Validate inputs, select a tool from REGISTRY, execute it, and return (result, trace)."""
    trace: dict[str, Any] = {
        "query": query,
        "n_images": len(images),
        "modalities": list(modalities),
    }
    if warnings:
        trace["warnings"] = list(warnings)

    if not validator_ok:
        trace.update(status="rejected", reasons=list(reasons))
        return None, trace

    if not (query or "").strip():
        trace.update(status="rejected", reasons=["Please enter a question about the image(s)."])
        return None, trace

    task = classify(query, len(images), modalities)
    trace["task"] = task

    if task == "unsupported":
        trace.update(
            status="unsupported",
            reasons=[_unsupported_reason(query, len(images), modalities)],
        )
        return None, trace

    compat_ok, compat_reason = check_compatibility(task, len(images), modalities)
    if not compat_ok:
        trace.update(status="unsupported", reasons=[compat_reason])
        return None, trace

    tool = REGISTRY[task]
    safe_params = filter_params(task, {"query": query, "images": list(images)})

    t0 = time.perf_counter()
    try:
        result = tool["fn"](**safe_params)
    except Exception as exc:
        trace.update(
            status="error",
            tools=[task],
            latency_s=round(time.perf_counter() - t0, 3),
            reasons=[f"Tool '{task}' failed: {exc}"],
        )
        return None, trace

    trace.update(
        status="ok",
        tools=[task],
        params={"query": query, "images": len(images)},
        latency_s=round(time.perf_counter() - t0, 3),
        confidence=result.get("confidence"),
        metadata=result.get("metadata", {}),
    )
    return result, trace
