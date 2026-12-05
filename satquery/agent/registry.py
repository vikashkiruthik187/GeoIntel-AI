"""Explicit tool registry for agentic orchestration."""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable

REGISTRY: dict[str, dict[str, Any]] = {}


def register(
    name: str,
    needs_images: int,
    needs_modalities: list[str] | None = None,
    allowed_params: dict[str, Any] | None = None,
) -> Callable[[Callable[..., dict[str, Any]]], Callable[..., dict[str, Any]]]:
    """Decorator to register a specialist tool with explicit I/O constraints."""

    def deco(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        REGISTRY[name] = {
            "fn": fn,
            "needs_images": needs_images,
            "needs_modalities": list(needs_modalities or []),
            "allowed_params": dict(allowed_params or {}),
        }
        return fn

    return deco


def check_compatibility(
    name: str,
    n_images: int,
    modalities: list[str],
) -> tuple[bool, str | None]:
    """Verify that the input count and modalities match the tool's contract."""
    if name not in REGISTRY:
        return False, f"Tool '{name}' is not registered."

    spec = REGISTRY[name]
    expected_n = spec["needs_images"]
    if n_images != expected_n:
        return (
            False,
            f"Tool '{name}' requires {expected_n} image(s), got {n_images}.",
        )

    expected_mods = spec["needs_modalities"]
    if expected_mods and Counter(modalities) != Counter(expected_mods):
        return (
            False,
            f"Tool '{name}' requires modalities {expected_mods}, got {modalities}.",
        )

    return True, None


def filter_params(name: str, params: dict[str, Any]) -> dict[str, Any]:
    """Restrict runtime parameters to those explicitly allowed by the tool."""
    allowed = set(REGISTRY[name]["allowed_params"].keys())
    return {k: v for k, v in params.items() if k in allowed}


def list_tools() -> list[dict[str, Any]]:
    """Return serializable metadata for all registered tools."""
    return [
        {
            "name": name,
            "needs_images": spec["needs_images"],
            "needs_modalities": spec["needs_modalities"],
            "allowed_params": list(spec["allowed_params"].keys()),
        }
        for name, spec in REGISTRY.items()
    ]
