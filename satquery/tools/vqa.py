"""Single-image Vision-Question Answering (VQA) tool with VLM + spectral fallback."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from PIL import Image

from satquery.agent.registry import register
from satquery.indices import (
    builtup_mask,
    load_optical_bands,
    ndvi,
    to_rgb_array,
    to_rgb_pil,
    water_mask,
)
from satquery.tools._visuals import add_legend_bar, blend_masks

DEFAULT_MODEL_ID = os.environ.get("SATQUERY_VLM_ID", "HuggingFaceTB/SmolVLM-Instruct")
_VLM_CACHE: dict[str, Any] = {}


def _should_load_vlm() -> bool:
    if os.environ.get("SATQUERY_VLM_OFFLINE", "").lower() in {"1", "true", "yes"}:
        return False
    if os.environ.get("SATQUERY_LOAD_VLM", "").lower() in {"1", "true", "yes"}:
        return True
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def _load_vlm(model_id: str = DEFAULT_MODEL_ID) -> tuple[Any, Any] | tuple[None, None]:
    """Lazily load a Hugging Face VLM and optional PEFT LoRA adapter."""
    if model_id in _VLM_CACHE:
        return _VLM_CACHE[model_id]
    if not _should_load_vlm():
        return None, None

    import torch
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLM

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoVLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    lora_path = os.environ.get("SATQUERY_LORA_PATH", "").strip()
    if lora_path and os.path.isdir(lora_path):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, lora_path)

    model.eval()
    _VLM_CACHE[model_id] = (processor, model)
    return processor, model


def _spectral_summary(path: str) -> dict[str, Any]:
    """Compute land-cover percentages from optical bands for grounded fallback & evidence."""
    bands = load_optical_bands(path)
    w_mask = water_mask(bands["green"], bands["nir"])
    b_mask = builtup_mask(bands["swir"], bands["nir"], bands["red"])
    v_mask = (ndvi(bands["nir"], bands["red"]) > 0.3) & ~w_mask

    total = max(w_mask.size, 1)
    water_pct = round(100.0 * float(w_mask.sum()) / total, 1)
    built_pct = round(100.0 * float(b_mask.sum()) / total, 1)
    veg_pct = round(100.0 * float(v_mask.sum()) / total, 1)
    other_pct = round(max(0.0, 100.0 - water_pct - built_pct - veg_pct), 1)

    rgb = to_rgb_array(path)
    overlay = blend_masks(
        rgb,
        [
            (w_mask, (0, 180, 255), 0.45),
            (v_mask, (46, 204, 113), 0.35),
            (b_mask, (255, 112, 67), 0.45),
        ],
    )
    evidence = add_legend_bar(
        overlay,
        f"Land Cover | Water {water_pct}% | Veg {veg_pct}% | Built-up {built_pct}%",
        [
            ("Water", (0, 180, 255)),
            ("Vegetation", (46, 204, 113)),
            ("Built-up", (255, 112, 67)),
        ],
    )
    return {
        "water_pct": water_pct,
        "veg_pct": veg_pct,
        "built_pct": built_pct,
        "other_pct": other_pct,
        "evidence_image": evidence,
    }


def _fallback_vqa(question: str, stats: dict[str, Any]) -> tuple[str, float]:
    """Answer common remote-sensing questions directly from pixel spectral statistics."""
    q = question.lower()
    w, v, b = stats["water_pct"], stats["veg_pct"], stats["built_pct"]
    dominant = max(
        [("water", w), ("vegetation", v), ("built-up/urban", b)],
        key=lambda item: item[1],
    )

    if any(k in q for k in ("water", "river", "lake", "pond", "flood")):
        present = "Yes" if w >= 3.0 else "Minimal or none"
        ans = (
            f"{present}: spectral NDWI detects water covering {w}% of the scene "
            f"(vegetation {v}%, built-up {b}%). [Spectral fallback — VLM not loaded]"
        )
        return ans, 0.72

    if any(k in q for k in ("built", "urban", "building", "city", "road", "impervious")):
        present = "Yes" if b >= 3.0 else "Minimal or none"
        ans = (
            f"{present}: NDBI/NDVI masking detects built-up area covering {b}% of the scene "
            f"(vegetation {v}%, water {w}%). [Spectral fallback — VLM not loaded]"
        )
        return ans, 0.72

    if any(k in q for k in ("vegetation", "forest", "tree", "green", "crop", "farm")):
        present = "Yes" if v >= 5.0 else "Minimal or none"
        ans = (
            f"{present}: NDVI detects vegetation covering {v}% of the scene "
            f"(built-up {b}%, water {w}%). [Spectral fallback — VLM not loaded]"
        )
        return ans, 0.72

    ans = (
        f"Dominant land cover is {dominant[0]} ({dominant[1]}%). Breakdown: "
        f"vegetation {v}%, built-up {b}%, water {w}%. "
        f"[Spectral fallback — set SATQUERY_LOAD_VLM=1 for full VLM inference]"
    )
    return ans, 0.65


def run_vlm_text(
    image: Image.Image,
    prompt_text: str,
    max_new_tokens: int = 48,
) -> tuple[str | None, float | None]:
    """Run Hugging Face VLM generation if enabled; returns (text, confidence) or (None, None)."""
    processor, model = _load_vlm()
    if processor is None or model is None:
        return None, None

    import torch

    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt_text}],
        }
    ]
    prompt = (
        processor.apply_chat_template(messages, add_generation_prompt=True)
        if hasattr(processor, "apply_chat_template")
        else prompt_text
    )
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            output_scores=True,
        )

    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = outputs.sequences[:, prompt_len:]
    text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

    conf = 0.80
    if outputs.scores:
        probs = [torch.softmax(step_logits[0], dim=-1).max().item() for step_logits in outputs.scores]
        if probs:
            conf = round(float(np.mean(probs)), 3)
    return text, conf


def answer_vqa(image: Image.Image | str, question: str, max_new_tokens: int = 48) -> str:
    """Answer a question about a single satellite image (PIL Image or GeoTIFF path)."""
    pil_img = to_rgb_pil(image) if isinstance(image, str) else image
    text, _ = run_vlm_text(pil_img, question, max_new_tokens=max_new_tokens)
    if text is not None:
        return text
    if isinstance(image, str):
        stats = _spectral_summary(image)
        ans, _ = _fallback_vqa(question, stats)
        return ans
    return "VLM weights are not loaded in offline CPU mode."


@register(
    name="vqa",
    needs_images=1,
    needs_modalities=["optical"],
    allowed_params={"query": str, "images": list},
)
def run_vqa_tool(query: str, images: list[str]) -> dict[str, Any]:
    """Registered single-image VQA tool returning answer, evidence map, and confidence."""
    path = images[0]
    stats = _spectral_summary(path)
    pil_img = to_rgb_pil(path)
    text, conf = run_vlm_text(pil_img, query, max_new_tokens=48)
    mode = "vlm"
    if text is None:
        text, conf = _fallback_vqa(query, stats)
        mode = "spectral_fallback"

    return {
        "text": text,
        "evidence_image": stats["evidence_image"],
        "confidence": conf,
        "metadata": {
            "mode": mode,
            "water_pct": stats["water_pct"],
            "veg_pct": stats["veg_pct"],
            "built_pct": stats["built_pct"],
        },
    }
