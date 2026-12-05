# SatQuery AI — Complete Project Explanation Document

## 1. What SatQuery AI Is & Why It Exists
**SatQuery AI** is an **agentic vision-language assistant for satellite imagery** (independent project inspired by ISRO Problem Statement **SIH26167** from the Smart India Hackathon 2026 catalogue).

Raw satellite imagery is hard for non-experts to query directly because:
- **Multispectral optical sensors** (such as Sentinel-2) store reflectance across invisible bands like Near-Infrared (`B08`) and Short-Wave Infrared (`B11`), often scaled as 16-bit integers (`x 10,000`).
- **Synthetic Aperture Radar (SAR)** sensors (such as Sentinel-1 `VV`/`VH`) measure microwave backscatter rather than RGB color, enabling all-weather/nighttime sensing of water and structures.
- Different questions require **different computational pipelines**: single-image VQA/captioning, bi-temporal pixel-level change comparison, or cross-sensor optical+SAR fusion.

SatQuery AI solves this with a **validated, registry-driven agentic architecture**: instead of sending raw GeoTIFFs blindly to a generic language model, a controller checks the inputs, picks the right specialist tool from an explicit registry, executes it with restricted parameters, and returns:
1. A **grounded text answer**
2. A **confidence score**
3. **Visual evidence** (a color-coded spectral/change/fusion overlay image)
4. An **auditable JSON execution trace** showing exactly what happened and why.

---

## 2. End-to-End System Architecture

```
User Upload (1 or 2 GeoTIFFs) + Plain-English Question
        │
        ▼
[1] Input Validator (satquery/validator.py)
    ├── Checks count (1 or 2), .tif/.tiff extension, rasterio readability
    ├── Checks pair dimensions (width x height) and CRS equality
    ├── Emits non-fatal warnings if spatial bounds differ
    └── Infers sensor modality ("optical" vs "sar") via tags, band names, or band count
        │
        ▼
[2] Agentic Controller & Tool Registry (satquery/agent/)
    ├── classify(query, n_images, modalities) -> task ("vqa", "caption", "change", "fusion", or "unsupported")
    ├── check_compatibility() verifies image count + modalities against REGISTRY[task]
    ├── filter_params() strips any non-permitted runtime parameters
    └── Rejects mismatches explicitly (e.g., change question with only 1 image)
        │
        ├──► [vqa]     satquery/tools/vqa.py     (Single optical VQA + spectral overlay)
        ├──► [caption] satquery/tools/caption.py (Single optical captioning + overlay)
        ├──► [change]  satquery/tools/change.py  (Bi-temporal NDWI/NDBI/NDVI + gained/lost map)
        └──► [fusion]  satquery/tools/fusion.py  (Optical+SAR rule fusion + FusionNet classifier)
        │
        ▼
[3] Gradio Web UI (app.py)
    └── Displays: Answer | Confidence | Visual Evidence Image | Execution Trace (JSON)
```

---

## 3. Module-by-Module Breakdown

### 3.1 Input Validator — `satquery/validator.py`
- **`inspect_raster(path)`**: Opens each raster via `rasterio.open(path)` and extracts `bands`, `width`, `height`, `crs`, `dtype`, `res`, `bounds`, `descriptions`, and `tags`.
- **`infer_modality(info)`**: Improves on naive band-count heuristics by checking explicit `MODALITY` tags first, then band descriptions (`VV`/`VH` vs `B02`/`B03`/`B04`/`B08`/`B11`), falling back to `bands <= 2 -> "sar"`.
- **`validate(paths)`**: Enforces 1 or 2 inputs, `.tif`/`.tiff` extensions, readability, and for pairs requires matching dimensions and CRS. If dimensions and CRS match but `bounds` differ, it attaches a non-fatal co-registration warning.

### 3.2 Spectral Indices & Band Loading — `satquery/indices.py`
Sentinel-2 Level-2A reflectance is typically stored as integers scaled by `10,000`. `scale_reflectance()` divides values `> 1.5` by `10,000.0` and clips to `[0, 1]`.

Implemented normalized-difference formulas:
- **NDWI (Water):** $\text{NDWI} = \frac{\text{Green (B03)} - \text{NIR (B08)}}{\text{Green (B03)} + \text{NIR (B08)} + \epsilon}$ — water has high green reflectance and strong NIR absorption (`NDWI > 0.0`).
- **NDBI (Built-up):** $\text{NDBI} = \frac{\text{SWIR (B11)} - \text{NIR (B08)}}{\text{SWIR (B11)} + \text{NIR (B08)} + \epsilon}$ — impervious surfaces reflect strongly in SWIR.
- **NDVI (Vegetation):** $\text{NDVI} = \frac{\text{NIR (B08)} - \text{Red (B04)}}{\text{NIR (B08)} + \text{Red (B04)} + \epsilon}$ — healthy chlorophyll reflects strongly in NIR.
- **Built-up Mask:** $(\text{NDBI} > 0.0) \land (\text{NDVI} < 0.3)$ — excludes bare/vegetated confusion by requiring low vegetation vigor.
- **`to_rgb_pil(path)`**: Applies a 2nd–98th percentile contrast stretch on Red (`B04`), Green (`B03`), Blue (`B02`) so raw 16-bit multispectral GeoTIFFs render naturally for both humans and Vision-Language Models.

### 3.3 Agentic Registry & Controller — `satquery/agent/`
- **`registry.py`**: Provides `@register(name, needs_images, needs_modalities, allowed_params)`. Each specialist tool declares its exact input contract. `check_compatibility()` and `filter_params()` ensure the controller never guesses when inputs mismatch or passes unauthorized parameters.
- **`controller.py`**:
  - `classify()` routes:
    - 2 images (`optical` + `sar`) $\rightarrow$ `fusion`
    - 2 images (`optical` + `optical`) + change keywords $\rightarrow$ `change`
    - 1 image (`optical`) + caption keywords $\rightarrow$ `caption`
    - 1 image (`optical`) + other question $\rightarrow$ `vqa`
    - Mismatches (e.g., 1 image + change question, or 1 SAR image alone) $\rightarrow$ `unsupported` with a clear explanation.
  - `run()` logs an auditable JSON trace containing `query`, `n_images`, `modalities`, `task`, `status` (`ok`, `rejected`, `unsupported`, or `error`), `tools`, `params`, `latency_s`, `confidence`, and `metadata`.

### 3.4 Specialist Tools — `satquery/tools/`
1. **`vqa.py` & `caption.py` (Single-image understanding):**
   - **GPU / VLM Mode (`SATQUERY_LOAD_VLM=1`):** Lazily loads a small open Hugging Face VLM (default `HuggingFaceTB/SmolVLM-Instruct`) using `float16` on CUDA, optionally attaches a PEFT LoRA adapter (`SATQUERY_LORA_PATH`), formats prompts via the model's chat template, and computes mean token probability as confidence.
   - **CPU / Offline Fallback Mode:** When running locally on CPU without downloading multi-GB weights, computes exact pixel-level NDWI/NDVI/NDBI land-cover percentages and returns a grounded fallback answer plus a color-coded land-cover overlay.
2. **`change.py` (Bi-temporal change detection):**
   - Computes target masks (`built-up`, `water`, or `vegetation`) at both dates `t1` and `t2`.
   - Applies morphological opening (`cv2.morphologyEx` with `3x3` kernel) to remove single-pixel speckles.
   - Computes `area_t1_px`, `area_t2_px`, percentage delta, verdict (`increased` / `decreased` / `unchanged` with `±5%` tolerance), and overlays **gained** pixels (green) and **lost** pixels (red) onto the `t2` RGB image.
3. **`fusion.py` (Optical + SAR fusion):**
   - **Physical Rule-Based Fusion:** Auto-detects whether SAR `VV` is already in dB or linear power (converting linear power via $10 \cdot \log_{10}(\max(x, 10^{-6}))$). Combines optical `NDWI` with dark SAR water backscatter (`VV < -18 dB`), or optical `NDBI` with bright SAR urban backscatter (`VV > -6 dB`).
   - Pixels where both sensors agree get `confidence = 1.0` (cyan); pixels where only one sensor fires get `confidence = 0.5` (amber/pink uncertain).
   - **Learned Late Fusion (`FusionNet`):** Two-branch ResNet-18 architecture (5-band Sentinel-2 encoder + 2-band Sentinel-1 encoder concatenated into a `1024 -> 19` multi-label classification head).

### 3.5 Training & Remote-Sensing Adaptation — `training/`
- **`prepare_subset.py`**: Reproducible seeded (`seed=42`) BigEarthNet metadata subset sampler (`5,000 / 1,000 / 1,000`), plus `MultispectralNPZDataset` and a synthetic multimodal NPZ generator for offline smoke verification.
- **`train_cnn.py`**: Safe-path BigEarthNet adaptation. Replaces ResNet-18 `conv1` for 5-band input and `fc` for 19 classes. Uses **`BCEWithLogitsLoss`** (not CrossEntropy/Softmax) because each satellite patch can contain *multiple* land-cover classes simultaneously. Evaluates unadapted baseline vs fine-tuned micro-F1 and macro-F1.
- **`train_fusion.py`**: Benchmarks optical-only ResNet-18 vs SAR-only ResNet-18 vs `FusionNet`.
- **`train_vlm.py`**: Stretch PEFT LoRA fine-tuning (`r=16, alpha=32`) for VLM adapters on JSONL RS-VQA pairs with prompt-token masking (`-100` on prompt tokens so loss is computed only on answer tokens), gradient accumulation, and epoch checkpoints.

### 3.6 Evaluation & Testing — `eval/` and `tests/`
- **`eval/eval_router.py`**: Tests 25 curated queries (single-image VQA, captioning, change, optical+SAR fusion, and tricky unsupported mismatches).
- **`eval/eval_vqa.py`**: Measures exact-match, prefix-match, and caption BLEU-1 overlap.
- **`eval/eval_change.py`**: Evaluates CDVQA verdict accuracy and pixel-level mask IoU/F1.
- **`eval/eval_cls.py`**: Evaluates saved CNN/FusionNet checkpoints and measures end-to-end query latency across 10 runs.
- **`tests/`**: 20 `pytest` unit and integration tests covering validation, spectral indices, tools, registry enforcement, and controller traces.

---

## 4. How to Run & Verify

### Local CPU Demo & Tests
```bash
# Activate virtual environment
.venv\Scripts\activate

# Generate 4 sample GeoTIFFs (single_scene, sentinel2_t1, sentinel2_t2, sentinel1_sar)
python -m samples.generate_samples

# Run all 20 unit & integration tests
python -m pytest -v

# Run router evaluation (25 queries)
python -m eval.eval_router

# Launch Gradio UI with 4 clickable examples
python app.py
```

### Kaggle / Colab T4 GPU Training Workflow
1. Upload your seeded BigEarthNet 5-band S2 + 2-band S1 `.npz` subset (`5,000 train / 1,000 val / 1,000 test`, `seed=42`) as a Kaggle Dataset.
2. Run `python -m training.train_cnn --data /kaggle/input/.../bigearthnet.npz --epochs 15` to record **baseline vs adapted** micro-F1 and macro-F1.
3. Run `python -m training.train_fusion --data /kaggle/input/.../bigearthnet.npz --epochs 15` to record **optical vs SAR vs fused** micro-F1.
4. Run `SATQUERY_LOAD_VLM=1 python -m eval.eval_vqa --vqa-jsonl /kaggle/input/.../rsvqa_val.jsonl` for your zero-shot VLM baseline, and optionally run `training/train_vlm.py` for LoRA fine-tuning.

---

## 5. Key Interview Talking Points
- **Why `BCEWithLogitsLoss` instead of `CrossEntropyLoss` for BigEarthNet?** BigEarthNet patches are *multi-label* (a single patch can contain forest, river, and urban fabric simultaneously), so each class needs an independent sigmoid probability rather than a mutually exclusive softmax distribution.
- **Why spectral indices for change detection instead of asking a VLM directly?** Spectral masks (`NDWI`, `NDBI`, `NDVI`) are grounded in physical pixel values, deterministic, cheap to compute, and produce auditable gained/lost area maps rather than hallucinated estimates.
- **How does the controller stay auditable and safe?** Every tool is registered with explicit `needs_images`, `needs_modalities`, and `allowed_params`. Mismatched inputs (like a change question with 1 image) are explicitly rejected and logged in the JSON execution trace rather than guessed.
- **Why combine Optical and SAR?** Optical sensors capture spectral material signatures (chlorophyll, water absorption, built-up SWIR) but fail under clouds/night; SAR measures structural/surface roughness backscatter through clouds and darkness, giving complementary confidence where both agree.
