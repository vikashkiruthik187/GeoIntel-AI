# SatQuery AI

An agentic vision-language assistant that answers natural-language questions about single, bi-temporal, and optical+SAR satellite imagery with grounded visual evidence and an auditable execution trace.

![SatQuery AI Architecture](docs/architecture.png)

## The Problem
Satellite imagery requires domain expertise to interpret across multispectral bands, multi-date pairs, and radar (SAR) backscatter. **SatQuery AI** bridges that gap by validating geospatial inputs, routing each query through an explicit tool registry, and returning a pixel-grounded answer, visual overlay, confidence score, and JSON execution trace.

Three core questions it answers:
1. **Single-image VQA / Captioning:** *"Is there water or built-up area in this scene?"* / *"Describe what is in this satellite image."*
2. **Bi-temporal Change Detection:** *"Has the built-up area changed between the two dates?"*
3. **Optical + SAR Fusion:** *"Detect water using optical and SAR fusion."*

## How the Controller & Auditable Trace Work
1. **Input Validator (`satquery/validator.py`):** Verifies image count (1 or 2), `.tif/.tiff` format, readability via `rasterio`, CRS match, dimension match, and emits non-fatal warnings if spatial bounds differ.
2. **Tool Registry (`satquery/agent/registry.py`):** Every tool explicitly declares `needs_images`, `needs_modalities`, and `allowed_params`.
3. **Agentic Controller (`satquery/agent/controller.py`):** Classifies the task (`vqa`, `caption`, `change`, `fusion`, or `unsupported`), enforces registry compatibility (rejecting mismatches instead of guessing — e.g., a change query with only 1 image), runs the selected tool with filtered parameters, and logs an auditable JSON trace (`query`, `n_images`, `modalities`, `task`, `status`, `tools`, `params`, `latency_s`, `confidence`).

## Evaluation Results

> **Honesty note:** Only numbers directly measured on this machine are filled in below. Dataset-scale BigEarthNet, RSVQA/VRSBench, and CDVQA evaluations are provided as ready-to-run scripts for a 16 GB Kaggle/Colab GPU.

| What to measure | Metric | Data / Slice | Measured Result |
| --- | --- | --- | --- |
| Router correctness | Task-selection accuracy | 25 curated test queries (`eval/eval_router.py`) | **25 / 25 (100.0%)** |
| Query latency (CPU fallback) | Seconds per query | 10 runs across sample tasks (`eval/eval_cls.py`) | **0.0213 s mean (0.0526 s max)** |
| Bi-temporal change (smoke) | Verdict exact match | `samples/sentinel2_t1.tif` vs `t2.tif` (2 queries) | **2 / 2 (100.0%, +97.3% built-up)** |
| Single-image VQA (fallback smoke) | Prefix / exact match | `samples/single_scene.tif` (3 queries, CPU fallback) | **3 / 3 prefix (0 / 3 strict exact)** |
| Adapted CNN vs baseline | Micro-F1 / Macro-F1 | BigEarthNet subset (5k/1k/1k, seed 42, Kaggle GPU) | Run `training/train_cnn.py` |
| Fusion vs single-sensor | Micro-F1 | BigEarthNet S1+S2 subset (seed 42, Kaggle GPU) | Run `training/train_fusion.py` |
| Single-image VQA (VLM) | Exact-match accuracy | RSVQA / VRSBench slice (200-500 items, GPU) | Run `eval/eval_vqa.py --vqa-jsonl ...` |
| Change-based VQA | Exact-match accuracy | CDVQA slice (GPU) | Run `eval/eval_change.py --cdvqa-jsonl ...` |

## Quickstart (Under 10 Minutes)

### 1. Environment & Dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```
*(If `rasterio` fails with `pip` on Windows, install it via `conda install -c conda-forge rasterio` or run the geospatial training notebooks on Kaggle.)*

### 2. Generate Sample GeoTIFFs & Run Tests
```bash
python -m samples.generate_samples
python -m pytest -v
python -m eval.eval_router
```

### 3. Launch the Gradio Web App
```bash
python app.py
```
By default on CPU machines without downloaded VLM weights, single-image VQA/captioning uses a deterministic spectral-index fallback (`NDWI`/`NDBI`/`NDVI`) so the app responds immediately with real pixel overlays. To enable full Hugging Face VLM inference (recommended on GPU):
```bash
# Windows PowerShell
$env:SATQUERY_LOAD_VLM="1"
$env:SATQUERY_VLM_ID="HuggingFaceTB/SmolVLM-Instruct"
python app.py
```

### 4. Remote-Sensing Training & Evaluation (Kaggle / Colab T4 GPU)
```bash
# 1) Prepare BigEarthNet subset (or synthetic smoke archive)
python -m training.prepare_subset --output data/bigearthnet_smoke.npz

# 2) Safe-path ResNet-18 adaptation on BigEarthNet
python -m training.train_cnn --data data/bigearthnet_subset.npz --epochs 15

# 3) Optical-only vs SAR-only vs FusionNet benchmark
python -m training.train_fusion --data data/bigearthnet_subset.npz --epochs 15

# 4) Stretch: LoRA VLM fine-tuning on RS VQA JSONL
python -m training.train_vlm --train-jsonl data/rsvqa_train.jsonl --epochs 1
```

## Limitations & Future Work
- **Sample vs Benchmark Scale:** Local verification uses synthetic Sentinel-1/2 GeoTIFFs and a smoke NPZ archive; full benchmark numbers require running the training/evaluation scripts on Kaggle/Colab GPU with BigEarthNet, RSVQA, VRSBench, and CDVQA subsets.
- **Spectral Threshold Sensitivity:** Default `NDWI > 0.0`, `NDBI > 0.0`, `NDVI < 0.3`, and `SAR VV < -18 dB` thresholds are starting points and should be tuned per biome/sensor.
- **Co-registration & Clouds:** Optical+SAR and bi-temporal pairs assume co-registered GeoTIFFs; heavy cloud cover degrades optical masks (partially mitigated by SAR fusion).
- **Future Work:** Add a small LLM router with rule fallback, Siamese learned change detection, and bounding-box visual grounding.

## Credits & Note
- Independent project inspired by **ISRO Problem Statement SIH26167** (Smart India Hackathon 2026 catalogue). Not an official SIH submission or entry.
- Designed for open remote-sensing datasets: **BigEarthNet** (S1/S2), **RSVQA**, **VRSBench**, and **CDVQA** (respect each dataset's official license and terms before redistributing).
