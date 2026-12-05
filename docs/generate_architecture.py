"""Generate the SatQuery AI architecture diagram at docs/architecture.png."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt


def draw_architecture(out_path: str | Path = "docs/architecture.png") -> Path:
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=160)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7)
    ax.axis("off")
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    def box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center",
                color="#F8FAFC", fontsize=10.5, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                color="#CBD5E1", fontsize=8.5)

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#38BDF8", lw=1.8),
        )

    ax.text(5.5, 6.6, "SatQuery AI — Agentic Vision-Language Architecture",
            ha="center", va="center", color="#F8FAFC", fontsize=14, fontweight="bold")

    box(2.7, 5.5, 5.6, 0.72, "User Input (Gradio UI)", "1 or 2 GeoTIFFs (.tif/.tiff) + Natural Language Query", "#1E293B", "#38BDF8")
    arrow(5.5, 5.5, 5.5, 5.15)

    box(2.2, 4.35, 6.6, 0.72, "Input Validator (satquery/validator.py)", "Count, Format, CRS, Dimensions, Modality & Bounds Check", "#1E293B", "#22C55E")
    arrow(5.5, 4.35, 5.5, 4.0)

    box(1.8, 3.15, 7.4, 0.78, "Agentic Controller & Registry (satquery/agent/)", "Classify Task -> Verify Registry Contract -> Filter Params -> Log Trace", "#1E293B", "#A855F7")

    # Arrows to 4 specialist tools
    for tx in (1.45, 4.15, 6.85, 9.55):
        arrow(5.5, 3.15, tx, 2.55)

    box(0.3, 1.65, 2.3, 0.85, "Single-Image VQA", "VLM / Spectral Fallback\n+ Land-Cover Overlay", "#172554", "#60A5FA")
    box(3.0, 1.65, 2.3, 0.85, "Scene Captioning", "VLM / Spectral Summary\n+ Land-Cover Overlay", "#172554", "#60A5FA")
    box(5.7, 1.65, 2.3, 0.85, "Bi-Temporal Change", "NDWI/NDBI/NDVI Masks\n+ Gained/Lost Map", "#172554", "#60A5FA")
    box(8.4, 1.65, 2.3, 0.85, "Optical + SAR Fusion", "NDWI/NDBI + SAR dB Rules\n+ FusionNet Classifier", "#172554", "#60A5FA")

    for tx in (1.45, 4.15, 6.85, 9.55):
        arrow(tx, 1.65, 5.5, 1.1)

    box(1.9, 0.25, 7.2, 0.8, "Evidence Builder & Auditable Output", "Grounded Text Answer | Confidence Score | Visual Evidence Map | JSON Trace", "#0F291E", "#10B981")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


if __name__ == "__main__":
    p = draw_architecture()
    print(f"Saved architecture diagram to {p}")
