"""Stretch remote-sensing adaptation: LoRA fine-tuning of a small VLM on RS VQA data.

Intended for Kaggle/Colab GPU (16 GB VRAM, fp16). Reads a JSONL file where each line
contains {"image_path": "...", "question": "...", "answer": "..."}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor

try:
    from transformers import AutoModelForImageTextToText as AutoVLM
except ImportError:
    from transformers import AutoModelForVision2Seq as AutoVLM

from satquery.indices import to_rgb_pil


class RSVQADataset(Dataset):
    """JSONL dataset of (image_path, question, answer) pairs for VLM LoRA tuning."""

    def __init__(self, jsonl_path: str | Path, max_samples: int | None = None) -> None:
        self.items: list[dict[str, str]] = []
        with open(jsonl_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    self.items.append(json.loads(line))
                    if max_samples and len(self.items) >= max_samples:
                        break

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.items[idx]
        path = row["image_path"]
        image = to_rgb_pil(path) if path.lower().endswith((".tif", ".tiff")) else Image.open(path).convert("RGB")
        return {
            "image": image,
            "question": row["question"],
            "answer": row["answer"],
        }


def make_collate_fn(processor: Any):
    """Format prompt + answer with the model's chat template and mask prompt tokens with -100."""

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        images = [b["image"] for b in batch]
        full_texts: list[str] = []
        prompt_texts: list[str] = []

        for b in batch:
            prompt_msgs = [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": b["question"]}],
                }
            ]
            full_msgs = prompt_msgs + [
                {"role": "assistant", "content": [{"type": "text", "text": b["answer"]}]}
            ]
            prompt_texts.append(processor.apply_chat_template(prompt_msgs, add_generation_prompt=True))
            full_texts.append(processor.apply_chat_template(full_msgs, add_generation_prompt=False))

        inputs = processor(images=images, text=full_texts, padding=True, return_tensors="pt")
        prompt_only = processor(images=images, text=prompt_texts, padding=True, return_tensors="pt")

        labels = inputs["input_ids"].clone()
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        # Mask prompt tokens so loss is computed exclusively on answer tokens.
        for i in range(len(batch)):
            prompt_len = int((prompt_only["attention_mask"][i] == 1).sum().item())
            labels[i, :prompt_len] = -100

        inputs["labels"] = labels
        return inputs

    return collate


def train_lora(
    model_id: str,
    train_jsonl: str | Path,
    output_dir: str | Path = "checkpoints/lora_v1",
    epochs: int = 1,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 1e-4,
    max_samples: int = 3000,
) -> None:
    """Attach LoRA adapters and fine-tune on RS VQA examples."""
    if not torch.cuda.is_available():
        raise RuntimeError("VLM LoRA fine-tuning requires a CUDA GPU (e.g., Kaggle T4).")

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoVLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    dataset = RSVQADataset(train_jsonl, max_samples=max_samples)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(processor),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        running_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / grad_accum
            loss.backward()
            running_loss += float(outputs.loss.item())

            if step % grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

            if step % 50 == 0:
                print(f"Epoch {epoch} step {step}/{len(loader)} avg_loss={running_loss / step:.4f}")

        ckpt = out_path / f"epoch_{epoch}"
        model.save_pretrained(ckpt)
        print(f"Saved LoRA adapter checkpoint to {ckpt}")

    model.save_pretrained(out_path)
    print(f"Saved final LoRA adapter to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune a small VLM on RS VQA data.")
    parser.add_argument("--model-id", type=str, default="HuggingFaceTB/SmolVLM-Instruct")
    parser.add_argument("--train-jsonl", type=str, required=True)
    parser.add_argument("--out", type=str, default="checkpoints/lora_v1")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-samples", type=int, default=3000)
    args = parser.parse_args()

    train_lora(
        model_id=args.model_id,
        train_jsonl=args.train_jsonl,
        output_dir=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
