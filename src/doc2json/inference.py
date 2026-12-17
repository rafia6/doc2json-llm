"""Run a (base or fine-tuned) model over a dataset split and store its raw outputs."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from .dataset import read_jsonl
from .prompts import chat_messages

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


class Extractor(Protocol):
    def generate(self, texts: list[str]) -> list[str]:
        """Return the raw model output for each document text."""
        ...


def pick_dtype(device: str):
    """bf16 where the GPU supports it, fp16 on older GPUs (e.g. Colab's T4), fp32 on CPU."""
    import torch

    if not device.startswith("cuda"):
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


class HFExtractor:
    """Greedy decoding with a Hugging Face causal LM, optionally with a LoRA adapter."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        adapter: str | None = None,
        device: str | None = None,
        max_new_tokens: int = 256,
        model=None,
        tokenizer=None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = max_new_tokens

        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.padding_side = "left"  # decoder-only models generate after the prompt
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if model is None:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=pick_dtype(self.device))
            if adapter:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, adapter)
        self.model = model.to(self.device).eval()

    def prompt(self, text: str) -> str:
        return self.tokenizer.apply_chat_template(
            chat_messages(text), tokenize=False, add_generation_prompt=True
        )

    def generate(self, texts: list[str]) -> list[str]:
        import torch

        batch = self.tokenizer(
            [self.prompt(t) for t in texts], return_tensors="pt", padding=True
        ).to(self.device)
        with torch.inference_mode():
            output = self.model.generate(
                **batch,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_tokens = output[:, batch["input_ids"].shape[1] :]
        return self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def _batches(items: list, size: int) -> Iterator[list]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def predict_file(
    extractor: Extractor,
    data_path: str | Path,
    out_path: str | Path,
    batch_size: int = 8,
    limit: int | None = None,
) -> int:
    """Write one JSON line per document: id, raw output and seconds per document."""
    records = read_jsonl(Path(data_path))[:limit]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for batch in _batches(records, batch_size):
            texts = [r["messages"][1]["content"].removeprefix("Document:\n\n") for r in batch]
            start = time.perf_counter()
            outputs = extractor.generate(texts)
            per_doc = (time.perf_counter() - start) / len(batch)
            for record, output in zip(batch, outputs, strict=True):
                line = {"id": record["id"], "output": output, "seconds": round(per_doc, 4)}
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
    return len(records)
