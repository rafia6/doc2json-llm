"""Checks HFExtractor's batching and decoding with a tiny randomly initialized model.

No download needed: the model and a character-level tokenizer are built locally.
Skipped when torch/transformers are not installed. Set RUN_MODEL_TESTS=1 to also
run the real Qwen model.
"""

import os

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

import torch  # noqa: E402

from doc2json.inference import HFExtractor, pick_dtype  # noqa: E402


def test_generate_returns_only_new_text(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer
    extractor = HFExtractor(model=model, tokenizer=tokenizer, device="cpu", max_new_tokens=5)
    outputs = extractor.generate(["Rechnung Nr. 1", "A much longer second document text"])

    assert len(outputs) == 2
    assert all(len(o) <= 5 for o in outputs)
    assert "Rechnung" not in outputs[0]  # prompt is not echoed
    assert tokenizer.padding_side == "left"


def test_batching_does_not_change_greedy_output(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer
    extractor = HFExtractor(model=model, tokenizer=tokenizer, device="cpu", max_new_tokens=5)
    alone = extractor.generate(["short doc"])
    together = extractor.generate(["short doc", "a considerably longer document in a batch"])
    assert alone[0] == together[0]


def test_prompt_contains_system_prompt_and_document(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer
    extractor = HFExtractor(model=model, tokenizer=tokenizer, device="cpu")
    prompt = extractor.prompt("Invoice INV-1")
    assert prompt.startswith("<|system|>You extract structured data")
    assert "Document:\n\nInvoice INV-1" in prompt
    assert prompt.endswith("<|assistant|>")


def test_cpu_uses_float32():
    assert pick_dtype("cpu") == torch.float32


@pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1", reason="downloads a real model")
def test_real_qwen_returns_json():
    extractor = HFExtractor(max_new_tokens=200)
    [output] = extractor.generate(["Rechnung Nr. RE-1\nDatum: 01.02.2026\nGesamt: 10,00 €"])
    assert "{" in output
