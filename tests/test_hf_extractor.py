"""Checks HFExtractor's batching and decoding with a tiny randomly initialized model.

No download needed: the model and a character-level tokenizer are built locally.
Skipped when torch/transformers are not installed. Set RUN_MODEL_TESTS=1 to also
run the real Qwen model.
"""

import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from doc2json.inference import HFExtractor  # noqa: E402

CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


@pytest.fixture(scope="module")
def tiny():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    chars = sorted(set(map(chr, range(32, 127))) | set("äöüÄÖÜß€£\n"))
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2} | {c: i + 3 for i, c in enumerate(chars)}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    core.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )
    tokenizer.chat_template = CHAT_TEMPLATE

    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=4096,
        pad_token_id=0,
        eos_token_id=1,
    )
    return Qwen2ForCausalLM(config), tokenizer


def test_generate_returns_only_new_text(tiny):
    model, tokenizer = tiny
    extractor = HFExtractor(model=model, tokenizer=tokenizer, device="cpu", max_new_tokens=5)
    outputs = extractor.generate(["Rechnung Nr. 1", "A much longer second document text"])

    assert len(outputs) == 2
    assert all(len(o) <= 5 for o in outputs)
    assert "Rechnung" not in outputs[0]  # prompt is not echoed
    assert tokenizer.padding_side == "left"


def test_batching_does_not_change_greedy_output(tiny):
    model, tokenizer = tiny
    extractor = HFExtractor(model=model, tokenizer=tokenizer, device="cpu", max_new_tokens=5)
    alone = extractor.generate(["short doc"])
    together = extractor.generate(["short doc", "a considerably longer document in a batch"])
    assert alone[0] == together[0]


def test_prompt_contains_system_prompt_and_document(tiny):
    model, tokenizer = tiny
    extractor = HFExtractor(model=model, tokenizer=tokenizer, device="cpu")
    prompt = extractor.prompt("Invoice INV-1")
    assert prompt.startswith("<|system|>You extract structured data")
    assert "Document:\n\nInvoice INV-1" in prompt
    assert prompt.endswith("<|assistant|>")


@pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1", reason="downloads a real model")
def test_real_qwen_returns_json():
    extractor = HFExtractor(max_new_tokens=200)
    [output] = extractor.generate(["Rechnung Nr. RE-1\nDatum: 01.02.2026\nGesamt: 10,00 €"])
    assert "{" in output
