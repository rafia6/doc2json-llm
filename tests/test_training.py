import copy
import json

import pytest

from doc2json.dataset import build_dataset, read_jsonl
from doc2json.training import (
    IGNORE_INDEX,
    PaddingCollator,
    TrainConfig,
    encode_example,
    encode_file,
    train,
)

MESSAGES = [
    {"role": "system", "content": "Extract."},
    {"role": "user", "content": "Rechnung 42"},
    {"role": "assistant", "content": '{"invoice_number": "42"}'},
]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    build_dataset(out, n=60, seed=0)
    return out


def test_config_defaults_and_yaml(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("epochs: 1\nlearning_rate: 1.0e-4\nlora:\n  r: 8\n")
    config = TrainConfig.from_yaml(path)
    assert config.epochs == 1 and config.learning_rate == 1e-4
    assert config.lora.r == 8 and config.lora.alpha == 32
    assert "q_proj" in config.lora.target_modules


def test_repo_config_loads():
    config = TrainConfig.from_yaml("configs/qwen2.5-0.5b-lora.yaml")
    assert config.model_id == "Qwen/Qwen2.5-0.5B-Instruct"


def test_unknown_config_key(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("epoch: 1\n")
    with pytest.raises(ValueError, match="epoch"):
        TrainConfig.from_yaml(path)


def test_only_the_answer_is_trained_on(tiny_model_and_tokenizer):
    _, tokenizer = tiny_model_and_tokenizer
    example = encode_example(tokenizer, MESSAGES, max_length=512)

    assert len(example["input_ids"]) == len(example["labels"])
    trained = [
        t
        for t, label in zip(example["input_ids"], example["labels"], strict=True)
        if label != IGNORE_INDEX
    ]
    assert tokenizer.decode(trained).startswith('{"invoice_number": "42"}')
    assert "Rechnung" not in tokenizer.decode(trained)


def test_too_long_examples_are_skipped(tiny_model_and_tokenizer):
    _, tokenizer = tiny_model_and_tokenizer
    assert encode_example(tokenizer, MESSAGES, max_length=10) is None


def test_encode_file(tiny_model_and_tokenizer, data):
    _, tokenizer = tiny_model_and_tokenizer
    examples, skipped = encode_file(tokenizer, data / "val.jsonl", max_length=4096)
    assert skipped == 0
    assert len(examples) == len(read_jsonl(data / "val.jsonl"))


def test_collator_pads_and_masks():
    pytest.importorskip("torch")
    batch = PaddingCollator(pad_token_id=0)(
        [
            {"input_ids": [5, 6, 7], "labels": [IGNORE_INDEX, 6, 7]},
            {"input_ids": [5], "labels": [5]},
        ]
    )
    assert batch["input_ids"].tolist() == [[5, 6, 7], [5, 0, 0]]
    assert batch["labels"].tolist() == [[IGNORE_INDEX, 6, 7], [5, IGNORE_INDEX, IGNORE_INDEX]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def test_dry_run_trains_and_saves_adapter(tiny_model_and_tokenizer, data, tmp_path):
    pytest.importorskip("peft")
    model, tokenizer = tiny_model_and_tokenizer
    config = TrainConfig(
        train_file=str(data / "train.jsonl"),
        val_file=str(data / "val.jsonl"),
        output_dir=str(tmp_path / "adapter"),
        max_length=4096,
        batch_size=2,
        gradient_checkpointing=True,
    )
    metrics = train(config, dry_run=True, model=copy.deepcopy(model), tokenizer=tokenizer)

    assert metrics["train_examples"] == 8
    assert metrics["eval_loss"] > 0
    assert 0 < metrics["trainable_parameters"] < metrics["total_parameters"]
    saved = tmp_path / "adapter"
    assert (saved / "adapter_config.json").exists()
    assert json.loads((saved / "training_metrics.json").read_text())["dry_run"] is True
