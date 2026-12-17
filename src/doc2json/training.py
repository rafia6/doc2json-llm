"""LoRA fine-tuning on the chat-format dataset.

The loss is computed on the assistant's JSON only: prompt tokens (system prompt
and document) are masked out, so the model learns to produce the answer instead
of spending capacity on reproducing the input.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .dataset import read_jsonl

IGNORE_INDEX = -100


@dataclass
class LoraSettings:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class TrainConfig:
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    train_file: str = "data/train.jsonl"
    val_file: str = "data/val.jsonl"
    output_dir: str = "adapters/qwen2.5-0.5b-doc2json"
    max_length: int = 1024
    epochs: float = 2.0
    learning_rate: float = 2e-4
    batch_size: int = 8
    gradient_accumulation_steps: int = 2
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    logging_steps: int = 10
    eval_steps: int = 100
    gradient_checkpointing: bool = True
    seed: int = 42
    lora: LoraSettings = field(default_factory=LoraSettings)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        import yaml

        raw = yaml.safe_load(Path(path).read_text()) or {}
        lora = LoraSettings(**raw.pop("lora", {}))
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw, lora=lora)


def encode_example(tokenizer, messages: list[dict], max_length: int) -> dict | None:
    """Tokenize one conversation; labels are -100 everywhere except the answer.

    Returns None if the example doesn't fit into `max_length`: truncating would cut
    off the JSON the model is supposed to learn.
    """
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(messages, tokenize=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("chat template renders the prompt differently with and without answer")

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(full_text[len(prompt_text) :], add_special_tokens=False)["input_ids"]
    input_ids = prompt_ids + answer_ids
    if len(input_ids) > max_length:
        return None
    return {
        "input_ids": input_ids,
        "labels": [IGNORE_INDEX] * len(prompt_ids) + answer_ids,
    }


def encode_file(tokenizer, path: str | Path, max_length: int) -> tuple[list[dict], int]:
    examples, skipped = [], 0
    for record in read_jsonl(Path(path)):
        encoded = encode_example(tokenizer, record["messages"], max_length)
        if encoded is None:
            skipped += 1
        else:
            examples.append(encoded)
    return examples, skipped


class PaddingCollator:
    """Right-pads a batch; padded label positions are ignored by the loss."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict]) -> dict:
        import torch

        width = max(len(ex["input_ids"]) for ex in batch)
        input_ids, labels, attention = [], [], []
        for ex in batch:
            pad = width - len(ex["input_ids"])
            input_ids.append(ex["input_ids"] + [self.pad_token_id] * pad)
            labels.append(ex["labels"] + [IGNORE_INDEX] * pad)
            attention.append([1] * len(ex["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attention),
        }


def train(
    config: TrainConfig,
    dry_run: bool = False,
    model=None,
    tokenizer=None,
) -> dict:
    """Fine-tune with LoRA and save the adapter. Returns the final metrics.

    `dry_run` trains for two steps on a handful of examples, which is enough to check
    the whole pipeline on a CPU before paying for GPU time.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    tokenizer = tokenizer or AutoTokenizer.from_pretrained(config.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_set, skipped_train = encode_file(tokenizer, config.train_file, config.max_length)
    val_set, skipped_val = encode_file(tokenizer, config.val_file, config.max_length)
    if dry_run:
        train_set, val_set = train_set[:8], val_set[:4]

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    if model is None:
        dtype = torch.bfloat16 if use_bf16 else torch.float32
        model = AutoModelForCausalLM.from_pretrained(config.model_id, dtype=dtype)

    model = get_peft_model(
        model,
        LoraConfig(
            r=config.lora.r,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            target_modules=config.lora.target_modules,
            task_type="CAUSAL_LM",
        ),
    )
    trainable, total = model.get_nb_trainable_parameters()

    accumulation = 1 if dry_run else config.gradient_accumulation_steps
    steps_per_epoch = math.ceil(len(train_set) / (config.batch_size * accumulation))
    total_steps = 2 if dry_run else math.ceil(steps_per_epoch * config.epochs)
    print(
        f"Training on {len(train_set)} examples (validation {len(val_set)}), "
        f"batch size {config.batch_size} x accumulation {accumulation}, {total_steps} steps, "
        f"gradient checkpointing {'on' if config.gradient_checkpointing else 'off'}"
    )

    args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.epochs,
        max_steps=2 if dry_run else -1,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=accumulation,
        warmup_steps=int(total_steps * config.warmup_ratio),
        weight_decay=config.weight_decay,
        lr_scheduler_type="cosine",
        logging_steps=1 if dry_run else config.logging_steps,
        eval_strategy="steps",
        eval_steps=1 if dry_run else config.eval_steps,
        save_strategy="no",
        gradient_checkpointing=config.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=use_bf16,
        fp16=use_fp16,
        seed=config.seed,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_set,
        eval_dataset=val_set,
        data_collator=PaddingCollator(tokenizer.pad_token_id),
    )
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    out = Path(config.output_dir)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)

    metrics = {
        "train_loss": train_result.training_loss,
        "eval_loss": eval_metrics["eval_loss"],
        "train_examples": len(train_set),
        "skipped_too_long": skipped_train + skipped_val,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "dry_run": dry_run,
        "config": asdict(config),
    }
    (out / "training_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
