"""Build train/val/test splits as chat-format JSONL for supervised fine-tuning."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .generator import DocumentGenerator, Sample
from .prompts import chat_messages

SPLITS = ("train", "val", "test")


def to_record(sample: Sample) -> dict:
    return {
        "id": sample.id,
        "messages": chat_messages(sample.text, sample.fields),
        "meta": {
            "document_type": sample.fields.document_type,
            "language": sample.fields.language,
            "noisy": sample.noisy,
        },
    }


def stratified_split(
    samples: list[Sample], val_frac: float, test_frac: float, seed: int
) -> dict[str, list[Sample]]:
    """Split so each (document type, language) group is spread evenly across splits."""
    if val_frac + test_frac >= 1:
        raise ValueError("val_frac + test_frac must be below 1")

    groups: dict[tuple[str, str], list[Sample]] = defaultdict(list)
    for s in samples:
        groups[(s.fields.document_type, s.fields.language)].append(s)

    rng = random.Random(seed)
    splits: dict[str, list[Sample]] = {name: [] for name in SPLITS}
    for key in sorted(groups):
        group = groups[key]
        rng.shuffle(group)
        n_test = round(len(group) * test_frac)
        n_val = round(len(group) * val_frac)
        splits["test"].extend(group[:n_test])
        splits["val"].extend(group[n_test : n_test + n_val])
        splits["train"].extend(group[n_test + n_val :])

    for name in SPLITS:
        rng.shuffle(splits[name])
    return splits


def write_jsonl(records: Iterable[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_dataset(
    out_dir: str | Path,
    n: int = 3000,
    seed: int = 42,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    noise_probability: float = 0.3,
) -> dict[str, int]:
    out_dir = Path(out_dir)
    generator = DocumentGenerator(seed=seed, noise_probability=noise_probability)
    splits = stratified_split(generator.generate_many(n), val_frac, test_frac, seed)
    return {
        name: write_jsonl((to_record(s) for s in samples), out_dir / f"{name}.jsonl")
        for name, samples in splits.items()
    }


@dataclass
class SplitStats:
    examples: int
    by_type: Counter
    by_language: Counter
    noisy: int
    avg_document_chars: float
    max_document_chars: int

    def as_markdown(self, name: str) -> str:
        types = ", ".join(f"{k} {v}" for k, v in sorted(self.by_type.items()))
        langs = ", ".join(f"{k} {v}" for k, v in sorted(self.by_language.items()))
        return (
            f"| {name} | {self.examples} | {types} | {langs} | {self.noisy} "
            f"| {self.avg_document_chars:.0f} | {self.max_document_chars} |"
        )


def split_stats(records: list[dict]) -> SplitStats:
    lengths = [len(r["messages"][1]["content"]) for r in records]
    return SplitStats(
        examples=len(records),
        by_type=Counter(r["meta"]["document_type"] for r in records),
        by_language=Counter(r["meta"]["language"] for r in records),
        noisy=sum(r["meta"]["noisy"] for r in records),
        avg_document_chars=sum(lengths) / len(lengths) if lengths else 0.0,
        max_document_chars=max(lengths, default=0),
    )


def stats_table(data_dir: str | Path) -> str:
    data_dir = Path(data_dir)
    rows = [
        "| split | examples | types | languages | noisy | avg chars | max chars |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in SPLITS:
        path = data_dir / f"{name}.jsonl"
        if path.exists():
            rows.append(split_stats(read_jsonl(path)).as_markdown(name))
    return "\n".join(rows)
