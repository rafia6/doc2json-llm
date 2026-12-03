"""Evaluation of extracted fields against the gold labels.

Values are normalized before comparison, so "1.234,56" and "1234.56" or
"2026-11-23" and "23.11.2026" count as the same answer. Names are compared
fuzzily because OCR noise can make the exact spelling unrecoverable.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher

from .schema import FIELD_NAMES

NAME_FIELDS = {"sender", "recipient"}
NAME_SIMILARITY = 0.85
NULL_STRINGS = {"", "null", "none", "n/a", "na", "-"}
DATE_FORMATS = ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%Y/%m/%d")


def _is_null(value) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in NULL_STRINGS)


def normalize_text(value) -> str:
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def normalize_date(value) -> str | None:
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def normalize_amount(value) -> str | None:
    text = re.sub(r"[^\d,.\-]", "", str(value))
    if "," in text and "." in text:
        # whichever separator comes last is the decimal separator
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        head, _, tail = text.rpartition(",")
        text = f"{head.replace(',', '')}.{tail}" if len(tail) != 3 else text.replace(",", "")
    try:
        return f"{Decimal(text):.2f}"
    except InvalidOperation:
        return None


def normalize(field_name: str, value):
    if _is_null(value):
        return None
    if field_name in {"date", "due_date"}:
        return normalize_date(value)
    if field_name == "total_amount":
        return normalize_amount(value)
    if field_name in {"iban", "currency", "invoice_number"}:
        return re.sub(r"\s+", "", str(value)).upper()
    return normalize_text(value)


def values_match(field_name: str, gold, pred) -> bool:
    g, p = normalize(field_name, gold), normalize(field_name, pred)
    if g is None or p is None:
        return g is None and p is None
    if field_name in NAME_FIELDS:
        return SequenceMatcher(None, g, p).ratio() >= NAME_SIMILARITY
    return g == p


@dataclass
class FieldCounts:
    correct: int = 0
    total: int = 0
    tp: int = 0  # gold has a value and the prediction matches it
    fp: int = 0  # prediction has a value that is wrong or should be null
    fn: int = 0  # gold has a value the prediction missed or got wrong

    def add(self, field_name: str, gold, pred) -> None:
        match = values_match(field_name, gold, pred)
        gold_null, pred_null = _is_null(gold), _is_null(pred)
        self.total += 1
        self.correct += match
        if match and not gold_null:
            self.tp += 1
        if not match and not pred_null:
            self.fp += 1
        if not match and not gold_null:
            self.fn += 1

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0


@dataclass
class EvalReport:
    n: int
    valid_json: int
    exact_documents: int
    fields: dict[str, FieldCounts]
    by_language: dict[str, EvalReport] = field(default_factory=dict)

    @property
    def valid_rate(self) -> float:
        return self.valid_json / self.n if self.n else 0.0

    @property
    def exact_rate(self) -> float:
        return self.exact_documents / self.n if self.n else 0.0

    @property
    def field_accuracy(self) -> float:
        total = sum(c.total for c in self.fields.values())
        return sum(c.correct for c in self.fields.values()) / total if total else 0.0

    @property
    def micro_f1(self) -> float:
        tp = sum(c.tp for c in self.fields.values())
        fp = sum(c.fp for c in self.fields.values())
        fn = sum(c.fn for c in self.fields.values())
        return 2 * tp / (2 * tp + fp + fn) if tp else 0.0

    def summary(self) -> dict[str, float]:
        return {
            "documents": self.n,
            "valid_json": round(self.valid_rate, 4),
            "field_accuracy": round(self.field_accuracy, 4),
            "micro_f1": round(self.micro_f1, 4),
            "exact_documents": round(self.exact_rate, 4),
        }

    def to_markdown(self) -> str:
        s = self.summary()
        lines = [
            "| metric | value |",
            "| --- | --- |",
            f"| documents | {s['documents']} |",
            f"| valid JSON | {s['valid_json']:.1%} |",
            f"| field accuracy | {s['field_accuracy']:.1%} |",
            f"| micro F1 | {s['micro_f1']:.3f} |",
            f"| all fields correct | {s['exact_documents']:.1%} |",
            "",
            "| field | accuracy |",
            "| --- | --- |",
        ]
        lines += [f"| {name} | {c.accuracy:.1%} |" for name, c in self.fields.items()]
        if self.by_language:
            lines += [
                "",
                "| language | documents | field accuracy | micro F1 |",
                "| --- | --- | --- | --- |",
            ]
            for lang, sub in sorted(self.by_language.items()):
                lines.append(
                    f"| {lang} | {sub.n} | {sub.field_accuracy:.1%} | {sub.micro_f1:.3f} |"
                )
        return "\n".join(lines)


def _evaluate(golds: list[dict], preds: list[dict | None]) -> EvalReport:
    fields = {name: FieldCounts() for name in FIELD_NAMES}
    valid = exact = 0
    for gold, pred in zip(golds, preds, strict=True):
        valid += pred is not None
        pred = pred or {}
        all_correct = True
        for name in FIELD_NAMES:
            fields[name].add(name, gold.get(name), pred.get(name))
            all_correct &= values_match(name, gold.get(name), pred.get(name))
        exact += all_correct
    return EvalReport(n=len(golds), valid_json=valid, exact_documents=exact, fields=fields)


def evaluate(golds: list[dict], preds: list[dict | None]) -> EvalReport:
    """Score predictions against gold labels.

    `preds[i]` is the parsed JSON for document i, or None if the model's output
    could not be parsed. Unparseable outputs count as wrong on every field that
    has a gold value.
    """
    report = _evaluate(golds, preds)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, gold in enumerate(golds):
        groups[str(gold.get("language"))].append(i)
    report.by_language = {
        lang: _evaluate([golds[i] for i in idx], [preds[i] for i in idx])
        for lang, idx in groups.items()
    }
    return report
