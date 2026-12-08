"""Turn raw model output into a dict of fields.

Small models often wrap the JSON in code fences, add a sentence before or
after it, leave a trailing comma, or get cut off at the token limit. This
module recovers what it can and records what went wrong, so evaluation can
tell formatting failures apart from extraction errors.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from pydantic import ValidationError

from .schema import FIELD_NAMES, DocumentFields

FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
SMART_QUOTES = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'"})


@dataclass
class ParseResult:
    data: dict | None
    repaired: bool = False
    schema_errors: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def valid_json(self) -> bool:
        return self.data is not None

    @property
    def schema_valid(self) -> bool:
        return self.data is not None and not self.schema_errors


def extract_json_block(text: str) -> str | None:
    """Return the first JSON object in `text`, or what there is of it if it was cut off."""
    fenced = FENCE.search(text)
    if fenced:
        text = fenced.group(1)

    start = text.find("{")
    if start == -1:
        return None

    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]  # unbalanced: probably truncated


def repair_json(text: str) -> str:
    """Fix the formatting mistakes small models make most often."""
    text = text.translate(SMART_QUOTES).strip()
    text = re.sub(r"\bNone\b", "null", text)
    text = re.sub(r"\bTrue\b", "true", text)
    text = re.sub(r"\bFalse\b", "false", text)
    if '"' not in text:
        text = text.replace("'", '"')
    text = re.sub(r",\s*([}\]])", r"\1", text)

    # Truncated output: drop a dangling key or half-written value, then close the object.
    if text.count("{") > text.count("}"):
        if text.count('"') % 2:
            text += '"'
        text = re.sub(r',\s*"[^"]*"\s*:?\s*"?$', "", text)
        text = re.sub(r":\s*$", ": null", text)
        text = text.rstrip().rstrip(",")
        text += "}" * (text.count("{") - text.count("}"))
    return text


def _coerce(obj: dict) -> tuple[dict, list[str]]:
    """Keep the schema's keys (missing ones become null) and report schema violations."""
    data = {name: obj.get(name) for name in FIELD_NAMES}
    errors = [f"unexpected key: {key}" for key in obj if key not in FIELD_NAMES]
    try:
        DocumentFields(**data)
    except ValidationError as exc:
        errors += [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
    return data, errors


def parse_output(text: str) -> ParseResult:
    block = extract_json_block(text)
    if block is None:
        return ParseResult(data=None, error="no JSON object found")

    repaired = False
    try:
        obj = json.loads(block)
    except json.JSONDecodeError:
        try:
            obj = json.loads(repair_json(block))
            repaired = True
        except json.JSONDecodeError as exc:
            return ParseResult(data=None, error=f"invalid JSON: {exc.msg}")

    if not isinstance(obj, dict):
        return ParseResult(data=None, error="JSON is not an object")

    data, schema_errors = _coerce(obj)
    return ParseResult(data=data, repaired=repaired, schema_errors=schema_errors)


@dataclass
class ParseStats:
    total: int
    valid_json: int
    repaired: int
    schema_valid: int
    errors: Counter

    def as_dict(self) -> dict:
        return {
            "total": self.total,
            "valid_json": self.valid_json,
            "repaired": self.repaired,
            "schema_valid": self.schema_valid,
            "top_errors": self.errors.most_common(5),
        }


def parse_stats(results: Iterable[ParseResult]) -> ParseStats:
    results = list(results)
    errors: Counter = Counter()
    for r in results:
        if r.error:
            errors[r.error] += 1
        for e in r.schema_errors:
            errors[e.split(":")[0]] += 1
    return ParseStats(
        total=len(results),
        valid_json=sum(r.valid_json for r in results),
        repaired=sum(r.repaired for r in results),
        schema_valid=sum(r.schema_valid for r in results),
        errors=errors,
    )
