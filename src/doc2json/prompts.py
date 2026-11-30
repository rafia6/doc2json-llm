"""Prompt shared by training and inference, so the model sees the same format in both."""

from __future__ import annotations

import json

from .schema import DocumentFields

SYSTEM_PROMPT = """You extract structured data from business documents (German or English).
Return only a JSON object with exactly these keys:
document_type ("invoice", "reminder" or "letter"), language ("de" or "en"), sender,
recipient, date, invoice_number, total_amount, currency, due_date, iban.
Rules: dates as YYYY-MM-DD; total_amount as a string with two decimals and a dot
("1234.56"); currency as a 3-letter ISO code; IBAN without spaces; use null for
fields that do not appear in the document. The text may contain OCR errors."""


def user_prompt(text: str) -> str:
    return f"Document:\n\n{text.strip()}"


def target_json(fields: DocumentFields) -> str:
    """The exact string the model is trained to produce."""
    return json.dumps(fields.to_json_dict(), ensure_ascii=False)


def chat_messages(text: str, fields: DocumentFields | None = None) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(text)},
    ]
    if fields is not None:
        messages.append({"role": "assistant", "content": target_json(fields)})
    return messages
