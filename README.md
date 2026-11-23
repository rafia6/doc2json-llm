# doc2json-llm

Fine-tuning a small open LLM to turn German and English business documents (invoices,
payment reminders, letters) into structured JSON.

## Why

Large API models can extract fields from documents well, but they are expensive at volume,
add latency, and send documents to a third party. The question this project answers:

> Can a 0.5B-1.5B parameter model, fine-tuned with LoRA on a single free GPU, match a
> prompted large model on a narrow extraction task?

## Target schema

Every document is mapped to the same fields (`src/doc2json/schema.py`):

| Field | Type | Notes |
| --- | --- | --- |
| `document_type` | `invoice` / `reminder` / `letter` | |
| `language` | `de` / `en` | |
| `sender`, `recipient` | string | |
| `date` | ISO date | German dates like `23.11.2026` must be normalized |
| `invoice_number` | string or null | |
| `total_amount` | decimal string or null | `1.234,56 €` becomes `"1234.56"` |
| `currency` | ISO 4217 or null | |
| `due_date` | ISO date or null | |
| `iban` | string or null | spaces removed |

Fields that don't apply are `null`, so a missing value is never confused with an empty one.

## Approach

1. Generate a synthetic dataset of realistic documents with known ground truth, including
   OCR-style noise
2. Measure a prompted baseline (Qwen2.5-0.5B-Instruct, no training)
3. Fine-tune with LoRA on the training split
4. Compare per-field accuracy, JSON validity, latency and cost against the baseline and a
   large prompted API model

See [ROADMAP.md](ROADMAP.md) for progress.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

MIT
