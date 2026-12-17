# doc2json-llm

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rafia6/doc2json-llm/blob/main/notebooks/train_colab.ipynb)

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

## Synthetic data

Real invoices can't be published, so training data is generated (`src/doc2json/generator.py`):

- invoices, payment reminders and letters in German (de_DE) and English (en_GB, en_US)
- varied wording, layouts and labels ("Rechnungsnummer", "Re.-Nr.", "Invoice #", ...)
- locale-specific formats: `1.234,56 €`, `23. November 2026`, `£1,234.56`, `11/23/2026`
- line items with VAT, so totals have to be read, not copied from a single line
- OCR-style noise on ~30% of documents (`0`/`O`, `1`/`l` swaps, dropped characters,
  broken lines), while the gold labels stay clean

```python
from doc2json.generator import DocumentGenerator

sample = DocumentGenerator(seed=42).generate(language="de", document_type="invoice")
print(sample.text)
print(sample.fields.to_json_dict())
```

## Building the dataset

```bash
doc2json data build --out data -n 3000
doc2json data stats data
```

Documents are split 80/10/10 into train, validation and test, stratified by document type and
language. Each line of the JSONL files is a chat example (system prompt, document, target
JSON), the format used for supervised fine-tuning. The same prompt (`src/doc2json/prompts.py`)
is used at inference time.

With the default settings (`-n 3000 --seed 42`):

| split | examples | types | languages | noisy | avg chars | max chars |
| --- | --- | --- | --- | --- | --- | --- |
| train | 2400 | invoice 1196, letter 749, reminder 455 | de 1222, en 1178 | 709 | 425 | 633 |
| val | 300 | invoice 149, letter 94, reminder 57 | de 153, en 147 | 79 | 424 | 624 |
| test | 300 | invoice 149, letter 94, reminder 57 | de 153, en 147 | 100 | 423 | 629 |

Documents are short (under ~650 characters), so a context of 1024 tokens is enough for
prompt, document and answer.

## Evaluation

`src/doc2json/metrics.py` scores predictions against the gold labels:

| Metric | Meaning |
| --- | --- |
| valid JSON | share of outputs that could be parsed at all |
| field accuracy | share of all fields that are correct (a correct `null` counts) |
| micro F1 | precision/recall over non-null values, so hallucinated values (e.g. an IBAN on a plain letter) are penalized |
| all fields correct | share of documents extracted perfectly |

Results are also broken down per field and per language.

Values are normalized before comparison (`1.234,56` = `1234.56`, `23.11.2026` = `2026-11-23`,
IBAN spacing and case ignored). Dates, amounts, IBANs and invoice numbers must match
exactly. Sender and recipient names are compared with a similarity threshold of 0.85,
because OCR noise can damage a name beyond recovery (`Stone-Ward` → `Stne-Ward`) and the
model shouldn't be punished for copying what is actually on the page.

## Parsing model output

Small models don't always return clean JSON. `src/doc2json/parsing.py` handles the common
failure modes before scoring:

- JSON wrapped in code fences or surrounded by explanations
- trailing commas, Python literals (`None`, `True`), single or typographic quotes
- output cut off at the token limit: complete fields are kept, the broken one becomes `null`
- missing keys (filled with `null`) and extra keys (dropped and reported)

Each result records whether the JSON had to be repaired and which schema rules it breaks,
so formatting problems are reported separately from extraction errors. Values that break
the schema (e.g. a German date) are kept, since the metrics can still normalize them.

## Baseline: the model without fine-tuning

The baseline is Qwen2.5-0.5B-Instruct with the same prompt, no training:

```bash
pip install -e ".[model]"
doc2json predict --model Qwen/Qwen2.5-0.5B-Instruct --data data/test.jsonl --out outputs/baseline.jsonl
doc2json evaluate --data data/test.jsonl --predictions outputs/baseline.jsonl --report reports/baseline.md
```

`predict` uses greedy decoding and stores the raw output and time per document, so the
same file can be re-scored if the metrics change. `evaluate` writes a Markdown report and
a JSON summary. On a CPU, use `--limit 50` for a quick check; the full run belongs on a
GPU (see below).

Results: TBD (run on GPU).

## Fine-tuning with LoRA

```bash
doc2json train --config configs/qwen2.5-0.5b-lora.yaml --dry-run   # 2 steps, checks the pipeline
doc2json train --config configs/qwen2.5-0.5b-lora.yaml             # full run (GPU)
doc2json predict --adapter adapters/qwen2.5-0.5b-doc2json --out outputs/finetuned.jsonl
```

Choices in `src/doc2json/training.py` and the config:

- **LoRA on all linear layers** (attention and MLP, r=16, alpha=32): only a small fraction
  of the parameters is trained, so it fits on a free 16 GB GPU and the adapter is a few MB.
- **Loss on the answer only:** system prompt and document tokens are masked with `-100`;
  the model is trained to write the JSON (and the end-of-turn token, so it learns to stop).
- **No truncation:** examples longer than `max_length` are skipped and counted, because a
  truncated example would teach the model to output broken JSON.
- **Same chat template as inference:** training examples are rendered with the model's own
  chat template, exactly like `doc2json predict` does.

The adapter directory also gets a `training_metrics.json` with losses, parameter counts and
the full config.

## Reproducing on a free GPU

[`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) runs the whole experiment on a
free Colab T4: dataset, baseline, LoRA training, evaluation of the fine-tuned model and a
comparison table (saved to `reports/comparison.md`). It takes roughly 30-45 minutes.

On GPUs without bfloat16 support (like the T4), inference runs in float16 and training uses
fp16 mixed precision automatically.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

MIT
