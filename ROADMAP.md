# Roadmap

- [x] Project setup and extraction schema
- [x] Synthetic dataset generator (German and English invoices, reminders, letters; OCR noise)
- [x] Dataset builder: train/val/test split, chat-format JSONL for fine-tuning, stats
- [x] Evaluation metrics: JSON validity, per-field accuracy, field-level F1, per-language breakdown
- [x] Robust output parsing: extract and repair JSON from model output, schema validation
- [x] Baseline: prompted Qwen2.5-0.5B-Instruct, batch prediction and evaluation CLI
- [x] LoRA fine-tuning script (peft + transformers Trainer) with YAML config and CPU dry run
- [ ] Colab notebook: baseline, training on a free T4, evaluation, comparison
- [ ] Error analysis report: per-field accuracy, worst examples, baseline vs fine-tuned
- [ ] Inference API (FastAPI) and Dockerfile
- [ ] Comparison with a large prompted API model (cost, latency, accuracy)
- [ ] Final README with results
