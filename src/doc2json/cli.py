"""Command line entry point: `doc2json data|train|predict|evaluate`."""

from __future__ import annotations

import argparse


def cmd_data_build(args: argparse.Namespace) -> int:
    from .dataset import build_dataset, stats_table

    counts = build_dataset(
        args.out,
        n=args.n,
        seed=args.seed,
        val_frac=args.val,
        test_frac=args.test,
        noise_probability=args.noise,
    )
    print(f"Wrote {sum(counts.values())} examples to {args.out}: {counts}\n")
    print(stats_table(args.out))
    return 0


def cmd_data_stats(args: argparse.Namespace) -> int:
    from .dataset import stats_table

    print(stats_table(args.data_dir))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    from .inference import HFExtractor, predict_file

    extractor = HFExtractor(args.model, adapter=args.adapter, max_new_tokens=args.max_new_tokens)
    n = predict_file(extractor, args.data, args.out, batch_size=args.batch_size, limit=args.limit)
    print(f"Wrote {n} predictions to {args.out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from .evaluation import evaluate_files

    result = evaluate_files(args.data, args.predictions)
    markdown = result.to_markdown(title=args.title or Path(args.predictions).stem)
    print(markdown)
    if args.report:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(markdown, encoding="utf-8")
        report.with_suffix(".json").write_text(json.dumps(result.summary(), indent=2))
        print(f"Saved {report} and {report.with_suffix('.json')}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .training import TrainConfig, train

    config = TrainConfig.from_yaml(args.config)
    if args.output_dir:
        config.output_dir = args.output_dir
    metrics = train(config, dry_run=args.dry_run)
    share = metrics["trainable_parameters"] / metrics["total_parameters"]
    print(
        f"Saved adapter to {config.output_dir}\n"
        f"train loss {metrics['train_loss']:.4f}, eval loss {metrics['eval_loss']:.4f}, "
        f"trainable parameters {metrics['trainable_parameters']:,} ({share:.2%})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="doc2json")
    commands = parser.add_subparsers(dest="command", required=True)

    data = commands.add_parser("data", help="generate and inspect datasets")
    data_commands = data.add_subparsers(dest="data_command", required=True)

    build = data_commands.add_parser("build", help="generate train/val/test JSONL files")
    build.add_argument("--out", default="data")
    build.add_argument("-n", type=int, default=3000, help="total number of documents")
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--val", type=float, default=0.1, help="validation fraction")
    build.add_argument("--test", type=float, default=0.1, help="test fraction")
    build.add_argument("--noise", type=float, default=0.3, help="share of OCR-noisy documents")
    build.set_defaults(func=cmd_data_build)

    stats = data_commands.add_parser("stats", help="summarize an existing dataset")
    stats.add_argument("data_dir", nargs="?", default="data")
    stats.set_defaults(func=cmd_data_stats)

    train = commands.add_parser("train", help="fine-tune a LoRA adapter")
    train.add_argument("--config", default="configs/qwen2.5-0.5b-lora.yaml")
    train.add_argument("--output-dir", help="override output_dir from the config")
    train.add_argument("--dry-run", action="store_true", help="2 steps on 8 examples")
    train.set_defaults(func=cmd_train)

    predict = commands.add_parser("predict", help="run a model over a dataset split")
    predict.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    predict.add_argument("--adapter", help="path to a LoRA adapter")
    predict.add_argument("--data", default="data/test.jsonl")
    predict.add_argument("--out", default="outputs/predictions.jsonl")
    predict.add_argument("--batch-size", type=int, default=8)
    predict.add_argument("--max-new-tokens", type=int, default=256)
    predict.add_argument("--limit", type=int, help="only the first N documents")
    predict.set_defaults(func=cmd_predict)

    evaluate = commands.add_parser("evaluate", help="score predictions against gold labels")
    evaluate.add_argument("--data", default="data/test.jsonl")
    evaluate.add_argument("--predictions", required=True)
    evaluate.add_argument("--report", help="write the report to this .md file (plus .json)")
    evaluate.add_argument("--title")
    evaluate.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
