"""Command line entry point: `doc2json data build`, `doc2json data stats`."""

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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
