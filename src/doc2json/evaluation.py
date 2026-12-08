"""Score a predictions file against the gold labels of a dataset split."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from .dataset import read_jsonl
from .metrics import EvalReport, evaluate
from .parsing import ParseStats, parse_output, parse_stats


@dataclass
class EvaluationResult:
    report: EvalReport
    parsing: ParseStats
    seconds_per_document: float | None

    def summary(self) -> dict:
        summary = self.report.summary()
        summary["repaired_json"] = self.parsing.repaired
        summary["schema_valid"] = round(self.parsing.schema_valid / self.parsing.total, 4)
        if self.seconds_per_document is not None:
            summary["seconds_per_document"] = round(self.seconds_per_document, 4)
        return summary

    def to_markdown(self, title: str = "Evaluation") -> str:
        lines = [f"# {title}", "", self.report.to_markdown(), "", "## Output format", ""]
        lines += [
            f"- repaired JSON: {self.parsing.repaired} of {self.parsing.total}",
            f"- schema-valid outputs: {self.parsing.schema_valid} of {self.parsing.total}",
        ]
        if self.seconds_per_document is not None:
            lines.append(f"- average time per document: {self.seconds_per_document:.2f} s")
        if self.parsing.errors:
            lines += ["", "Most common problems:", ""]
            lines += [f"- {error} ({count})" for error, count in self.parsing.errors.most_common(5)]
        return "\n".join(lines) + "\n"


def evaluate_files(data_path: str | Path, predictions_path: str | Path) -> EvaluationResult:
    gold = {r["id"]: json.loads(r["messages"][2]["content"]) for r in read_jsonl(Path(data_path))}
    predictions = read_jsonl(Path(predictions_path))

    unknown = [p["id"] for p in predictions if p["id"] not in gold]
    if unknown:
        raise ValueError(f"{len(unknown)} predictions have no gold label, e.g. {unknown[0]}")

    parsed = [parse_output(p["output"]) for p in predictions]
    report = evaluate([gold[p["id"]] for p in predictions], [r.data for r in parsed])
    seconds = [p["seconds"] for p in predictions if "seconds" in p]
    return EvaluationResult(
        report=report,
        parsing=parse_stats(parsed),
        seconds_per_document=mean(seconds) if seconds else None,
    )
