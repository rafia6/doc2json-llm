import json

import pytest

from doc2json.cli import main
from doc2json.dataset import build_dataset, read_jsonl
from doc2json.evaluation import evaluate_files
from doc2json.inference import predict_file


class FakeExtractor:
    """Answers correctly for every document except every `break_every`-th one."""

    def __init__(self, records, break_every=4):
        self.answers = {
            r["messages"][1]["content"].removeprefix("Document:\n\n"): r["messages"][2]["content"]
            for r in records
        }
        self.break_every = break_every
        self.calls = 0

    def generate(self, texts):
        outputs = []
        for text in texts:
            self.calls += 1
            answer = self.answers[text]
            if self.calls % self.break_every == 0:
                answer = "Sorry, I can't read this document."
            elif self.calls % self.break_every == 1:
                answer = f"```json\n{answer}\n```"
            outputs.append(answer)
        return outputs


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    build_dataset(out, n=100, seed=0)
    return out


def test_predict_file_writes_one_line_per_document(data, tmp_path):
    records = read_jsonl(data / "test.jsonl")
    out = tmp_path / "preds.jsonl"
    n = predict_file(FakeExtractor(records), data / "test.jsonl", out, batch_size=3)

    lines = read_jsonl(out)
    assert n == len(records) == len(lines)
    assert [line["id"] for line in lines] == [r["id"] for r in records]
    assert all(line["seconds"] >= 0 for line in lines)


def test_limit(data, tmp_path):
    records = read_jsonl(data / "test.jsonl")
    n = predict_file(FakeExtractor(records), data / "test.jsonl", tmp_path / "p.jsonl", limit=4)
    assert n == 4


def test_evaluate_files(data, tmp_path):
    records = read_jsonl(data / "test.jsonl")
    out = tmp_path / "preds.jsonl"
    predict_file(FakeExtractor(records, break_every=4), data / "test.jsonl", out)

    result = evaluate_files(data / "test.jsonl", out)
    broken = len(records) // 4
    assert result.report.valid_json == len(records) - broken
    assert result.report.exact_documents == len(records) - broken
    assert result.parsing.errors["no JSON object found"] == broken
    assert result.seconds_per_document is not None
    assert "# Evaluation" in result.to_markdown()


def test_unknown_prediction_ids_are_rejected(data, tmp_path):
    preds = tmp_path / "preds.jsonl"
    preds.write_text(json.dumps({"id": "nope", "output": "{}"}) + "\n")
    with pytest.raises(ValueError, match="no gold label"):
        evaluate_files(data / "test.jsonl", preds)


def test_cli_evaluate_writes_reports(data, tmp_path, capsys):
    records = read_jsonl(data / "test.jsonl")
    preds = tmp_path / "baseline.jsonl"
    predict_file(FakeExtractor(records, break_every=1000), data / "test.jsonl", preds)

    report = tmp_path / "reports" / "baseline.md"
    args = ["evaluate", "--data", str(data / "test.jsonl"), "--predictions", str(preds)]
    assert main([*args, "--report", str(report)]) == 0

    assert "| valid JSON | 100.0% |" in report.read_text()
    summary = json.loads(report.with_suffix(".json").read_text())
    assert summary["field_accuracy"] == 1.0
    assert "# baseline" in capsys.readouterr().out
