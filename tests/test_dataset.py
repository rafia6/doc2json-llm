import json
from collections import Counter

import pytest

from doc2json.cli import main
from doc2json.dataset import build_dataset, read_jsonl, stats_table, stratified_split, to_record
from doc2json.generator import DocumentGenerator
from doc2json.prompts import SYSTEM_PROMPT, chat_messages
from doc2json.schema import DocumentFields


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    counts = build_dataset(out, n=400, seed=1)
    return out, counts


def test_split_sizes(built):
    _, counts = built
    assert sum(counts.values()) == 400
    assert 30 <= counts["val"] <= 50 and 30 <= counts["test"] <= 50


def test_splits_do_not_overlap(built):
    out, _ = built
    ids = {
        name: {r["id"] for r in read_jsonl(out / f"{name}.jsonl")}
        for name in ("train", "val", "test")
    }
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]


def test_split_is_stratified():
    samples = DocumentGenerator(seed=3).generate_many(600)
    splits = stratified_split(samples, val_frac=0.1, test_frac=0.2, seed=0)
    test_types = Counter(s.fields.document_type for s in splits["test"])
    all_types = Counter(s.fields.document_type for s in samples)
    for doc_type, total in all_types.items():
        assert abs(test_types[doc_type] / total - 0.2) < 0.03


def test_split_is_reproducible():
    samples = DocumentGenerator(seed=3).generate_many(100)
    a = stratified_split(list(samples), 0.1, 0.1, seed=5)
    b = stratified_split(list(samples), 0.1, 0.1, seed=5)
    assert [s.id for s in a["test"]] == [s.id for s in b["test"]]


def test_invalid_fractions():
    with pytest.raises(ValueError):
        stratified_split([], val_frac=0.5, test_frac=0.5, seed=0)


def test_record_format(built):
    out, _ = built
    record = read_jsonl(out / "train.jsonl")[0]
    roles = [m["role"] for m in record["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert record["messages"][0]["content"] == SYSTEM_PROMPT
    assert set(record["meta"]) == {"document_type", "language", "noisy"}
    # the assistant target must be valid JSON that matches the schema
    DocumentFields(**json.loads(record["messages"][2]["content"]))


def test_target_keeps_umlauts_unescaped():
    sample = DocumentGenerator(seed=0).generate(language="de", document_type="letter")
    target = to_record(sample)["messages"][2]["content"]
    assert "\\u00" not in target


def test_inference_messages_have_no_answer():
    assert [m["role"] for m in chat_messages("text")] == ["system", "user"]


def test_stats_table(built):
    out, counts = built
    table = stats_table(out)
    assert table.count("\n") == 4
    assert f"| test | {counts['test']} |" in table


def test_cli_build_and_stats(tmp_path, capsys):
    assert main(["data", "build", "--out", str(tmp_path), "-n", "50"]) == 0
    assert (tmp_path / "train.jsonl").exists()
    assert main(["data", "stats", str(tmp_path)]) == 0
    assert "| train |" in capsys.readouterr().out
