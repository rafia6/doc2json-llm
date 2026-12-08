import json

import pytest

from doc2json.parsing import extract_json_block, parse_output, parse_stats, repair_json

GOOD = {
    "document_type": "invoice",
    "language": "de",
    "sender": "Muster GmbH",
    "recipient": "Erika Mustermann",
    "date": "2026-11-23",
    "invoice_number": "RE-2026-0042",
    "total_amount": "1234.56",
    "currency": "EUR",
    "due_date": "2026-12-07",
    "iban": "DE89370400440532013000",
}
GOOD_TEXT = json.dumps(GOOD, ensure_ascii=False)


def test_clean_output():
    result = parse_output(GOOD_TEXT)
    assert result.data == GOOD
    assert result.valid_json and result.schema_valid and not result.repaired


@pytest.mark.parametrize(
    "wrapped",
    [
        f"```json\n{GOOD_TEXT}\n```",
        f"```\n{GOOD_TEXT}\n```",
        f"Here is the extracted data:\n{GOOD_TEXT}\nLet me know if you need more.",
        f"{GOOD_TEXT}\n{GOOD_TEXT}",
    ],
)
def test_json_is_found_in_surrounding_text(wrapped):
    assert parse_output(wrapped).data == GOOD


def test_braces_inside_strings_are_ignored():
    text = '{"sender": "A {weird} name", "recipient": "B"} trailing'
    assert extract_json_block(text) == '{"sender": "A {weird} name", "recipient": "B"}'


def test_no_json():
    result = parse_output("I could not find any invoice data.")
    assert not result.valid_json
    assert result.error == "no JSON object found"


NO_IBAN = GOOD | {"iban": None}


@pytest.mark.parametrize(
    ("broken", "expected"),
    [
        (GOOD_TEXT[:-1] + ",}", GOOD),
        (json.dumps(NO_IBAN).replace("null", "None"), NO_IBAN),
        (GOOD_TEXT.replace('"', "'"), GOOD),
        (GOOD_TEXT.replace('"Muster GmbH"', "\u201cMuster GmbH\u201d"), GOOD),
    ],
)
def test_common_mistakes_are_repaired(broken, expected):
    result = parse_output(broken)
    assert result.repaired
    assert result.data == expected


def test_truncated_output_keeps_complete_fields():
    cut = GOOD_TEXT[: GOOD_TEXT.index('"currency"') + len('"currency": "EU')]
    result = parse_output(cut)
    assert result.valid_json and result.repaired
    assert result.data["total_amount"] == "1234.56"
    assert result.data["iban"] is None


def test_truncated_after_colon():
    result = parse_output('{"document_type": "letter", "language":')
    assert result.data["document_type"] == "letter"
    assert result.data["language"] is None


def test_missing_and_extra_keys():
    obj = {k: v for k, v in GOOD.items() if k != "iban"} | {"tax_id": "123"}
    result = parse_output(json.dumps(obj))
    assert result.data["iban"] is None
    assert "tax_id" not in result.data
    assert "unexpected key: tax_id" in result.schema_errors


def test_schema_violations_are_reported_but_data_kept():
    result = parse_output(json.dumps(GOOD | {"date": "23.11.2026", "currency": "euro"}))
    assert result.valid_json and not result.schema_valid
    assert result.data["date"] == "23.11.2026"  # kept so the metrics can still normalize it
    assert any(e.startswith("date") for e in result.schema_errors)
    assert any(e.startswith("currency") for e in result.schema_errors)


def test_json_array_is_rejected():
    assert parse_output("[1, 2, 3]").error == "no JSON object found"


def test_repair_leaves_valid_json_alone():
    assert json.loads(repair_json(GOOD_TEXT)) == GOOD


def test_parse_stats():
    outputs = [
        GOOD_TEXT,
        GOOD_TEXT[:-1] + ",}",
        "no json here",
        json.dumps(GOOD | {"currency": "x"}),
    ]
    stats = parse_stats(parse_output(o) for o in outputs)
    assert (stats.total, stats.valid_json, stats.repaired, stats.schema_valid) == (4, 3, 1, 2)
    assert stats.errors["no JSON object found"] == 1
    assert stats.errors["currency"] == 1
