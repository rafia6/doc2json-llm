import pytest

from doc2json.metrics import evaluate, normalize_amount, normalize_date, values_match

GOLD_INVOICE = {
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
GOLD_LETTER = {
    "document_type": "letter",
    "language": "en",
    "sender": "Acme Ltd",
    "recipient": "John Smith",
    "date": "2026-01-05",
    "invoice_number": None,
    "total_amount": None,
    "currency": None,
    "due_date": None,
    "iban": None,
}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1234.56", "1234.56"),
        ("1.234,56", "1234.56"),
        ("1,234.56", "1234.56"),
        ("1234,5", "1234.50"),
        ("1.234,56 €", "1234.56"),
        ("£1,234", "1234.00"),
        (1234.56, "1234.56"),
        ("abc", None),
    ],
)
def test_normalize_amount(raw, expected):
    assert normalize_amount(raw) == expected


@pytest.mark.parametrize("raw", ["2026-11-23", "23.11.2026", "23/11/2026", "2026/11/23"])
def test_normalize_date(raw):
    assert normalize_date(raw) == "2026-11-23"


def test_unparseable_date():
    assert normalize_date("sometime in November") is None


def test_null_variants_match_null():
    for value in [None, "", "null", "N/A", " - "]:
        assert values_match("iban", None, value)
    assert not values_match("iban", None, "DE89370400440532013000")


def test_iban_spaces_and_case_ignored():
    assert values_match("iban", "DE89370400440532013000", "de89 3704 0044 0532 0130 00")


def test_names_match_fuzzily():
    assert values_match("recipient", "Carly Stone-Ward", "Carly Stne-Ward")
    assert values_match("sender", "Muster GmbH", "muster  gmbh")
    assert not values_match("sender", "Muster GmbH", "Beispiel AG")


def test_invoice_number_must_be_exact():
    assert not values_match("invoice_number", "RE-2026-0042", "RE-2026-0043")


def test_perfect_predictions():
    report = evaluate([GOLD_INVOICE, GOLD_LETTER], [dict(GOLD_INVOICE), dict(GOLD_LETTER)])
    assert report.valid_rate == 1.0
    assert report.field_accuracy == 1.0
    assert report.micro_f1 == 1.0
    assert report.exact_rate == 1.0


def test_invalid_json_counts_as_wrong():
    report = evaluate([GOLD_INVOICE, GOLD_LETTER], [None, dict(GOLD_LETTER)])
    assert report.valid_rate == 0.5
    assert report.fields["iban"].accuracy == 0.5  # letter: both null is correct
    assert report.fields["sender"].fn == 1
    assert report.exact_rate == 0.5


def test_wrong_and_hallucinated_values():
    pred_invoice = {**GOLD_INVOICE, "total_amount": "1243.56"}
    pred_letter = {**GOLD_LETTER, "iban": "DE89370400440532013000"}
    report = evaluate([GOLD_INVOICE, GOLD_LETTER], [pred_invoice, pred_letter])

    amount = report.fields["total_amount"]
    assert (amount.tp, amount.fp, amount.fn) == (0, 1, 1)
    iban = report.fields["iban"]
    assert (iban.tp, iban.fp, iban.fn) == (1, 1, 0)  # hallucinated IBAN on the letter
    assert report.exact_rate == 0.0
    assert 0 < report.micro_f1 < 1


def test_per_language_breakdown():
    report = evaluate([GOLD_INVOICE, GOLD_LETTER], [dict(GOLD_INVOICE), None])
    assert set(report.by_language) == {"de", "en"}
    assert report.by_language["de"].field_accuracy == 1.0
    assert report.by_language["en"].valid_rate == 0.0


def test_markdown_report():
    md = evaluate([GOLD_INVOICE], [dict(GOLD_INVOICE)]).to_markdown()
    assert "| valid JSON | 100.0% |" in md
    assert "| total_amount | 100.0% |" in md
    assert "| de | 1 |" in md
