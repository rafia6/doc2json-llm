import random
from collections import Counter
from datetime import date
from decimal import Decimal

import pytest

from doc2json.formatting import format_amount, format_date
from doc2json.generator import DocumentGenerator
from doc2json.noise import add_ocr_noise


@pytest.fixture(scope="module")
def samples():
    return DocumentGenerator(seed=42).generate_many(300)


def test_same_seed_same_samples():
    a = DocumentGenerator(seed=7).generate_many(20)
    b = DocumentGenerator(seed=7).generate_many(20)
    assert [s.text for s in a] == [s.text for s in b]
    assert [s.fields for s in a] == [s.fields for s in b]


def test_different_seed_different_samples():
    a = DocumentGenerator(seed=1).generate_many(5)
    b = DocumentGenerator(seed=2).generate_many(5)
    assert [s.text for s in a] != [s.text for s in b]


def test_mix_of_types_and_languages(samples):
    types = Counter(s.fields.document_type for s in samples)
    langs = Counter(s.fields.language for s in samples)
    assert set(types) == {"invoice", "reminder", "letter"}
    assert min(langs.values()) > 100


def test_ids_are_unique(samples):
    assert len({s.id for s in samples}) == len(samples)


def test_invoice_fields_are_consistent(samples):
    for s in samples:
        f = s.fields
        if f.document_type == "letter":
            assert f.invoice_number is None and f.total_amount is None and f.due_date is None
        else:
            assert f.invoice_number and f.total_amount > 0 and f.currency
            assert f.due_date > f.date


def test_clean_text_contains_key_values(samples):
    for s in (s for s in samples if not s.noisy):
        assert s.fields.sender in s.text
        assert s.fields.recipient in s.text
        if s.fields.invoice_number:
            assert s.fields.invoice_number in s.text
        if s.fields.iban:
            assert s.fields.iban in s.text


def test_some_samples_are_noisy(samples):
    share = sum(s.noisy for s in samples) / len(samples)
    assert 0.15 < share < 0.45


def test_explicit_language_and_type():
    s = DocumentGenerator(seed=3).generate(language="de", document_type="reminder")
    assert s.fields.language == "de" and s.fields.document_type == "reminder"
    assert s.id.startswith("reminder-de-")


@pytest.mark.parametrize(
    ("language", "expected"),
    [("de", {"23.11.2026", "23. November 2026"}), ("en", {"23 November 2026", "23/11/2026"})],
)
def test_format_date(language, expected):
    rng = random.Random(0)
    seen = {format_date(date(2026, 11, 23), language, rng) for _ in range(50)}
    assert expected <= seen


def test_format_amount_german_and_english():
    rng = random.Random(0)
    de = {format_amount(Decimal("1234.56"), "EUR", "de", rng) for _ in range(50)}
    en = {format_amount(Decimal("1234.56"), "GBP", "en", rng) for _ in range(50)}
    assert "1.234,56 €" in de and "1234,56 EUR" in de
    assert "£1,234.56" in en and "1,234.56 GBP" in en


def test_noise_rate_zero_is_identity():
    text = "Rechnung Nr. 1005\nGesamtbetrag: 150,00 €"
    assert add_ocr_noise(text, random.Random(0), rate=0) == text


def test_noise_changes_text_but_keeps_most_of_it():
    text = "Invoice number INV-10050\nTotal due: 1,500.00 EUR\n" * 20
    noisy = add_ocr_noise(text, random.Random(0), rate=0.05)
    assert noisy != text
    assert abs(len(noisy) - len(text)) < len(text) * 0.1


def test_us_dates_are_month_first():
    rng = random.Random(0)
    seen = {format_date(date(2026, 11, 23), "en", rng, us=True) for _ in range(50)}
    assert "11/23/2026" in seen and "23/11/2026" not in seen
