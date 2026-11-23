from decimal import Decimal

import pytest
from pydantic import ValidationError

from doc2json.schema import FIELD_NAMES, DocumentFields


def invoice(**overrides):
    data = {
        "document_type": "invoice",
        "language": "de",
        "sender": "Muster GmbH",
        "recipient": "Erika Mustermann",
        "date": "2026-11-23",
        "invoice_number": "RE-2026-0042",
        "total_amount": "1234.56",
        "currency": "EUR",
        "due_date": "2026-12-07",
        "iban": "DE89 3704 0044 0532 0130 00",
    }
    data.update(overrides)
    return DocumentFields(**data)


def test_valid_invoice():
    doc = invoice()
    assert doc.total_amount == Decimal("1234.56")
    assert doc.iban == "DE89370400440532013000"
    assert doc.document_type == "invoice"


def test_letter_without_invoice_fields():
    doc = DocumentFields(
        document_type="letter",
        language="en",
        sender="Acme Ltd",
        recipient="John Smith",
        date="2026-11-01",
    )
    assert doc.invoice_number is None
    assert doc.total_amount is None


def test_json_dict_roundtrip():
    data = invoice().to_json_dict()
    assert data["date"] == "2026-11-23"
    assert data["total_amount"] == "1234.56"
    assert DocumentFields(**data) == invoice()


def test_field_order_is_stable():
    assert FIELD_NAMES[:5] == ("document_type", "language", "sender", "recipient", "date")


@pytest.mark.parametrize(
    "overrides",
    [
        {"document_type": "receipt"},
        {"language": "fr"},
        {"currency": "euro"},
        {"total_amount": "-5.00"},
        {"total_amount": "10.999"},
        {"iban": "not an iban"},
        {"date": "23.11.2026"},
        {"unexpected": "field"},
    ],
)
def test_invalid_values_are_rejected(overrides):
    with pytest.raises(ValidationError):
        invoice(**overrides)
