"""Target schema: the fields the model has to extract from a document."""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DocumentType(str, Enum):
    INVOICE = "invoice"
    REMINDER = "reminder"
    LETTER = "letter"


class Language(str, Enum):
    DE = "de"
    EN = "en"


class DocumentFields(BaseModel):
    """Fields extracted from one document.

    Fields that do not apply to a document (e.g. an invoice number on a plain
    letter) are null rather than empty strings, so "missing" is unambiguous
    during evaluation.
    """

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    document_type: DocumentType
    language: Language
    sender: str = Field(min_length=1)
    recipient: str = Field(min_length=1)
    date: date
    invoice_number: str | None = None
    total_amount: Decimal | None = Field(default=None, ge=0, decimal_places=2)
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    due_date: date | None = None
    iban: str | None = None

    @field_validator("iban")
    @classmethod
    def normalize_iban(cls, value: str | None) -> str | None:
        if value is None:
            return None
        iban = re.sub(r"\s+", "", value).upper()
        if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", iban):
            raise ValueError(f"not a valid IBAN format: {value!r}")
        return iban

    def to_json_dict(self) -> dict:
        """Plain JSON-compatible dict, the format the model is trained to produce."""
        data = self.model_dump(mode="json")
        if self.total_amount is not None:
            data["total_amount"] = f"{self.total_amount:.2f}"
        return data


FIELD_NAMES: tuple[str, ...] = tuple(DocumentFields.model_fields)
