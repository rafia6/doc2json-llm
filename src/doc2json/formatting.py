"""Locale-specific rendering of dates and amounts, as they appear in real documents."""

from __future__ import annotations

import random
from datetime import date
from decimal import Decimal

MONTHS_DE = [
    "Januar",
    "Februar",
    "März",
    "April",
    "Mai",
    "Juni",
    "Juli",
    "August",
    "September",
    "Oktober",
    "November",
    "Dezember",
]
MONTHS_EN = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

CURRENCY_SYMBOLS = {"EUR": "€", "GBP": "£", "USD": "$"}


def format_date(d: date, language: str, rng: random.Random, us: bool = False) -> str:
    """Render a date the way it is commonly written; `us` switches to month-first."""
    if language == "de":
        styles = [
            f"{d.day:02d}.{d.month:02d}.{d.year}",
            f"{d.day}.{d.month}.{d.year}",
            f"{d.day}. {MONTHS_DE[d.month - 1]} {d.year}",
        ]
    else:
        styles = [
            f"{d.day} {MONTHS_EN[d.month - 1]} {d.year}",
            f"{MONTHS_EN[d.month - 1]} {d.day}, {d.year}",
            f"{d.month:02d}/{d.day:02d}/{d.year}" if us else f"{d.day:02d}/{d.month:02d}/{d.year}",
        ]
    return rng.choice(styles)


def _group(value: Decimal, thousands: str, decimal: str) -> str:
    text = f"{value:,.2f}"  # 1,234.56
    return text.replace(",", "\x00").replace(".", decimal).replace("\x00", thousands)


def format_amount(value: Decimal, currency: str, language: str, rng: random.Random) -> str:
    symbol = CURRENCY_SYMBOLS[currency]
    if language == "de":
        number = _group(value, rng.choice([".", ""]), ",")
        return rng.choice([f"{number} {symbol}", f"{number} {currency}", f"{number}{symbol}"])
    number = _group(value, ",", ".")
    return rng.choice([f"{symbol}{number}", f"{number} {currency}", f"{currency} {number}"])
