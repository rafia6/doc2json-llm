"""OCR-style corruption, so the model learns to read imperfect scanned text."""

from __future__ import annotations

import random

# Character confusions typical for OCR engines on printed text.
CONFUSIONS = {
    "0": "O",
    "O": "0",
    "1": "l",
    "l": "1",
    "5": "S",
    "S": "5",
    "8": "B",
    "e": "c",
    "m": "rn",
    "ü": "u",
    "ö": "o",
    "ä": "a",
    "ß": "B",
}


def add_ocr_noise(text: str, rng: random.Random, rate: float = 0.02) -> str:
    """Corrupt roughly `rate` of the characters and some of the line structure."""
    if rate <= 0:
        return text

    chars: list[str] = []
    for ch in text:
        roll = rng.random()
        if roll < rate and ch in CONFUSIONS:
            chars.append(CONFUSIONS[ch])
        elif roll < rate * 1.3 and ch.isalpha():
            continue  # dropped character
        elif roll < rate * 1.6 and ch == " ":
            chars.append("  ")
        else:
            chars.append(ch)

    lines = "".join(chars).split("\n")
    noisy_lines: list[str] = []
    for line in lines:
        # Occasionally break a long line in two, as happens with column layouts.
        if len(line) > 30 and rng.random() < rate * 5:
            cut = rng.randrange(10, len(line) - 10)
            noisy_lines.extend([line[:cut].rstrip(), line[cut:].lstrip()])
        else:
            noisy_lines.append(line)
    return "\n".join(noisy_lines)
