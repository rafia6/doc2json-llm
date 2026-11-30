"""Synthetic German and English business documents with known ground truth.

Each sample is the document text plus the `DocumentFields` the model should
extract from it. Wording, layout and number/date formats vary per sample so the
model can't learn a single template.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from faker import Faker

from .formatting import format_amount, format_date
from .noise import add_ocr_noise
from .schema import DocumentFields

LOCALES = {"de": ["de_DE"], "en": ["en_GB", "en_US"]}
VAT_RATE = {"de_DE": Decimal("0.19"), "en_GB": Decimal("0.20"), "en_US": Decimal("0")}
CURRENCY = {"de_DE": "EUR", "en_GB": "GBP", "en_US": "USD"}

ITEMS_DE = [
    "Beratung",
    "Wartung",
    "Softwarelizenz",
    "Montage",
    "Reparatur",
    "Schulung",
    "Druckerpatronen",
    "Büromaterial",
    "Webhosting",
    "Reinigung",
    "Transport",
]
ITEMS_EN = [
    "Consulting",
    "Maintenance",
    "Software licence",
    "Installation",
    "Repair",
    "Training",
    "Printer cartridges",
    "Office supplies",
    "Web hosting",
    "Cleaning",
    "Delivery",
]

LETTER_TOPICS_DE = [
    ("Kündigung des Vertrags", "hiermit kündige ich den oben genannten Vertrag fristgerecht."),
    ("Terminbestätigung", "wir bestätigen Ihnen gerne den vereinbarten Termin."),
    ("Änderung der Bankverbindung", "bitte beachten Sie, dass sich unsere Bankverbindung ändert."),
    ("Ihre Anfrage", "vielen Dank für Ihre Anfrage, die wir gerne beantworten."),
]
LETTER_TOPICS_EN = [
    ("Contract termination", "I am writing to give notice of termination of our contract."),
    ("Appointment confirmation", "we are pleased to confirm the appointment we agreed on."),
    ("Change of address", "please note that our office address will change next month."),
    ("Your enquiry", "thank you for your enquiry, which we are happy to answer."),
]


@dataclass
class Sample:
    id: str
    text: str
    fields: DocumentFields
    noisy: bool = False


def _money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


class DocumentGenerator:
    """Generates reproducible samples from a seed."""

    def __init__(self, seed: int = 0, noise_probability: float = 0.3, noise_rate: float = 0.02):
        self.rng = random.Random(seed)
        self.noise_probability = noise_probability
        self.noise_rate = noise_rate
        self._fakers: dict[str, Faker] = {}
        self._count = 0
        self._lang, self._locale = "de", "de_DE"

    # ---- helpers ------------------------------------------------------------

    def _faker(self, locale: str) -> Faker:
        if locale not in self._fakers:
            self._fakers[locale] = Faker(locale)
        fake = self._fakers[locale]
        fake.seed_instance(self.rng.randrange(2**32))
        return fake

    def _party(self, fake: Faker, company: bool) -> tuple[str, list[str]]:
        name = fake.company() if company else fake.name()
        return name, [name, *fake.address().split("\n")]

    def _format_date(self, d: date) -> str:
        return format_date(d, self._lang, self.rng, us=self._locale == "en_US")

    def _date(self) -> date:
        return date(2024, 1, 1) + timedelta(days=self.rng.randrange(0, 3 * 365))

    def _invoice_number(self, issued: date) -> str:
        r = self.rng
        return r.choice(
            [
                f"RE-{issued.year}-{r.randrange(1, 9999):04d}",
                f"INV-{r.randrange(10000, 99999)}",
                f"{issued.year}{r.randrange(1, 999):03d}",
                f"R{r.randrange(100000, 999999)}",
            ]
        )

    def _line_items(self, lang: str) -> list[tuple[str, int, Decimal]]:
        names = ITEMS_DE if lang == "de" else ITEMS_EN
        return [
            (
                self.rng.choice(names),
                self.rng.randint(1, 10),
                _money(Decimal(self.rng.uniform(5, 900))),
            )
            for _ in range(self.rng.randint(1, 5))
        ]

    # ---- public API ---------------------------------------------------------

    def generate(self, language: str | None = None, document_type: str | None = None) -> Sample:
        lang = language or self.rng.choice(["de", "en"])
        doc_type = (
            document_type
            or self.rng.choices(["invoice", "reminder", "letter"], weights=[5, 2, 3])[0]
        )
        locale = self.rng.choice(LOCALES[lang])
        self._lang, self._locale = lang, locale
        fake = self._faker(locale)

        build = {"invoice": self._invoice, "reminder": self._reminder, "letter": self._letter}
        text, fields = build[doc_type](fake, locale, lang)

        noisy = self.rng.random() < self.noise_probability
        if noisy:
            text = add_ocr_noise(text, self.rng, self.noise_rate)

        self._count += 1
        sample_id = f"{doc_type}-{lang}-{self._count:05d}"
        return Sample(id=sample_id, text=text, fields=fields, noisy=noisy)

    def generate_many(self, n: int) -> list[Sample]:
        return [self.generate() for _ in range(n)]

    # ---- document types -----------------------------------------------------

    def _invoice(self, fake: Faker, locale: str, lang: str):
        r = self.rng
        currency = CURRENCY[locale]
        sender, sender_block = self._party(fake, company=True)
        recipient, recipient_block = self._party(fake, company=r.random() < 0.5)
        issued = self._date()
        due = issued + timedelta(days=r.choice([7, 10, 14, 30]))
        number = self._invoice_number(issued)
        iban = fake.iban() if locale != "en_US" and r.random() < 0.8 else None

        items = self._line_items(lang)
        net = _money(sum((q * p for _, q, p in items), Decimal(0)))
        vat = _money(net * VAT_RATE[locale])
        total = net + vat

        def amt(v: Decimal) -> str:
            return format_amount(v, currency, lang, r)

        if lang == "de":
            title = r.choice(["RECHNUNG", "Rechnung", f"Rechnung Nr. {number}"])
            meta = [
                f"{r.choice(['Rechnungsnummer', 'Rechnungs-Nr.', 'Re.-Nr.'])}: {number}",
                f"{r.choice(['Rechnungsdatum', 'Datum'])}: {self._format_date(issued)}",
            ]
            rows = [
                f"{i}. {name}  {q} x {amt(p)}  {amt(q * p)}"
                for i, (name, q, p) in enumerate(items, 1)
            ]
            totals = [
                f"Nettobetrag: {amt(net)}",
                f"zzgl. 19 % MwSt.: {amt(vat)}",
                f"{r.choice(['Gesamtbetrag', 'Rechnungsbetrag', 'Zu zahlen'])}: {amt(total)}",
            ]
            payment = f"Bitte überweisen Sie den Betrag bis zum {self._format_date(due)}"
            payment += f" auf folgendes Konto:\nIBAN: {iban}" if iban else "."
            closing = r.choice(["Vielen Dank für Ihren Auftrag!", "Mit freundlichen Grüßen"])
        else:
            title = r.choice(["INVOICE", "Invoice", "Tax Invoice"])
            meta = [
                f"{r.choice(['Invoice number', 'Invoice No.', 'Invoice #'])}: {number}",
                f"{r.choice(['Invoice date', 'Date'])}: {self._format_date(issued)}",
            ]
            rows = [f"{name}  {q} x {amt(p)}  {amt(q * p)}" for name, q, p in items]
            totals = [f"Subtotal: {amt(net)}"]
            if vat:
                totals.append(f"VAT (20%): {amt(vat)}")
            totals.append(f"{r.choice(['Total', 'Total due', 'Amount due'])}: {amt(total)}")
            payment = f"Payment due by {self._format_date(due)}."
            if iban:
                payment += f"\nBank transfer to IBAN {iban}"
            closing = r.choice(["Thank you for your business.", "Kind regards"])

        header = [sender_block, recipient_block]
        r.shuffle(header)
        text = "\n\n".join(
            [
                "\n".join(header[0]),
                "\n".join(header[1]),
                title,
                "\n".join(meta),
                "\n".join(rows),
                "\n".join(totals),
                payment,
                closing,
            ]
        )

        fields = DocumentFields(
            document_type="invoice",
            language=lang,
            sender=sender,
            recipient=recipient,
            date=issued,
            invoice_number=number,
            total_amount=total,
            currency=currency,
            due_date=due,
            iban=iban,
        )
        return text, fields

    def _reminder(self, fake: Faker, locale: str, lang: str):
        r = self.rng
        currency = CURRENCY[locale]
        sender, sender_block = self._party(fake, company=True)
        recipient, recipient_block = self._party(fake, company=r.random() < 0.5)
        invoice_date = self._date()
        sent = invoice_date + timedelta(days=r.randint(20, 60))
        due = sent + timedelta(days=r.choice([7, 10, 14]))
        number = self._invoice_number(invoice_date)
        iban = fake.iban() if locale != "en_US" and r.random() < 0.8 else None
        outstanding = _money(Decimal(r.uniform(20, 5000)))
        fee = _money(Decimal(r.choice([0, 0, 5, 10])))
        total = outstanding + fee

        def amt(v: Decimal) -> str:
            return format_amount(v, currency, lang, r)

        if lang == "de":
            title = r.choice(["Zahlungserinnerung", "1. Mahnung", "Mahnung"])
            body = (
                f"Sehr geehrte Damen und Herren,\n\nunsere Rechnung Nr. {number} vom "
                f"{self._format_date(invoice_date)} über {amt(outstanding)} ist noch offen."
            )
            if fee:
                body += (
                    f"\nZzgl. Mahngebühr von {amt(fee)} ergibt sich ein Betrag von {amt(total)}."
                )
            body += f"\nBitte begleichen Sie den Betrag bis zum {self._format_date(due)}."
            if iban:
                body += f"\nIBAN: {iban}"
            dated = f"{r.choice(['Datum', fake.city()])}, {self._format_date(sent)}"
            closing = "Mit freundlichen Grüßen"
        else:
            title = r.choice(["Payment reminder", "Overdue invoice", "Final reminder"])
            body = (
                f"Dear Sir or Madam,\n\nour records show that invoice {number} dated "
                f"{self._format_date(invoice_date)} for {amt(outstanding)} remains unpaid."
            )
            if fee:
                body += f"\nIncluding a late fee of {amt(fee)}, the amount due is {amt(total)}."
            body += f"\nPlease pay by {self._format_date(due)}."
            if iban:
                body += f"\nIBAN: {iban}"
            dated = f"Date: {self._format_date(sent)}"
            closing = "Yours faithfully"

        text = "\n\n".join(
            [
                "\n".join(sender_block),
                "\n".join(recipient_block),
                dated,
                title,
                body,
                closing,
                sender,
            ]
        )
        fields = DocumentFields(
            document_type="reminder",
            language=lang,
            sender=sender,
            recipient=recipient,
            date=sent,
            invoice_number=number,
            total_amount=total,
            currency=currency,
            due_date=due,
            iban=iban,
        )
        return text, fields

    def _letter(self, fake: Faker, locale: str, lang: str):
        r = self.rng
        from_company = r.random() < 0.6
        sender, sender_block = self._party(fake, company=from_company)
        recipient, recipient_block = self._party(fake, company=not from_company)
        sent = self._date()
        topics = LETTER_TOPICS_DE if lang == "de" else LETTER_TOPICS_EN
        subject, opening = r.choice(topics)
        filler = fake.paragraph(nb_sentences=r.randint(2, 4))

        if lang == "de":
            dated = f"{fake.city()}, den {self._format_date(sent)}"
            greeting = r.choice(["Sehr geehrte Damen und Herren,", "Guten Tag,"])
            closing = r.choice(["Mit freundlichen Grüßen", "Freundliche Grüße"])
            subject = f"Betreff: {subject}" if r.random() < 0.5 else subject
        else:
            dated = self._format_date(sent)
            greeting = r.choice(["Dear Sir or Madam,", "Hello,"])
            closing = r.choice(["Kind regards", "Yours sincerely", "Best regards"])
            subject = f"Re: {subject}" if r.random() < 0.5 else subject

        text = "\n\n".join(
            [
                "\n".join(sender_block),
                "\n".join(recipient_block),
                dated,
                subject,
                f"{greeting}\n\n{opening} {filler}",
                closing,
                sender,
            ]
        )
        fields = DocumentFields(
            document_type="letter", language=lang, sender=sender, recipient=recipient, date=sent
        )
        return text, fields
