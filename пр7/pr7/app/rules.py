"""Програмні правила: перевірка змісту вилучених даних.

Схема (`app/schema.py`) каже, що IBAN — рядок, а сума — число. Чи це
справжній IBAN і чи сходиться сума з позиціями, схема не знає. Це знає
документ: у рахунку багато надлишковості — контрольні розряди в кодах,
підсумки, що мають дорівнювати сумі рядків, ПДВ, що має дорівнювати
п'ятій частині. Модель, яка прочитала 8 замість 3, цю надлишковість
порушує, і код це бачить. Правила тут не знають ні про модель, ні про
веб-рівень: на вході — перевірений за схемою словник, на виході — перелік
знайдених проблем.

Набір правил задано (розділ 2 практичної роботи):

* IBAN: формат і контрольне число за ISO 13616 (залишок mod 97);
* код постачальника й покупця: 8 цифр ЄДРПОУ з контрольним розрядом
  або 10 цифр РНОКПП;
* арифметика: кількість × ціна = сума в кожному рядку; сума рядків =
  разом без ПДВ; ПДВ = 20 % (або нуль для неплатника); разом + ПДВ =
  до сплати — з допуском на округлення, який ви оберете й обґрунтуєте;
* дати: існують, не з майбутнього, строк дії не раніше дати рахунку;
* покупець — ваша компанія (`reference/company.json`);
* постачальник відомий, і IBAN збігається з довідником
  (`reference/suppliers.json`);
* обовʼязкові поля присутні.

Рішення — ваші: які правила дають помилку, а які — попередження; чи
перевіряти правило, якщо потрібного поля немає; як рахувати гроші, щоб
0,1 + 0,2 не дало 0,30000000000000004.
"""

import datetime
import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "reference"


@dataclass
class Issue:
    """Проблема, знайдена правилом.

    `field` — шлях до поля, наприклад `supplier.iban` чи `items.1.amount`
    (другий рядок: індекс — з нуля); сторінка підсвічує поле з таким
    шляхом. `rule` — коротка назва
    правила. `message` — пояснення для людини, яка перевірятиме документ.
    `severity` — `error` або `warning`; що з цього випливає для рішення,
    вирішує `app/extraction.py`.
    """

    field: str
    rule: str
    message: str
    severity: str = "error"


def load_reference() -> tuple[dict, list[dict]]:
    """Прочитати реквізити своєї компанії й довідник постачальників."""
    company = json.loads((REFERENCE_DIR / "company.json").read_text(encoding="utf-8"))
    suppliers = json.loads((REFERENCE_DIR / "suppliers.json").read_text(encoding="utf-8"))
    return company, suppliers


def _decimal(value) -> Decimal | None:
    if value is None:
        return None
    try:
        number = Decimal(str(value).replace(" ", "").replace("\u00a0", "").replace(",", "."))
        return number if number.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


def _iban_valid(iban: str | None) -> bool:
    if not isinstance(iban, str):
        return False
    compact = "".join(iban.split()).upper()
    if not re.fullmatch(r"UA\d{27}", compact):
        return False
    rearranged = compact[4:] + compact[:4]
    digits = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    return int(digits) % 97 == 1


def _edrpou_valid(code: str | None) -> bool:
    if not isinstance(code, str) or len(code) != 8 or not code.isdigit():
        return False
    digits = [int(ch) for ch in code]
    weights = (1, 2, 3, 4, 5, 6, 7)
    remainder = sum(d * w for d, w in zip(digits[:7], weights)) % 11
    if remainder == 10:
        weights = (7, 8, 9, 10, 11, 12, 13)
        remainder = sum(d * w for d, w in zip(digits[:7], weights)) % 11
    return (0 if remainder == 10 else remainder) == digits[7]


def _rnokpp_valid(code: str | None) -> bool:
    if not isinstance(code, str) or len(code) != 10 or not code.isdigit():
        return False
    digits = [int(ch) for ch in code]
    weights = (7, 6, 5, 4, 3, 2, 1, 9, 8)
    remainder = sum(d * w for d, w in zip(digits[:9], weights)) % 11
    return (remainder % 10) == digits[9]


def check(document: dict) -> list[Issue]:
    """Застосувати правила до вилученого документа.

    Порожній перелік означає, що правила нічого не знайшли, — а не що
    документ прочитано правильно. Різниця між цими двома речами і є
    предметом перевірки на наборі зразків.
    """
    issues: list[Issue] = []
    company, suppliers = load_reference()

    def add(field: str, rule: str, message: str, severity: str = "error") -> None:
        issues.append(Issue(field=field, rule=rule, message=message, severity=severity))

    def normalized_name(value: str | None) -> str:
        if not value:
            return ""
        return " ".join(
            value.casefold()
            .replace("’", "'")
            .replace("ʼ", "'")
            .replace("‘", "'")
            .replace("`", "'")
            .split()
        )

    if document.get("document_type") != "рахунок":
        add("document_type", "document_type", "Це не рахунок на оплату; визначено інший тип документа", "error")

    supplier = document.get("supplier") or {}
    buyer = document.get("buyer") or {}

    iban = supplier.get("iban")
    if not iban:
        add("supplier.iban", "missing_required", "IBAN постачальника відсутній", "error")
    elif not _iban_valid(iban):
        add("supplier.iban", "iban_checksum", "IBAN має невірний формат або контрольне число ISO 13616", "error")

    supplier_code = supplier.get("code")
    supplier_code_valid = _edrpou_valid(supplier_code) if supplier_code and len(supplier_code) == 8 else _rnokpp_valid(supplier_code)
    if not supplier_code:
        add("supplier.code", "missing_required", "Код постачальника відсутній", "error")
    elif not supplier_code_valid:
        add("supplier.code", "code_checksum", "ЄДРПОУ або РНОКПП постачальника не проходить контрольний розряд", "error")

    buyer_code = buyer.get("code")
    buyer_code_valid = _edrpou_valid(buyer_code) if buyer_code and len(buyer_code) == 8 else _rnokpp_valid(buyer_code)
    if not buyer_code:
        add("buyer.code", "missing_required", "Код покупця відсутній", "error")
    elif not buyer_code_valid:
        add("buyer.code", "code_checksum", "Код покупця не проходить контрольний розряд", "error")

    if not buyer.get("name") or normalized_name(buyer.get("name")) != normalized_name(company["name"]):
        add("buyer.name", "buyer", f"Покупець не є «{company['name']}»", "error")
    if not buyer_code or buyer_code != company["code"]:
        add("buyer.code", "buyer", f"Код покупця не збігається з кодом «{company['name']}»", "error")

    if not supplier.get("name"):
        add("supplier.name", "missing_required", "Назва постачальника відсутня", "error")
    known = next((x for x in suppliers if x["code"] == supplier_code), None)
    if known is None:
        add("supplier.name", "supplier_registry", "Постачальника немає в довіднику", "warning")
    else:
        if supplier.get("iban") != known["iban"]:
            add("supplier.iban", "iban_registry", "IBAN не збігається з довідником постачальника", "error")
        if supplier.get("name") and normalized_name(supplier["name"]) != normalized_name(known["name"]):
            add("supplier.name", "supplier_registry", "Назва постачальника не збігається з довідником", "warning")

    for field in ("number", "date"):
        if not document.get(field):
            add(field, "missing_required", f"Обов'язкове поле «{field}» відсутнє", "error")

    items = document.get("items")
    if not isinstance(items, list) or not items:
        add("items", "missing_required", "У рахунку немає позицій", "error")
        items = []

    subtotal = Decimal("0")
    for index, item in enumerate(items):
        for field in ("name", "unit"):
            if not item.get(field):
                add(
                    f"items.{index}.{field}",
                    "missing_required",
                    f"{field} у позиції відсутнє",
                    "error",
                )
        qty = _decimal(item.get("quantity"))
        price = _decimal(item.get("price"))
        amount = _decimal(item.get("amount"))
        for field, raw_value, parsed_value in (
            ("quantity", item.get("quantity"), qty),
            ("price", item.get("price"), price),
            ("amount", item.get("amount"), amount),
        ):
            if raw_value is None:
                add(f"items.{index}.{field}", "missing_required", f"{field} у позиції відсутнє", "error")
            elif parsed_value is None:
                add(f"items.{index}.{field}", "number_format", f"{field} у позиції має некоректний числовий формат", "error")
        if qty is not None and price is not None and amount is not None:
            try:
                expected = (qty * price).quantize(Decimal("0.01"))
            except InvalidOperation:
                add(f"items.{index}.amount", "number_range", "Числа в позиції надто великі для перевірки", "error")
            else:
                if abs(amount - expected) > Decimal("0.01"):
                    add(f"items.{index}.amount", "arithmetic_line", f"Сума позиції {amount:.2f} не дорівнює кількості × ціну {expected:.2f}", "error")
        if amount is not None:
            subtotal += amount

    total_without_vat = _decimal(document.get("total_without_vat"))
    vat = _decimal(document.get("vat"))
    total = _decimal(document.get("total"))
    for field, value in (("total_without_vat", total_without_vat), ("vat", vat), ("total", total)):
        raw_value = document.get(field)
        if raw_value is None:
            add(field, "missing_required", f"Обов'язкове підсумкове поле «{field}» відсутнє", "error")
        elif value is None:
            add(field, "number_format", f"Підсумкове поле «{field}» має некоректний числовий формат", "error")

    if total_without_vat is not None and items:
        if abs(subtotal - total_without_vat) > Decimal("0.01"):
            add("total_without_vat", "arithmetic_subtotal", f"Разом без ПДВ {total_without_vat:.2f}, а сума рядків {subtotal:.2f}", "error")

    vat_payer = known["vat_payer"] if known is not None else True
    if vat is not None and total_without_vat is not None:
        try:
            expected_vat = (
                (total_without_vat * Decimal("0.20")).quantize(Decimal("0.01"))
                if vat_payer else Decimal("0.00")
            )
        except InvalidOperation:
            add("vat", "number_range", "Підсумки надто великі для перевірки ПДВ", "error")
        else:
            if abs(vat - expected_vat) > Decimal("0.01"):
                add("vat", "vat_rate", f"ПДВ {vat:.2f}, очікується {expected_vat:.2f}", "error")

    if total is not None and total_without_vat is not None and vat is not None:
        if abs(total - (total_without_vat + vat)) > Decimal("0.01"):
            add("total", "arithmetic_total", f"До сплати {total:.2f}, очікується {total_without_vat + vat:.2f}", "error")

    today = datetime.date.today()
    date_text = document.get("date")
    try:
        invoice_date = datetime.date.fromisoformat(date_text) if date_text else None
    except ValueError:
        invoice_date = None
        add("date", "date_format", "Дата рахунку не є коректною датою РРРР-ММ-ДД", "error")
    if invoice_date:
        if invoice_date > today:
            add("date", "date_future", "Дата рахунку з майбутнього", "error")
        valid_until = document.get("valid_until")
        if valid_until:
            try:
                valid_date = datetime.date.fromisoformat(valid_until)
                if valid_date < invoice_date:
                    add("valid_until", "date_order", "Строк дії раніше за дату рахунку", "error")
            except ValueError:
                add("valid_until", "date_format", "Строк дії не є коректною датою РРРР-ММ-ДД", "error")

    return issues
