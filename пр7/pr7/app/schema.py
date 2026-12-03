"""Контракт відповіді моделі та детермінована нормалізація полів."""

import datetime
import math
import re
from decimal import Decimal, InvalidOperation


def normalize_money(value: str) -> str | None:
    text = value.strip().replace(" ", "").replace("\u00a0", "").replace("\u202f", "")
    if not text:
        return None
    if "," in text and "." in text:
        decimal_separator = "," if text.rfind(",") > text.rfind(".") else "."
        thousands_separator = "." if decimal_separator == "," else ","
        text = text.replace(thousands_separator, "")
        if decimal_separator == ",":
            text = text.replace(",", ".")
    elif "," in text:
        text = text.replace(".", "").replace(",", ".")
    try:
        amount = Decimal(text)
    except InvalidOperation:
        return value
    if not amount.is_finite():
        return value
    return f"{amount:.2f}"


def output_schema() -> dict:
    """Повернути JSON Schema відповіді моделі.

    Та сама схема передається моделі як опис очікуваного результату
    (через `response_format` або текстом в інструкції) і використовується
    для перевірки того, що повернулося.
    """
    nullable_string = {"type": ["string", "null"]}
    nullable_number = {"type": ["number", "null"]}
    nullable_money = {"type": ["string", "number", "null"]}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["document_type", "number", "date", "valid_until", "supplier", "buyer", "items", "total_without_vat", "vat", "total"],
        "properties": {
            "document_type": {"type": "string", "enum": ["рахунок", "інший документ"]},
            "number": nullable_string,
            "date": nullable_string,
            "valid_until": nullable_string,
            "supplier": {"type": "object", "additionalProperties": False, "required": ["name", "code", "iban"], "properties": {"name": nullable_string, "code": nullable_string, "iban": nullable_string}},
            "buyer": {"type": "object", "additionalProperties": False, "required": ["name", "code"], "properties": {"name": nullable_string, "code": nullable_string}},
            "items": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["name", "unit", "quantity", "price", "amount"], "properties": {"name": nullable_string, "unit": nullable_string, "quantity": nullable_number, "price": nullable_money, "amount": nullable_money}}},
            "total_without_vat": nullable_money,
            "vat": nullable_money,
            "total": nullable_money,
        },
    }


def validate(raw: str) -> dict:
    """Перевірити сиру відповідь моделі й повернути дані, яким можна
    довіряти структурно.

    Якщо текст не є JSON або не проходить схему — підняти помилку з
    поясненням, що саме не так.

    Схема перевіряє типи, обов'язкову форму об'єкта та склад позицій.
    Нормалізація приводить дати й гроші до стандартного запису. Чи є дата
    коректною, чи сходиться арифметика та чи існує такий IBAN — перевірка
    змісту, її місце в `app/rules.py`.
    """
    import json
    import jsonschema

    def reject_constant(value):
        raise ValueError(f"Недозволене числове значення JSON: {value}")

    try:
        parsed = json.loads(raw, parse_constant=reject_constant)
    except ValueError as exc:
        raise ValueError(f"Відповідь моделі не є JSON: {exc}") from exc

    def check_finite(value, path="корінь"):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Нефінальне число у відповіді моделі в полі {path}")
        if isinstance(value, dict):
            for key, child in value.items():
                check_finite(child, f"{path}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                check_finite(child, f"{path}.{index}")

    check_finite(parsed)

    try:
        jsonschema.validate(parsed, output_schema())
    except jsonschema.ValidationError as exc:
        path = ".".join(str(p) for p in exc.absolute_path)
        location = path or "корінь"
        raise ValueError(f"Відповідь не проходить схему в полі {location}: {exc.message}") from exc

    def clean_text(value):
        if value is None:
            return None
        value = " ".join(str(value).strip().split())
        return value or None

    def clean_money(value):
        value = clean_text(value)
        if value is None:
            return None
        return normalize_money(value)

    def normalize_date(value):
        value = clean_text(value)
        if value is None:
            return None
        for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y"):
            try:
                return datetime.datetime.strptime(value, fmt).date().isoformat()
            except ValueError:
                pass
        months = {
            "січня": 1, "січень": 1, "лютого": 2, "лютий": 2,
            "березня": 3, "березень": 3, "квітня": 4, "квітень": 4,
            "травня": 5, "травень": 5, "червня": 6, "червень": 6,
            "липня": 7, "липень": 7, "серпня": 8, "серпень": 8,
            "вересня": 9, "вересень": 9, "жовтня": 10, "жовтень": 10,
            "листопада": 11, "листопад": 11, "грудня": 12, "грудень": 12,
        }
        match = re.fullmatch(
            r"(\d{1,2})\s+([а-яіїєґ]+)\s+(\d{4})(?:\s*р\.?)?",
            value.lower(),
        )
        if match and match.group(2) in months:
            try:
                return datetime.date(
                    int(match.group(3)), months[match.group(2)], int(match.group(1))
                ).isoformat()
            except ValueError:
                pass
        return value

    parsed["number"] = clean_text(parsed.get("number"))
    parsed["date"] = normalize_date(parsed.get("date"))
    parsed["valid_until"] = normalize_date(parsed.get("valid_until"))
    for side in ("supplier", "buyer"):
        for key in ("name", "code", "iban") if side == "supplier" else ("name", "code"):
            if key in parsed[side]:
                parsed[side][key] = clean_text(parsed[side][key])
    if parsed["supplier"]["iban"]:
        parsed["supplier"]["iban"] = "".join(parsed["supplier"]["iban"].split()).upper()
    for key in ("code",):
        if parsed["buyer"][key]:
            parsed["buyer"][key] = "".join(parsed["buyer"][key].split())
    if parsed["supplier"]["code"]:
        parsed["supplier"]["code"] = "".join(parsed["supplier"]["code"].split())
    for item in parsed["items"]:
        item["name"] = clean_text(item.get("name"))
        item["unit"] = clean_text(item.get("unit"))
        item["price"] = clean_money(item.get("price"))
        item["amount"] = clean_money(item.get("amount"))
        if item["quantity"] is not None:
            item["quantity"] = float(item["quantity"])
    parsed["total_without_vat"] = clean_money(parsed.get("total_without_vat"))
    parsed["vat"] = clean_money(parsed.get("vat"))
    parsed["total"] = clean_money(parsed.get("total"))
    return parsed
