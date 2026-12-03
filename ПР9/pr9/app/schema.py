"""Контракт кроку розбору: що модель має витягти зі звернення клієнта
і як це перевіряється.

Окремий модуль, як у ПР4, ПР6 і ПР7: схема — домовленість між моделлю
та рештою workflow. Наступні кроки працюють лише з тим, що пройшло
перевірку тут, і не бачать сирого тексту відповіді моделі.

Що має дати розбір (розділ 2 практичної роботи): вид звернення —
повернення товару, скасування замовлення, питання про стан замовлення
або щось інше; номер замовлення, якщо клієнт його назвав; товар, як
клієнт його назвав; причину повернення.

Рішення — ваші:

* які поля й що з них обовʼязкове; як модель каже «номер не названо» і
  «не розумію, про що звернення» — і чи це одне й те саме;
* причина повернення: категорія сервісу (`not_suitable`, `defect`, …),
  слова клієнта чи обидва? Хто вирішує категорію — модель чи ваш код за
  словами клієнта? Згадайте q11 із ПР8;
* що робити зі зверненням, у якому дві дії, — схема це дозволяє чи ні;
* чи просити від моделі щось понад потрібне наступним крокам — і чи буде
  кому цим скористатися;
* що в цій схемі статичне, а що будується з даних: наприклад, вибір
  товару з позицій конкретного замовлення — це окремий крок із власною
  схемою, `enum` якої складається з результату інструмента.

Описати схему можна JSON Schema вручну або pydantic-моделлю.
"""


import json
from jsonschema import Draft7Validator


_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["return", "cancel", "status", "other", "multiple", "unclear"]},
        "order_id": {"type": ["string", "null"], "pattern": "^([0-9]{5})?$"},
        "item": {"type": ["string", "null"], "maxLength": 160},
        "reason": {"type": ["string", "null"], "enum": [None, "not_suitable", "defect", "wrong_item", "damaged"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["kind", "order_id", "item", "reason", "confidence"],
    "additionalProperties": False,
}


def request_schema() -> dict:
    return _SCHEMA


def validate(raw: str) -> dict:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"модель повернула не JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("розбір має бути JSON-обʼєктом")
    errors = sorted(Draft7Validator(_SCHEMA).iter_errors(data), key=lambda e: list(e.path))
    if errors:
        details = "; ".join(f"{'.'.join(str(p) for p in e.path) or 'root'}: {e.message}" for e in errors)
        raise ValueError(f"розбір не проходить схему: {details}")
    if data["confidence"] < 0.5:
        data["kind"] = "unclear"
    if data["kind"] == "multiple":
        data["order_id"] = None
    return data
