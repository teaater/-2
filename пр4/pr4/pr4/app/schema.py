"""Контракт відповіді помічника: що саме модель має повернути і як це
перевіряється.

Окремий модуль навмисно. Схема — це домовленість між моделлю і рештою
застосунку, і вона не залежить від провайдера: змінивши модель або спосіб
виклику, схему ви не змінюєте. Веб-рівень і сторінка працюють лише з тим,
що пройшло перевірку тут.

Що потрібно решті застосунку від відповіді (розділ 2 практичної роботи):

* текст відповіді для клієнта;
* тема звернення з фіксованого переліку — за нею звернення передається
  потрібному відділу;
* чи відповідь ґрунтується на правилах, чи правила про це мовчать;
* чи потрібне уточнення;
* чи передати розмову оператору;
* номер замовлення, якщо клієнт його назвав (формат — у `context.md`).

У схемі обовʼязкові всі поля; тема та статус правил мають фіксовані переліки,
а номер замовлення може бути `null`. Перевірка форми виконується через
`jsonschema`; додаткова семантична перевірка не дозволяє повернути номер,
якого клієнт не називав.

Сторінка каркаса бере текст для клієнта з поля `reply`, а решту полів
показує як картку звернення. Назвете інакше — змініть сторінку.
"""

import json
import re

from jsonschema import Draft202012Validator

TOPICS = ["замовлення", "доставка", "оплата", "повернення", "гарантія", "інше"]


def extract_order_number(user_text: str) -> str | None:
    """Повернути номер лише якщо клієнт назвав рівно один шестизначний номер."""
    mentioned = set(re.findall(r"(?<!\d)\d{6}(?!\d)", user_text or ""))
    return next(iter(mentioned)) if len(mentioned) == 1 else None


def output_schema() -> dict:
    """Повернути схему, що використовується і провайдером, і валідатором."""
    return {
        "type": "object",
        "properties": {
            "reply": {"type": "string", "minLength": 1, "maxLength": 1200},
            "topic": {"type": "string", "enum": TOPICS},
            "rules_status": {"type": "string", "enum": ["covered", "partial", "not_covered"]},
            "needs_clarification": {"type": "boolean"},
            "escalate_to_human": {"type": "boolean"},
            "order_number": {
                "anyOf": [
                    {"type": "string", "pattern": r"^\d{6}$"},
                    {"type": "null"},
                ]
            },
        },
        "required": [
            "reply", "topic", "rules_status", "needs_clarification",
            "escalate_to_human", "order_number",
        ],
        "additionalProperties": False,
    }


def validate(raw: str, user_text: str | None = None) -> dict:
    """Перевірити JSON і його схему; відхилити номер, якого клієнт не називав."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Відповідь моделі не є коректним JSON.") from exc

    errors = sorted(Draft202012Validator(output_schema()).iter_errors(data), key=lambda error: list(error.path))
    if errors:
        error = errors[0]
        location = ".".join(str(part) for part in error.path) or "корінь"
        raise ValueError(f"Відповідь не відповідає схемі ({location}): {error.message}")

    if not data["reply"].strip():
        raise ValueError("Текст відповіді не може бути порожнім.")

    mentioned = set(re.findall(r"(?<!\d)\d{6}(?!\d)", user_text or ""))
    if len(mentioned) == 1:
        only_order_number = next(iter(mentioned))
        if data["order_number"] is None:
            data["order_number"] = only_order_number
        elif data["order_number"] != only_order_number:
            raise ValueError("Відповідь містить номер замовлення, якого клієнт не називав.")
    elif data["order_number"] is not None and data["order_number"] not in mentioned:
        raise ValueError("Відповідь містить номер замовлення, якого клієнт не називав.")
    return data
