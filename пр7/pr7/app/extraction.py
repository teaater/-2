"""Конвеєр обробки документа: від байтів файлу до рішення, що з ним робити.

Єдине місце, яке знає всі кроки послідовно: підготувати зображення
(`images.prepare`), вилучити поля (`llm.extract`), перевірити їх
правилами (`rules.check`) і вирішити долю документа. Учасники одне про
одного не знають: модуль зображень — про модель, модель — про правила,
правила — про веб-рівень.

Рішення про документ — одне з трьох:

* `auto` — дані можна передати в реєстр платежів без людини;
* `review` — дані є, але їх має переглянути людина: причини перелічено;
* `reject` — це не рахунок на оплату або з документа нічого не взяти.

Рішення ухвалює код за результатами перевірок, а не модель. `auto`
можливе лише тоді, коли обов'язкові поля на місці й жодне правило не
знайшло проблему; неповний рахунок іде на `review`, а не в реєстр.
Підготовка, вилучення та перевірки вимірюються окремо.
"""

import time
from dataclasses import dataclass, field

from . import images, llm, rules
from .rules import Issue


MAX_UPLOAD_BYTES = images.UPLOAD_MAX_BYTES


class PipelineError(Exception):
    """Помилка етапу конвеєра з HTTP-статусом для веб-рівня."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class Result:
    """Результат конвеєра — те, з чим працює веб-рівень.

    `decision` — `auto`, `review` або `reject`; `reasons` — чому саме так,
    словами для людини. `document` — поля, які повернула модель і які
    пройшли схему (або `None`, якщо до цього не дійшло). `issues` —
    проблеми, знайдені правилами. `image` — розміри до й після підготовки.
    `elapsed` — час за етапами, наприклад `{"prepare": 0.05,
    "extraction": 6.8, "checks": 0.001}`. `usage` — токени, якщо модель
    викликалась.
    """

    decision: str
    reasons: list[str] = field(default_factory=list)
    document: dict | None = None
    issues: list[Issue] = field(default_factory=list)
    image: dict = field(default_factory=dict)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None
    raw_response: str | None = None


def decide(document: dict, issues: list[Issue]) -> tuple[str, list[str]]:
    """Вирішити долю документа за вилученими полями й знайденими
    проблемами. Повертає рішення і його причини."""
    if document.get("document_type") != "рахунок":
        return "reject", ["Документ не є рахунком на оплату"]

    supplier = document.get("supplier") or {}
    buyer = document.get("buyer") or {}
    extracted_values = [
        document.get("number"),
        document.get("date"),
        supplier.get("name"),
        supplier.get("code"),
        supplier.get("iban"),
        buyer.get("name"),
        buyer.get("code"),
        document.get("total_without_vat"),
        document.get("vat"),
        document.get("total"),
    ]
    items = document.get("items") or []
    has_item_data = any(
        any(value is not None and value != "" for value in item.values())
        for item in items
    )
    if not any(extracted_values) and not has_item_data:
        return "reject", ["З документа не вдалося взяти жодного поля"]

    if issues:
        reasons = [f"{issue.field}: {issue.message}" for issue in issues]
        return "review", reasons
    return "auto", ["Усі критичні поля на місці; усі програмні перевірки пройдено"]


def process(content: bytes) -> Result:
    """Обробити файл: підготувати → вилучити → перевірити → вирішити."""
    elapsed: dict[str, float] = {}

    started = time.perf_counter()
    try:
        prepared = images.prepare(content)
    except images.ImageError as exc:
        raise PipelineError(str(exc), exc.status_code) from exc
    elapsed["prepare"] = time.perf_counter() - started

    started = time.perf_counter()
    try:
        extracted = llm.extract(prepared)
    except llm.LLMError as exc:
        raise PipelineError(str(exc), 502) from exc
    elapsed["extraction"] = extracted["elapsed"]

    started = time.perf_counter()
    document = extracted["document"]
    try:
        issues = rules.check(document)
    except (OSError, ValueError, KeyError) as exc:
        raise PipelineError(f"Не вдалося завантажити довідники перевірки: {exc}", 500) from exc
    elapsed["checks"] = time.perf_counter() - started

    decision, reasons = decide(document, issues)
    return Result(
        decision=decision,
        reasons=reasons,
        document=document,
        issues=issues,
        image={"original": prepared.original, "sent": prepared.sent},
        model=extracted["model"],
        elapsed=elapsed,
        usage=extracted["usage"],
        raw_response=extracted["raw"],
    )
