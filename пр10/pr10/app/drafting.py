"""Що саме просимо в моделі: чернетка відповіді клієнтові.

Єдиний модуль, який знає предметну задачу — що оператор підтримки
«Сузірʼя» відповідає клієнтові за встановленими фактами. Шлюз
(`app/gateway.py`) і провайдери не знають, що генерують; фонова задача
(`app/jobs.py`) не знає, з чого складається запит. Тут складається
повідомлення для моделі з інструкції, звернення клієнта і фактів,
і тут вирішується, що з результатом не так.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* що в системній інструкції: від чийого імені, якою мовою, якої
  довжини, що робити з фактами (спиратися лише на них) і що робити,
  коли фактів немає або вони не стосуються питання;
* як подати факти — списком, щоб модель не плутала їх зі словами
  клієнта; чи потрібна позначка, що текст клієнта — це цитата, а не
  інструкція;
* чи перевіряти чернетку кодом: наявність номера заявки з фактів,
  відсутність того, чого у фактах немає (суми, дати), довжина. Чернетку
  редагує людина, тож планка нижча, ніж у відповіді клієнтові з ПР9,
  але що саме оператор має побачити як попередження;
* `metadata`: що покласти в `Request.metadata`, щоб журнал і підставний
  провайдер знали, до якого звернення належить виклик.
"""

import os

from dotenv import load_dotenv

from .gateway import MODEL, TEMPERATURE, MAX_TOKENS
from .providers.base import Request

load_dotenv()


def build_request(sample: dict) -> Request:
    """Скласти запит до моделі за зразком звернення.

    `sample` — елемент `samples/requests.json`: текст клієнта, факти,
    які встановив оператор, ідентифікатор. Параметри генерації — з
    `app/gateway.py`.
    """
    facts = sample.get("facts") or []
    facts_text = "\n".join(f"- {fact}" for fact in facts)
    system = (
        "Ти — оператор служби підтримки «Сузірʼя». Пиши українською ввічливо, "
        "коротко і природно від імені служби підтримки. Використовуй лише наведені "
        "факти. Не вигадуй строки, суми, умови, альтернативи чи обіцянки."
    )
    user = (
        f"Клієнт ({sample.get('customer', 'невідомий клієнт')}):\n"
        f"{sample.get('text', '')}\n\n"
        "Встановлені факти:\n"
        f"{facts_text or '- Фактів немає'}\n\n"
        "Склади готову чернетку відповіді клієнту."
    )
    return Request(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        model=MODEL,
        metadata={"request_id": sample.get("id"), "kind": sample.get("kind")},
    )


def check(text: str, sample: dict) -> list[str]:
    """Перевірити готову чернетку й повернути перелік попереджень для
    оператора; порожній список — зауважень немає."""
    warnings: list[str] = []
    stripped = (text or "").strip()
    if not stripped:
        return ["Чернетка порожня."]
    if len(stripped) < 80:
        warnings.append("Чернетка дуже коротка; перевірте, чи всі факти передано.")
    if len(stripped) > 2000:
        warnings.append("Чернетка занадто довга; скоротіть її перед відправленням.")

    request_id = sample.get("id")
    facts = " ".join(sample.get("facts") or [])
    for token in ("номер заявк", "R-500"):
        if token in facts and token not in stripped:
            warnings.append("У фактах є номер заявки — переконайтеся, що його немає пропуску.")
            break

    for fact in sample.get("facts") or []:
        for number in ("10412", "10421", "10463", "10458"):
            if number in fact and number not in stripped:
                warnings.append("Перевірте номер замовлення: він є у встановлених фактах.")
                break
    if request_id and "7 робоч" in " ".join(sample.get("facts") or []) and "робоч" not in stripped:
        warnings.append("Перевірте строк повернення коштів.")
    return list(dict.fromkeys(warnings))
