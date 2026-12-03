"""Реалізовано з ПР8. Агентний підхід для порівняння з workflow.

У ПР9 це **агентний підхід**, з яким порівнюється workflow: модель
сама обирає інструменти й порядок, код перевіряє кожен виклик і
обмежує кількість звертань. Змінювати його для порівняння не потрібно —
порівнюється саме те, що ви здали в ПР8. Звернення клієнта агент
отримує як питання.

Нижче — заготовка ПР8 без змін.

Цикл помічника: від питання клієнта до відповіді, спертої на дані
магазину.

Єдине місце, яке знає послідовність: спитати модель з описами
інструментів (`llm.chat`), виконати виклики, які вона запропонувала
(`tools.call`), повернути їй результати і спитати ще раз — доки вона не
відповість текстом або доки не вичерпано обмеження. Учасники одне про
одного не знають: модель — про сервіс магазину, інструменти — про API
моделі, веб-рівень — ні про що з цього.

Функція `answer` — заготовка. Рішення з розділу 2 практичної роботи:

* скільки разів можна повернутися до моделі і що робити, коли ліміт
  вичерпано, а відповіді текстом так і немає;
* що робити, якщо модель запропонувала кілька викликів одразу: виконати
  всі, частину, жодного? Чи залежить це від того, що саме вони роблять?
* як звʼязати результат із викликом, до якого він належить;
* що потрапляє в журнал викликів (`ToolTrace`) і що з нього показувати
  на сторінці;
* що рахувати окремо: час моделі й час інструментів — це різні витрати.
"""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

# Скільки разів можна звернутися до моделі за одне питання клієнта.
MAX_ROUNDS = int(os.getenv("TOOL_MAX_ROUNDS", "3"))


@dataclass
class ToolTrace:
    """Запис про один виклик інструмента — для сторінки й для перевірки.

    `round` — на якому звертанні до моделі його запропоновано (з 1).
    `name` і `arguments` — як їх повернула модель, до будь-яких
    перевірок. `status` і `reason` — що з викликом зробив ваш код.
    `result` — що повернулося моделі. `elapsed` — час виконання, секунди.
    """

    round: int
    name: str
    arguments: str
    status: str
    reason: str | None = None
    result: dict | list | str | None = None
    elapsed: float | None = None


@dataclass
class Answer:
    """Результат циклу — те, з чим працює веб-рівень.

    `text` — відповідь клієнтові. `calls` — журнал викликів інструментів
    у порядку виконання. `rounds` — скільки разів звертались до моделі.
    `stopped` — чому цикл завершився, наприклад `answer` (модель
    відповіла текстом) чи `limit` (вичерпано обмеження). `elapsed` — час
    за видами, наприклад `{"model": 3.4, "tools": 0.02}`. `usage` —
    токени запиту й відповіді, сумарно за всі звертання.
    """

    text: str
    calls: list[ToolTrace] = field(default_factory=list)
    rounds: int = 0
    stopped: str = "answer"
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


def answer(question: str, customer_id: str) -> Answer:
    from . import llm, tools
    messages = llm.build_messages(question)
    messages[1]["content"] = f"Клієнт {customer_id}. Звернення: {question}"
    calls = []
    elapsed = {"model": 0.0, "tools": 0.0}
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    stopped = "answer"
    model_name = llm.MODEL
    for round_no in range(1, MAX_ROUNDS + 1):
        try:
            result = llm.chat(messages, tools.specs())
        except llm.LLMError as exc:
            return Answer(text=f"Не вдалося обробити звернення: {exc}", calls=calls, rounds=round_no - 1,
                          stopped="error", model=model_name, elapsed=elapsed, usage=usage)
        elapsed["model"] += float(result["elapsed"])
        model_name = result["model"]
        usage = _sum_usage(usage, result["usage"])
        message = result["message"]
        tool_calls = getattr(message, "tool_calls", None)
        if not tool_calls:
            return Answer(text=message.content or "", calls=calls, rounds=round_no,
                          stopped="answer", model=model_name, elapsed=elapsed, usage=usage)
        messages.append({"role": "assistant", "content": message.content,
                         "tool_calls": [tc.model_dump() for tc in tool_calls]})
        for tc in tool_calls:
            started = __import__("time").perf_counter()
            raw = tc.function.arguments
            tr = tools.call(tc.function.name, raw, tools.Context(customer_id))
            tool_elapsed = __import__("time").perf_counter() - started
            elapsed["tools"] += tool_elapsed
            calls.append(ToolTrace(round=round_no, name=tc.function.name, arguments=raw,
                                   status=tr.status, reason=tr.reason,
                                   result=tr.content, elapsed=tool_elapsed))
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": __import__("json").dumps(tr.content if tr.content is not None else {"status": tr.status, "reason": tr.reason}, ensure_ascii=False)})
    stopped = "limit"
    return Answer(text="Досягнуто обмеження кроків. Звернення передано для уточнення оператором.",
                  calls=calls, rounds=MAX_ROUNDS, stopped=stopped, model=model_name,
                  elapsed=elapsed, usage=usage)


def _sum_usage(total: dict, usage: dict) -> dict:
    if not usage:
        return total
    out = dict(total)
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        out[key] = int(out.get(key, 0)) + int(usage.get(key, 0) or 0)
    return out
