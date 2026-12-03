"""Цикл помічника: від питання клієнта до відповіді, спертої на дані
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
    """Виконати обмежений цикл модель → перевірені інструменти → модель."""
    from .llm import build_messages, chat
    from .tools import Context, call, specs

    if not question or not question.strip():
        raise ValueError("Порожнє питання")

    messages = build_messages(question)
    ctx = Context(customer_id=customer_id)
    calls: list[ToolTrace] = []
    elapsed = {"model": 0.0, "tools": 0.0}
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    model_name = None
    rounds = 0
    stopped = "answer"
    mutation_keys: set[str] = set()

    for round_number in range(1, MAX_ROUNDS + 1):
        rounds = round_number
        result = chat(messages, specs(), "auto")
        model_name = result["model"]
        elapsed["model"] += result["elapsed"]
        if result["usage"]:
            for key in usage:
                usage[key] += result["usage"].get(key, 0)

        message = result["message"]
        messages.append(message)
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            text = (message.get("content") or "").strip()
            stopped = "answer"
            if not text:
                text = "Не вдалося сформувати зрозумілу відповідь. Спробуйте, будь ласка, переформулювати запит."
            return Answer(text=text, calls=calls, rounds=rounds, stopped=stopped,
                          model=model_name, elapsed=elapsed, usage=usage)

        import json
        import time
        for tc in tool_calls:
            function = tc.get("function") or {}
            name = str(function.get("name") or "")
            raw = str(function.get("arguments") or "")
            call_id = tc.get("id") or f"call-{round_number}-{len(calls)}"

            mutation = name == "create_return"
            import json as json_module
            try:
                parsed_mutation = json_module.loads(raw)
                if isinstance(parsed_mutation, dict):
                    normalized_mutation = (
                        str(parsed_mutation.get("order_id", "")),
                        str(parsed_mutation.get("sku", "")),
                        str(parsed_mutation.get("reason", "")),
                        int(parsed_mutation.get("quantity", 1)),
                    )
                else:
                    normalized_mutation = raw
            except (json_module.JSONDecodeError, TypeError, ValueError):
                normalized_mutation = raw
            key = f"{name}:{normalized_mutation}"
            if mutation and key in mutation_keys:
                from .tools import ToolResult
                tool_result = ToolResult(status="rejected", arguments=None,
                                         reason="повторний виклик заявки повернення відхилено",
                                         content={"code": "duplicate_request", "message": "Цю заявку вже запропоновано створити; повторну заявку не створено."})
                started = time.perf_counter()
                tool_elapsed = time.perf_counter() - started
            else:
                if mutation:
                    mutation_keys.add(key)
                started = time.perf_counter()
                tool_result = call(name, raw, ctx)
                tool_elapsed = time.perf_counter() - started
            elapsed["tools"] += tool_elapsed

            calls.append(ToolTrace(round=round_number, name=name, arguments=raw,
                                   status=tool_result.status, reason=tool_result.reason,
                                   result=tool_result.content, elapsed=tool_elapsed))
            messages.append({"role": "tool", "tool_call_id": call_id,
                             "content": json.dumps(tool_result.content if tool_result.content is not None else
                                                   {"code": "error", "message": tool_result.reason or "Виклик не виконано"},
                                                   ensure_ascii=False)})

    controlled = "Досягнуто обмеження кількості звертань до моделі. Запит не завершено; надайте, будь ласка, уточнення або повторіть питання."
    stopped = "limit"
    return Answer(text=controlled, calls=calls, rounds=rounds, stopped=stopped,
                  model=model_name, elapsed=elapsed, usage=usage)
