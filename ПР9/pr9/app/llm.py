"""Реалізація клієнта моделі з підтримкою workflow і агента.
до нього те, що потрібно workflow.

Агентові (`app/assistant.py`) потрібне те саме, що в ПР8: системна
інструкція помічника і виклик моделі з описами інструментів (`chat`).
Workflow (`app/workflow.py`) звертається до моделі інакше — на окремих
кроках, без інструментів:

* розбір звернення — відповідь за схемою з `app/schema.py`
  (structured output, як у ПР4 і ПР7);
* відповідь клієнтові — звичайний текст за фактами, які зібрав workflow.

Для цього нижче є заготовка `complete`. Перенесіть її у свій файл
разом із тим, що вона потребує. Решта функцій — заготовки ПР8 без змін.

Модуль, як і в ПР8, не знає про сервіс магазину і про те, які кроки є
у workflow. Рішення, які додаються в ПР9:

* де живуть інструкції кроків workflow — тут, поруч з інструкцією
  агента, чи в `app/workflow.py`, а сюди приходять готові повідомлення;
* що робити, якщо провайдер не прийняв схему або повернув текст, який
  не є JSON: це збій моделі (`LLMError`) чи результат, який перевірить
  і обробить крок workflow?
* як повертати витрати кожного звертання, щоб workflow міг рахувати
  бюджет токенів до наступного кроку, а не після.

Обробку збоїв із ПР3–ПР8 (таймаут, ліміт, недоступність, невірний ключ)
перенесіть сюди.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# Доступ до сервісу. Значень тут немає навмисно — вони у вашому `.env`.
BASE_URL = os.getenv("LLM_BASE_URL")
API_KEY = os.getenv("LLM_API_KEY")
MODEL = os.getenv("LLM_MODEL")

# Параметри генерації.
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "800"))
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "30"))


class LLMError(Exception):
    """Помилка роботи з моделлю, зрозуміла решті застосунку.

    Заготовка ПР8. Види збоїв ті самі, що в ПР3–ПР8.
    """


from openai import OpenAI, APIConnectionError, APITimeoutError, AuthenticationError, RateLimitError
import time

_client = None


def get_client():
    global _client
    if _client is None:
        if not BASE_URL or not API_KEY or not MODEL:
            raise LLMError("не налаштовано доступ до моделі")
        _client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=TIMEOUT)
    return _client


def build_messages(question: str) -> list[dict]:
    return [
        {"role": "system", "content": "Ти помічник магазину «Сузірʼя». Відповідати українською. Використовуй лише перевірені дані інструментів. Для дій зі змінами спочатку попроси підтвердження клієнта або передай оператору."},
        {"role": "user", "content": question},
    ]


def chat(messages: list[dict], tools: list[dict], tool_choice: str = "auto") -> dict:
    started = time.perf_counter()
    try:
        response = get_client().chat.completions.create(
            model=MODEL, messages=messages, tools=tools,
            tool_choice=tool_choice, temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
        )
        elapsed = time.perf_counter() - started
        message = response.choices[0].message
        usage = _usage(response)
        return {"message": message, "elapsed": elapsed, "usage": usage, "model": getattr(response, "model", MODEL)}
    except (APITimeoutError, APIConnectionError, AuthenticationError, RateLimitError) as exc:
        raise LLMError(str(exc)) from exc
    except Exception as exc:
        raise LLMError(str(exc)) from exc


def _usage(response) -> dict:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0
    total = getattr(usage, "total_tokens", prompt + completion) or (prompt + completion)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}


def complete(messages: list[dict], schema: dict | None = None) -> dict:
    started = time.perf_counter()
    kwargs = {"model": MODEL, "messages": messages, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS}
    if schema is not None:
        kwargs["response_format"] = {"type": "json_schema", "json_schema": {"name": "request_parse", "schema": schema}}
    try:
        response = get_client().chat.completions.create(**kwargs)
        elapsed = time.perf_counter() - started
        text = response.choices[0].message.content or ""
        return {"text": text, "model": getattr(response, "model", MODEL),
                "elapsed": elapsed, "usage": _usage(response)}
    except (APITimeoutError, APIConnectionError, AuthenticationError, RateLimitError) as exc:
        raise LLMError(str(exc)) from exc
    except Exception as exc:
        raise LLMError(str(exc)) from exc
