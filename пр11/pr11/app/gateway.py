"""Заготовка з ПР10. Замініть цей файл своїм `pr10/app/gateway.py` і
допишіть те, що перелічено нижче.

Що додати в ПР11:

* журнал: запис на кожну спробу — початок і кінець — та підсумок на
  запит. Поля: ідентифікатори запиту й чернетки (з `Request.metadata`),
  клієнт, спроба, провайдер, модель, яка відповіла, версія prompt, час
  очікування в черзі одночасності, час до першого фрагмента, тривалість,
  статус або вид збою, запасний варіант, токени, вартість, кеш. Рівень:
  `INFO` для штатного, `WARNING` для повтору й запасного варіанту,
  `ERROR` для остаточного збою. Без тексту повідомлень і без ключа;
* кеш: перед першою спробою — `cache.get(cache.make_key(...))`.
  Влучання — результат із `cached=True` без звертання до провайдера,
  але фрагменти споживачеві все одно віддаються (одним шматком чи
  кількома — ваше рішення). Промах — після вдалої генерації
  `cache.put`. Прапорець `fresh` у `metadata` оминає читання кешу
  (а запис?). Запасний варіант і підставний провайдер — кешувати чи ні;
* бюджет: `budget.check()` перед звертанням до провайдера — не перед
  кешем. Вичерпано — `ProviderError(kind="budget", retryable=False)` з
  повідомленням для людини й часом відновлення, без повторів.
  `budget.record(cost)` після кожного платного звертання — включно зі
  спробами, що завершилися збоєм після того, як токени вже витрачено;
* вартість: `costs.estimate(usage, ...)` після кожного звертання → у
  `Result.cost`, `Result.cost_estimated` і в журнал; `usage` зі
  streaming — див. провайдера.

Шлюз і далі не знає, як влаштовані журнал, кеш, бюджет і ціни: він
викликає `cache.get/put`, `budget.check/record`, `costs.estimate` і
`logging` — і все.

Нижче — заготовка ПР10 без змін.

Шлюз до моделі: єдиний шлях, яким застосунок звертається до
провайдера.

Решта застосунку не викликає провайдерів напряму. Вона каже шлюзу
«згенеруй» — і отримує або результат, або контрольовану помилку. Між
цими двома подіями шлюз робить те, що не повинен робити ані провайдер,
ані веб-рівень, ані фонова задача:

* обирає провайдера за конфігурацією (`LLM_PROVIDER`) і запасний
  варіант (`LLM_FALLBACK`);
* тримає таймаути: на спробу, на бездіяльність у streaming, на весь
  запит разом зі спробами;
* повторює спроби — лише ті збої, які має сенс повторювати, з
  наростаючою паузою й випадковою часткою, не більше `MAX_ATTEMPTS`
  і не довше за `TOTAL_TIMEOUT`;
* обмежує кількість одночасних звертань до провайдера на весь
  застосунок (`MAX_CONCURRENT`);
* перериває роботу, коли той, хто просив, передумав;
* повідомляє, що відбувається: яка спроба, який провайдер, чи це
  запасний варіант — щоб сторінка могла це показати.

Шлюз не знає, що саме генерується (чернетка відповіді чи щось інше) і
звідки прийшов запит (сторінка, тест, скрипт). Він знає лише
`providers.base`.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* три таймаути — на спробу, на бездіяльність, на весь запит. Який
  ловить що, і що стається, коли спливає кожен із них посеред
  streaming, коли частину тексту вже віддано;
* які `kind` повторювати, а які ні; що робити з `retry_after` від
  провайдера, якщо він більший за ваш бюджет часу;
* чи повторювати спробу після того, як перший фрагмент уже віддано
  споживачеві. Якщо так — як сказати йому «починаємо спочатку»;
* коли вмикати запасний варіант: після всіх спроб, після першої, одразу
  на певних видах збою? Що з результату має сказати, що він запасний;
* що означає `MAX_CONCURRENT`, коли місця немає: чекати (скільки?) чи
  відмовляти одразу — і як це відрізняється від обмеження частоти для
  клієнтів у `app/limits.py`;
* як передавати фрагменти й стан назовні: зворотний виклик, генератор,
  черга? Як дізнаватися про скасування між фрагментами й між спробами;
* що потрапляє в підсумок для журналу: спроби, провайдер, модель, час
  до першого фрагмента, загальний час, токени.
"""

import os
from typing import Callable
import threading
import time
import logging
import random

from dotenv import load_dotenv
from . import cache, budget, costs, telemetry
from .providers.mock import MockProvider
from .providers.openai_compat import OpenAICompatProvider

from .providers.base import Provider, ProviderError, Request, Result

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
FALLBACK = os.getenv("LLM_FALLBACK", "none")

TIMEOUT = float(os.getenv("LLM_TIMEOUT", "20"))
IDLE_TIMEOUT = float(os.getenv("LLM_IDLE_TIMEOUT", "8"))
TOTAL_TIMEOUT = float(os.getenv("LLM_TOTAL_TIMEOUT", "45"))
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
BACKOFF_BASE = float(os.getenv("LLM_BACKOFF_BASE", "0.5"))
BACKOFF_MAX = float(os.getenv("LLM_BACKOFF_MAX", "8"))
MAX_CONCURRENT = int(os.getenv("LLM_MAX_CONCURRENT", "2"))

# Параметри генерації — спільні для всіх провайдерів.
MODEL = os.getenv("LLM_MODEL")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))


def settings() -> dict:
    """Чинні налаштування шлюзу — для сторінки й журналу. Ключа тут
    немає і бути не може."""
    return {
        "provider": PROVIDER,
        "fallback": FALLBACK,
        "model": MODEL,
        "timeout": TIMEOUT,
        "idle_timeout": IDLE_TIMEOUT,
        "total_timeout": TOTAL_TIMEOUT,
        "max_attempts": MAX_ATTEMPTS,
        "max_concurrent": MAX_CONCURRENT,
    }


def make_provider(name: str) -> Provider:
    """Зібрати провайдера за назвою: `openai` — з налаштувань доступу в
    `.env`, `mock` — підставний. Інша назва — та сама адреса й ключ, але
    інша модель (для запасного варіанту)."""
    if name == "mock":
        return MockProvider()
    if name == "openai" or name not in ("none", ""):
        base_url = os.getenv("LLM_BASE_URL", "")
        api_key = os.getenv("LLM_API_KEY", "")
        model = os.getenv("LLM_MODEL") if name == "openai" else name
        if not model:
            model = "gemini-3.8-flash"
        return OpenAICompatProvider(base_url, api_key, model, TIMEOUT)
    return MockProvider()

_semaphore = threading.Semaphore(MAX_CONCURRENT)
_inflight: dict[str, dict] = {}
_inflight_lock = threading.Lock()
_log = logging.getLogger("app.gateway")

def _wait_for_cache(key: str) -> tuple[bool, Result | None]:
    with _inflight_lock:
        entry = _inflight.get(key)
        if entry is None:
            _inflight[key] = {"event": threading.Event(), "result": None}
            return True, None
    entry["event"].wait(timeout=TOTAL_TIMEOUT)
    return False, entry.get("result")

def _finish_cache(key: str, result: Result | None) -> None:
    with _inflight_lock:
        entry = _inflight.pop(key, None)
    if entry:
        entry["result"] = result
        entry["event"].set()


def generate(request: Request, on_delta: Callable[[str], None],
             on_status: Callable[[dict], None], is_cancelled: Callable[[], bool]) -> Result:
    """Згенерувати відповідь, дотримуючись таймаутів, спроб, обмеження
    одночасності й запасного варіанту.

    `on_delta` отримує кожен фрагмент тексту, `on_status` — зміни стану
    (наприклад, `{"attempt": 2, "provider": "openai"}` або
    `{"fallback": True}`), `is_cancelled` опитується між фрагментами й
    між спробами. Сигнатура — відправна точка: якщо вам зручніше
    генератор чи черга, змініть і її, і `app/jobs.py`.

    Повертає `Result` або підіймає `ProviderError` — уже остаточний,
    після всіх спроб і запасного варіанту. Інших винятків назовні не
    виходить.
    """
    metadata = request.metadata
    prompt_version = str(metadata.get("prompt_version", "unknown"))
    provider_name = PROVIDER
    request.model = request.model or MODEL
    request.metadata["provider"] = provider_name
    cache_key = cache.make_key(request, prompt_version)

    if metadata.get("fresh"):
        cache.bypass()
    else:
        cached = cache.get(cache_key)
        if cached:
            cached.cost = 0.0
            cached.cost_estimated = False
            on_status({"status": "running", "provider": cached.provider,
                       "model": cached.model, "cached": True})
            on_delta(cached.text)
            _log.info("llm.attempt", extra={
                "draft_id": metadata.get("draft_id"), "request_id": metadata.get("http_request_id"),
                "client": metadata.get("client"), "attempt": 0, "provider": cached.provider,
                "model": cached.model, "prompt_version": prompt_version, "status": "success",
                "failure_kind": None, "fallback": False, "cached": True,
                "ttft_ms": 0, "duration_ms": 0, "queue_wait_ms": 0,
                "tokens_in": (cached.usage or {}).get("prompt_tokens"),
                "tokens_out": (cached.usage or {}).get("completion_tokens"),
                "cost": 0.0, "cost_estimated": False,
                "cache_key": cache_key,
            })
            return cached
        owner, wait_result = _wait_for_cache(cache_key)
        if not owner:
            if wait_result:
                wait_result.cached = True
                on_status({"status": "running", "provider": wait_result.provider,
                           "model": wait_result.model, "cached": True})
                on_delta(wait_result.text)
                return wait_result

    started = time.perf_counter()
    text_parts: list[str] = []
    total_text_usage = None
    total_attempt_cost = 0.0
    final_result: Result | None = None
    fallback_used = False
    overall_error: ProviderError | None = None

    providers = [provider_name]
    if FALLBACK not in ("none", ""):
        providers.append(FALLBACK)

    for provider_idx, provider_name_attempt in enumerate(providers):
        fallback_used = provider_idx > 0
        provider = make_provider(provider_name_attempt)
        effective_model = provider.model if hasattr(provider, "model") else (request.model or "")
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if is_cancelled():
                err = ProviderError("cancelled", "Генерацію скасовано користувачем", retryable=False)
                _log.warning("llm.attempt", extra={
                    "draft_id": metadata.get("draft_id"), "request_id": metadata.get("http_request_id"),
                    "client": metadata.get("client"), "attempt": attempt,
                    "provider": provider_name_attempt, "model": effective_model,
                    "prompt_version": prompt_version, "status": "cancelled",
                    "failure_kind": "cancelled", "fallback": fallback_used, "cached": False,
                    "ttft_ms": None, "duration_ms": round((time.perf_counter()-started)*1000),
                })
                raise err

            try:
                budget.check()
            except budget.BudgetExceeded as exc:
                err = ProviderError("budget", str(exc), retryable=False,
                                    detail=f"spent={exc.spent}; limit={exc.limit}; resets_at={exc.resets_at}")
                err.resets_at = exc.resets_at
                _log.error("llm.attempt", extra={
                    "draft_id": metadata.get("draft_id"), "request_id": metadata.get("http_request_id"),
                    "client": metadata.get("client"), "attempt": attempt,
                    "provider": provider_name_attempt, "model": effective_model,
                    "prompt_version": prompt_version, "status": "error",
                    "failure_kind": "budget", "fallback": fallback_used, "cached": False,
                    "cost": 0.0, "cost_estimated": False, "retry_after": exc.resets_at,
                })
                raise err
            on_status({"status": "running", "attempt": attempt, "provider": provider_name_attempt,
                       "model": effective_model, "fallback": fallback_used})
            attempt_started = time.perf_counter()
            queue_started = time.perf_counter()
            acquired = _semaphore.acquire(timeout=min(TIMEOUT, 1.0))
            if not acquired:
                queue_wait = time.perf_counter() - queue_started
                err = ProviderError("unavailable", "Усі місця провайдера зайняті; спробуйте пізніше",
                                    retryable=True)
                overall_error = err
            else:
                queue_wait = time.perf_counter() - queue_started
                first_token_ms = None
                usage = None
                finish_reason = None
                try:
                    chunk_text: list[str] = []
                    for chunk in provider.stream(request):
                        if is_cancelled():
                            raise ProviderError("cancelled", "Генерацію скасовано користувачем", retryable=False)
                        if chunk.text:
                            if first_token_ms is None:
                                first_token_ms = round((time.perf_counter()-attempt_started)*1000)
                            chunk_text.append(chunk.text)
                            text_parts.append(chunk.text)
                            on_delta(chunk.text)
                        if chunk.usage:
                            usage = chunk.usage
                        if chunk.finish_reason:
                            finish_reason = chunk.finish_reason
                    full_text = "".join(chunk_text)
                    cost, estimated = costs.estimate(usage, provider=provider_name_attempt,
                                                     model=effective_model, text=full_text)
                    budget.record(cost)
                    result = Result(full_text, provider_name_attempt, effective_model,
                                    usage=usage, finish_reason=finish_reason,
                                    elapsed={"first_token": (first_token_ms or 0)/1000,
                                             "total": time.perf_counter()-attempt_started},
                                    cost=cost, cost_estimated=estimated)
                    final_result = result
                    total_attempt_cost += cost or 0.0
                    _log.info("llm.attempt", extra={
                        "draft_id": metadata.get("draft_id"), "request_id": metadata.get("http_request_id"),
                        "client": metadata.get("client"), "attempt": attempt,
                        "provider": provider_name_attempt, "model": effective_model,
                        "prompt_version": prompt_version, "status": "success",
                        "failure_kind": None, "fallback": fallback_used, "cached": False,
                        "ttft_ms": first_token_ms,
                        "duration_ms": round((time.perf_counter()-attempt_started)*1000),
                        "queue_wait_ms": round(queue_wait*1000),
                        "tokens_in": (usage or {}).get("prompt_tokens"),
                        "tokens_out": (usage or {}).get("completion_tokens"),
                        "cost": cost, "cost_estimated": estimated,
                        "cache_key": cache_key,
                    })
                    if not metadata.get("fresh"):
                        cache.put(cache_key, result)
                    _finish_cache(cache_key, result)
                    return result
                except ProviderError as exc:
                    overall_error = exc
                    cost = None
                    # Приблизна estimate for partial text cannot access usage.
                    if text_parts:
                        cost, estimated = costs.estimate(None, provider=provider_name_attempt,
                                                         model=effective_model,
                                                         text="".join(text_parts))
                        budget.record(cost)
                    else:
                        estimated = False
                    _log.error("llm.attempt", extra={
                        "draft_id": metadata.get("draft_id"), "request_id": metadata.get("http_request_id"),
                        "client": metadata.get("client"), "attempt": attempt,
                        "provider": provider_name_attempt, "model": effective_model,
                        "prompt_version": prompt_version, "status": "error",
                        "failure_kind": exc.kind, "fallback": fallback_used, "cached": False,
                        "ttft_ms": first_token_ms,
                        "duration_ms": round((time.perf_counter()-attempt_started)*1000),
                        "queue_wait_ms": round(queue_wait*1000),
                        "cost": cost, "cost_estimated": estimated,
                        "cache_key": cache_key,
                    })
                    if exc.kind == "cancelled" or not exc.retryable:
                        break
                finally:
                    _semaphore.release()

            if not overall_error or not overall_error.retryable:
                break
            if attempt < MAX_ATTEMPTS:
                delay = min(BACKOFF_MAX, BACKOFF_BASE * (2 ** (attempt - 1)))
                delay *= random.uniform(0.8, 1.2)
                if overall_error.retry_after:
                    delay = min(overall_error.retry_after, delay if delay > 0 else 0)
                time.sleep(delay)
            if time.perf_counter() - started >= TOTAL_TIMEOUT:
                break

    _finish_cache(cache_key, None)
    if overall_error:
        raise overall_error
    raise ProviderError("unknown", "Провайдер не повернув відповідь", retryable=False)
