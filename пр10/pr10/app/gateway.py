"""Шлюз до моделі: єдиний шлях, яким застосунок звертається до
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
import queue
import random
import threading
import time
from typing import Callable

from dotenv import load_dotenv

from .providers.base import Provider, Request, Result, ProviderError, Chunk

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
_semaphore = threading.BoundedSemaphore(max(1, MAX_CONCURRENT))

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
    name = (name or "openai").strip()
    if name == "mock":
        from .providers.mock import MockProvider
        return MockProvider()
    if name in ("openai", "none"):
        base_url = os.getenv("LLM_BASE_URL", "")
        api_key = os.getenv("LLM_API_KEY", "")
        model = MODEL or os.getenv("LLM_MODEL", "")
        from .providers.openai_compat import OpenAICompatProvider
        return OpenAICompatProvider(base_url, api_key, model, TIMEOUT)
    base_url = os.getenv("LLM_BASE_URL", "")
    api_key = os.getenv("LLM_API_KEY", "")
    from .providers.openai_compat import OpenAICompatProvider
    return OpenAICompatProvider(base_url, api_key, name, TIMEOUT)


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
    deadline = time.monotonic() + TOTAL_TIMEOUT
    last_error: ProviderError | None = None
    total_attempts = 0
    first_fragment_at: float | None = None
    started = time.monotonic()
    accumulated = ""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        if is_cancelled():
            raise ProviderError("cancelled", "Генерацію скасовано.",
                                retryable=False, detail="cancelled by user")
        if time.monotonic() >= deadline:
            raise ProviderError("timeout", "Ліміт часу на весь запит вичерпано.",
                                retryable=True, detail="total request timeout")

        if not _semaphore.acquire(timeout=1.0):
            raise ProviderError("unavailable", "Сервіс тимчасово перевантажений.",
                                retryable=False, detail="MAX_CONCURRENT exhausted")

        provider = make_provider(PROVIDER)
        model_request = request
        if provider.name == "openai" and request.model:
            model_request = Request(request.messages, request.max_tokens,
                                    request.temperature, request.model, request.metadata)
        total_attempts += 1
        on_status({"status": "running", "attempt": attempt,
                   "provider": provider.name, "model": provider.model,
                   "fallback": False, "detail": "зʼєднання з провайдером"})

        try:
            attempt_result = _stream_attempt(
                provider, model_request, on_delta, is_cancelled,
                deadline, first_fragment_at, attempt_started=time.monotonic(),
            )
            attempt_result.elapsed = round(time.monotonic() - started, 3)
            attempt_result.provider = provider.name
            attempt_result.model = getattr(attempt_result, "model", None) or provider.model
            if first_fragment_at is None:
                first_fragment_at = attempt_result.elapsed
            return attempt_result
        except ProviderError as exc:
            last_error = exc
            if exc.kind == "cancelled":
                raise
            if not exc.retryable or attempt >= MAX_ATTEMPTS:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProviderError("timeout", "Ліміт часу на весь запит вичерпано.",
                                    retryable=True, detail="total request timeout")
            delay = min(BACKOFF_MAX, BACKOFF_BASE * (2 ** (attempt - 1))) * random.uniform(0.5, 1.5)
            if exc.retry_after is not None:
                delay = exc.retry_after if exc.retry_after <= remaining else remaining
            if delay > remaining:
                raise ProviderError("timeout", "Ліміт часу на весь запит вичерпано.",
                                    retryable=True, detail="retry_after exceeds budget")
            on_status({"status": "running", "attempt": attempt + 1,
                       "provider": provider.name, "fallback": False,
                       "detail": f"повтор через {delay:.1f} с"})
            end_wait = time.monotonic() + delay
            while time.monotonic() < end_wait:
                if is_cancelled():
                    raise ProviderError("cancelled", "Генерацію скасовано.",
                                        retryable=False, detail="cancelled during backoff")
                time.sleep(min(0.05, end_wait - time.monotonic()))
        finally:
            _semaphore.release()

    if last_error and FALLBACK != "none":
        if is_cancelled():
            raise ProviderError("cancelled", "Генерацію скасовано.",
                                retryable=False, detail="cancelled before fallback")
        on_status({"status": "running", "attempt": total_attempts + 1,
                   "provider": FALLBACK, "fallback": True,
                   "detail": "запущено запасний варіант"})
        fallback_request = request
        fallback_provider = make_provider(FALLBACK)
        if not _semaphore.acquire(timeout=1.0):
            raise ProviderError("unavailable", "Сервіс тимчасово перевантажений.",
                                retryable=False, detail="MAX_CONCURRENT exhausted")
        try:
            result = _stream_attempt(fallback_provider, fallback_request,
                                     on_delta, is_cancelled, deadline,
                                     first_fragment_at, attempt_started=time.monotonic())
            result.provider = fallback_provider.name
            result.model = fallback_provider.model
            result.elapsed = round(time.monotonic() - started, 3)
            return result
        finally:
            _semaphore.release()

    assert last_error is not None
    raise last_error


def _stream_attempt(provider: Provider, request: Request,
                    on_delta: Callable[[str], None],
                    is_cancelled: Callable[[], bool],
                    deadline: float,
                    first_fragment_at: float | None,
                    attempt_started: float) -> Result:
    import queue
    events: queue.Queue = queue.Queue(maxsize=100)
    iterator = provider.stream(request)

    def producer() -> None:
        try:
            for chunk in iterator:
                events.put(("chunk", chunk))
                if is_cancelled():
                    break
        except ProviderError as exc:
            events.put(("error", exc))
        except Exception as exc:
            events.put(("error", ProviderError("unknown", "Несподівана помилка провайдера.",
                                               retryable=False,
                                               detail=type(exc).__name__)))
        finally:
            events.put(("done", None))

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()
    text_parts: list[str] = []
    usage = None
    finish_reason = None
    started = attempt_started
    last_chunk = time.monotonic()

    while True:
        if is_cancelled():
            try:
                iterator.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            raise ProviderError("cancelled", "Генерацію скасовано.",
                                retryable=False, detail="cancelled by user")
        if time.monotonic() >= deadline:
            try:
                iterator.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            raise ProviderError("timeout", "Ліміт часу на весь запит вичерпано.",
                                retryable=True, detail="total request timeout")
        if time.monotonic() - started >= TIMEOUT:
            try:
                iterator.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            raise ProviderError("timeout", "Час спроби провайдера вичерпано.",
                                retryable=True, detail="attempt timeout")
        if time.monotonic() - last_chunk >= IDLE_TIMEOUT:
            try:
                iterator.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            raise ProviderError("timeout", "Потік не отримував фрагменти вчасно.",
                                retryable=True, detail="stream idle timeout")
        try:
            kind, value = events.get(timeout=0.05)
        except queue.Empty:
            continue
        if kind == "chunk":
            chunk: Chunk = value
            if chunk.text:
                if first_fragment_at is None:
                    first_fragment_at = time.monotonic() - started
                text_parts.append(chunk.text)
                on_delta(chunk.text)
            if chunk.usage:
                usage = chunk.usage
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
            started = time.monotonic()
            last_chunk = time.monotonic()
        elif kind == "error":
            raise value
        elif kind == "done":
            if not text_parts:
                return Result("", provider=provider.name, model=provider.model,
                              usage=usage, finish_reason=finish_reason)
            return Result("".join(text_parts), provider=provider.name,
                          model=provider.model, usage=usage,
                          finish_reason=finish_reason)
