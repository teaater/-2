"""Справжній провайдер: OpenAI-сумісний API — той самий, що в ПР3–ПР9.

Єдиний модуль застосунку, який імпортує SDK `openai`. Його справа —
перетворити наш `Request` на виклик API, а відповідь і збої API — на
`Result`, `Chunk` і `ProviderError` з `base.py`. Що робити зі збоєм —
повторити, зачекати, перейти на запасний варіант — тут не вирішується:
це справа шлюзу.

Клас нижче — заготовка. Рішення з розділу 2 практичної роботи:

* який виняток SDK у який `kind` перетворюється і який із них
  `retryable`: `APITimeoutError`, `RateLimitError` (429),
  `APIConnectionError`, `InternalServerError` (5xx),
  `AuthenticationError` (401), `BadRequestError` (400). Де взяти
  `Retry-After`, якщо провайдер його надіслав;
* таймаут: SDK приймає його при створенні клієнта і на окремий виклик
  (`with_options`). Що передавати — `LLM_TIMEOUT` на спробу чи щось
  інше — і хто рахує таймаут бездіяльності в streaming: SDK такого не
  вміє, це робиться у споживача фрагментів;
* `max_retries` SDK за замовчуванням не нульовий — SDK сам мовчки
  повторює деякі запити. Залишити це йому чи вимкнути й повторювати у
  шлюзі, де видно спроби, бюджет і запасний варіант;
* streaming: `stream=True` віддає обʼєкт, по якому йдуть фрагментами
  (`choices[0].delta.content`). Як закрити його, якщо споживач
  перестав читати (скасування, таймаут бездіяльності), і чи приходить
  `usage` в останньому фрагменті (`stream_options`), а якщо ні —
  що записати;
* що з відповіді потрапляє в `detail` для журналу, а що — у `message`
  для людини. Ключ і повний текст запиту — ні туди, ні туди.

Обробку збоїв із ПР3–ПР9 перенесіть сюди — але тепер вона не підіймає
власний `LLMError`, а зводить усе до `ProviderError`.
"""

from typing import Iterator

import openai

from .base import Chunk, ProviderError, Request, Result


class OpenAICompatProvider:
    """Провайдер поверх OpenAI-сумісного API."""

    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def complete(self, request: Request) -> Result:
        """Отримати відповідь цілком."""
        try:
            client = self._client()
            response = client.chat.completions.create(
                model=request.model or self.model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
            text = response.choices[0].message.content or ""
            usage = getattr(response, "usage", None)
            usage_dict = usage.model_dump() if usage and hasattr(usage, "model_dump") else None
            return Result(text=text, provider=self.name,
                          model=request.model or self.model, usage=usage_dict)
        except Exception as exc:
            raise self._translate(exc) from None

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати фрагменти відповіді в міру надходження."""
        stream = None
        try:
            client = self._client()
            stream = client.chat.completions.create(
                model=request.model or self.model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )
            usage = None
            for event in stream:
                if getattr(event, "usage", None):
                    usage_obj = event.usage
                    usage = usage_obj.model_dump() if hasattr(usage_obj, "model_dump") else None
                if not getattr(event, "choices", None):
                    continue
                choice = event.choices[0]
                delta = choice.delta.content if choice.delta else None
                finish = choice.finish_reason
                if delta or finish:
                    yield Chunk(text=delta or "", usage=usage if finish else None,
                                finish_reason=finish)
        except ProviderError:
            raise
        except Exception as exc:
            raise self._translate(exc) from None
        finally:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    def _client(self) -> openai.OpenAI:
        return openai.OpenAI(base_url=self.base_url, api_key=self.api_key,
                             timeout=self.timeout, max_retries=0)

    @staticmethod
    def _translate(exc: Exception) -> ProviderError:
        if isinstance(exc, openai.APITimeoutError):
            return ProviderError("timeout", "Час очікування провайдера вичерпано.",
                                 retryable=True, detail="SDK APITimeoutError")
        if isinstance(exc, openai.RateLimitError):
            retry_after = None
            if getattr(exc, "response", None) is not None:
                raw = exc.response.headers.get("retry-after")
                if raw:
                    try:
                        retry_after = float(raw)
                    except ValueError:
                        pass
            return ProviderError("rate_limit", "Провайдер тимчасово перевищив ліміт.",
                                 retryable=True, retry_after=retry_after,
                                 detail="SDK 429")
        if isinstance(exc, openai.AuthenticationError):
            return ProviderError("auth", "Не вдалося перевірити доступ до провайдера.",
                                 retryable=False, detail="SDK 401")
        if isinstance(exc, openai.BadRequestError):
            return ProviderError("bad_request", "Провайдер не прийняв параметри запиту.",
                                 retryable=False, detail="SDK 400")
        if isinstance(exc, openai.APIConnectionError):
            return ProviderError("unavailable", "Провайдер тимчасово недоступний.",
                                 retryable=True, detail="SDK connection error")
        if isinstance(exc, openai.APIStatusError):
            retry_after = None
            raw = exc.response.headers.get("retry-after") if exc.response is not None else None
            if raw:
                try:
                    retry_after = float(raw)
                except ValueError:
                    pass
            if exc.status_code >= 500:
                return ProviderError("unavailable", "Провайдер тимчасово недоступний.",
                                     retryable=True, retry_after=retry_after,
                                     detail=f"SDK status {exc.status_code}")
            return ProviderError("unknown", "Провайдер повернув неконтрольований збій.",
                                 retryable=False, detail=f"SDK status {exc.status_code}")
        return ProviderError("unknown", "Несподівана помилка провайдера.",
                             retryable=False, detail=type(exc).__name__)
