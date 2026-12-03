"""Заготовка з ПР10. Замініть цей файл своїм
`pr10/app/providers/openai_compat.py`.

Що перевірити в ПР11: `usage`. Для вартості потрібні токени на вході й
на виході, а в режимі streaming SDK віддає їх лише в останньому
фрагменті й лише з `stream_options={"include_usage": True}` — і не
кожен провайдер це підтримує (скрипт перевірки середовища покаже).
Якщо `usage` в потоці немає, `Chunk.usage` лишається `None`, і вартість
оцінює шлюз через `costs.estimate` за текстом. Кешовані провайдером
вхідні токени — у `usage.prompt_tokens_details.cached_tokens`, якщо є;
передайте їх далі як є. Журнал у провайдері не потрібен: його веде
шлюз.

Нижче — заготовка ПР10 без змін.

Справжній провайдер: OpenAI-сумісний API — той самий, що в ПР3–ПР9.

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
import os
from openai import OpenAI, APITimeoutError, RateLimitError, APIConnectionError, InternalServerError, AuthenticationError, BadRequestError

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
        chunks = list(self.stream(request))
        return Result(text="".join(c.text for c in chunks), provider=self.name, model=self.model,
                      usage=chunks[-1].usage if chunks and chunks[-1].usage else None,
                      finish_reason=chunks[-1].finish_reason if chunks else "stop")

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати фрагменти відповіді в міру надходження."""
        client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout, max_retries=0)
        try:
            stream = client.chat.completions.create(
                model=request.model or self.model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )
            for item in stream:
                usage = None
                if getattr(item, "usage", None):
                    u = item.usage
                    usage = {"prompt_tokens": getattr(u, "prompt_tokens", None),
                             "completion_tokens": getattr(u, "completion_tokens", None),
                             "total_tokens": getattr(u, "total_tokens", None)}
                    details = getattr(u, "prompt_tokens_details", None)
                    if details:
                        usage["prompt_tokens_details"] = {"cached_tokens": getattr(details, "cached_tokens", None)}
                text = ""
                finish_reason = None
                if item.choices:
                    choice = item.choices[0]
                    text = getattr(choice.delta, "content", None) or ""
                    finish_reason = getattr(choice, "finish_reason", None)
                yield Chunk(text=text, usage=usage, finish_reason=finish_reason)
        except APITimeoutError as exc:
            raise ProviderError("timeout", "Провайдер не відповів вчасно", retryable=True, detail=str(exc))
        except RateLimitError as exc:
            headers = getattr(exc, "response", None)
            retry_after = None
            if headers is not None:
                value = headers.headers.get("retry-after") if getattr(headers, "headers", None) else None
                if value:
                    try: retry_after = float(value)
                    except ValueError: pass
            raise ProviderError("rate_limit", "Провайдер тимчасово обмежив запити",
                                retryable=True, retry_after=retry_after, detail=str(exc))
        except APIConnectionError as exc:
            raise ProviderError("unavailable", "Провайдер тимчасово недоступний",
                                retryable=True, detail=str(exc))
        except (InternalServerError,) as exc:
            raise ProviderError("unavailable", "Провайдер повернув внутрішню помилку",
                                retryable=True, detail=str(exc))
        except AuthenticationError as exc:
            raise ProviderError("auth", "Доступ до провайдера відхилено", retryable=False, detail=str(exc))
        except BadRequestError as exc:
            raise ProviderError("bad_request", "Провайдер не прийняв запит", retryable=False, detail=str(exc))
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError("unknown", "Неочікуваний збій провайдера", retryable=False, detail=str(exc))
