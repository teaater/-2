"""Заготовка з ПР10. Замініть цей файл своїм `pr10/app/providers/mock.py`.

Що перевірити в ПР11: підставний провайдер має повертати правдоподібний
`usage` (наприклад, за кількістю слів у запиті й відповіді), інакше
вартість, бюджет і порівняння з кешем не перевірити без ключа. За
замовчуванням він рахується за цінами справжнього (`MOCK_BILLABLE=1`).

Нижче — заготовка ПР10 без змін.

Підставний провайдер: поводиться як справжній, але без мережі й
ключа — і збоїть тоді, коли ви просите.

Навіщо він потрібен:

* застосунок запускається й демонструється без ключа і без доступу до
  провайдера — у поїзді, на захисті, в автоматичних тестах;
* збої відтворюються на вимогу. Дочекатися справжнього 429 чи обриву
  посеред streaming можна довго; тут вони стаються за налаштуванням;
* безкоштовний ліміт ключа не витрачається на перевірку кнопок.

Поводитися він має так само, як справжній: ті самі `Result`, `Chunk`,
`ProviderError`; фрагменти — із затримкою, а не всі одразу, інакше
сторінка не покаже, як виглядає streaming. Текст відповіді не мусить
бути розумним — досить правдоподібного: у `samples/requests.json` для
кожного звернення є `reply_example`, а яке саме звернення зараз
обробляється, видно з `Request.metadata`.

Клас нижче — заготовка. Рішення з розділу 2 практичної роботи:

* звідки текст: `reply_example` за `metadata["request_id"]`, щось
  складене з останнього повідомлення користувача чи сталий рядок — і
  що робити, коли звернення невідоме;
* як відтворити кожен вид збою з `MOCK_FAILURE_KIND`: `timeout` —
  мовчати довше за таймаут чи одразу підняти `ProviderError("timeout")`?
  Перше чесніше, бо перевіряє ваш таймаут, а не лише обробку помилки;
  `rate_limit` — з яким `retry_after`; `mid_stream` — обрив після
  кількох фрагментів, коли частину тексту вже показано;
* випадковість: `MOCK_FAILURE_RATE=0.3` дає різні прогони — зручно для
  демонстрації, незручно для тестів. Чи потрібен спосіб зробити збій
  детермінованим (наприклад, через `metadata`);
* чи має підставний провайдер поважати скасування: якщо споживач
  перестав читати фрагменти, затримки мають припинитися.

Значення нижче читаються з `.env`; їхній зміст описано в
`.env.example`.
"""

import os
import random
import time
import hashlib
import json
from typing import Iterator

from dotenv import load_dotenv

from .base import Chunk, ProviderError, Request, Result

load_dotenv()

FIRST_DELAY_MS = int(os.getenv("MOCK_FIRST_DELAY_MS", "600"))
DELAY_MS = int(os.getenv("MOCK_DELAY_MS", "40"))
FAILURE_RATE = float(os.getenv("MOCK_FAILURE_RATE", "0"))
FAILURE_KIND = os.getenv("MOCK_FAILURE_KIND", "unavailable")


class MockProvider:
    """Провайдер без моделі: канонічні тексти, затримки, збої на вимогу."""

    name = "mock"
    model = "mock-1"

    def complete(self, request: Request) -> Result:
        """Повернути відповідь цілком — після тих самих затримок і з
        тими самими збоями, що й у `stream`."""
        chunks = list(self.stream(request))
        text = "".join(chunk.text for chunk in chunks)
        usage = chunks[-1].usage if chunks else None
        return Result(text=text, provider=self.name, model=self.model, usage=usage,
                      finish_reason="stop")

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати текст фрагментами з затримкою `DELAY_MS` між ними."""
        seed = request.metadata.get("mock_seed")
        if seed is not None:
            rng = random.Random(str(seed))
        else:
            rng = random.Random()

        request_id = str(request.metadata.get("request_id", ""))
        forced = str(request.metadata.get("mock_failure_kind", "") or "")
        kind = forced or (FAILURE_KIND if rng.random() < FAILURE_RATE else "")

        time.sleep(FIRST_DELAY_MS / 1000)
        if kind == "timeout":
            time.sleep(10)
            raise ProviderError("timeout", "Підставний провайдер не відповів вчасно", retryable=True)
        if kind == "auth":
            raise ProviderError("auth", "Ключ провайдера недійсний", retryable=False)
        if kind == "rate_limit":
            raise ProviderError("rate_limit", "Підставний провайдер просить зачекати", retryable=True, retry_after=2)
        if kind == "unavailable":
            raise ProviderError("unavailable", "Підставний провайдер тимчасово недоступний", retryable=True)
        if kind == "mid_stream":
            partial = "Добрий день! Частина чернетки вже зʼявилась. "
            time.sleep(DELAY_MS / 1000)
            yield Chunk(partial)
            raise ProviderError("timeout", "Підставний потік обірвався посеред відповіді",
                                retryable=True, detail="simulated mid_stream")

        text = str(request.metadata.get("reply_example") or "")
        if not text:
            text = "Добрий день! Наша команда підготувала для вас відповідь за встановленими фактами. "
            text += f"Звернення має позначку {request_id}. З повагою, служба підтримки «Сузірʼя»."
        # Детермінований правдоподібний usage без PII.
        prompt_text = json.dumps(request.messages, ensure_ascii=False)
        prompt_tokens = max(1, len(prompt_text) // 4)
        completion_tokens = max(1, len(text) // 4)
        pieces = [text[i:i+24] for i in range(0, len(text), 24)]
        for i, piece in enumerate(pieces):
            time.sleep(DELAY_MS / 1000)
            if i == len(pieces) - 1:
                yield Chunk(piece, usage={"prompt_tokens": prompt_tokens,
                                          "completion_tokens": completion_tokens,
                                          "total_tokens": prompt_tokens + completion_tokens},
                            finish_reason="stop")
            else:
                yield Chunk(piece)
