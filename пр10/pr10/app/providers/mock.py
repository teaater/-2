"""Підставний провайдер: поводиться як справжній, але без мережі й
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
        text = ""
        for chunk in self.stream(request):
            text += chunk.text
        return Result(text=text, provider=self.name, model=self.model)

    def stream(self, request: Request) -> Iterator[Chunk]:
        """Віддавати текст фрагментами з затримкою `DELAY_MS` між ними."""
        request_id = (request.metadata or {}).get("request_id")
        text = _reply_for(request_id)
        time.sleep(FIRST_DELAY_MS / 1000)

        kind = FAILURE_KIND
        if FAILURE_RATE > 0 and random.random() < FAILURE_RATE:
            if kind == "timeout":
                time.sleep(120)
                raise ProviderError("timeout", "Час очікування провайдера вичерпано.",
                                    retryable=True, detail="mock timeout")
            if kind == "rate_limit":
                raise ProviderError("rate_limit", "Провайдер тимчасово перевищив ліміт.",
                                    retryable=True, retry_after=2.0,
                                    detail="mock 429 Retry-After=2")
            if kind == "auth":
                raise ProviderError("auth", "Не вдалося перевірити доступ до провайдера.",
                                    retryable=False, detail="mock authentication")
            if kind == "bad_request":
                raise ProviderError("bad_request", "Провайдер не прийняв параметри запиту.",
                                    retryable=False, detail="mock bad_request")
            if kind == "mid_stream":
                words = text[: max(1, len(text) // 3)]
                for i in range(0, len(words), 12):
                    yield Chunk(text=words[i:i + 12])
                    time.sleep(DELAY_MS / 1000)
                raise ProviderError("unavailable", "Під час отримання відповіді зʼєднання обірвалося.",
                                    retryable=True, detail="mock mid_stream")
            raise ProviderError("unavailable", "Провайдер тимчасово недоступний.",
                                retryable=True, detail=f"mock {kind}")

        for i in range(0, len(text), 12):
            yield Chunk(text=text[i:i + 12])
            time.sleep(DELAY_MS / 1000)


def _reply_for(request_id: str | None) -> str:
    try:
        from ..samples import get
        sample = get(request_id) if request_id else None
        if sample and sample.get("reply_example"):
            return sample["reply_example"]
    except Exception:
        pass
    return "Добрий день! Дякуємо за звернення. Ми перевіримо ваші дані та допоможемо."
