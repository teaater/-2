"""Реалізація інструментів з перевіркою власника й дозволених операцій.

У ПР9 інструменти не змінюються: ті самі описи, та сама перевірка
(назва, JSON, схема, власник, дозволеність) і той самий відбір полів.
Змінюється лише те, хто їх викликає. Агент (`app/assistant.py`)
викликає їх, коли так вирішила модель; workflow (`app/workflow.py`) —
коли до цього дійшов його код. В обох випадках виклик іде через
`call` і повертає `ToolResult`, тож перевірка власника й відбір полів
працюють однаково для обох підходів.

Якщо workflow знадобиться операція, якої у вашому наборі інструментів
немає (наприклад, перелік уже створених заявок на повернення), додайте
її тут — з тією самою перевіркою, — а не викликайте сервіс напряму з
workflow.

Нижче — заготовка ПР8 без змін.

Інструменти помічника: що модель може попросити виконати і як це
перевіряється.

Єдине місце застосунку, яке знає і про модель, і про сервіс магазину
(`shop/service.py`). Тут описано інструменти для моделі, тут перевіряють
аргументи, які вона повернула, і тут викликають сервіс. Модуль моделі
(`app/llm.py`) не знає, які інструменти існують, а сервіс не знає, що
його викликає модель.

Набір можливостей помічника задано (розділ 2 практичної роботи):

* перелік замовлень клієнта і стан конкретного замовлення;
* пошук товарів у каталозі й картка товару;
* наявність товару на складі;
* вартість і строк доставки;
* заявка на повернення товару.

Скасування замовлення — на ваш розсуд, з обґрунтуванням. Адміністративні
операції сервісу моделі недоступні за жодних умов.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* скільки інструментів і які саме: одна функція сервісу — один
  інструмент, чи інакше; як їх назвати й описати, щоб модель обирала
  правильно — і коли не обирала жодного;
* які параметри має кожен інструмент і як їх обмежити схемою: типи,
  переліки допустимих значень, формати, межі;
* звідки береться, хто клієнт: з аргументів, які заповнила модель, чи з
  контексту сеансу, який модель не бачить і не може змінити;
* що перевірити після схеми: чи існує замовлення, чиє воно, чи
  дозволена операція;
* що повертати моделі з результату сервісу: запис цілком чи лише
  потрібні поля — і чому;
* як повідомляти моделі про відмову й помилку так, щоб вона могла
  пояснити їх клієнтові, не вигадуючи.
"""

import json
from dataclasses import dataclass
from jsonschema import Draft7Validator, ValidationError
from shop import service


@dataclass
class Context:
    """Те, що відомо про сеанс незалежно від моделі.

    `customer_id` — клієнт, який увійшов. У справжньому застосунку його
    бере веб-рівень із сесії після автентифікації; тут його обирають на
    сторінці. Модель цього поля не бачить і змінити не може.
    """

    customer_id: str


@dataclass
class ToolResult:
    """Підсумок одного виклику інструмента.

    `status` — що сталося, наприклад: `ok` — виконано; `rejected` —
    виклик не пройшов ваших перевірок, сервіс не викликався; `error` —
    сервіс відмовив або не відповів. `content` — те, що піде моделі як
    результат виклику. `reason` — пояснення для журналу й сторінки, якщо
    виклик відхилено або він завершився помилкою. `arguments` —
    аргументи після перевірки, якщо до неї дійшло. Склад полів — ваше
    рішення; `app/assistant.py` і сторінка працюють з тим, що тут буде.
    """

    status: str
    content: dict | list | str | None = None
    reason: str | None = None
    arguments: dict | None = None


def specs() -> list[dict]:
    return [
        {"type":"function","function":{"name":"list_orders","description":"Список замовлень поточного клієнта","parameters":{"type":"object","properties":{},"required":[],"additionalProperties":False}}},
        {"type":"function","function":{"name":"get_order","description":"Деталі замовлення поточного клієнта","parameters":{"type":"object","properties":{"order_id":{"type":"string","pattern":"^[0-9]{5}$"}},"required":["order_id"],"additionalProperties":False}}},
        {"type":"function","function":{"name":"search_products","description":"Пошук товарів у каталозі","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer","minimum":1,"maximum":50}},"required":[],"additionalProperties":False}}},
        {"type":"function","function":{"name":"get_product","description":"Картка товару","parameters":{"type":"object","properties":{"sku":{"type":"string"}},"required":["sku"],"additionalProperties":False}}},
        {"type":"function","function":{"name":"list_returns","description":"Наявні заявки на повернення","parameters":{"type":"object","properties":{"order_id":{"type":"string","pattern":"^[0-9]{5}$"}},"required":[],"additionalProperties":False}}},
        {"type":"function","function":{"name":"create_return","description":"Створити заявку на повернення","parameters":{"type":"object","properties":{"order_id":{"type":"string"},"sku":{"type":"string"},"reason":{"type":"string","enum":["not_suitable","defect","wrong_item","damaged"]},"quantity":{"type":"integer","minimum":1},"comment":{"type":"string"}},"required":["order_id","sku","reason","quantity"],"additionalProperties":False}}},
        {"type":"function","function":{"name":"cancel_order","description":"Скасувати замовлення поточного клієнта","parameters":{"type":"object","properties":{"order_id":{"type":"string","pattern":"^[0-9]{5}$"}},"required":["order_id"],"additionalProperties":False}}},
    ]


def call(name: str, raw_arguments: str, ctx: Context) -> ToolResult:
    """Виконати виклик інструмента, який запропонувала модель.

    `name` і `raw_arguments` — як їх повернула модель: назва й рядок з
    аргументами у JSON. Ні тому, ні іншому не можна вірити наперед:
    назви може не бути серед ваших інструментів, рядок може не бути
    JSON, аргументи можуть не пройти схему або стосуватися чужого
    замовлення.

    Жоден виняток звідси не має вийти назовні: будь-який результат —
    `ToolResult`.
    """
    try:
        args = json.loads(raw_arguments or "{}")
        if not isinstance(args, dict):
            return ToolResult("rejected", reason="аргументи мають бути JSON-обʼєктом")
    except json.JSONDecodeError as exc:
        return ToolResult("rejected", reason=f"невалідний JSON: {exc}")
    spec = next((s["function"] for s in specs() if s["function"]["name"] == name), None)
    if spec is None:
        return ToolResult("rejected", reason=f"невідомий інструмент {name}")
    try:
        Draft7Validator(spec["parameters"]).validate(args)
    except ValidationError as exc:
        return ToolResult("rejected", reason=f"невалідні аргументи: {exc.message}")
    if name in {"get_order", "cancel_order", "create_return", "list_returns"}:
        order_id = args.get("order_id")
        if order_id is not None:
            try:
                order = service.get_order(str(order_id))
            except service.ShopError as exc:
                return ToolResult("error", reason=str(exc), content={"code": exc.code, "message": str(exc)}, arguments=args)
            if order.get("customer_id") != ctx.customer_id:
                return ToolResult("rejected", reason="замовлення належить іншому клієнту")
    try:
        if name == "list_orders":
            content = service.list_orders(ctx.customer_id)
        elif name == "get_order":
            content = service.get_order(args["order_id"])
        elif name == "search_products":
            content = service.search_products(args.get("query", ""), limit=args.get("limit", 10))
        elif name == "get_product":
            content = service.get_product(args["sku"])
        elif name == "list_returns":
            content = service.list_returns(args.get("order_id"))
        elif name == "create_return":
            content = service.create_return(**args)
        elif name == "cancel_order":
            content = service.cancel_order(args["order_id"])
        else:
            return ToolResult("rejected", reason=f"невідомий інструмент {name}")
        return ToolResult("ok", content=content, arguments=args)
    except service.ShopError as exc:
        return ToolResult("error", reason=str(exc), content={"code": exc.code, "message": str(exc)}, arguments=args)
    except Exception as exc:
        return ToolResult("error", reason=f"збій сервісу: {exc}", arguments=args)
