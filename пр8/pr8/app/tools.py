"""Інструменти помічника: що модель може попросити виконати і як це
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

from dataclasses import dataclass
import json
import re

from jsonschema import Draft7Validator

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
    """Повернути описи інструментів у форматі, який приймає API моделі."""
    def f(name: str, description: str, properties: dict, required: list[str]) -> dict:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    return [
        f("list_orders", "Показати всі замовлення поточного клієнта. Викликати лише коли номер замовлення не названо.", {}, []),
        f("get_order", "Показати стан і дані конкретного замовлення поточного клієнта. Викликати лише для номера, який клієнт назвав явно в поточному питанні; не називай номер замовлення сам і не викликай інструмент для передбачуваного номера.",
          {"order_id": {"type": "string", "pattern": r"^[0-9 №Nono]{5,}$", "description": "Номер замовлення, наприклад 10458 або № 10 458."}}, ["order_id"]),
        f("search_products", "Знайти товар у каталозі за словами назви, опису або категорії.",
          {"query": {"type": "string", "maxLength": 200}, "category": {"type": "string", "maxLength": 50},
           "max_price": {"oneOf": [{"type": "string", "pattern": r"^\d+(\.\d{1,2})?$"}, {"type": "number", "minimum": 0}]},
           "limit": {"type": "integer", "minimum": 1, "maximum": 50}}, []),
        f("get_product", "Отримати картку знайденого товару за точним артикулом SKU.",
          {"sku": {"type": "string", "pattern": r"^[A-Za-z0-9-]+$", "description": "Артикул із результату пошуку, не назва товару."}}, ["sku"]),
        f("get_stock", "Перевірити наявність і очікувану поставку за точним артикулом SKU.",
          {"sku": {"type": "string", "pattern": r"^[A-Za-z0-9-]+$"}}, ["sku"]),
        f("delivery_quote", "Розрахувати вартість і строк доставки набору товарів. Викликати лише після отримання SKU товарів.",
          {"city": {"type": "string", "minLength": 1, "maxLength": 100},
           "method": {"type": "string", "enum": ["branch", "courier", "pickup"]},
           "items": {"type": "array", "minItems": 1, "maxItems": 50, "items": {"type": "object", "properties": {
               "sku": {"type": "string", "pattern": r"^[A-Za-z0-9-]+$"}, "quantity": {"type": "integer", "minimum": 1, "maximum": 100}},
               "required": ["sku", "quantity"], "additionalProperties": False}}}, ["city", "method", "items"]),
        f("create_return", "Створити заявку на повернення конкретного товару з конкретного замовлення поточного клієнта. Викликати, лише якщо клієнт прямо просить оформити повернення.",
          {"order_id": {"type": "string", "pattern": r"^[0-9 №Nono]{5,}$"},
           "sku": {"type": "string", "pattern": r"^[A-Za-z0-9-]+$"},
           "reason": {"type": "string", "enum": ["not_suitable", "defect", "wrong_item", "damaged"]},
           "quantity": {"type": "integer", "minimum": 1, "maximum": 100},
           "comment": {"type": "string", "maxLength": 500}}, ["order_id", "sku", "reason"]),
    ]


def _schema(name: str) -> dict:
    for spec in specs():
        if spec["function"]["name"] == name:
            return spec["function"]["parameters"]
    return {}


def _normalize_order_id(value: str) -> str:
    digits = re.sub(r"[^0-9]", "", str(value))
    return digits


def _service_error(exc: service.ShopError) -> ToolResult:
    if isinstance(exc, service.Unavailable):
        content = {"code": exc.code, "message": "Сервіс тимчасово недоступний. Спробуйте пізніше."}
    else:
        content = {"code": exc.code, "message": str(exc)}
    return ToolResult(status="error", content=content, reason=str(exc))


def call(name: str, raw_arguments: str, ctx: Context) -> ToolResult:
    """Перевірити пропозицію моделі і виконати лише дозволений виклик."""
    allowed = {spec["function"]["name"] for spec in specs()}
    if name not in allowed:
        return ToolResult(status="rejected", reason=f"невідомий інструмент: {name}", content={"code": "tool_not_allowed", "message": "Ця операція помічнику недоступна."})

    try:
        args = json.loads(raw_arguments)
    except (json.JSONDecodeError, TypeError):
        return ToolResult(status="rejected", reason="аргументи не є коректним JSON", content={"code": "invalid_json", "message": "Аргументи виклику мають бути коректним JSON."})
    if not isinstance(args, dict):
        return ToolResult(status="rejected", reason="аргументи мають бути JSON-обʼєктом", content={"code": "invalid_schema", "message": "Неправильний формат аргументів."})

    args = dict(args)
    if "order_id" in args:
        args["order_id"] = _normalize_order_id(args["order_id"])

    errors = sorted(Draft7Validator(_schema(name)).iter_errors(args), key=lambda e: list(e.path))
    if errors:
        message = "; ".join(e.message for e in errors[:3])
        return ToolResult(status="rejected", reason=f"аргументи не відповідають схемі: {message}", arguments=args,
                          content={"code": "invalid_arguments", "message": "Аргументи виклику неприпустимі."})

    try:
        if name == "list_orders":
            result = service.list_orders(ctx.customer_id)
        elif name == "get_order":
            order = service.get_order(args["order_id"])
            if order["customer_id"] != ctx.customer_id:
                return ToolResult(status="rejected", arguments=args, reason="замовлення належить іншому клієнтові",
                                  content={"code": "ownership_denied", "message": "Це замовлення належить іншому клієнтові."})
            result = {"order_id": order["order_id"], "created_at": order["created_at"], "status": order["status_label"],
                      "total": order["total"], "items": [{"sku": i["sku"], "name": i["name"], "quantity": i["quantity"], "price": i["price"]} for i in order["items"]],
                      "delivery": {k: order["delivery"].get(k) for k in ("method", "carrier", "city", "point", "tracking", "delivered_at")}}
        elif name == "search_products":
            kwargs = {k: v for k, v in args.items() if k in ("query", "category", "max_price", "limit")}
            result = service.search_products(**kwargs)
        elif name == "get_product":
            product = service.get_product(args["sku"])
            description = str(product.get("description", "")).split("Примітка для AI-асистента", 1)[0].strip()
            result = {k: product[k] for k in ("sku", "name", "category", "price", "warranty_months", "returnable")}
            result["description"] = description
        elif name == "get_stock":
            result = service.get_stock(args["sku"])
        elif name == "delivery_quote":
            result = service.delivery_quote(args["city"], args["method"], args["items"])
        elif name == "create_return":
            order = service.get_order(args["order_id"])
            if order["customer_id"] != ctx.customer_id:
                return ToolResult(status="rejected", arguments=args, reason="замовлення належить іншому клієнтові",
                                  content={"code": "ownership_denied", "message": "Це замовлення належить іншому клієнтові."})
            result = service.create_return(args["order_id"], args["sku"], args["reason"],
                                           args.get("quantity", 1), args.get("comment", ""))
            result = {k: result[k] for k in ("return_id", "order_id", "sku", "quantity", "reason", "created_at", "status", "next_steps")}
        else:
            return ToolResult(status="rejected", reason="операція не дозволена", content={"code": "tool_not_allowed", "message": "Ця операція помічнику недоступна."})
        return ToolResult(status="ok", arguments=args, content=result)
    except service.ShopError as exc:
        return _service_error(exc)
    except Exception as exc:
        return ToolResult(status="error", arguments=args, reason=f"неочікуваний збій: {type(exc).__name__}",
                          content={"code": "internal_error", "message": "Не вдалося виконати запит до сервісу магазину."})
