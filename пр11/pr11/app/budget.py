"""Денний ліміт витрат: скільки застосунок може витратити за добу.

Обмеження частоти з ПР10 рахує запити за хвилину і не завадить
витратити місячний бюджет рівномірним потоком. Тут рахуються гроші за
день на весь застосунок. Ліній дві: мʼяка — попередження на частці
`WARN_AT` (оператор бачить, журнал отримує `WARNING`), жорстка —
відмова після вичерпання.

Модуль знає лише суму, ліміт і день. Шлюз (`app/gateway.py`) викликає
`check()` перед платним звертанням до провайдера і `record(cost)`
після нього; веб-рівень показує `status()` на сторінці.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* де перевіряти: перед кожним платним викликом у шлюзі — обовʼязково
  (влучання в кеш безкоштовне й перевірки не потребує); чи ще й до
  запуску фонової роботи, щоб оператор дізнався одразу, а не подією
  через секунду;
* що з двома одночасними викликами на залишок бюджету: обидва пройдуть
  перевірку. Резервувати очікувану вартість наперед і уточнювати після
  — чи змиритися з невеликим перевищенням;
* стан на диску: лічильник у памʼяті обнулюється з перезапуском — і
  перезапуск «поповнює» бюджет. Файл у `state/` з датою і сумою,
  атомарний запис, як у ПР9;
* межа доби: за яким часом — локальним чи UTC; коли саме відновлюється
  ліміт і як це сказати операторові (`resets_at`);
* чернетка, яка вже генерується, коли бюджет вичерпався посеред неї:
  дати завершити чи перервати;
* вартість `None` (не визначено): рахувати як нуль, як оцінку, чи
  відмовляти, бо не знаємо, скільки витратили.
"""

import os
import json
import threading
import datetime as dt
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DAILY_USD = float(os.getenv("BUDGET_DAILY_USD", "1.00"))
WARN_AT = float(os.getenv("BUDGET_WARN_AT", "0.8"))
BUDGET_FILE = os.getenv("BUDGET_FILE", "state/budget.json")


class BudgetExceeded(Exception):
    """Денний ліміт вичерпано. `spent`, `limit` — у доларах; `resets_at` —
    коли ліміт відновиться, у форматі ISO."""

    def __init__(self, spent: float, limit: float, resets_at: str) -> None:
        super().__init__(f"денний ліміт витрат {limit:.2f} $ вичерпано (витрачено {spent:.4f} $); "
                         f"відновиться {resets_at}")
        self.spent = spent
        self.limit = limit
        self.resets_at = resets_at


def settings() -> dict:
    """Чинні налаштування — для сторінки."""
    return {"daily_usd": DAILY_USD, "warn_at": WARN_AT, "file": BUDGET_FILE}


def check(expected_cost: float | None = None) -> None:
    """Переконатися, що платний виклик ще дозволений; інакше підняти
    `BudgetExceeded`. `expected_cost` — очікувана вартість, якщо ви
    вирішите резервувати її наперед."""
    with _lock:
        _rollover()
        projected = _spent + max(0.0, expected_cost or 0.0)
        if projected > DAILY_USD + 1e-9:
            status = _status_locked()
            raise BudgetExceeded(_spent, DAILY_USD, status["resets_at"])


def record(cost: float | None) -> None:
    """Зарахувати вартість виконаного звертання до витрат дня."""
    if cost is None:
        return
    with _lock:
        _rollover()
        global _spent
        _spent = round(max(0.0, _spent + float(cost)), 8)
        _save()
        if _spent >= DAILY_USD * WARN_AT:
            log.warning("budget.warning", extra={"spent": _spent, "limit": DAILY_USD,
                                                 "remaining": round(max(0.0, DAILY_USD-_spent), 8),
                                                 "resets_at": _status_locked()["resets_at"]})


def status() -> dict:
    """Стан для `GET /api/usage` і сторінки: наприклад,
    `{"day": "2026-10-23", "spent": 0.1234, "limit": 1.0, "remaining": 0.8766,
    "warning": False, "exceeded": False, "resets_at": "2026-10-24T00:00:00+03:00"}`."""
    with _lock:
        _rollover()
        return _status_locked()

_lock = threading.RLock()
_spent = 0.0
_day = ""

def _utc_midnight() -> dt.datetime:
    now = dt.datetime.now(dt.timezone.utc)
    return (now + dt.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)

def _rollover() -> None:
    global _spent, _day
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    if _day != today:
        _day = today
        _spent = 0.0
        _load()

def _status_locked() -> dict:
    remaining = round(max(0.0, DAILY_USD - _spent), 8)
    reset = _utc_midnight().isoformat(timespec="seconds")
    return {
        "day": _day, "spent": round(_spent, 8), "limit": DAILY_USD,
        "remaining": remaining, "warning": _spent >= DAILY_USD * WARN_AT,
        "exceeded": _spent >= DAILY_USD, "resets_at": reset,
    }

def _save() -> None:
    if not BUDGET_FILE:
        return
    path = Path(BUDGET_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({"day": _day, "spent": _spent}), encoding="utf-8")
    tmp.replace(path)

def _load() -> None:
    global _spent
    if not BUDGET_FILE:
        return
    path = Path(BUDGET_FILE)
    if not path.exists():
        _save()
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("day") == _day:
            _spent = float(data.get("spent") or 0.0)
    except (OSError, json.JSONDecodeError, ValueError):
        _spent = 0.0
        _save()

import logging
log = logging.getLogger("app.budget")
