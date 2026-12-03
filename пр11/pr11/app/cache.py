"""Кеш відповідей: однакове питання — одна оплата.

Повтори беруться звідусіль: «Повторити» без правок, пʼять натискань
поспіль, двоє операторів над одним зверненням. Кеш повертає готовий
результат, не звертаючись до провайдера, — і це видно операторові,
журналу й бюджету.

Модуль знає `Request` і `Result` з контракту провайдера і більше
нічого: ані хто питає, ані навіщо. Шлюз (`app/gateway.py`) перед
першою спробою питає `get(make_key(...))`, після вдалої генерації
кладе `put`; прапорець `fresh` у `Request.metadata` каже кеш оминути.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* що входить у ключ: усе, що впливає на відповідь (провайдер, модель,
  версія prompt, повідомлення, температура, `max_tokens`), і нічого з
  того, що не впливає (клієнт, номер чернетки, час). Канонічне подання
  — `json.dumps(..., sort_keys=True)` → `hashlib.sha256`;
* термін життя: факти звернення змінюються; що таке «застаріло» для
  чернетки — година, день? Коли видаляти прострочене — при читанні чи
  окремо;
* сховище: словник у памʼяті (зникає з перезапуском) чи файл JSON у
  `state/` (переживає, але потребує обмеження розміру й атомарного
  запису). Що робити, коли записів більше за `MAX_ENTRIES`;
* що кешувати: результат запасного варіанту? підставного провайдера?
  відповідь, у якій `finish_reason` не `stop`;
* `fresh` оминає читання — а запис? Нова чернетка після «Повторити»
  має замінити стару в кеші чи ні;
* пʼять однакових запитів одночасно промахнуться всі — чи має другий
  чекати на перший (обʼєднання запитів у польоті) і скільки;
* лічильники для `stats`: влучання, промахи, обходи, записів зараз;
  чи скидати їх із перезапуском.
"""

import os
import json
import hashlib
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

from .providers.base import Request, Result

load_dotenv()

ENABLED = os.getenv("CACHE_ENABLED", "1") == "1"
TTL_SECONDS = float(os.getenv("CACHE_TTL_SECONDS", "3600"))
MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", "500"))
# Порожнє значення — кеш лише в памʼяті процесу.
CACHE_FILE = os.getenv("CACHE_FILE", "state/cache.json")


def settings() -> dict:
    """Чинні налаштування — для сторінки й журналу."""
    return {
        "enabled": ENABLED,
        "ttl_seconds": TTL_SECONDS,
        "max_entries": MAX_ENTRIES,
        "file": CACHE_FILE or None,
    }


def make_key(request: Request, prompt_version: str) -> str:
    """Ключ кешу для запиту: однакові запити — однаковий ключ, будь-яка
    відмінність у тому, що впливає на відповідь, — інший."""
    payload = {
        "provider": request.metadata.get("provider", os.getenv("LLM_PROVIDER", "openai")),
        "model": request.model,
        "prompt_version": prompt_version,
        "messages": request.messages,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get(key: str) -> Result | None:
    """Результат за ключем, якщо він є й не прострочений; інакше `None`.
    Коли кеш вимкнено — завжди `None`."""
    if not ENABLED:
        return None
    with _lock:
        _purge()
        record = _store.get(key)
        if record:
            result = record["result"]
            _stats["hits"] += 1
            return Result(
                text=result["text"], provider=result["provider"], model=result["model"],
                usage=result.get("usage"), finish_reason=result.get("finish_reason"),
                elapsed=result.get("elapsed"), cost=result.get("cost"),
                cost_estimated=result.get("cost_estimated", False), cached=True,
            )
        _stats["misses"] += 1
    return None


def put(key: str, result: Result) -> None:
    """Зберегти результат. Коли кеш вимкнено — нічого не робити."""
    if not ENABLED or result.cached:
        return
    if result.finish_reason not in (None, "stop"):
        return
    with _lock:
        _purge()
        _store[key] = {
            "expires_at": time.time() + TTL_SECONDS,
            "result": {
                "text": result.text, "provider": result.provider, "model": result.model,
                "usage": result.usage, "finish_reason": result.finish_reason,
                "elapsed": result.elapsed, "cost": result.cost,
                "cost_estimated": result.cost_estimated,
            },
        }
        if len(_store) > MAX_ENTRIES:
            oldest = sorted(_store, key=lambda k: _store[k]["expires_at"] - TTL_SECONDS)[:len(_store)-MAX_ENTRIES]
            for old in oldest:
                _store.pop(old, None)
        _save()


def stats() -> dict:
    """Лічильники для `GET /api/usage` і сторінки: наприклад,
    `{"hits": 3, "misses": 7, "bypassed": 1, "entries": 6}`."""
    with _lock:
        _purge()
        return {
            "hits": _stats["hits"], "misses": _stats["misses"],
            "bypassed": _stats["bypassed"], "entries": len(_store),
        }

def bypass() -> None:
    if ENABLED:
        with _lock:
            _stats["bypassed"] += 1

_store: dict[str, dict] = {}
_stats = {"hits": 0, "misses": 0, "bypassed": 0}
_lock = threading.RLock()

def _save() -> None:
    if not CACHE_FILE:
        return
    path = Path(CACHE_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_store, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def _load() -> None:
    if not CACHE_FILE:
        return
    path = Path(CACHE_FILE)
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            _store.update(data)
    except (OSError, json.JSONDecodeError):
        pass

def _purge() -> None:
    now = time.time()
    expired = [key for key, value in _store.items() if value.get("expires_at", 0) <= now]
    for key in expired:
        _store.pop(key, None)

_load()
