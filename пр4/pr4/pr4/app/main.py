"""Веб-рівень застосунку: сторінка діалогу і JSON-ендпоінт.

Цей файл не має знати ані про провайдера моделі, ані про те, як
складається запит, ані про те, як виглядає схема відповіді, — усе це
лишається в `app/llm.py` і `app/schema.py`. Тут вирішується інше: що
застосунок приймає від сторінки, що віддає їй і з яким HTTP-статусом.

Запуск із папки pr4:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

import logging
import time
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import llm

app = FastAPI(title="Помічник служби підтримки — ПР4")
logger = logging.getLogger(__name__)

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
CONTEXT_FILE = Path(__file__).parent.parent / "context.md"
SESSION_TTL_SECONDS = 3600
MAX_SESSIONS = 500
sessions: OrderedDict[str, dict] = OrderedDict()
sessions_lock = Lock()


class ChatRequest(BaseModel):
    """Нове повідомлення та необовʼязковий ID серверного діалогу."""

    message: str = Field(min_length=1, max_length=4000)
    conversation_id: UUID | None = None


def get_session(conversation_id: UUID | None) -> tuple[str, list[dict]]:
    """Повернути тільки серверну історію, ніколи не приймати її від клієнта."""
    now = time.time()
    with sessions_lock:
        expired = [key for key, value in sessions.items() if now - value["updated"] > SESSION_TTL_SECONDS]
        for key in expired:
            del sessions[key]

        key = str(conversation_id) if conversation_id else ""
        session = sessions.get(key)
        if session is None:
            key = str(uuid4())
            session = {"history": [], "updated": now}
            sessions[key] = session
            while len(sessions) > MAX_SESSIONS:
                sessions.popitem(last=False)
        else:
            sessions.move_to_end(key)
        return key, list(session["history"])


def save_turn(conversation_id: str, user_message: str, assistant_reply: str) -> None:
    with sessions_lock:
        session = sessions.get(conversation_id)
        if session is None:
            return
        session["history"].extend([
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": assistant_reply},
        ])
        session["history"] = session["history"][-80:]
        session["updated"] = time.time()
        sessions.move_to_end(conversation_id)
        while len(sessions) > MAX_SESSIONS:
            sessions.popitem(last=False)


def load_context() -> str:
    """Прочитати правила організації, на підставі яких відповідає модель.

    Контекст — це дані застосунку, а не знання моделі. Він живе окремим
    файлом і передається в запит разом з історією та зверненням.
    """
    return CONTEXT_FILE.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Віддати сторінку діалогу."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.post("/api/chat")
def api_chat(payload: ChatRequest):
    """Повернути лише перевірений результат і службові дані запиту."""
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="Повідомлення не може бути порожнім.")

    conversation_id, history = get_session(payload.conversation_id)
    try:
        context = load_context()
    except OSError as exc:
        logger.exception("Could not load context.md")
        raise HTTPException(status_code=500, detail="Не вдалося завантажити правила магазину.") from exc

    try:
        response = llm.ask(payload.message, history, context)
    except llm.LLMError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    save_turn(conversation_id, payload.message, response["result"]["reply"])
    response["conversation_id"] = conversation_id
    return response
