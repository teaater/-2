"""Веб-рівень застосунку: сторінка зі зверненням і JSON-ендпоінт.

Цей файл не має знати ані про провайдера моделі, ані про те, як
складається запит до неї, — усе це лишається в `app/llm.py`. Тут
вирішується інше: що застосунок віддає клієнтові та з яким HTTP-статусом.

Запуск із папки pr3:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import llm

app = FastAPI(title="Помічник служби підтримки — ПР3")
logger = logging.getLogger(__name__)

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"
CONTEXT_FILE = Path(__file__).parent.parent / "context.md"


class Question(BaseModel):
    """Звернення користувача."""

    question: str = Field(..., min_length=1, max_length=4000)


def load_context() -> str:
    """Прочитати правила організації з окремого файлу даних."""
    try:
        return CONTEXT_FILE.read_text(encoding="utf-8")
    except (FileNotFoundError, PermissionError, UnicodeDecodeError, OSError) as exc:
        logger.exception("Cannot load context.md")
        raise HTTPException(status_code=500, detail="Файл правил магазину тимчасово недоступний.") from exc


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Віддати сторінку зі зверненням."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.post("/api/ask")
def api_ask(payload: Question):
    """Повернути відповідь помічника або зрозумілу помилку сервісу."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Введіть текст звернення.")

    try:
        return llm.ask(question, load_context())
    except llm.LLMError as exc:
        if exc.kind not in ("validation",):
            logger.warning("LLM request failed: kind=%s status=%d", exc.kind, exc.status_code)
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
