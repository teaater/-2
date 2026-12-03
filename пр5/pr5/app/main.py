"""Веб-рівень застосунку: сторінка пошуку і JSON-ендпоінти.

Цей файл не знає ані якою моделлю отримано вектори, ані як влаштований
індекс, ані як ранжує пошук за словами — усе це лишається в модулях
`app/embeddings.py`, `app/index.py`, `app/keyword.py`. Тут вирішується
інше: що застосунок приймає від сторінки, що віддає їй і з яким
HTTP-статусом.

Індекс будується заздалегідь командою `python ingest.py` (з папки pr5),
а тут лише читається при старті.

Запуск із папки pr5:

    uvicorn app.main:app --reload

Далі відкрийте http://127.0.0.1:8000
"""

import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import embeddings, index, keyword

app = FastAPI(title="Пошук у базі знань — ПР5")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


class SearchRequest(BaseModel):
    """Те, що надсилає сторінка.

    `mode` — `semantic`, `keyword` або `both`. `filters` — умови на
    метадані фрагментів, наприклад `{"category": "інструкція"}`; порожній
    словник означає «без фільтрів». `threshold` — поріг схожості для
    семантичного пошуку; `None` — узяти значення з конфігурації.
    """

    query: str = Field(min_length=1, max_length=4000)
    mode: Literal["semantic", "keyword", "both"] = "both"
    top_k: int = Field(default=index.DEFAULT_TOP_K, ge=1, le=50)
    filters: dict[str, str] = Field(default_factory=dict)
    threshold: float | None = Field(default=None, ge=-1, le=1)


def hit_to_dict(hit: index.Hit) -> dict:
    """Перетворити влучення на те, що піде на сторінку."""
    return {
        "score": hit.score,
        "text": hit.chunk.text,
        "source": hit.chunk.source,
        "metadata": hit.chunk.metadata,
    }


@app.on_event("startup")
def load_indexes() -> None:
    """Прочитати збудований індекс і зібрати індекс за словами з тих
    самих фрагментів.

    Якщо індексу на диску немає, застосунок усе одно стартує; сторінка
    показує підказку з командою побудови індексу. Інші помилки читання
    індексу не приховуються.
    """
    app.state.index = None
    app.state.keyword_index = None
    try:
        app.state.index = index.load()
    except index.IndexNotFoundError as exc:
        app.state.index_error = str(exc)
        print(str(exc))
        return
    app.state.index_error = None
    app.state.keyword_index = keyword.build(app.state.index.chunks)


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    """Віддати сторінку пошуку."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.get("/api/status")
def api_status() -> dict:
    """Стан індексу: чи збудовано, скільки фрагментів, якою моделлю.

    Сторінка викликає це при відкритті, щоб показати підказку, якщо
    індексу ще немає.
    """
    idx = app.state.index
    if idx is None:
        return {"ready": False, "hint": app.state.index_error}
    sources = {chunk.source for chunk in idx.chunks}
    return {
        "ready": True,
        "chunks": len(idx),
        "documents": len(sources),
        "model": idx.model_name,
        "chunk_size": idx.extra.get("chunk_size"),
        "chunk_overlap": idx.extra.get("chunk_overlap"),
    }


@app.post("/api/search")
def api_search(payload: SearchRequest) -> dict:
    """Виконати пошук і повернути влучення обох способів.

    Сторінка очікує обʼєкт із полями `semantic` і `keyword` (список
    влучень або `null`, якщо спосіб не запитували) та `elapsed` — час
    кожного способу в секундах.

    Некоректний запит і невідомий фільтр отримують 422, відсутній індекс
    — 503, а спроба запросити документи персоналу — 403. Публічний
    пошук завжди обмежений аудиторією клієнтів.
    """
    idx = app.state.index
    if idx is None:
        raise HTTPException(status_code=503, detail=app.state.index_error)
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="Запит не може бути порожнім")
    unknown_filters = set(payload.filters) - {"category", "product", "audience", "status"}
    if unknown_filters:
        raise HTTPException(status_code=422, detail=f"Невідомі поля фільтра: {', '.join(sorted(unknown_filters))}")
    if "audience" in payload.filters and payload.filters["audience"].casefold() != "клієнти":
        raise HTTPException(status_code=403, detail="Пошук у вебзастосунку обмежено документами для клієнтів")
    filters = {**payload.filters, "audience": "клієнти"}
    result: dict = {"query": query, "semantic": None, "keyword": None, "elapsed": {}}

    if payload.mode in ("semantic", "both"):
        if idx.model_name != embeddings.MODEL_NAME:
            raise HTTPException(
                status_code=409,
                detail=f"Індекс побудовано моделлю {idx.model_name}; налаштовано {embeddings.MODEL_NAME}. Виконайте python ingest.py",
            )
        started = time.perf_counter()
        vector = embeddings.embed_query(query)
        hits = index.search(
            idx, vector,
            top_k=payload.top_k,
            filters=filters,
            threshold=payload.threshold if payload.threshold is not None
            else index.SIMILARITY_THRESHOLD,
        )
        result["elapsed"]["semantic"] = time.perf_counter() - started
        result["semantic"] = [hit_to_dict(h) for h in hits]

    if payload.mode in ("keyword", "both"):
        started = time.perf_counter()
        hits = keyword.search(
            app.state.keyword_index, query,
            top_k=payload.top_k,
            filters=filters,
        )
        result["elapsed"]["keyword"] = time.perf_counter() - started
        result["keyword"] = [hit_to_dict(h) for h in hits]

    return result
