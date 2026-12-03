"""Відбір фрагментів для моделі та збирання контексту.

Між пошуком із ПР5 і мовною моделлю стоїть шар, якого в ПР5 не було: він
вирішує, *що саме* модель побачить. Пошук повертає влучення з оцінками —
стільки, скільки попросили; модель потребує тексту — обмеженого за
розміром, упорядкованого, з позначками джерел, на які вона зможе
послатися. Цей шар — тут.

Сам пошук сюди імпортується, а не переписується: `index.search` і
`keyword.search` — ваші модулі з ПР5. Веб-рівень сюди не звертається;
цей модуль викликає `app/rag.py`.

Функції нижче — заготовки. Реалізуйте їх самі, ухваливши рішення з
розділу 2 практичної роботи:

* яким пошуком добирати фрагменти — семантичним, за словами, обома
  (і як тоді злити дві видачі в одну);
* які фільтри накладає код **завжди**, незалежно від того, що просив
  користувач: аудиторія, статус документа;
* скільки фрагментів віддавати моделі, чи згортати кілька фрагментів
  одного документа й чи потрібен поріг «нижче — не віддавати»;
* у якому порядку ставити фрагменти в контекст і як їх позначати, щоб
  модель могла послатися на конкретний;
* як умістити контекст у бюджет і що відкидати, коли він не вміщується.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from .documents import Chunk
from .index import Hit, SearchIndex, search as vector_search
from .keyword import KeywordIndex, search as keyword_search
from . import embeddings

load_dotenv()

# Скільки фрагментів іде в контекст моделі й скільки токенів на них є.
# Значення — відправна точка; їхнє обґрунтування — результат вашої
# перевірки на наборі запитань, а не здогадка.
CONTEXT_CHUNKS = int(os.getenv("RAG_CONTEXT_CHUNKS", "4"))
CONTEXT_BUDGET = int(os.getenv("RAG_CONTEXT_BUDGET", "1500"))
RETRIEVAL_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.35") or "0.35")


@dataclass
class Source:
    """Джерело, показане моделі й користувачеві.

    `ref` — номер, під яким фрагмент стоїть у контексті й на який модель
    посилається у відповіді. `chunk` — сам фрагмент із метаданими;
    `score` — оцінка пошуку, за якою його відібрано.
    """

    ref: int
    chunk: Chunk
    score: float


class RetrievalFilterError(Exception):
    """Неприпустимий фільтр, який коду не дозволено застосувати."""


def retrieve(query: str, index: SearchIndex, keyword_index: KeywordIndex | None,
             filters: dict | None = None) -> list[Hit]:
    """Гібридний пошук із кодовими фільтрами безпечної аудиторії та статусу."""
    mandatory = {"audience": "клієнти", "status": "чинний"}
    requested = dict(filters or {})
    allowed_keys = {"product", "category", "title", "heading", "updated"}
    unknown = set(requested) - allowed_keys
    if unknown:
        raise RetrievalFilterError("Невідомий фільтр: " + ", ".join(sorted(unknown)))

    for key, value in requested.items():
        if value is None or not str(value).strip():
            continue
        values = {str(chunk.metadata.get(key, "")) for chunk in index.chunks}
        if str(value) not in values:
            raise RetrievalFilterError(f"Невідоме значення фільтра {key}: {value}")

    search_filters = dict(mandatory)
    search_filters.update({k: v for k, v in requested.items()
                           if k not in {"audience", "status"}})

    query_vector = embeddings.embed_query(query)
    semantic = vector_search(index, query_vector, top_k=8,
                             filters=search_filters, threshold=RETRIEVAL_THRESHOLD)
    keyword_hits = [] if keyword_index is None else keyword_search(
        keyword_index, query, top_k=8, filters=search_filters)

    ranks: dict[str, Hit] = {}
    rrf: dict[str, float] = {}
    for rank, hit in enumerate(semantic, 1):
        key = hit.chunk.source + "#" + str(hit.chunk.metadata.get("chunk", ""))
        rrf[key] = rrf.get(key, 0.0) + 1.0 / (60 + rank)
        ranks.setdefault(key, hit)
    for rank, hit in enumerate(keyword_hits, 1):
        key = hit.chunk.source + "#" + str(hit.chunk.metadata.get("chunk", ""))
        rrf[key] = rrf.get(key, 0.0) + 1.0 / (60 + rank)
        ranks.setdefault(key, hit)

    merged = [ranks[key] for key in sorted(rrf, key=rrf.get, reverse=True)]
    return merged[:CONTEXT_CHUNKS]


def build_context(hits: list[Hit], budget: int = CONTEXT_BUDGET) -> tuple[str, list[Source]]:
    """Зібрати пронумерований контекст у межах бюджету."""
    def estimate(text: str) -> int:
        return max(1, (len(text) + 3) // 4)

    selected: list[tuple[Hit, str]] = []
    used = 0
    for hit in hits:
        metadata = hit.chunk.metadata
        title = metadata.get("title") or hit.chunk.source
        heading = metadata.get("heading") or ""
        updated = metadata.get("updated") or ""
        label = f"[source {len(selected) + 1}] Додаткове джерело:"
        label = f"[джерело {len(selected) + 1}] Назва: {title}; Розділ: {heading}; Дата редакції: {updated}"
        block = f"{label}\n{hit.chunk.text.strip()}"
        cost = estimate(block)
        if used + cost > budget:
            continue
        selected.append((hit, block))
        used += cost

    sources = [Source(ref=i, chunk=hit.chunk, score=hit.score)
               for i, (hit, _) in enumerate(selected, 1)]
    context = "\n\n".join(block for _, block in selected)
    return context, sources
