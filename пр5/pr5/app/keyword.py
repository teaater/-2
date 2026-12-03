"""Пошук за ключовими словами — точка порівняння для семантичного.

Той самий набір фрагментів, той самий формат влучень (`Hit`), ті самі
фільтри — інший спосіб ранжувати. Без цього модуля не буде з чим
порівнювати семантичний пошук, а без порівняння — не буде відповіді на
питання, чи він узагалі потрібен для цієї колекції.

Токенізатор зберігає дефісні артикули як один токен, але не виконує
стемінг. BM25 обчислюється локально, а його оцінки не зіставляються з
косинусною схожістю семантичного пошуку.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .documents import Chunk
from .index import DEFAULT_TOP_K, Hit, matches_filters


@dataclass
class KeywordIndex:
    """Індекс для пошуку за словами. Що саме тут зберігати — вирішуєте ви."""

    chunks: list[Chunk]
    extra: dict = field(default_factory=dict)


def tokenize(text: str) -> list[str]:
    """Lowercase Unicode words while retaining hyphenated product codes."""
    return re.findall(r"[\w]+(?:-[\w]+)*", text.casefold(), flags=re.UNICODE)


def build(chunks: list[Chunk]) -> KeywordIndex:
    """Build BM25 over exactly the same chunk collection as semantic search."""
    tokens = [tokenize(chunk.text) for chunk in chunks]
    frequencies = [Counter(document) for document in tokens]
    document_frequency = Counter(token for document in frequencies for token in document)
    count = len(chunks)
    idf = {
        token: math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
        for token, frequency in document_frequency.items()
    }
    lengths = [len(document) for document in tokens]
    average_length = sum(lengths) / count if count else 0.0
    return KeywordIndex(
        chunks=list(chunks),
        extra={"frequencies": frequencies, "idf": idf, "lengths": lengths, "average_length": average_length},
    )


def search(
    index: KeywordIndex,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
) -> list[Hit]:
    """Знайти фрагменти за словами запиту.

    Формат результату — той самий `Hit`, що й у векторного пошуку, з тими
    самими фільтрами за метаданими, щоб сторінка показувала обидва
    способи поруч.
    """
    if top_k < 1:
        raise ValueError("top_k має бути щонайменше 1")
    query_tokens = tokenize(query)
    if not query_tokens or not index.chunks:
        return []
    k1, b = 1.5, 0.75
    frequencies = index.extra["frequencies"]
    idf = index.extra["idf"]
    lengths = index.extra["lengths"]
    average_length = index.extra["average_length"] or 1.0
    candidates = [i for i, chunk in enumerate(index.chunks) if matches_filters(chunk, filters)]
    scored = []
    for i in candidates:
        score = 0.0
        for token in query_tokens:
            frequency = frequencies[i].get(token, 0)
            if frequency:
                denominator = frequency + k1 * (1 - b + b * lengths[i] / average_length)
                score += idf.get(token, 0.0) * frequency * (k1 + 1) / denominator
        if score > 0:
            scored.append(Hit(index.chunks[i], score))
    return sorted(scored, key=lambda hit: -hit.score)[:top_k]
