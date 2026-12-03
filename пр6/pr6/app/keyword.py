"""Пошук за ключовими словами — точка порівняння для семантичного.

Цей модуль — той самий, що в ПР5, і тут він лишений заготовкою навмисно.
Замініть файл своєю реалізацією з `pr5/app/` цілком: у ПР6 вона не
змінюється, а лише використовується. Якщо в ПР5 ви перейменували
функції або поля — узгодьте з ними виклики в нових модулях.

Той самий набір фрагментів, той самий формат влучень (`Hit`), ті самі
фільтри — інший спосіб ранжувати. Без цього модуля не буде з чим
порівнювати семантичний пошук, а без порівняння — не буде відповіді на
питання, чи він узагалі потрібен для цієї колекції.

Функції нижче — заготовки. Реалізуйте їх самі, ухваливши рішення:

* як розбивати текст на слова: що робити з регістром, розділовими
  знаками, апострофом у «звʼязок», числами й артикулами на кшталт
  `OR-X2-BLK`;
* чи зводити слова до основи — і чим, якщо так; без цього «повернути»
  й «повернення» для пошуку різні слова;
* чим ранжувати: кількістю збігів, TF-IDF, BM25 (пакет `rank_bm25`
  вже в залежностях);
* у яких одиницях оцінка й чи можна її порівнювати з оцінкою
  семантичного пошуку.
"""

from dataclasses import dataclass, field
import re

from .documents import Chunk
from .index import DEFAULT_TOP_K, Hit


@dataclass
class KeywordIndex:
    """Індекс для пошуку за словами. Що саме тут зберігати — вирішуєте ви."""

    chunks: list[Chunk]
    extra: dict = field(default_factory=dict)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\\w]+(?:-[\\w]+)*", text.lower(), flags=re.UNICODE)


def build(chunks: list[Chunk]) -> KeywordIndex:
    return KeywordIndex(chunks=list(chunks), extra={"tokens": [tokenize(c.text) for c in chunks]})


def search(index: KeywordIndex, query: str, top_k: int = DEFAULT_TOP_K,
           filters: dict | None = None) -> list[Hit]:
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return []
    hit_rows: list[Hit] = []
    for chunk, tokens in zip(index.chunks, index.extra["tokens"]):
        if filters:
            if any(not chunk.metadata.get(key) or str(chunk.metadata[key]) != str(value)
                   for key, value in filters.items() if value):
                continue
        overlap = len(query_tokens.intersection(tokens))
        if overlap:
            score = overlap / (len(query_tokens) ** 0.5)
            hit_rows.append(Hit(chunk, float(score)))
    hit_rows.sort(key=lambda h: h.score, reverse=True)
    return hit_rows[:top_k]
