"""Модуль ембедінгів: єдине місце застосунку, яке знає, яка модель
перетворює текст на вектор і як її викликати.

Індекс (`app/index.py`) і веб-рівень (`app/main.py`) отримують звідси
готові вектори й не знають, локальна це модель чи API. Замінивши модель
тут, ви не змінюєте решту коду — але маєте перебудувати індекс: вектори
різних моделей непорівнянні.

Реалізація використовує локальну багатомовну Sentence Transformers-модель.
Моделям E5 додаються окремі префікси для запитів і документів; вектори
нормалізуються, а фрагменти кодуються пакетами.
"""

import os
from functools import lru_cache

import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Назва моделі ембедінгів. Для локальної моделі — ідентифікатор на
# Hugging Face Hub; для моделі через API — назва в провайдера.
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")


@lru_cache(maxsize=1)
def get_model():
    """Створити локальну SentenceTransformer-модель один раз на процес."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def _with_prefix(texts: list[str], prefix: str) -> list[str]:
    return [prefix + text for text in texts]


def _encode(texts: list[str]) -> np.ndarray:
    vectors = get_model().encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_passages(texts: list[str]) -> np.ndarray:
    """Кодувати документи пакетно; E5 очікує passage: перед кожним."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    prefix = "passage: " if "e5" in MODEL_NAME.casefold() else ""
    return _encode(_with_prefix(texts, prefix))


def embed_query(text: str) -> np.ndarray:
    """Кодувати один запит із відповідним для E5 префіксом."""
    prefix = "query: " if "e5" in MODEL_NAME.casefold() else ""
    return _encode([prefix + text])[0]
