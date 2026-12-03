"""Векторний індекс: зберігання векторів фрагментів і пошук найближчих.

Індекс — це вектори всіх фрагментів, самі фрагменти з метаданими й назва
моделі, якою вектори отримано. Він будується окремою командою
(`ingest.py`) і зберігається на диску, а застосунок при старті лише
читає його: перераховувати ембедінги колекції на кожен запуск — марна
трата часу, а на кожен запит — тим паче.

Веб-рівень (`app/main.py`) звертається сюди з вектором запиту й отримує
список влучень із оцінкою схожості. Звідки береться вектор — не справа
індексу; що показувати клієнтові — не його справа теж.

Використовується повний перебір нормалізованих векторів із косинусною
схожістю. Метадані фільтруються до ранжування; модель та фрагменти
зберігаються разом з векторами для валідації індексу.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from .documents import Chunk

load_dotenv()

INDEX_DIR = Path(__file__).parent.parent / "index"

# Скільки результатів повертати за замовчуванням і чи відсікати слабкі.
# Порожній поріг означає «без порога».
DEFAULT_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
_threshold = os.getenv("SIMILARITY_THRESHOLD", "").strip()
SIMILARITY_THRESHOLD: float | None = float(_threshold) if _threshold else None


@dataclass
class Hit:
    """Одне влучення пошуку: фрагмент і оцінка його схожості із запитом."""

    chunk: Chunk
    score: float


@dataclass
class SearchIndex:
    """Індекс у памʼяті.

    `vectors` — масив (кількість фрагментів × розмірність); рядок i
    відповідає `chunks[i]`. `model_name` — модель, якою отримано вектори:
    без неї індекс, збудований однією моделлю, мовчки шукатиме векторами
    іншої.
    """

    chunks: list[Chunk]
    vectors: np.ndarray
    model_name: str
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.chunks)


class IndexNotFoundError(FileNotFoundError):
    """The index has not been built yet."""


def build(chunks: list[Chunk], vectors: np.ndarray, model_name: str) -> SearchIndex:
    """Validate inputs and store L2-normalized vectors for cosine search."""
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != len(chunks):
        raise ValueError("Вектори мають бути матрицею з одним рядком на кожен фрагмент")
    if not model_name.strip():
        raise ValueError("Назва моделі не може бути порожньою")
    if not np.isfinite(values).all():
        raise ValueError("Вектори містять NaN або нескінченні значення")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    normalized = np.divide(values, norms, out=np.zeros_like(values), where=norms > 0)
    return SearchIndex(chunks=list(chunks), vectors=normalized, model_name=model_name)


def save(index: SearchIndex, path: Path = INDEX_DIR) -> None:
    """Save normalized vectors and JSON metadata, including the model ID."""
    path.mkdir(parents=True, exist_ok=True)
    vector_tmp = path / "vectors.npy.tmp"
    chunks_tmp = path / "chunks.json.tmp"
    with vector_tmp.open("wb") as stream:
        np.save(stream, index.vectors, allow_pickle=False)
    payload = {
        "format_version": 1,
        "model_name": index.model_name,
        "chunks": [asdict(chunk) for chunk in index.chunks],
        "extra": index.extra,
    }
    with chunks_tmp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    vector_tmp.replace(path / "vectors.npy")
    chunks_tmp.replace(path / "chunks.json")


def load(path: Path = INDEX_DIR) -> SearchIndex:
    """Load and validate a previously built index."""
    chunks_path = path / "chunks.json"
    vectors_path = path / "vectors.npy"
    if not chunks_path.is_file() or not vectors_path.is_file():
        raise IndexNotFoundError(f"Індекс не знайдено в {path}; виконайте python ingest.py")
    with chunks_path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("format_version") != 1:
        raise ValueError("Непідтримувана версія формату індексу")
    chunks = [Chunk(**chunk) for chunk in payload["chunks"]]
    vectors = np.load(vectors_path, allow_pickle=False)
    built = build(chunks, vectors, payload["model_name"])
    built.extra = payload.get("extra", {})
    return built


def matches_filters(chunk: Chunk, filters: dict | None) -> bool:
    """Apply exact, case-insensitive metadata filters before ranking."""
    if not filters:
        return True
    supported = {"category", "product", "audience", "status"}
    unknown = set(filters) - supported
    if unknown:
        raise ValueError(f"Невідомі поля фільтра: {', '.join(sorted(unknown))}")
    return all(
        str(chunk.metadata.get(key, "")).casefold() == str(value).strip().casefold()
        for key, value in filters.items()
    )


def search(
    index: SearchIndex,
    query_vector: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    filters: dict | None = None,
    threshold: float | None = SIMILARITY_THRESHOLD,
) -> list[Hit]:
    """Знайти фрагменти, найближчі до вектора запиту.

    `filters` — умови на метадані фрагмента, наприклад
    `{"category": "інструкція", "audience": "клієнти"}`. Як трактувати
    поле з датою і що робити з невідомим полем — ваше рішення.

    Повертає щонайбільше `top_k` влучень, упорядкованих за спаданням
    оцінки. Оцінка — та сама міра схожості, що й для ранжування, і саме
    вона показується користувачеві.
    """
    if top_k < 1:
        raise ValueError("top_k має бути щонайменше 1")
    if threshold is not None and (not np.isfinite(threshold) or not -1 <= threshold <= 1):
        raise ValueError("threshold має бути в межах [-1, 1]")
    query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    if query.size != index.vectors.shape[1]:
        raise ValueError("Розмірність вектора запиту не відповідає індексу")
    norm = np.linalg.norm(query)
    if not np.isfinite(query).all() or norm == 0:
        raise ValueError("Вектор запиту має містити скінченні ненульові значення")
    query /= norm

    candidates = [i for i, chunk in enumerate(index.chunks) if matches_filters(chunk, filters)]
    if not candidates:
        return []
    scores = index.vectors[candidates] @ query
    order = np.argsort(-scores, kind="stable")
    hits = []
    for position in order:
        score = float(np.clip(scores[position], -1.0, 1.0))
        if threshold is not None and score < threshold:
            continue
        hits.append(Hit(index.chunks[candidates[int(position)]], score))
        if len(hits) == top_k:
            break
    return hits
