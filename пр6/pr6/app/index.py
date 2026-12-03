"""Векторний індекс: зберігання векторів фрагментів і пошук найближчих.

Цей модуль — той самий, що в ПР5, і тут він лишений заготовкою навмисно.
Замініть файл своєю реалізацією з `pr5/app/` цілком: у ПР6 вона не
змінюється, а лише використовується. Якщо в ПР5 ви перейменували
функції або поля — узгодьте з ними виклики в нових модулях.

Індекс — це вектори всіх фрагментів, самі фрагменти з метаданими й назва
моделі, якою вектори отримано. Він будується окремою командою
(`ingest.py`) і зберігається на диску, а застосунок при старті лише
читає його: перераховувати ембедінги колекції на кожен запуск — марна
трата часу, а на кожен запит — тим паче.

Веб-рівень (`app/main.py`) звертається сюди з вектором запиту й отримує
список влучень із оцінкою схожості. Звідки береться вектор — не справа
індексу; що показувати клієнтові — не його справа теж.

Функції нижче — заготовки. Реалізуйте їх самі, ухваливши рішення з
розділу 2 практичної роботи:

* яку міру схожості взяти й що зробити з векторами перед порівнянням;
* як шукати: перебір усіх векторів (для сотень фрагментів — цілком
  доречно) чи бібліотека наближеного пошуку;
* у якому вигляді зберігати індекс на диску і що обовʼязково покласти
  поруч із векторами, щоб потім не переплутати, чиї вони;
* де застосовувати фільтри за метаданими — до ранжування чи після — і що
  станеться з top-k у кожному з варіантів;
* що робити з кількома фрагментами одного документа у видачі;
* чи потрібен поріг схожості й звідки взяти його значення.
"""

import os
from dataclasses import dataclass, field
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


def build(chunks: list[Chunk], vectors: np.ndarray, model_name: str) -> SearchIndex:
    matrix = np.asarray(vectors, dtype=np.float32)
    if len(chunks) != matrix.shape[0]:
        raise ValueError("кількість фрагментів не відповідає кількості векторів")
    if matrix.ndim != 2:
        raise ValueError("вектори мають бути двовимірним масивом")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms != 0)
    return SearchIndex(chunks=list(chunks), vectors=matrix, model_name=model_name)


def save(index: SearchIndex, path: Path = INDEX_DIR) -> None:
    import json
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "vectors.npy", index.vectors)
    payload = {"model_name": index.model_name,
               "chunks": [{"text": c.text, "source": c.source, "metadata": c.metadata}
                          for c in index.chunks],
               "extra": index.extra}
    (path / "index.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load(path: Path = INDEX_DIR) -> SearchIndex:
    import json
    if not (path / "index.json").exists() or not (path / "vectors.npy").exists():
        raise FileNotFoundError("індекс не збудовано: виконайте python ingest.py")
    payload = json.loads((path / "index.json").read_text(encoding="utf-8"))
    chunks = [Chunk(c["text"], c["source"], c.get("metadata", {}))
              for c in payload["chunks"]]
    vectors = np.load(path / "vectors.npy")
    return SearchIndex(chunks=chunks, vectors=vectors,
                       model_name=payload["model_name"], extra=payload.get("extra", {}))


def search(index: SearchIndex, query_vector: np.ndarray, top_k: int = DEFAULT_TOP_K,
           filters: dict | None = None,
           threshold: float | None = SIMILARITY_THRESHOLD) -> list[Hit]:
    if not len(index):
        return []
    query = np.asarray(query_vector, dtype=np.float32)
    norm = np.linalg.norm(query)
    if norm:
        query = query / norm
    allowed = np.ones(len(index.chunks), dtype=bool)
    for key, value in (filters or {}).items():
        if not value:
            continue
        field_exists = any(key in chunk.metadata for chunk in index.chunks)
        if not field_exists:
            return []
        allowed &= np.array([str(chunk.metadata.get(key, "")) == str(value)
                             for chunk in index.chunks])
    scores = index.vectors @ query
    hits: list[Hit] = []
    for pos in np.argsort(-scores):
        if not allowed[pos]:
            continue
        score = float(scores[pos])
        if threshold is not None and score < threshold:
            break
        hits.append(Hit(index.chunks[int(pos)], score))
        if len(hits) >= top_k:
            break
    return hits
