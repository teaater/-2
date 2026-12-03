"""Колекція документів: читання, метадані, поділ на фрагменти.

Це єдине місце, яке знає, як влаштовані файли в `docs/`: де в них
метадані, як розмічено текст, за якими межами його ділити. Решта
застосунку працює з готовими фрагментами (`Chunk`) і не читає файлів.

Розбір блоку метаданих і поділ за заголовками та абзацами реалізовані
тут, щоб решта застосунку працювала лише з готовими фрагментами.
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DOCS_DIR = Path(__file__).parent.parent / "docs"

# Параметри поділу — відправна точка, а не рекомендація. У чому їх
# рахувати (символи, слова, токени моделі) і як застосовувати, коли
# ділите за заголовками, — ваше рішення.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))


@dataclass
class Chunk:
    """Фрагмент документа — одиниця індексування й пошуку.

    `text` — те, що перетворюється на вектор і показується в результатах.
    `source` — імʼя файлу, з якого взято фрагмент.
    `metadata` — поля з блоку метаданих файлу (title, category, product,
    audience, updated, status) плюс те, що ви вирішите додати самі:
    заголовок розділу, порядковий номер фрагмента, позицію в документі.
    Фільтри пошуку працюють саме з цим словником.
    """

    text: str
    source: str
    metadata: dict = field(default_factory=dict)


def parse_front_matter(raw: str) -> tuple[dict, str]:
    """Відокремити блок метаданих від тексту документа.

    Блок — рядки `ключ: значення` між двома рядками `---` на початку
    файлу. Повертає словник метаданих і решту тексту. Порожні значення
    (`product:` без нічого) стають порожнім рядком. Якщо блоку немає —
    порожній словник і текст як є.
    """
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw
    metadata: dict = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            body = "\n".join(lines[i + 1:]).lstrip("\n")
            return metadata, body
        if ":" in line:
            key, _, value = line.partition(":")
            metadata[key.strip()] = value.strip()
    return {}, raw


def load_documents(docs_dir: Path = DOCS_DIR) -> list[tuple[str, dict, str]]:
    """Прочитати всі документи колекції.

    Повертає список трійок (імʼя файлу, метадані, текст) для кожного
    `*.md` у папці, крім `README.md` — він описує колекцію, а не є її
    частиною. Порядок — за іменем файлу, щоб індекс будувався однаково
    від запуску до запуску.
    """
    documents = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        metadata, body = parse_front_matter(path.read_text(encoding="utf-8"))
        documents.append((path.name, metadata, body))
    return documents


def split(text: str, source: str, metadata: dict) -> list[Chunk]:
    """Ділити за розділами й абзацами, а довгі абзаци — вікнами символів."""
    if CHUNK_SIZE < 1 or CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("CHUNK_SIZE має бути додатним, а CHUNK_OVERLAP — меншим за нього")

    title = str(metadata.get("title") or source)
    sections: list[tuple[str, list[str]]] = []
    heading = ""
    paragraphs: list[str] = []
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        if paragraph_lines:
            paragraphs.append(" ".join(paragraph_lines))
            paragraph_lines.clear()

    for line in text.splitlines():
        match = re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", line)
        if match:
            flush_paragraph()
            if paragraphs:
                sections.append((heading, paragraphs))
                paragraphs = []
            heading = match.group(1).strip()
        elif line.strip():
            paragraph_lines.append(line.strip())
        else:
            flush_paragraph()

    flush_paragraph()
    if paragraphs:
        sections.append((heading, paragraphs))

    chunks: list[Chunk] = []
    for section_heading, section_paragraphs in sections:
        prefix = f"{title} — {section_heading}\n\n" if section_heading else f"{title}\n\n"
        pieces: list[str] = []
        current = ""

        def flush() -> None:
            nonlocal current
            if current.strip():
                pieces.append(current.strip())
            current = ""

        for paragraph in section_paragraphs:
            if paragraph == " ":
                continue
            if len(paragraph) > CHUNK_SIZE:
                flush()
                start = 0
                while start < len(paragraph):
                    end = min(start + CHUNK_SIZE, len(paragraph))
                    if end < len(paragraph):
                        boundary = paragraph.rfind(" ", start, end)
                        if boundary > start + CHUNK_SIZE // 2:
                            end = boundary
                    pieces.append(paragraph[start:end].strip())
                    if end == len(paragraph):
                        break
                    start = max(start + 1, end - CHUNK_OVERLAP)
                continue
            if current and len(current) + len(paragraph) + 2 > CHUNK_SIZE:
                flush()
            current = f"{current}\n\n{paragraph}" if current else paragraph
        flush()

        for piece in pieces:
            chunk_metadata = dict(metadata)
            chunk_metadata["heading"] = section_heading
            chunk_metadata["chunk_index"] = len(chunks)
            chunks.append(Chunk(text=prefix + piece, source=source, metadata=chunk_metadata))
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    """Прочитати колекцію й повернути всі її фрагменти."""
    chunks: list[Chunk] = []
    for source, metadata, body in load_documents(docs_dir):
        chunks.extend(split(body, source, metadata))
    return chunks
