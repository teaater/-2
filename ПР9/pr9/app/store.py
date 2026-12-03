"""Сховище стану звернень: зберегти, прочитати, перелічити.

Стан живе поза памʼяттю процесу, бо звернення чекає на оператора
довше, ніж живе один процес застосунку. Модуль не знає ані про модель,
ані про магазин, ані про кроки workflow: він зберігає `Run` і
повертає його таким, яким зберіг.

Каталог — `RUNS_DIR` з `.env` (за замовчуванням `runs/` у папці
роботи). До репозиторію він не потрапляє: там тексти звернень клієнтів.

Функції нижче — заготовки. Рішення з розділу 2 практичної роботи:

* у чому зберігати: JSON-файл на звернення чи SQLite (`sqlite3` зі
  стандартної бібліотеки) — і що це змінює для переліку за статусом;
* як записувати, щоб збій посередині запису не лишив зіпсованого файлу;
* як перетворити `Run` на JSON і назад, разом зі списком `Step`;
* що робити, якщо два запити одночасно змінюють те саме звернення —
  наприклад, оператор двічі натиснув «підтвердити». Чи це справа
  сховища, чи workflow?
"""

import os
import json
import tempfile
import threading
from pathlib import Path
from dataclasses import asdict

from dotenv import load_dotenv

from .state import Run, Step

load_dotenv()

RUNS_DIR = Path(os.getenv("RUNS_DIR", "runs"))
_lock = threading.RLock()


def save(run: Run) -> None:
    with _lock:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        target = RUNS_DIR / f"{run.run_id}.json"
        fd, tmp_name = tempfile.mkstemp(prefix=".run-", suffix=".tmp", dir=str(RUNS_DIR))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(asdict(run), handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)


def load(run_id: str) -> Run | None:
    with _lock:
        path = RUNS_DIR / f"{run_id}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        steps = [Step(**step) for step in data.pop("steps", [])]
        return Run(**data, steps=steps)


def list_runs(status: str | None = None) -> list[Run]:
    with _lock:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        runs = []
        for path in RUNS_DIR.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                steps = [Step(**step) for step in data.pop("steps", [])]
                run = Run(**data, steps=steps)
            except (json.JSONDecodeError, OSError, TypeError):
                continue
            if status is None or run.status == status:
                runs.append(run)
        runs.sort(key=lambda r: r.updated_at or r.created_at or "", reverse=True)
        return runs
