"""Підготовка зображення до надсилання моделі.

Файл, який надіслав користувач, — недовірені байти: це може бути не
зображення, зображення завбільшки 40 мегапікселів, фото, повернуте на
бік (орієнтація записана в EXIF, а не в пікселях), або знімок 300 × 200,
на якому цифр не розібрати. Модуль вирішує, що з цього можна віддати
моделі і в якому вигляді. Про модель він не знає: повертає підготовлені
байти й відомості про них, а як вкласти їх у запит — справа `app/llm.py`.

`prepare` перевіряє розмір файла й зображення до декодування, застосовує
EXIF-орієнтацію, відсіює знімки з короткою стороною меншою за 300 px,
зменшує довгу сторону до 1600 px і надсилає PNG без втрат. Ці пороги
можна змінити через налаштування середовища:

* `UPLOAD_MAX_MB` — найбільший розмір вхідного файла;
* `IMAGE_MAX_SIDE` — найбільша сторона зображення для моделі;
* `IMAGE_MIN_SIDE` — мінімальна коротка сторона;
* `IMAGE_MAX_PIXELS` — захист від надмірного декодування.
"""

import io
import os
import warnings
from dataclasses import dataclass

from dotenv import load_dotenv
from PIL import Image, ImageOps

load_dotenv()

UPLOAD_MAX_BYTES = int(float(os.getenv("UPLOAD_MAX_MB", "10")) * 1024 * 1024)
IMAGE_MAX_SIDE = int(os.getenv("IMAGE_MAX_SIDE", "1600"))
IMAGE_MIN_SIDE = int(os.getenv("IMAGE_MIN_SIDE", "300"))
MAX_PIXELS = int(os.getenv("IMAGE_MAX_PIXELS", "40000000"))


class ImageError(Exception):
    """Файл не можна віддати моделі. Повідомлення — для користувача."""

    status_code = 400


class ImageTooLargeError(ImageError):
    """Файл перевищує налаштований ліміт завантаження."""

    status_code = 413


@dataclass
class PreparedImage:
    """Зображення, готове до надсилання.

    `data` і `mime` — те, що піде моделі. `original` і `sent` — розміри
    до й після підготовки, наприклад `{"width": 1240, "height": 1754,
    "bytes": 179639}`: сторінка показує їх поруч із токенами, щоб було
    видно, скільки коштує роздільність.
    """

    data: bytes
    mime: str
    original: dict
    sent: dict


def prepare(content: bytes) -> PreparedImage:
    """Перевірити байти, що надійшли, і підготувати зображення для моделі.

    Непридатний файл — `ImageError` з поясненням, що не так.
    """
    if not content:
        raise ImageError("Файл порожній")
    if len(content) > UPLOAD_MAX_BYTES:
        raise ImageTooLargeError(
            f"Файл перевищує ліміт {UPLOAD_MAX_BYTES / 1024 / 1024:.0f} МБ"
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content)) as source:
                if source.width * source.height > MAX_PIXELS:
                    raise ImageError(
                        f"Зображення перевищує ліміт у {MAX_PIXELS} пікселів"
                    )
                source.verify()
            with Image.open(io.BytesIO(content)) as source:
                if source.width * source.height > MAX_PIXELS:
                    raise ImageError(
                        f"Зображення перевищує ліміт у {MAX_PIXELS} пікселів"
                    )
                source.load()
                image = ImageOps.exif_transpose(source).convert("RGB")
    except ImageError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageError(f"Зображення перевищує безпечний ліміт: {exc}") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise ImageError(f"Файл не є придатним зображенням: {exc}") from exc

    width, height = image.size
    if width * height > MAX_PIXELS:
        raise ImageError(f"Зображення перевищує ліміт у {MAX_PIXELS} пікселів")
    if width < IMAGE_MIN_SIDE or height < IMAGE_MIN_SIDE:
        raise ImageError(
            f"Зображення замале ({width}x{height}). Перезніміть документ щонайменше {IMAGE_MIN_SIDE}px по короткій стороні"
        )

    original = {"width": width, "height": height, "bytes": len(content)}
    longest = max(width, height)
    if longest > IMAGE_MAX_SIDE:
        scale = IMAGE_MAX_SIDE / longest
        image = image.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.LANCZOS,
        )

    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    data = buffer.getvalue()
    sent = {"width": image.width, "height": image.height, "bytes": len(data)}
    return PreparedImage(data=data, mime="image/png", original=original, sent=sent)
