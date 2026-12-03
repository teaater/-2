from io import BytesIO
from threading import Lock
from time import perf_counter

WEIGHTS = "yolov8n.pt"
DEFAULT_CONFIDENCE = 0.25
MAX_IMAGE_BYTES = 10 * 1024 * 1024


class DetectionError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


_model = None
_model_lock = Lock()


def load_model():
    """Завантажує YOLO один раз і повторно повертає той самий екземпляр."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    from ultralytics import YOLO

                    _model = YOLO(WEIGHTS)
                except Exception as exc:
                    raise DetectionError(
                        f"Не вдалося завантажити модель: {exc}", status_code=503
                    ) from exc
    return _model


def detect(image_bytes: bytes, confidence: float = DEFAULT_CONFIDENCE):
    if not image_bytes:
        raise DetectionError("Файл порожній")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise DetectionError("Зображення перевищує 10 МБ", status_code=413)
    if not 0 <= confidence <= 1:
        raise DetectionError("Поріг confidence має бути від 0 до 1")

    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
        from PIL.Image import DecompressionBombError
    except ImportError as exc:
        raise DetectionError("Не встановлено залежність Pillow", status_code=503) from exc

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            source.verify()
        with Image.open(BytesIO(image_bytes)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            width, height = image.size
    except (UnidentifiedImageError, OSError, DecompressionBombError) as exc:
        raise DetectionError("Файл не є коректним зображенням") from exc

    model = load_model()
    started = perf_counter()
    try:
        result = model.predict(image, conf=confidence, verbose=False)[0]
    except Exception as exc:
        raise DetectionError(f"Помилка inference: {exc}", status_code=503) from exc
    inference_time_ms = (perf_counter() - started) * 1000

    names = result.names
    objects = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        objects.append(
            {
                "class": names[class_id],
                "confidence": round(float(box.conf.item()), 4),
                "box": [round(value, 2) for value in (x1, y1, x2, y2)],
            }
        )

    objects.sort(key=lambda item: item["confidence"], reverse=True)
    return {
        "objects": objects,
        "count": len(objects),
        "inference_time_ms": round(inference_time_ms, 2),
        "confidence_threshold": confidence,
        "image_width": width,
        "image_height": height,
    }
