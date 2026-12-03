from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse

from . import detector

app = FastAPI(title="Детекція обʼєктів — ПР2")

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Віддати веб-сторінку застосунку."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.post("/api/detect")
async def api_detect(
    image: UploadFile = File(...),
    confidence: float = Query(
        detector.DEFAULT_CONFIDENCE,
        ge=0,
        le=1,
        description="Мінімальна впевненість (від 0 до 1)",
    ),
):
    if not image.filename:
        raise HTTPException(status_code=400, detail="Не вибрано файл")
    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Файл має бути зображенням")

    content = await image.read()
    try:
        return detector.detect(content, confidence=confidence)
    except detector.DetectionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
