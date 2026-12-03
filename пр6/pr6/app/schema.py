"""Контракт відповіді моделі: що саме вона має повернути і як це
перевіряється.

Окремий модуль, як у ПР4, і з тієї самої причини: схема — домовленість
між моделлю та рештою застосунку, і вона не залежить від провайдера.
`app/rag.py` працює лише з тим, що пройшло перевірку тут.

Що потрібно решті застосунку від відповіді (розділ 2 практичної роботи):

* текст відповіді для клієнта;
* на які фрагменти контексту відповідь спирається — номери з позначок,
  які ви поставили в `retrieval.build_context`;
* чи знайдено відповідь у наданих фрагментах, чи їх для відповіді не
  вистачило.

Як назвати поля, які з них обовʼязкові, чи потрібні ще якісь — ваше
рішення. Як і те, чим описати схему: JSON Schema вручну або
pydantic-модель. Реалізацію з ПР4 можна взяти за основу.

Сторінка каркаса бере текст відповіді з поля `answer` результату
`rag.answer`, а не з відповіді моделі напряму — тож назви полів у схемі
ні до чого не привʼязані, крім вашого коду.
"""


def output_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["text", "source_refs", "found"],
        "properties": {
            "text": {"type": "string", "minLength": 1},
            "source_refs": {"type": "array", "items": {"type": "integer", "minimum": 1}},
            "found": {"type": "boolean"}
        }
    }


def validate(raw: str) -> dict:
    import json
    from jsonschema import Draft202012Validator
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"модель повернула не JSON: {exc.msg}") from exc
    errors = sorted(Draft202012Validator(output_schema()).iter_errors(value),
                    key=lambda err: list(err.path))
    if errors:
        details = "; ".join(err.message for err in errors)
        raise ValueError(f"відповідь не проходить схему: {details}")
    return value
