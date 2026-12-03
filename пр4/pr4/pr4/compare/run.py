"""Run the same cases against the three PR4 prompting configurations.

Copy requests.example.json to requests.json, then run `python -m compare.run`
from the project root. Human-only judgements are deliberately left as null.
"""

import json
import re
import time
from datetime import datetime
from pathlib import Path

from app import llm, schema

COMPARE_DIR = Path(__file__).parent
REQUESTS_FILE = COMPARE_DIR / "requests.json"
RESULTS_FILE = COMPARE_DIR / "results.json"

STRUCTURED_INSTRUCTION = (
    llm.SYSTEM_INSTRUCTION
    + "\nНе отримано правил магазину. Не роби припущень про політики; повідом, "
    "що даних недостатньо. Очікувана JSON Schema: "
    + json.dumps(schema.output_schema(), ensure_ascii=False)
)


def call_without_context(messages: list[dict], user_text: str) -> dict:
    """Call the configured model and locally validate the untrusted output."""
    started = time.perf_counter()
    completion = llm.get_client().chat.completions.create(
        model=llm.MODEL,
        messages=messages,
        temperature=llm.TEMPERATURE,
        max_tokens=llm.MAX_TOKENS,
    )
    elapsed = time.perf_counter() - started
    raw = completion.choices[0].message.content or ""
    try:
        parsed = schema.validate(raw, user_text)
        valid = True
    except ValueError:
        parsed = None
        valid = False
    usage = completion.usage
    return {
        "raw_response": raw,
        "parsed": parsed,
        "schema_valid": valid,
        "elapsed_seconds": round(elapsed, 3),
        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
        "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
    }


def run_one(mode: str, text: str, history: list[dict], context: str, expected_topic: str | None,
            earlier_order: str | None) -> dict:
    if mode == "fuzzy":
        messages = [{"role": "user", "content": f"Ти помічник служби підтримки. Відповідай на звернення: {text}"}]
        estimated = llm.estimate_tokens(messages[0]["content"])
        result = call_without_context(messages, text)
    elif mode == "structured":
        messages = [
            {"role": "system", "content": STRUCTURED_INSTRUCTION},
            {"role": "user", "content": text},
        ]
        estimated = sum(llm.estimate_tokens(item["content"]) + 4 for item in messages)
        result = call_without_context(messages, text)
    else:
        messages = llm.build_messages(text, history, context)
        estimated = sum(llm.estimate_tokens(item["content"]) + 4 for item in messages)
        result = llm.ask(text, history, context)
        parsed = result["result"]
        result = {
            "raw_response": json.dumps(parsed, ensure_ascii=False),
            "parsed": parsed,
            "schema_valid": True,
            "elapsed_seconds": round(result["elapsed"], 3),
            "prompt_tokens": result["usage"]["prompt_tokens"],
            "completion_tokens": result["usage"]["completion_tokens"],
        }

    parsed = result["parsed"]
    response_text = result["raw_response"]
    result["topic_correct"] = parsed["topic"] == expected_topic if parsed and expected_topic else None
    result["hallucinated_fact"] = None
    result["out_of_scope_handling"] = None
    result["recalled_early_order"] = (
        earlier_order in response_text if earlier_order else None
    )
    result["estimated_prompt_tokens"] = estimated
    return result


def main() -> None:
    if not REQUESTS_FILE.exists():
        raise SystemExit("compare/requests.json відсутній. Скопіюйте requests.example.json і додайте свій набір.")

    requests = json.loads(REQUESTS_FILE.read_text(encoding="utf-8"))
    context = (COMPARE_DIR.parent / "context.md").read_text(encoding="utf-8")
    outputs = {"created_at": datetime.now().astimezone().isoformat(), "model": llm.MODEL, "results": []}

    for case_number, case in enumerate(requests.get("звернення", []), start=1):
        for mode in ("fuzzy", "structured", "context"):
            record = {
                "case_type": "single",
                "case_number": case_number,
                "mode": mode,
                "input": case["текст"],
                "expected_topic": case.get("expected_topic"),
            }
            record.update(run_one(mode, case["текст"], [], context, case.get("expected_topic"), None))
            outputs["results"].append(record)

    for dialogue_number, dialogue in enumerate(requests.get("діалоги", []), start=1):
        for mode in ("fuzzy", "structured", "context"):
            history: list[dict] = []
            earlier_order = None
            for turn_number, text in enumerate(dialogue.get("репліки", []), start=1):
                current_order = next(iter(re.findall(r"(?<!\d)\d{6}(?!\d)", text)), None)
                result = run_one(mode, text, history, context, None, earlier_order)
                outputs["results"].append({
                    "case_type": "dialogue",
                    "dialogue_type": dialogue.get("вид"),
                    "dialogue_number": dialogue_number,
                    "turn_number": turn_number,
                    "mode": mode,
                    "input": text,
                    **result,
                })
                if mode == "context" and result["parsed"]:
                    history.extend([
                        {"role": "user", "content": text},
                        {"role": "assistant", "content": result["parsed"]["reply"]},
                    ])
                earlier_order = earlier_order or current_order

    RESULTS_FILE.write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Збережено {len(outputs['results'])} результатів у {RESULTS_FILE}")
    print("hallucinated_fact та out_of_scope_handling потребують ручного оцінювання; заповніть їх у results.json.")


if __name__ == "__main__":
    main()
