import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import index, keyword, rag


def main() -> int:
    questions_path = ROOT / "eval" / "questions.json"
    if not questions_path.exists():
        print("Створіть eval/questions.json з набору питань")
        return 1
    idx = index.load()
    kw = keyword.build(idx.chunks)
    rows = json.loads(questions_path.read_text(encoding="utf-8"))["питання"]

    report = []
    for item in rows:
        result = rag.answer(item["питання"], idx, kw,
                            filters=item.get("filters") or None)
        context = "\n\n".join(hit.chunk.text for hit in result.retrieved)
        context_sources = [hit.chunk.source for hit in result.retrieved]
        expected_sources = item["очікувані_документи"]
        retrieval_ok = all(source in context_sources for source in expected_sources)
        report.append({
            "питання": item["питання"],
            "вид": item.get("вид", ""),
            "очікується_відповідь": item["очікується_відповідь"],
            "очікувані_документи": expected_sources,
            "факти": item["очікувана_відповідь"],
            "document_in_context": retrieval_ok,
            "context_sources": context_sources,
            "found": result.found,
            "answer": result.text,
            "sources": [s.chunk.source for s in result.sources],
            "elapsed": result.elapsed,
            "usage": result.usage,
            "context": context,
        })

    output = ROOT / "eval" / "results.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    in_context = sum(r["document_in_context"] for r in report)
    false_positive = sum(r["found"] and not r["очікується_відповідь"] for r in report)
    false_negative = sum((not r["found"] ) and r["очікується_відповідь"] for r in report)
    print(f"Питань: {len(report)}")
    print(f"Очікуваний документ у контексті: {in_context}/{len(report)}")
    print(f"Відповідь там, де мала бути відмова: {false_positive}")
    print(f"Відмова там, де мала бути відповідь: {false_negative}")
    print(f"Повний звіт: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
