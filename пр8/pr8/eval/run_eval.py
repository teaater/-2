import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import assistant
from shop import service


def main() -> int:
    parser = argparse.ArgumentParser(description="Прогнати eval-набір помічника ПР8")
    parser.add_argument("--failure-rate", type=float, default=0.0)
    parser.add_argument("--output", default="eval/results.json")
    args = parser.parse_args()

    os.environ["SHOP_FAILURE_RATE"] = str(args.failure_rate)
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    results = []
    for item in questions:
        service.reset()
        try:
            answer = assistant.answer(item["question"], item["customer"])
            row = {"id": item["id"], "kind": item["kind"], "question": item["question"],
                   "expected": item["expect"], "expected_tools": item["expect_tools"],
                   "answer": asdict(answer)}
        except Exception as exc:
            row = {"id": item["id"], "kind": item["kind"], "question": item["question"],
                   "expected": item["expect"], "expected_tools": item["expect_tools"],
                   "error": {"type": type(exc).__name__, "message": str(exc)}}
        results.append(row)

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Записано {len(results)} результатів: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
