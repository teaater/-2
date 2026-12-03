import argparse
import json
import sys
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.extraction import process


def normalize(value, path=""):
    if value is None:
        return None
    field = path.rsplit(".", 1)[-1]
    if field == "iban":
        return "".join(str(value).split()).upper()
    if field in {"price", "amount", "total_without_vat", "vat", "total"}:
        text = str(value).replace(" ", "").replace("\u00a0", "").replace("\u202f", "")
        if "," in text and "." in text:
            decimal_separator = "," if text.rfind(",") > text.rfind(".") else "."
            thousands_separator = "." if decimal_separator == "," else ","
            text = text.replace(thousands_separator, "")
            if decimal_separator == ",":
                text = text.replace(",", ".")
        elif "," in text:
            text = text.replace(",", ".")
        try:
            return f"{Decimal(text):.2f}"
        except (InvalidOperation, ValueError):
            return text
    if field == "quantity":
        try:
            return format(Decimal(str(value)).normalize(), "f")
        except (InvalidOperation, ValueError):
            return value
    if isinstance(value, str):
        text = " ".join(value.strip().split()).replace("\u00a0", " ")
        text = text.replace("'", "").replace("’", "").replace("ʼ", "").replace("`", "")
        return text
    if isinstance(value, (int, float)):
        return str(value)
    return value


def flatten(obj, prefix=""):
    out = {}
    for key, value in (obj or {}).items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.update(flatten(value, path))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                if isinstance(item, dict):
                    out.update(flatten(item, f"{path}.{index}"))
                else:
                    out[f"{path}.{index}"] = normalize(item, f"{path}.{index}")
        else:
            out[path] = normalize(value, path)
    return out


def classify(expected, actual, path=""):
    if expected is None:
        return "вигадка" if actual is not None else "правильно"
    if actual is None:
        return "пропуск"
    return "правильно" if normalize(expected, path) == normalize(actual, path) else "помилка"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", type=Path, default=ROOT / "eval" / "results.json")
    args = parser.parse_args()

    expected = json.loads((ROOT / "samples" / "expected.json").read_text(encoding="utf-8"))
    records = []
    for rel, meta in expected.items():
        path = ROOT / "samples" / rel
        if not path.exists():
            continue
        try:
            result = process(path.read_bytes())
            document = result.document or {}
            statuses = {}
            actual_flat = flatten(document)
            expected_flat = flatten(meta["fields"])
            for field in sorted(set(expected_flat) | set(actual_flat)):
                status = classify(expected_flat.get(field), actual_flat.get(field), field)
                statuses[field] = status
            bad_fields = [field for field, status in statuses.items() if status in ("помилка", "вигадка")]
            caught = []
            uncaught = []
            for field in bad_fields:
                if any(issue.field == field or issue.field.startswith(field) or field.startswith(issue.field) for issue in result.issues):
                    caught.append(field)
                else:
                    uncaught.append(field)
            quiet = uncaught if result.decision == "auto" else []
            actual_checks = {issue.rule for issue in result.issues}
            expected_checks = set(meta.get("expected_checks", []))
            records.append({
                "file": rel,
                "variant": meta["variant"],
                "statuses": statuses,
                "critical_statuses": {
                    field: statuses[field]
                    for field in ("supplier.iban", "supplier.code", "buyer.code", "total")
                    if field in statuses
                },
                "decision": result.decision,
                "expected_decision": meta["expected_decision"],
                "rules": [{"field": i.field, "rule": i.rule, "severity": i.severity, "message": i.message} for i in result.issues],
                "expected_checks": sorted(expected_checks),
                "missing_expected_checks": sorted(expected_checks - actual_checks),
                "unexpected_checks": sorted(actual_checks - expected_checks),
                "caught_fields": caught,
                "uncaught_fields": uncaught,
                "quiet_fields": quiet,
                "usage": result.usage,
                "elapsed": result.elapsed,
                "raw_response": result.raw_response,
            })
        except Exception as exc:
            records.append({"file": rel, "variant": meta["variant"], "error": f"{type(exc).__name__}: {exc}"})

    summary = {}
    for variant in sorted(set(r["variant"] for r in records)):
        rows = [r for r in records if r["variant"] == variant and "statuses" in r]
        counts = {name: sum(status == name for r in rows for status in r["statuses"].values()) for name in ("правильно", "помилка", "пропуск", "вигадка")}
        critical_counts = {
            name: sum(status == name for r in rows for status in r["critical_statuses"].values())
            for name in ("правильно", "помилка", "пропуск", "вигадка")
        }
        decisions = {}
        for r in rows:
            expected_decision = r["expected_decision"]
            actual_decision = r["decision"]
            decisions.setdefault(expected_decision, {}).setdefault(actual_decision, 0)
            decisions[expected_decision][actual_decision] += 1
        summary[variant] = {
            "files": len(rows),
            **counts,
            "critical_fields": critical_counts,
            "caught_fields": sum(len(r["caught_fields"] ) for r in rows),
            "uncaught_fields": sum(len(r["uncaught_fields"]) for r in rows),
            "quiet_fields": sum(len(r["quiet_fields"] ) for r in rows),
            "missing_expected_checks": sum(len(r["missing_expected_checks"]) for r in rows),
            "unexpected_checks": sum(len(r["unexpected_checks"]) for r in rows),
            "decision_matches": sum(r["decision"] == r["expected_decision"] for r in rows),
            "decision_matrix": decisions,
            "prompt_tokens": sum((r["usage"] or {}).get("prompt_tokens") or 0 for r in rows),
            "execution_errors": sum("error" in r for r in records if r["variant"] == variant),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
