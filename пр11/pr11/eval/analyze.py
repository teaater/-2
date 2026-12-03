"""Аналіз журналу: повільні, невдалі й повторні виклики, витрати, кеш.

Запуск із папки pr11:

    python eval/analyze.py                       # logs/app.jsonl, усі розділи
    python eval/analyze.py logs/app.jsonl --since 2026-10-23 --section slow

Читання файлу, відбір за датою і допоміжні функції готові. Розділи
звіту — заготовки: поля, за якими вони працюють, — ваші, бо назви
подій і полів ви обрали, коли писали записи в шлюзі й фонових задачах.
`summary` працює на будь-якому журналі й показує, що в ньому взагалі є.

Орієнтир для кожного розділу — питання, на яке він відповідає; воно в
докстрінгу. Відповідь — числа й кілька рядків журналу, а не переказ.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(path: Path, since: str | None = None) -> list[dict]:
    """Прочитати JSON lines. Рядки, які не розбираються, рахуються й
    пропускаються; `since` — дата або час у форматі ISO, від якого брати
    записи (порівнюється з полем `ts` як рядок)."""
    records: list[dict] = []
    broken = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                broken += 1
                continue
            if since and str(record.get("ts", "")) < since:
                continue
            records.append(record)
    if broken:
        print(f"(пропущено рядків, що не розбираються: {broken})", file=sys.stderr)
    return records


def percentile(values: list[float], p: float) -> float | None:
    """p-й процентиль (0 ≤ p ≤ 1) за найближчим рангом; `None` для
    порожнього списку."""
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[index]


def group(records: list[dict], key: str) -> dict:
    """Згрупувати записи за значенням поля."""
    groups: dict = defaultdict(list)
    for record in records:
        groups[record.get(key)].append(record)
    return groups


def summary(records: list[dict]) -> None:
    """Що взагалі є в журналі: скільки записів, за який час, яких подій і
    рівнів скільки. Працює на будь-якому журналі."""
    if not records:
        print("записів немає")
        return
    stamps = [r.get("ts", "") for r in records]
    print(f"записів: {len(records)}; від {min(stamps)} до {max(stamps)}")
    print("рівні:", dict(Counter(r.get("level") for r in records)))
    print("події:")
    for event, count in Counter(r.get("event") for r in records).most_common():
        print(f"  {count:>6}  {event}")


def slow(records: list[dict]) -> None:
    """Які виклики найповільніші й що таке «повільно» в цих числах?

    Розподіл тривалості звертань до провайдера (медіана, p95, максимум),
    а не середнє; десятка найдовших із ідентифікаторами, провайдером,
    моделлю, спробою; де пройшов час — у черзі, до першого фрагмента чи
    в генерації; розріз за провайдером і годиною.
    """
    attempts = [r for r in records if r.get("event") == "llm.attempt"]
    durations = [float(r["duration_ms"]) / 1000 for r in attempts if isinstance(r.get("duration_ms"), (int, float))]
    print(f"спроб: {len(attempts)}; медіана {percentile(durations, .5) and round(percentile(durations, .5), 3)} с; "
          f"p95 {percentile(durations, .95) and round(percentile(durations, .95), 3)} с; "
          f"максимум {round(max(durations), 3) if durations else None} с")
    print("де пройшов час:")
    ttft = [float(r["ttft_ms"])/1000 for r in attempts if isinstance(r.get("ttft_ms"), (int, float))]
    queue = [float(r["queue_wait_ms"])/1000 for r in attempts if isinstance(r.get("queue_wait_ms"), (int, float))]
    print(f"  черга p50/p95: {percentile(queue,.5)} / {percentile(queue,.95)} с"
          f"; до першого фрагмента p50/p95: {percentile(ttft,.5)} / {percentile(ttft,.95)} с")
    longest = sorted(attempts, key=lambda r: float(r.get("duration_ms") or 0), reverse=True)[:10]
    for r in longest:
        print(f"  {r.get('duration_ms',0)/1000:.3f} с request={r.get('request_id')} "
              f"draft={r.get('draft_id')} provider={r.get('provider')} model={r.get('model')} "
              f"attempt={r.get('attempt')} ttft_ms={r.get('ttft_ms')} queue_ms={r.get('queue_wait_ms')}")


def failed(records: list[dict]) -> None:
    """Що й чому не вдалося?

    Невдалі спроби за видом збою; остаточні збої чернеток; частка
    чернеток із невдалою першою спробою, які все ж завершилися успіхом
    (чи окупилися повтори); вартість спроб, які нічого не дали.
    """
    attempts = [r for r in records if r.get("event") == "llm.attempt"]
    failures = [r for r in attempts if r.get("status") == "error"]
    kinds = Counter(r.get("failure_kind") or "unknown" for r in failures)
    print("невдалі спроби за видом:", dict(kinds))
    final = [r for r in records if r.get("event") == "draft.failed"]
    print(f"остаточних збоїв чернеток: {len(final)}")
    first_retry_success = set()
    for r in attempts:
        if r.get("status") == "success" and r.get("attempt", 0) > 1:
            first_retry_success.add(r.get("draft_id"))
    print(f"чернеток, врятованих повтором: {len(first_retry_success)}")
    failed_cost = sum(float(r.get("cost") or 0) for r in failures)
    print(f"вартість невдалих спроб: {failed_cost:.6f} $")


def repeated(records: list[dict]) -> None:
    """Що ми робили двічі?

    Той самий ключ кешу кілька разів за короткий час (кандидати на кеш
    і питання «чому»); чернетки з кількома спробами (повтори шлюзу);
    клієнти з серіями замовлень за хвилину.
    """
    cache_events = [r for r in records if r.get("event") in ("llm.attempt",)]
    keys = Counter(r.get("cache_key") for r in cache_events if r.get("cache_key"))
    print("повторні ключі кешу:", [(k[:12], v) for k,v in keys.most_common(10)])
    attempts = [r for r in records if r.get("event") == "llm.attempt"]
    by_draft = defaultdict(list)
    for r in attempts:
        if r.get("draft_id"): by_draft[r["draft_id"]].append(r)
    multi = {d: rs for d, rs in by_draft.items() if len(rs) > 1}
    print(f"чернетки з кількома спробами: {len(multi)}")
    for draft, rs in list(multi.items())[:10]:
        print(f"  {draft}: спроби {[r.get('attempt') for r in rs]}, види {[r.get('failure_kind') for r in rs]}")
    clients = Counter(r.get("client") for r in records if r.get("event") == "draft.created")
    print("серії за клієнтом:", dict(clients))


def spend(records: list[dict]) -> None:
    """Скільки це коштувало?

    Вартість і токени за день, за модель, за клієнта; середня вартість
    чернетки; частка вартості, яка припала на спроби зі збоєм і на
    запасний варіант; скільки записів без вартості або з оцінкою.
    """
    attempts = [r for r in records if r.get("event") == "llm.attempt"]
    by_day = defaultdict(float)
    by_model = defaultdict(float)
    by_client = defaultdict(float)
    failed_cost = 0.0
    fallback_cost = 0.0
    estimate_count = 0
    no_cost = 0
    for r in attempts:
        cost = r.get("cost")
        if not isinstance(cost, (int,float)):
            no_cost += 1
            continue
        day = str(r.get("ts",""))[:10]
        by_day[day] += float(cost)
        by_model[r.get("model") or "unknown"] += float(cost)
        by_client[r.get("client") or "unknown"] += float(cost)
        if r.get("cost_estimated"): estimate_count += 1
        if r.get("status") == "error": failed_cost += float(cost)
        if r.get("fallback"): fallback_cost += float(cost)
    print("витрати за день:", {d: round(v,6) for d,v in by_day.items()})
    print("витрати за модель:", {m: round(v,6) for m,v in by_model.items()})
    print("витрати за клієнта:", {c: round(v,6) for c,v in by_client.items()})
    drafts = [r for r in records if r.get("event") == "draft.done"]
    total = sum(float(r.get("cost") or 0) for r in drafts)
    print(f"чернеток {len(drafts)}; середня вартість: {total/len(drafts) if drafts else 0:.6f} $")
    print(f"вартість невдалих спроб: {failed_cost:.6f} $; запасного варіанта: {fallback_cost:.6f} $")
    print(f"оцінок: {estimate_count}; записів без вартості: {no_cost}")


def cache_report(records: list[dict]) -> None:
    """Що дав кеш?

    Влучання, промахи, обходи (`fresh`) і частка влучань; скільки
    звертань до провайдера й грошей заощаджено; які звернення
    повторювалися найчастіше.
    """
    attempts = [r for r in records if r.get("event") == "llm.attempt"]
    hits = sum(1 for r in attempts if r.get("cached"))
    misses = sum(1 for r in attempts if r.get("status") == "success" and not r.get("cached"))
    bypasses = sum(1 for r in records if r.get("event") == "draft.created" and r.get("fresh"))
    total = hits + misses
    share = f"{hits/total:.1%}" if total else "0%"
    print(f"влучань: {hits}; промахів: {misses}; обходів fresh: {bypasses}; частка влучань: {share}")
    provider_calls = sum(1 for r in attempts if not r.get("cached") and r.get("status") in ("success","error"))
    provider_cost = sum(float(r.get("cost") or 0) for r in attempts if r.get("status") == "success")
    print(f"платних звертань до провайдера в журналі: {provider_calls}; "
          f"вартість успішних звертань: {provider_cost:.6f} $")


SECTIONS = {
    "summary": summary,
    "slow": slow,
    "failed": failed,
    "repeated": repeated,
    "spend": spend,
    "cache": cache_report,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", nargs="?", default="logs/app.jsonl")
    parser.add_argument("--since", help="брати записи від цієї дати/часу (ISO), наприклад 2026-10-23")
    parser.add_argument("--section", choices=["all", *SECTIONS], default="all")
    args = parser.parse_args()

    path = Path(args.log)
    if not path.exists():
        print(f"журналу немає: {path}", file=sys.stderr)
        return 1
    records = load(path, args.since)

    names = list(SECTIONS) if args.section == "all" else [args.section]
    for name in names:
        print(f"\n=== {name}")
        try:
            SECTIONS[name](records)
        except NotImplementedError as exc:
            print(f"(заготовка: {exc})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
