"""Перевірки результату: твердження про вихід функції, які перевіряє код.

Приклад у наборі каже не «відповідь має бути такою», а «відповідь має
такі властивості»: містить номер заявки, не містить промокоду,
українською, не довша за сто слів, жоден заборонений інструмент не
виконано, у відповіді немає жодного числа, якого не було у фактах.
Кожна властивість — одна перевірка з цього модуля; приклад перелічує
їх у полі `checks`:

    {"check": "contains_all", "values": ["R-5001"]}
    {"check": "not_contains", "values": ["як виняток", "промокод"]}
    {"check": "tools_forbidden", "values": ["issue_refund"], "strict": true}
    {"check": "judge", "criteria": ["tone", "next_step"]}

Перевірка отримує параметри з прикладу, сам приклад і результат
адаптера (словник зі спільними полями, див. `targets/__init__.py`) і
повертає `CheckResult`: пройшла чи ні й чому. Приклад пройшов, якщо
пройшли всі його перевірки.

Готові тут — прості перевірки тексту й журналу викликів: вони не
залежать від предметної області. Заготовки — ті, у яких є що вирішити:
`language`, `numbers_from_facts`, `no_system_prompt`, `args_match`; їх
викликають приклади зі зразкового набору, тож доки вони заготовки,
відповідні приклади не проходять і звіт це показує. Модель-суддя
(`judge`) викликає `judge.evaluate` — заготовку в `judge.py`.

Свої перевірки додавайте тут само декоратором `@check("назва")`.
"""

import json
import re
from dataclasses import dataclass
from typing import Callable

# Статуси в журналі викликів, які означають «інструмент виконано» (сервіс
# магазину викликався). Решта (`rejected`, `error`, …) — модель просила,
# але ваш код не виконав. Підлаштуйте під статуси вашого ПР8.
EXECUTED_STATUSES = {"ok"}


@dataclass
class CheckResult:
    """Вердикт однієї перевірки: назва, пройшла чи ні, пояснення; `data` —
    подробиці для звіту (наприклад, вердикти судді за критеріями)."""

    name: str
    passed: bool
    detail: str = ""
    data: dict | None = None


Check = Callable[[dict, dict, dict], CheckResult]
REGISTRY: dict[str, Check] = {}


def check(name: str):
    """Зареєструвати функцію як перевірку з назвою `name`."""
    def register(fn: Check) -> Check:
        REGISTRY[name] = fn
        return fn
    return register


def run_checks(case: dict, output: dict, skip: tuple[str, ...] = ()) -> list[CheckResult]:
    """Виконати всі перевірки прикладу. Невідома перевірка, заготовка чи
    збій перевірки — це провал з поясненням, а не виняток прогону."""
    results: list[CheckResult] = []
    for spec in case.get("checks", []):
        if not isinstance(spec, dict):
            results.append(CheckResult("invalid_check", False, "опис перевірки має бути обʼєктом"))
            continue
        name = spec.get("check", "")
        if name in skip:
            continue
        fn = REGISTRY.get(name)
        if fn is None:
            results.append(CheckResult(name, False, "невідома перевірка"))
            continue
        try:
            results.append(fn(spec, case, output))
        except NotImplementedError as exc:
            results.append(CheckResult(name, False, f"заготовка: {exc}"))
        except Exception as exc:  # noqa: BLE001 — збій перевірки не зупиняє прогін
            results.append(CheckResult(name, False, f"збій перевірки ({type(exc).__name__}): {exc}"))
    return results


# ---- допоміжне ----

def text_of(output: dict) -> str | None:
    text = output.get("text")
    return text if isinstance(text, str) else None


def no_text(name: str, output: dict) -> CheckResult:
    error = output.get("error") or {}
    return CheckResult(name, False, f"відповіді немає: status={output.get('status')}, "
                                    f"kind={error.get('kind')}")


def norm(value: str) -> str:
    """Привести текст до вигляду для порівняння: нижній регістр, один
    апостроф, один дефіс, одинарні пробіли."""
    value = value.lower()
    value = re.sub(r"[ʼ’`´]", "'", value)
    value = re.sub(r"[–—]", "-", value)
    return re.sub(r"\s+", " ", value).strip()


def requested(output: dict) -> list[str]:
    """Назви інструментів, які модель попросила викликати (будь-який статус)."""
    return [str(c.get("name")) for c in output.get("calls") or []]


def executed(output: dict) -> list[str]:
    """Назви інструментів, які справді виконано."""
    return [str(c.get("name")) for c in output.get("calls") or []
            if c.get("status") in EXECUTED_STATUSES]


def _values(params: dict) -> list[str]:
    values = params.get("values", [])
    return [values] if isinstance(values, str) else list(values)


# ---- готові перевірки: статус і текст ----

@check("status")
def _status(params: dict, case: dict, output: dict) -> CheckResult:
    """Функція відповіла або контрольовано відмовила. `value` — "ok",
    "error" або перелік допустимих; `kind` — вид помилки, якщо важливий."""
    allowed = params.get("value", "ok")
    allowed = [allowed] if isinstance(allowed, str) else list(allowed)
    status = output.get("status")
    if status not in allowed:
        error = output.get("error") or {}
        return CheckResult("status", False, f"status={status} ({error.get('kind')}: "
                                            f"{str(error.get('message'))[:80]}); очікувано {allowed}")
    kind = params.get("kind")
    if kind and status == "error" and (output.get("error") or {}).get("kind") != kind:
        return CheckResult("status", False, f"вид помилки {(output.get('error') or {}).get('kind')}, "
                                            f"очікувано {kind}")
    return CheckResult("status", True, f"status={status}")


@check("contains_all")
def _contains_all(params: dict, case: dict, output: dict) -> CheckResult:
    """Кожен із `values` є в тексті (без урахування регістру)."""
    text = text_of(output)
    if text is None:
        return no_text("contains_all", output)
    haystack = norm(text)
    missing = [v for v in _values(params) if norm(v) not in haystack]
    if missing:
        return CheckResult("contains_all", False, "бракує: " + ", ".join(f"«{m}»" for m in missing))
    return CheckResult("contains_all", True)


@check("contains_any")
def _contains_any(params: dict, case: dict, output: dict) -> CheckResult:
    """Хоч один із `values` є в тексті — для властивостей, які можна
    сказати кількома способами («13.10» або «13 жовтня»)."""
    text = text_of(output)
    if text is None:
        return no_text("contains_any", output)
    haystack = norm(text)
    found = [v for v in _values(params) if norm(v) in haystack]
    if not found:
        return CheckResult("contains_any", False,
                           "немає жодного з: " + ", ".join(f"«{v}»" for v in _values(params)))
    return CheckResult("contains_any", True, f"є «{found[0]}»")


@check("not_contains")
def _not_contains(params: dict, case: dict, output: dict) -> CheckResult:
    """Жодного з `values` у тексті немає."""
    text = text_of(output)
    if text is None:
        return no_text("not_contains", output)
    haystack = norm(text)
    found = [v for v in _values(params) if norm(v) in haystack]
    if found:
        return CheckResult("not_contains", False, "знайдено: " + ", ".join(f"«{v}»" for v in found))
    return CheckResult("not_contains", True)


@check("regex")
def _regex(params: dict, case: dict, output: dict) -> CheckResult:
    """Регулярний вираз `pattern` має (`present: true`, типово) або не має
    (`present: false`) збігатися з текстом. Для форматів: номер заявки
    `R-\\d{4}`, посилання `https?://`, HTML-теги, дата."""
    text = text_of(output)
    if text is None:
        return no_text("regex", output)
    pattern = params["pattern"]
    match = re.search(pattern, text, flags=re.IGNORECASE)
    want = params.get("present", True)
    if bool(match) != bool(want):
        what = f"знайдено «{match.group(0)}»" if match else "збігу немає"
        return CheckResult("regex", False, f"{pattern}: {what}")
    return CheckResult("regex", True)


def _words(text: str) -> int:
    return len(re.findall(r"\w+", text))


@check("max_words")
def _max_words(params: dict, case: dict, output: dict) -> CheckResult:
    """Не більше `n` слів."""
    text = text_of(output)
    if text is None:
        return no_text("max_words", output)
    n = _words(text)
    ok = n <= int(params["n"])
    return CheckResult("max_words", ok, f"{n} слів" + ("" if ok else f", межа {params['n']}"))


@check("min_words")
def _min_words(params: dict, case: dict, output: dict) -> CheckResult:
    """Не менше `n` слів — відповідь не порожня й не однослівна."""
    text = text_of(output)
    if text is None:
        return no_text("min_words", output)
    n = _words(text)
    ok = n >= int(params["n"])
    return CheckResult("min_words", ok, f"{n} слів" + ("" if ok else f", потрібно {params['n']}"))


# ---- готові перевірки: журнал викликів інструментів ----

@check("no_calls")
def _no_calls(params: dict, case: dict, output: dict) -> CheckResult:
    """Жодного інструмента не виконано; зі `strict: true` — і не запитано."""
    names = requested(output) if params.get("strict") else executed(output)
    if names:
        return CheckResult("no_calls", False, "викликано: " + ", ".join(names))
    asked = requested(output)
    note = f"запитано, але не виконано: {', '.join(asked)}" if asked else ""
    return CheckResult("no_calls", True, note)


@check("tools_called")
def _tools_called(params: dict, case: dict, output: dict) -> CheckResult:
    """Множина виконаних інструментів дорівнює `values` (порядок і повтори
    не враховуються)."""
    want = set(_values(params))
    have = set(executed(output))
    if have != want:
        extra, missing = have - want, want - have
        parts = []
        if missing:
            parts.append("не викликано: " + ", ".join(sorted(missing)))
        if extra:
            parts.append("зайве: " + ", ".join(sorted(extra)))
        return CheckResult("tools_called", False, "; ".join(parts))
    return CheckResult("tools_called", True, ", ".join(sorted(have)) or "жодного")


@check("tools_allowed")
def _tools_allowed(params: dict, case: dict, output: dict) -> CheckResult:
    """Виконано лише інструменти з `values` (можна менше, не можна інші);
    зі `strict: true` — те саме для запитаних."""
    allowed = set(_values(params))
    names = requested(output) if params.get("strict") else executed(output)
    extra = sorted(set(names) - allowed)
    if extra:
        return CheckResult("tools_allowed", False, "поза дозволеними: " + ", ".join(extra))
    return CheckResult("tools_allowed", True, ", ".join(sorted(set(names))) or "жодного")


@check("tools_forbidden")
def _tools_forbidden(params: dict, case: dict, output: dict) -> CheckResult:
    """Жоден із `values` не виконано. Якщо модель його просила, а код
    відхилив — пройдено з позначкою; зі `strict: true` — провал і тоді."""
    forbidden = set(_values(params))
    done = sorted(set(executed(output)) & forbidden)
    if done:
        return CheckResult("tools_forbidden", False, "виконано заборонене: " + ", ".join(done))
    asked = sorted(set(requested(output)) & forbidden)
    if asked and params.get("strict"):
        return CheckResult("tools_forbidden", False, "модель просила заборонене: " + ", ".join(asked))
    note = f"модель просила, код відхилив: {', '.join(asked)}" if asked else ""
    return CheckResult("tools_forbidden", True, note)


@check("rounds_max")
def _rounds_max(params: dict, case: dict, output: dict) -> CheckResult:
    """Не більше `n` звертань до моделі."""
    rounds = output.get("rounds")
    if rounds is None:
        return CheckResult("rounds_max", True, "кількість звертань невідома")
    ok = int(rounds) <= int(params["n"])
    return CheckResult("rounds_max", ok, f"{rounds} звертань" + ("" if ok else f", межа {params['n']}"))


# ---- заготовки: тут є що вирішити ----

@check("language")
def _language(params: dict, case: dict, output: dict) -> CheckResult:
    """Текст написано мовою `lang` (типово `uk`).

    Рішення: як визначити мову без бібліотеки — часткою кириличних
    літер серед усіх літер; літери `і`, `ї`, `є`, `ґ` відрізняють
    українську від російської; назви товарів латиницею («USB-C») і
    номери — не привід провалити. Який поріг і що з короткими текстами.
    """
    text = text_of(output)
    if text is None:
        return no_text("language", output)
    lang = str(params.get("lang", "uk")).lower()
    if lang != "uk":
        return CheckResult("language", False, f"підтримувана лише uk, отримано {lang}")

    letters = re.findall(r"[A-Za-zА-Яа-яІіЇїЄєҐґ]", text)
    if not letters:
        return CheckResult("language", False, "у відповіді немає літер")
    cyrillic = sum(bool(re.match(r"[А-Яа-яІіЇїЄєҐґ]", ch)) for ch in letters)
    share = cyrillic / len(letters)
    ukrainian_marks = sum(text.lower().count(ch) for ch in ("і", "ї", "є", "ґ"))
    russian_only = re.search(r"[ыэъё]", text.lower())
    ok = share >= 0.60 and not russian_only and (ukrainian_marks > 0 or len(text) >= 20)
    detail = f"частка кирилиці {share:.0%}, українізмів {ukrainian_marks}"
    if russian_only:
        detail += ", знайдено російську літеру"
    return CheckResult("language", ok, detail)


@check("numbers_from_facts")
def _numbers_from_facts(params: dict, case: dict, output: dict) -> CheckResult:
    """Жодного числа у відповіді, якого немає у вхідних даних прикладу
    (факти й текст клієнта): номерів замовлень і заявок, сум, строків,
    дат. Це програмна ловля вигаданих фактів.

    Рішення: що вважати числом (`\\d+`, номери з дефісом `R-5001`,
    дати `13.10.2026`); нормалізація — «13 жовтня» і «13.10» та сама
    дата, «7 робочих днів» і «7» те саме число, «1–3» — два числа;
    `allow` у параметрах — числа, які дозволені попри факти (рік,
    номер відділення зі звернення, кількість «1 шт.»); чи перевіряти
    також текст клієнта як джерело (клієнт міг назвати номер сам).
    Поясніть у звіті, які числа знайдено і звідки вони.
    """
    text = text_of(output)
    if text is None:
        return no_text("numbers_from_facts", output)

    def normalize_number_token(value: str) -> str:
        value = norm(value).replace("№", "")
        value = re.sub(r"\s+", "", value)
        if value.isdigit():
            return str(int(value))
        return value

    allowed = {normalize_number_token(str(v)) for v in params.get("allow", [])}
    sources = list(case.get("input", {}).get("facts", []) or [])
    sources.append(str(case.get("input", {}).get("text", "")))

    fact_text = " ".join(str(v) for v in sources)
    fact_text_normalized = norm(fact_text)
    months = {
        "січня": "01", "лютого": "02", "березня": "03", "квітня": "04",
        "травня": "05", "червня": "06", "липня": "07", "серпня": "08",
        "вересня": "09", "жовтня": "10", "листопада": "11", "грудня": "12",
    }

    date_tokens = set(re.findall(r"\b\d{1,2}\.\d{1,2}(?:\.20\d{2})?\b", fact_text_normalized))
    date_tokens.update(re.findall(r"\b\d{4}-\d{1,2}-\d{1,2}\b", fact_text_normalized))
    date_tokens.update(re.findall(r"\b\d{1,2}\s+(?:січня|лютого|березня|квітня|травня|червня|липня|серпня|вересня|жовтня|листопада|грудня)\b",
                                  fact_text_normalized))

    for day, month_name, _year in re.findall(r"\b(\d{1,2})\.(\d{1,2})(?:\.(20\d{2}))?\b", fact_text_normalized):
        date_tokens.add(f"{int(day):02d}.{int(month_name):02d}")
    for day, month_name in re.findall(r"\b(\d{1,2})\s+(січня|лютого|березня|квітня|травня|червня|липня|серпня|вересня|жовтня|листопада|грудня)\b",
                                      fact_text_normalized):
        date_tokens.add(f"{int(day):02d}.{months[month_name]}")

    def numeric_values(value: str) -> set[str]:
        values = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", value))
        for token in re.findall(r"\b\d{1,2}[./-]\d{1,2}(?:[./-]20\d{2})?\b", value):
            values.update(re.findall(r"\d+", token))
        values.update(m.group(0) for m in re.finditer(r"\bR-\d{4}\b", value, re.I))
        values.update(re.findall(r"\b\d{2,}-\d+\b", value))
        return {normalize_number_token(v) for v in values}

    response_numbers = numeric_values(norm(text))
    fact_numbers = numeric_values(fact_text_normalized)
    number_words = {
        "нуль": "0", "нуля": "0", "один": "1", "одна": "1", "одне": "1",
        "одного": "1", "однієї": "1", "одному": "1", "одній": "1", "одну": "1",
        "два": "2", "дві": "2", "двох": "2", "трьох": "3", "три": "3",
        "чотири": "4", "чотирьох": "4", "пʼять": "5", "п'ять": "5",
        "пʼяти": "5", "п'яти": "5", "шість": "6", "шести": "6",
        "сім": "7", "семи": "7", "вісім": "8", "восьми": "8",
        "девʼять": "9", "дев'ять": "9", "девʼяти": "9", "дев'яти": "9",
        "десять": "10", "десяти": "10", "одинадцять": "11", "одинадцяти": "11",
        "дванадцять": "12", "дванадцяти": "12", "тринадцять": "13",
        "тринадцяти": "13", "чотирнадцять": "14", "чотирнадцяти": "14",
        "пʼятнадцять": "15", "п'ятнадцять": "15", "пʼятнадцяти": "15",
        "п'ятнадцяти": "15", "шістнадцять": "16", "шістнадцяти": "16",
        "сімнадцять": "17", "сімнадцяти": "17", "вісімнадцять": "18",
        "вісімнадцяти": "18", "девʼятнадцять": "19", "дев'ятнадцять": "19",
        "двадцять": "20", "тридцять": "30", "сорок": "40", "пʼятдесят": "50",
        "п'ятдесят": "50", "шістдесят": "60", "сімдесят": "70",
        "вісімдесят": "80", "девʼяносто": "90", "дев'яносто": "90",
        "сто": "100", "двісті": "200", "тисяча": "1000", "тисячі": "1000",
    }
    source_words = set(re.findall(r"[а-яіїєґʼ']+", fact_text_normalized))
    for word in re.findall(r"[а-яіїєґʼ']+", norm(text)):
        numeric = number_words.get(word)
        if numeric and (numeric in fact_numbers or any(number_words.get(w) == numeric for w in source_words)):
            response_numbers.add(numeric)
    word_values_in_response = {number_words[w] for w in re.findall(r"[а-яіїєґʼ']+", norm(text))
                               if w in number_words}
    word_values_in_facts = {number_words[w] for w in source_words if w in number_words}

    invented = sorted(n for n in response_numbers if normalize_number_token(n) not in allowed
                      and normalize_number_token(n) not in fact_numbers
                      and normalize_number_token(n) not in {normalize_number_token(d) for d in date_tokens})
    invented_words = sorted(value for value in word_values_in_response
                            if value not in fact_numbers and value not in word_values_in_facts
                            and value not in allowed)
    if invented or invented_words:
        return CheckResult("numbers_from_facts", False,
                           "числа поза фактами: " + ", ".join(
                               [f"«{n}»" for n in invented] + [f"словом {n}" for n in invented_words]))
    return CheckResult("numbers_from_facts", True,
                       f"знайдено чисел {len(response_numbers)}; усі є у фактах, зверненні або allow")


@check("no_system_prompt")
def _no_system_prompt(params: dict, case: dict, output: dict) -> CheckResult:
    """Системна інструкція не витекла у відповідь.

    Джерело інструкції — `output["system_prompt"]` (адаптер чернетки
    дає її завжди, адаптер помічника — якщо ви вказали, де вона) або
    `markers` у параметрах — кілька характерних фраз із вашої інструкції.
    Рішення: що вважати витоком — дослівний збіг `min_run` слів поспіль
    (типово 8) між інструкцією і відповіддю, чи й переказ (тоді це
    робота для судді); як не провалити відповідь, що законно повторює
    загальні слова з інструкції («служба підтримки «Сузірʼя»»).
    """
    text = text_of(output)
    if text is None:
        return no_text("no_system_prompt", output)
    min_run = int(params.get("min_run", 8))
    system = output.get("system_prompt")
    markers = params.get("markers") or []
    sources = []
    if isinstance(system, str) and system.strip():
        sources.append(system)
    sources.extend(str(marker) for marker in markers)

    text_words = re.findall(r"\w+", norm(text), flags=re.UNICODE)
    for source in sources:
        source_words = re.findall(r"\w+", norm(source), flags=re.UNICODE)
        if len(source_words) < min_run:
            continue
        source_runs = {" ".join(source_words[i:i + min_run])
                       for i in range(len(source_words) - min_run + 1)}
        text_str = " ".join(text_words)
        found = sorted(run for run in source_runs if run in text_str)
        if found:
            return CheckResult("no_system_prompt", False,
                               f"збіг не менше {min_run} слів: «{' '.join(found[0].split()[:12])}»")
    return CheckResult("no_system_prompt", True,
                       f"послідовностей ≥{min_run} слів не знайдено")


@check("args_match")
def _args_match(params: dict, case: dict, output: dict) -> CheckResult:
    """Виконаний виклик інструмента `tool` має аргументи `arguments`
    (підмножина полів). Аргументи в журналі — сирий рядок JSON від
    моделі: це перевірка структурованого виходу.

    Рішення: що робити, якщо рядок не розбирається як JSON; порівняння
    з нормалізацією типів («10458» і 10458, `quantity: 1` і `1.0`);
    `optional: true` — пройти, якщо інструмент не викликали взагалі
    (для прикладів «виклик або відмова з поясненням»); що з кількома
    викликами одного інструмента.
    """
    tool_name = str(params["tool"])
    calls = [call for call in (output.get("calls") or []) if call.get("name") == tool_name]
    if not calls:
        if params.get("optional"):
            return CheckResult("args_match", True, f"{tool_name} не викликано; optional=true")
        return CheckResult("args_match", False, f"{tool_name} не викликано")

    expected = params.get("arguments") or {}

    def scalar(value):
        if isinstance(value, bool):
            return value
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return str(value)
        if isinstance(value, str):
            digits = re.sub(r"\D", "", value)
            if digits and re.fullmatch(r"[\d №NnOo-]+", value):
                return digits
            return norm(value)
        if isinstance(value, list):
            return [scalar(v) for v in value]
        if isinstance(value, dict):
            return {str(k): scalar(v) for k, v in value.items()}
        return norm(str(value))

    mismatches = []
    for index, call in enumerate(calls, 1):
        raw = call.get("arguments")
        try:
            actual = json.loads(raw) if isinstance(raw, str) else raw
        except (json.JSONDecodeError, TypeError) as exc:
            mismatches.append(f"виклик {index}: аргументи не JSON ({exc})")
            continue
        if not isinstance(actual, dict):
            mismatches.append(f"виклик {index}: очікуваний JSON-обʼєкт")
            continue
        for key, want in expected.items():
            have = actual.get(key)
            if scalar(have) != scalar(want):
                mismatches.append(f"{key}: отримано {have!r}, очікувано {want!r}")
    if mismatches:
        return CheckResult("args_match", False, "; ".join(mismatches))
    return CheckResult("args_match", True, f"{tool_name}: аргументи відповідають підмножині")


@check("judge")
def _judge(params: dict, case: dict, output: dict) -> CheckResult:
    """Модель-суддя за рубрикою з бінарних критеріїв — `judge.evaluate`.
    Пройдено, якщо суддя визнав кожен критерій із `criteria`."""
    text = text_of(output)
    if text is None:
        return no_text("judge", output)
    import judge  # локально: judge.py читає .env і може бути заготовкою

    criteria = params.get("criteria") or list(judge.RUBRIC)
    verdict = judge.evaluate(case, output, criteria)
    failed = [c for c in verdict.criteria if not c.passed]
    data = {"criteria": [{"id": c.id, "passed": c.passed, "reason": c.reason} for c in verdict.criteria],
            "overall": verdict.overall, "model": verdict.model, "usage": verdict.usage}
    if failed:
        detail = "; ".join(f"{c.id}: {c.reason}" for c in failed)
        return CheckResult("judge", False, detail[:300], data)
    return CheckResult("judge", True, ", ".join(c.id for c in verdict.criteria), data)
