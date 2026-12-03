"""Конвеєр відповіді за базою знань: від питання до відповіді з джерелами.

Це єдине місце, яке знає всі кроки послідовно: знайти фрагменти
(`retrieval.retrieve`), зібрати з них контекст (`retrieval.build_context`),
спитати модель (`llm.ask`), перевірити те, що вона повернула, і скласти
результат для веб-рівня. Модулі-учасники одне про одного не знають:
пошук не знає про модель, модель — про індекс, веб-рівень — ні про що з
цього.

Функція `answer` — заготовка. Порядок кроків очевидний; рішення — ні:

* що робити, коли пошук не повернув нічого придатного: не викликати
  модель і відповісти наперед заданим текстом, чи викликати все одно —
  і чому;
* чи довіряти полю «відповідь знайдено», яке заповнила сама модель, і
  чим його перевірити: наприклад, чи існують названі нею номери джерел
  серед показаних, чи не порожній їх перелік;
* що показувати як джерела: лише ті фрагменти, на які модель послалася,
  чи всі, які їй показали;
* що потрапляє в `retrieved` — те, що бачила модель, — і чи віддавати
  це користувачеві чи лише вам для налагодження;
* що рахувати окремо: час пошуку і час генерації — це різні витрати, і
  на сторінці вони показуються окремо.
"""

from dataclasses import dataclass, field

from .index import Hit, SearchIndex
from .keyword import KeywordIndex
import time

from .retrieval import Source, retrieve, build_context
from . import llm


@dataclass
class Answer:
    """Результат конвеєра — те, з чим працює веб-рівень.

    `text` — відповідь для клієнта. `found` — чи відповідь спирається на
    базу знань (після вашої перевірки, а не зі слів моделі). `sources` —
    джерела, які показуються під відповіддю. `retrieved` — фрагменти,
    які бачила модель, для налагодження: за ними видно, чия це помилка —
    пошуку чи генерації. `elapsed` — час за етапами, наприклад
    `{"retrieval": 0.04, "generation": 1.9}`. `usage` — токени запиту й
    відповіді, якщо модель викликалась.
    """

    text: str
    found: bool
    sources: list[Source] = field(default_factory=list)
    retrieved: list[Hit] = field(default_factory=list)
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


def answer(question: str, index: SearchIndex,
           keyword_index: KeywordIndex | None,
           filters: dict | None = None) -> Answer:
    """Повний пошук → контекст → генерація → перевірка посилань."""
    started = time.perf_counter()
    hits = retrieve(question, index, keyword_index, filters)
    elapsed_retrieval = time.perf_counter() - started

    if not hits:
        text = "У базі знань не знайдено інформації, достатньої для відповіді на це питання."
        return Answer(text=text, found=False, sources=[], retrieved=[], elapsed={"retrieval": elapsed_retrieval,
                                                                              "generation": 0.0}, usage=None)

    context, context_sources = build_context(hits)
    if not context_sources:
        text = "У базі знань не знайдено фрагментів, достатніх для відповіді на це питання."
        return Answer(text=text, found=False, sources=[], retrieved=hits,
                      elapsed={"retrieval": elapsed_retrieval, "generation": 0.0})

    generation = llm.ask(question, context)
    parsed = generation["parsed"]
    valid_refs = {source.ref for source in context_sources}
    refs = [ref for ref in parsed.get("source_refs", []) if ref in valid_refs]
    refs = list(dict.fromkeys(refs))

    found = bool(parsed["found"] and refs)
    text = parsed["text"]
    if parsed["found"] and not refs:
        text = "У базі знань неможливо підтвердити цю відповідь, тому я не наводжу неперевірене твердження."

    sources = [source for source in context_sources if source.ref in refs] if found else []
    return Answer(text=text, found=found, sources=sources,
                  retrieved=[Hit(source.chunk, source.score) for source in context_sources],
                  model=generation["model"],
                  elapsed={"retrieval": elapsed_retrieval,
                           "generation": generation["elapsed"]},
                  usage=generation["usage"])
