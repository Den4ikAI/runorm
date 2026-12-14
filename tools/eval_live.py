#!/usr/bin/env python3
"""Сквозной бенчмарк на ЖИВОМ тексте: прогон, авто-проверки, сводка.

Чем отличается от соседей:
  * tools/run_golden.py — 73 ручные пары, регрессия;
  * tools/eval_domains.py — 540 строк синтетики, намеренно злой;
  * ЭТО — 501 строка из реальных корпусов (tests/live/corpus.jsonl),
    отобранных по поверхностному признаку, а НЕ по тому, что нашёл наш
    детектор; метрика считается по сущностям, а не по строке целиком.

Что считается:
  1. Сущности = правки пайплайна + «остатки» (нормализуемое написание,
     которое осталось в выходе нетронутым = пропуск детектора).
  2. Вердикт по сущности берётся из ручной разметки ОШИБОК
     (tests/live/annotations.tsv): по умолчанию сущность верна, в файле
     лежат только ошибочные и спорные. Так разметка не превращается в
     сочинение 500 эталонов «как я бы прочитал».
  3. Порча — отдельная, автоматическая метрика: нетронутый текст обязан
     дойти до выхода дословно. Склейка слов, съеденное слово, потерянный
     знак препинания ловятся сравнением выхода с «ожидаемым» текстом,
     собранным из исходных кусков и строк замен.

Запуск:
    python tools/eval_live.py                      # прогон + сводка
    python tools/eval_live.py --dump runs/live.jsonl
    python tools/eval_live.py --from-dump runs/live.jsonl   # без модели
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "src")

# --------------------------------------------------------------------------
# «остатки»: что в выходе всё ещё выглядит ненормализованным
# --------------------------------------------------------------------------
RESIDUAL = [
    # порядок = приоритет: пересечения отдаются первому виду
    ("digit", re.compile(r"\d+(?:[.,:/-]\d+)*")),
    ("sign", re.compile(r"[%‰₽$€£№°]")),
    ("roman", re.compile(r"\b(?:[IVXLCM]{2,7})\b")),
    ("latin", re.compile(r"\b[A-Za-z][A-Za-z&'-]{1,}\b")),
    # сокращение с точкой: точка НЕ в конце предложения (за ней строчная
    # буква или цифра) — иначе «году.» в конце строки попадёт в остатки.
    # Одиночная ЗАГЛАВНАЯ буква исключена: это инициал («Лебедев В. С.
    # сотрудничал»), и пайплайн намеренно его не раскрывает — считать
    # это пропуском значило бы требовать от него ошибки.
    ("abbr", re.compile(r"(?:^|(?<=[\s(«\"]))(?![А-ЯЁ]\.)"
                        r"([А-Яа-яЁё]{1,6})\."
                        r"(?=\s*[а-яё\d])")),
    # кириллическая аббревиатура: вне текущей области пайплайна, считаем
    # отдельным видом, чтобы цифра не врала ни в плюс, ни в минус
    ("acronym", re.compile(r"\b[А-ЯЁ]{2,}\b")),
]


def residuals(out_text, edits):
    """Нормализуемые написания, оставшиеся в выходе вне строк замен."""
    covered = bytearray(len(out_text))
    pos = 0
    # отметить то, что пайплайн сам вписал: там цифры/латиница законны
    for after in edits:
        i = out_text.find(after, pos)
        if i >= 0:
            covered[i:i + len(after)] = b"\1" * len(after)
            pos = i + len(after)
    found = []
    for kind, rx in RESIDUAL:
        for m in rx.finditer(out_text):
            if any(covered[m.start():m.end()]):
                continue
            covered[m.start():m.end()] = b"\1" * (m.end() - m.start())
            found.append({"kind": kind, "span": m.group(), "pos": m.start()})
    found.sort(key=lambda d: d["pos"])
    return found


# --------------------------------------------------------------------------
# порча: нетронутый текст обязан дойти до выхода дословно
# --------------------------------------------------------------------------
def _loose(s):
    """Сравнение без пробелов, регистра и финальной точки.

    Пробелы и заглавная на стыке — законная работа склейки. Финальную
    точку пайплайн восстанавливает намеренно («основан в 1756 г.» ->
    «...шестом году.»), поэтому в сравнении её нет; потеря знака
    препинания всё равно ловится отдельным счётчиком ниже.
    """
    return re.sub(r"\s+", "", s).lower().rstrip(".")


PUNCT = ".,!?;:«»()—…%№"

#: Сущности, у которых точка сокращения НИКОГДА не относится к
#: следующему слову: за «см.», «м.», «кг.», «в.» (век) имя собственное
#: не идёт, поэтому заглавная после них = конец предложения, и съеденная
#: точка — порча. Для «г.», «им.», «с.», «ул.» это не так («г. Иркутск»),
#: и там отличить конец предложения нечем — такие случаи не считаем.
DOT_DECIDABLE = {"measure", "range", "scaled", "int", "money", "percent",
                 "decimal", "time", "date", "fraction", "cadj"}


def corruption(text, out_text, edits):
    """Список видов порчи для строки (пусто = порчи нет).

    edits: список (start, end, before, after) или (…, after, kind), где
    kind — etype/модуль правки, в координатах входа.
    Ожидаемый выход = куски входа между правками + after каждой правки.
    Расхождение значит, что склейка задела текст, которого не касалась
    ни одна правка: именно это для TTS дороже всего.
    """
    bad = []
    edits = [(e[0], e[1], e[2], e[3], e[4] if len(e) > 4 else "")
             for e in edits]
    exp, pos = [], 0
    for st, en, before, after, _k in sorted(edits, key=lambda e: e[0]):
        if st < pos:            # перекрытие правок — само по себе дефект
            bad.append("overlap")
            continue
        exp.append(text[pos:st])
        exp.append(after)
        pos = en
    exp.append(text[pos:])
    expected = "".join(exp)
    if _loose(expected) != _loose(out_text):
        bad.append("splice_mismatch")

    # знаки препинания: ни один не должен исчезнуть (кроме тех, что
    # стояли внутри заменённого куска — они учтены через expected).
    # Финальная точка — исключение: пайполайн её восстанавливает.
    exp_cmp = expected.rstrip()
    out_cmp = out_text.rstrip()
    if exp_cmp.endswith(".") and not out_cmp.endswith("."):
        bad.append("lost_punct:final.")
    exp_cmp, out_cmp = exp_cmp.rstrip("."), out_cmp.rstrip(".")
    for ch in PUNCT:
        if exp_cmp.count(ch) > out_cmp.count(ch):
            bad.append(f"lost_punct:{ch}")

    # Точка сокращения, которая была и точкой конца предложения:
    # «длина тела 112 см. Имеют промысловое значение» -> раскрытие съело
    # точку, синтез потерял паузу и падение тона. Пайплайн возвращает её
    # только в самом конце текста; середина строки — порча.
    for st, en, before, after, kind in edits:
        if (kind in DOT_DECIDABLE or "century" in kind) \
                and before.rstrip().endswith(".") \
                and not after.rstrip().endswith(".") \
                and text[en:].strip() \
                and re.match(r"\s+[А-ЯЁA-Z]", text[en:]):
            bad.append("lost_sentence_dot:" + before)

    # склейка слов на стыке замены
    for m in re.finditer(r"[А-Яа-яЁё]{25,}", out_text):
        bad.append("long_token:" + m.group()[:30])

    # слово входа пропало (не внутри правки)
    taken = bytearray(len(text))
    for st, en, _b, _a, _k in edits:
        taken[st:en] = b"\1" * (en - st)
    out_words = set(re.findall(r"[А-Яа-яЁё]+", out_text.lower()))
    for m in re.finditer(r"[А-Яа-яЁё]{3,}", text):
        if any(taken[m.start():m.end()]):
            continue
        if m.group().lower() not in out_words:
            bad.append("lost_word:" + m.group())
    return bad


# --------------------------------------------------------------------------
# прогон
# --------------------------------------------------------------------------
def etypes(text):
    """Типы сущностей от детектора: (start, end) -> etype."""
    from runorm.detector import detect       # noqa: E402
    return {(e.start, e.end): e.etype for e in detect(text)}


def run(corpus, dump, root=".", ml=True, limit=None):
    from runorm.pipeline import RUNorm        # noqa: E402

    rn = RUNorm(root, ml=ml)
    rows = [json.loads(l) for l in open(corpus, encoding="utf-8")]
    if limit:
        rows = rows[:limit]
    out_rows = []
    for i, r in enumerate(rows, 1):
        res = rn.norm(r["text"])
        edits = [(e.start, e.end, e.before, e.after, e.module)
                 for e in res.edits]
        et = etypes(r["text"])
        rec = dict(r)
        rec["out"] = res.text
        rec["edits"] = [{"before": b, "after": a, "module": m,
                         "start": s, "end": e,
                         "etype": et.get((s, e), "")}
                        for s, e, b, a, m in edits]
        rec["residual"] = residuals(res.text, [a for _s, _e, _b, a, _m
                                               in edits])
        rec["corruption"] = corruption(
            r["text"], res.text,
            [(s, e, b, a, et.get((s, e), m))
             for s, e, b, a, m in edits])
        out_rows.append(rec)
        if i % 50 == 0:
            print(f"  {i}/{len(rows)}", file=sys.stderr)
    if dump:
        Path(dump).parent.mkdir(parents=True, exist_ok=True)
        with open(dump, "w", encoding="utf-8") as f:
            for rec in out_rows:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out_rows


# --------------------------------------------------------------------------
# разметка ошибок
# --------------------------------------------------------------------------
#: виды ошибок (поле kind в annotations.tsv)
KINDS = {
    "case": "падеж",
    "gender": "род",
    "number": "число",
    "miss": "не найдено",
    "type": "неверный тип сущности",
    "lexeme": "неверная лексема/раскрытие",
    "corrupt": "порча текста",
    "partial": "раскрыто частично",
}


def load_annotations(path):
    """Файл разметки: key, verdict(err|dis|ok), kind, span, комментарий.

    span дублирует написание сущности не для красоты: ключ «id#номер»
    смещается, если пайплайн начнёт находить в строке другое число
    сущностей, и тогда разметка молча прилипнет не туда. Сверка по span
    превращает это в громкое предупреждение.
    """
    ann = {}
    if not Path(path).exists():
        return ann
    for ln in open(path, encoding="utf-8"):
        ln = ln.rstrip("\n")
        if not ln or ln.startswith("#"):
            continue
        f = ln.split("\t")
        if len(f) < 3:
            continue
        key, verdict, kind = f[0].strip(), f[1].strip(), f[2].strip()
        span = f[3] if len(f) > 3 else ""
        note = f[4] if len(f) > 4 else ""
        ann[key] = (verdict, kind, span, note)
    return ann


def entities(rec):
    """Сущности строки: правки (по позиции) + остатки. Ключ — id#номер."""
    ents = []
    for e in sorted(rec["edits"], key=lambda x: x["start"]):
        ents.append({"slot": "edit", "span": e["before"],
                     "after": e["after"], "module": e["module"],
                     "etype": e.get("etype", "")})
    for r in rec.get("residual", []):
        ents.append({"slot": "miss", "span": r["span"], "after": "",
                     "module": "residual:" + r["kind"]})
    for i, e in enumerate(ents, 1):
        e["key"] = f"{rec['id']}#{i}"
    return ents


#: тип сущности для разреза метрики: сначала etype детектора, потом модуль
ETYPE_NAME = {
    "int": "число", "scaled": "число с множителем", "signed": "число со знаком",
    "money": "деньги", "percent": "процент", "measure": "единица",
    "date_num": "дата (цифрами)", "date_word": "дата (с месяцем)",
    "year_era": "год/эра", "time": "время", "range": "диапазон",
    "decimal": "дробь (десятичная)", "fraction": "дробь",
    "adorned": "порядковое (наращение)", "roman": "римское",
    "code": "код/номер", "phone": "телефон", "version": "версия",
    "cadj": "числ.-прилагательное", "dims": "размеры", "mult_x": "кратность",
    "power": "степень", "flight": "рейс/борт", "times": "разы",
    "date": "дата", "sign": "знак+число", "season": "сезон",
    "zero_lead": "число с нулём впереди",
}
MODULE_TYPE = [
    (re.compile(r"abbr"), "сокращение"),
    (re.compile(r"latin"), "латиница"),
    (re.compile(r"roman|monarch|century"), "римское"),
    (re.compile(r"unit|measure"), "единица"),
    (re.compile(r"date"), "дата (с месяцем)"),
]


def ent_type(ent):
    if ent["slot"] == "miss":
        return "пропуск:" + ent["module"].split(":")[1]
    et = ent.get("etype") or ""
    if et in ETYPE_NAME:
        return ETYPE_NAME[et]
    for rx, name in MODULE_TYPE:
        if rx.search(ent["module"]):
            return name
    return et or "прочее"


def report(rows, ann, verbose=False):
    """Сводка. Политика вердиктов по умолчанию:

      * правка пайплайна без записи в разметке считается ВЕРНОЙ —
        размечаются только ошибки и спорное (иначе разметка вырождается
        в сочинение 500 эталонов «как бы прочитал я»);
      * остаток (нормализуемое написание, дошедшее до выхода) без записи
        считается ОШИБКОЙ «не найдено» — ложные тревоги детектора
        остатков гасятся явной записью ok;
      * кириллические аббревиатуры (США, ПДД) — вне области пайплайна,
        считаются отдельно и в основную точность не входят.
    """
    tot = Counter()
    by_type = defaultdict(Counter)
    by_source = defaultdict(Counter)
    kinds = Counter()
    examples = defaultdict(list)
    disputed = []
    stale = []
    acronyms = Counter()
    corrupt_lines = []
    line_tot = line_clean = line_clean_soft = 0

    for rec in rows:
        line_err = line_dis = 0
        for ent in entities(rec):
            if ent["module"] == "residual:acronym":
                acronyms[ent["span"]] += 1
                continue
            default = ("ok", "", "", "") if ent["slot"] == "edit" \
                else ("err", "miss", "", "")
            v, kind, span, note = ann.get(ent["key"], default)
            if span and span != ent["span"]:
                stale.append((ent["key"], span, ent["span"]))
                v, kind, note = default[0], default[1], ""
            t = ent_type(ent)
            tot[v] += 1
            by_type[t][v] += 1
            by_source[rec["source"]][v] += 1
            line_err += v == "err"
            line_dis += v == "dis"
            if v == "err":
                kinds[kind] += 1
                if len(examples[kind]) < 8:
                    examples[kind].append(
                        (rec["id"], ent["span"], ent["after"], note))
            elif v == "dis":
                disputed.append((rec["id"], ent["span"], ent["after"], note))
        if rec.get("corruption"):
            corrupt_lines.append((rec["id"], rec["corruption"]))
        line_tot += 1
        line_clean += not line_err and not line_dis
        line_clean_soft += not line_err

    n = sum(tot.values())
    ok, err, dis = tot["ok"], tot["err"], tot["dis"]
    print(f"строк: {len(rows)}   сущностей: {n}   "
          f"(+ {sum(acronyms.values())} кириллических аббревиатур вне области)")
    if n:
        print(f"верно: {ok} ({100 * ok / n:.1f}%)   "
              f"ошибок: {err} ({100 * err / n:.1f}%)   "
              f"спорно: {dis} ({100 * dis / n:.1f}%)")
        print(f"точность: строго {100 * ok / n:.1f}% / "
              f"со спорными в плюс {100 * (ok + dis) / n:.1f}%")
    # построчная метрика — её и сравнивают с eval_domains (там строка
    # целиком совпала с эталоном или нет)
    print(f"строк без ошибок: {line_clean_soft}/{line_tot} "
          f"({100 * line_clean_soft / max(1, line_tot):.1f}%), "
          f"из них совсем без спорного: {line_clean} "
          f"({100 * line_clean / max(1, line_tot):.1f}%)")
    n_corrupt = kinds.get("corrupt", 0)
    print(f"\nпорча (авто-проверка нетронутого текста): "
          f"{len(corrupt_lines)} строк из {len(rows)} "
          f"({100 * len(corrupt_lines) / max(1, len(rows)):.1f}%)")
    for rid, kk in corrupt_lines[:15]:
        print(f"  {rid}: {kk}")
    print(f"порча внутри замен (ручная разметка kind=corrupt): "
          f"{n_corrupt} сущностей "
          f"({100 * n_corrupt / max(1, n):.1f}% всех сущностей)")

    print("\nпо типам сущностей:")
    for t, c in sorted(by_type.items(), key=lambda kv: -sum(kv[1].values())):
        m = sum(c.values())
        print(f"  {t:<24} n={m:<5} верно {100 * c['ok'] / m:5.1f}%  "
              f"ошибок {c['err']:<3} спорно {c['dis']}")
    print("\nпо источникам:")
    for s, c in sorted(by_source.items()):
        m = sum(c.values())
        print(f"  {s:<8} n={m:<5} верно {100 * c['ok'] / m:5.1f}%  "
              f"ошибок {c['err']:<3} спорно {c['dis']}")
    print("\nвиды ошибок:")
    for k, c in kinds.most_common():
        print(f"  {KINDS.get(k, k):<26} {c}")
        if verbose:
            for rid, span, after, note in examples[k]:
                print(f"      {rid}: «{span}» -> «{after}» {note}")
    if stale:
        print(f"\nУСТАРЕВШАЯ РАЗМЕТКА: {len(stale)} записей "
              f"(ключ есть, написание не совпало — перепроверить)")
        for key, want, got in stale[:20]:
            print(f"    {key}: в разметке «{want}», в прогоне «{got}»")
    if verbose and disputed:
        print("\nспорные:")
        for rid, span, after, note in disputed:
            print(f"  {rid}: «{span}» -> «{after}» {note}")
    if verbose and acronyms:
        print("\nкириллические аббревиатуры в выходе:",
              ", ".join(f"{k}×{v}" for k, v in acronyms.most_common(25)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="tests/live/corpus.jsonl")
    ap.add_argument("--ann", default="tests/live/annotations.tsv")
    ap.add_argument("--dump", default=None)
    ap.add_argument("--from-dump", default=None)
    ap.add_argument("--root", default=".")
    ap.add_argument("--no-ml", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    if args.from_dump:
        rows = [json.loads(l) for l in open(args.from_dump, encoding="utf-8")]
    else:
        rows = run(args.corpus, args.dump, args.root, not args.no_ml,
                   args.limit)
    report(rows, load_annotations(args.ann), args.verbose)


if __name__ == "__main__":
    main()
