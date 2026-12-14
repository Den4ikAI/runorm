#!/usr/bin/env python3
"""Доменный прогон пайплайна: дословное совпадение с эталоном синтетики.

Метрика строгая (вся строка целиком), часть расхождений — политика
чтения, а не ошибка. Показывает разрез по доменам: где слабее всего.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter

sys.path.insert(0, "src")
from runorm.pipeline import RUNorm  # noqa: E402


def norm(s):
    return " ".join(re.sub(r"[^а-яёa-z ]", " ", s.lower().replace("ё", "е")).split())


#: Побуквенные чтения латиницы: и сам токен, и его чтение сводим к одной
#: метке. Политика чтения латиницы решена (читаем по-русски), поэтому
#: метрика её не оценивает — иначе эталон, оставляющий «ppm» как есть,
#: штрафует за намеренное поведение.
_LAT_LETTER = {"a": "эй", "b": "би", "c": "си", "d": "ди", "e": "и",
               "f": "эф", "g": "джи", "h": "эйч", "i": "ай", "j": "джей",
               "k": "кей", "l": "эль", "m": "эм", "n": "эн", "o": "оу",
               "p": "пи", "q": "кью", "r": "ар", "s": "эс", "t": "ти",
               "u": "ю", "v": "ви", "w": "дабл ю", "x": "икс",
               "y": "уай", "z": "зед"}


def canon(s):
    """Строку сводим к виду, в котором решённые политики не различаются.

    Чем НЕ является: подгонкой под наш вывод. Здесь только те случаи,
    где оба варианта грамматичны, а выбор между ними — решение, уже
    принятое для продукта:
      * дробь «два и пять десятых» == «две целых пять десятых»;
      * латиница как токен == латиница, прочитанная по буквам.
    """
    s = norm(s)
    # латиница и её побуквенное чтение -> одна метка
    s = re.sub(r"\b[a-z]{2,6}\b",
               lambda m: " ".join("@" for _ in m.group()), s)
    rev = "|".join(sorted(set(_LAT_LETTER.values()), key=len, reverse=True))
    s = re.sub(rf"\b(?:{rev})(?:\s+(?:{rev}))+\b",
               lambda m: " ".join("@" for _ in m.group().split()), s)
    # дробь: разделитель целой части и род числительного перед ним
    s = re.sub(r"\b(целых|целая|целыми|целой|и)\b", "@@", s)
    # род сворачиваем ТОЛЬКО перед разделителем дроби: «два @@» == «две @@».
    # Глобально это замаскировало бы настоящие ошибки согласования
    # («семьдесят две удара»), то есть дало бы незаслуженный зачёт.
    s = re.sub(r"\b(?:два|две)\b(?=\s+@@)", "2", s)
    s = re.sub(r"\b(?:один|одна)\b(?=\s+@@)", "1", s)
    return " ".join(s.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default="data/synth/clean.jsonl")
    ap.add_argument("--per-domain", type=int, default=10)
    ap.add_argument("--domains", nargs="*", default=None)
    ap.add_argument("--no-ml", action="store_true")
    ap.add_argument("--show-fails", type=int, default=0)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--policy", default=None, metavar="JSON",
                    help='политика чтения поверх умолчаний, напр. '
                         '\'{"celsius_scale": false}\'')
    ap.add_argument("--dump", default=None, metavar="JSONL",
                    help="сохранить ВСЕ строки прогона (src/tgt/got/domain/ok) "
                         "для построчного сравнения двух политик")
    args = ap.parse_args()

    policy = json.loads(args.policy) if args.policy else None
    random.seed(args.seed)
    rows = [json.loads(l) for l in open(args.synth, encoding="utf-8")]
    by = {}
    for r in rows:
        by.setdefault(r.get("domain", "?"), []).append(r)
    doms = args.domains or sorted(by)

    rn = RUNorm(".", ml=not args.no_ml, policy=policy)
    stats = Counter()
    fails = []
    dump = open(args.dump, "w", encoding="utf-8") if args.dump else None
    for dom in doms:
        if dom not in by:
            continue
        sample = random.sample(by[dom], min(args.per_domain, len(by[dom])))
        for r in sample:
            got = rn.norm(r["src"]).text
            good = norm(got) == norm(r["tgt"])
            ok_pol = canon(got) == canon(r["tgt"])
            stats["ok_pol"] += ok_pol
            stats[f"{dom}_ok"] += good
            stats[f"{dom}_tot"] += 1
            stats["ok"] += good
            stats["tot"] += 1
            if dump:
                dump.write(json.dumps(
                    {"domain": dom, "src": r["src"], "tgt": r["tgt"],
                     "got": got, "ok": bool(good), "ok_pol": bool(ok_pol)},
                    ensure_ascii=False) + "\n")
            if not good and len(fails) < args.show_fails:
                fails.append((r["src"], r["tgt"], got))
    if dump:
        dump.close()

    if policy:
        print(f"политика: {json.dumps(policy, ensure_ascii=False)}")
    print(f"ИТОГО: {stats['ok']}/{stats['tot']} "
          f"({100 * stats['ok'] / max(stats['tot'], 1):.1f}%)")
    print(f"  без решённых политик (дробь, латиница): {stats['ok_pol']}/"
          f"{stats['tot']} ({100 * stats['ok_pol'] / max(stats['tot'], 1):.1f}%)")
    rank = sorted(((d, stats[f"{d}_ok"], stats[f"{d}_tot"]) for d in doms
                   if stats[f"{d}_tot"]), key=lambda x: x[1] / x[2])
    for d, ok, tot in rank:
        print(f"  {d:16s} {ok:3d}/{tot:<3d} {100 * ok / tot:5.1f}%")
    for src, exp, got in fails:
        print(f"\n  SRC: {src}\n  ЭТАЛОН: {exp}\n  НАШ:    {got}")


if __name__ == "__main__":
    main()
