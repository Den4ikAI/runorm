#!/usr/bin/env python3
"""Прогон golden-пар через пайплайн: регрессия и табло качества."""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "src")
from runorm.pipeline import RUNorm  # noqa: E402


def norm_cmp(s):
    s = s.lower().replace("ё", "е")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s)).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="tests/golden/core.tsv")
    ap.add_argument("--no-ml", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--policy", default=None, metavar="JSON",
                    help='политика чтения поверх умолчаний, напр. '
                         '\'{"celsius_scale": false}\'')
    args = ap.parse_args()

    rn = RUNorm(".", ml=not args.no_ml,
                policy=json.loads(args.policy) if args.policy else None)
    ok = fail = 0
    fails = []
    for line in open(args.golden, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        src, exp = parts[0], parts[1]
        got = rn.norm(src).text
        if norm_cmp(got) == norm_cmp(exp):
            ok += 1
        else:
            fail += 1
            fails.append((src, exp, got))
    total = ok + fail
    print(f"golden: {ok}/{total} ({100 * ok / max(total, 1):.1f}%)")
    if not args.quiet:
        for src, exp, got in fails:
            print(f"  FAIL: {src}")
            print(f"    ожидалось: {exp}")
            print(f"    получено:  {got}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
