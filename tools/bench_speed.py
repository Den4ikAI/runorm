#!/usr/bin/env python3
"""Замер скорости нормализации на CPU: что сколько стоит в проде.

Мерим то, что важно для TTS: задержку на ОДНОЙ фразе (пользователь ждёт
именно её) и пропускную способность на потоке текста. Отдельно — время
холодного старта: загрузка моделей один раз за процесс, в задержку
первой фразы она входит целиком.

Режимы:
  rules   — ml=False, только правила и словари;
  lite    — дистиллированная 11 МБ INT8-модель (чистый NumPy);
  base    — полная ONNX-модель (RuModernBERT + ByteBPE, без torch);
  torch   — запасной torch-путь, для сравнения с ONNX.

Разделение по строкам важно: фраза без чисел и сокращений не доходит до
моделей вообще (детектор не нашёл кандидатов), и её время — это цена
регулярок. Смешав такие строки с «тяжёлыми», получаешь среднее, которое
не описывает ни один реальный случай, поэтому они считаются врозь.

Каждый режим считается в ОТДЕЛЬНОМ процессе (`--child` — служебный флаг
для него). Иначе замер врёт: пул потоков ORT один на процесс, его размер
задаёт первый созданный RUNorm, и прогон «1 поток» потом держал за горло
прогон «4 потока» — 37 строк/с показывались как 18.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from runorm.pipeline import RUNorm  # noqa: E402


def load_lines(path, limit):
    """Строки корпуса: jsonl с полем src/text, либо простой текст."""
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        if line.lstrip().startswith("{"):
            d = json.loads(line)
            line = d.get("src") or d.get("text") or d.get("input") or ""
        if line.strip():
            out.append(line)
        if limit and len(out) >= limit:
            break
    return out


def percentile(xs, q):
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def bench(rn, lines, warmup):
    """-> список (секунды, символы, были_ли_правки) по строкам."""
    for s in lines[:warmup]:
        rn.norm(s)
    rows = []
    for s in lines:
        t0 = time.perf_counter()
        res = rn.norm(s)
        dt = time.perf_counter() - t0
        edits = len(getattr(res, "edits", []) or [])
        rows.append((dt, len(s), edits > 0))
    return rows


def report(name, rows, cold):
    heavy = [r for r in rows if r[2]]
    light = [r for r in rows if not r[2]]
    tot_t = sum(r[0] for r in rows)
    tot_c = sum(r[1] for r in rows)
    print(f"\n### {name}")
    print(f"холодный старт (загрузка моделей): {cold:.2f} с")
    print(f"строк {len(rows)}, символов {tot_c}, время {tot_t:.2f} с")
    print(f"пропускная способность: {len(rows)/tot_t:.1f} строк/с, "
          f"{tot_c/tot_t/1000:.1f} тыс. символов/с")
    for tag, part in (("со правками", heavy), ("без правок", light)):
        if not part:
            continue
        ms = [r[0] * 1000 for r in part]
        chars = statistics.mean(r[1] for r in part)
        print(f"  {tag:12s} n={len(part):4d}  "
              f"средняя {statistics.mean(ms):7.2f} мс  "
              f"медиана {percentile(ms, .5):7.2f}  "
              f"p95 {percentile(ms, .95):7.2f}  "
              f"max {max(ms):7.2f}   (в среднем {chars:.0f} симв.)")
    return {
        "name": name, "cold_s": round(cold, 3), "lines": len(rows),
        "chars": tot_c, "wall_s": round(tot_t, 3),
        "lines_per_s": round(len(rows) / tot_t, 2),
        "kchars_per_s": round(tot_c / tot_t / 1000, 2),
        "heavy_mean_ms": round(statistics.mean([r[0] * 1000 for r in heavy]), 2) if heavy else None,
        "heavy_p95_ms": round(percentile([r[0] * 1000 for r in heavy], .95), 2) if heavy else None,
        "light_mean_ms": round(statistics.mean([r[0] * 1000 for r in light]), 2) if light else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="tests/live/corpus.jsonl")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--threads", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--modes", nargs="*", default=["rules", "lite", "base"],
                    choices=["rules", "lite", "base", "onnx", "torch"])
    ap.add_argument("--root", default=".")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--child", default=None,
                    help="служебный: «режим:потоки», считает один прогон")
    args = ap.parse_args()

    lines = load_lines(args.corpus, args.limit)

    if args.child:
        mode, th = args.child.split(":")
        th = int(th)
        t0 = time.perf_counter()
        if mode == "rules":
            rn = RUNorm(root=args.root, ml=False, threads=th)
        elif mode == "lite":
            rn = RUNorm(root=args.root, ml=True, model="lite", threads=th)
        else:
            rn = RUNorm(root=args.root, ml=True, model="base",
                        onnx=(mode in ("base", "onnx")), threads=th)
        cold = time.perf_counter() - t0
        name = mode if mode in ("rules", "lite") else f"{mode}, {th} поток(а)"
        print("__JSON__" + json.dumps(report(name, bench(rn, lines, args.warmup),
                                             cold), ensure_ascii=False))
        return

    avg = sum(len(s) for s in lines) / max(1, len(lines))
    print(f"корпус {args.corpus}: {len(lines)} строк, "
          f"в среднем {avg:.0f} символов")

    out = []
    for mode in args.modes:
        for th in ([1] if mode in ("rules", "lite") else args.threads):
            cmd = [sys.executable, str(Path(__file__).resolve()),
                   "--child", f"{mode}:{th}",
                   "--corpus", args.corpus, "--limit", str(args.limit),
                   "--warmup", str(args.warmup), "--root", args.root]
            res = subprocess.run(cmd, capture_output=True, text=True)
            got = None
            for line in res.stdout.splitlines():
                if line.startswith("__JSON__"):
                    got = json.loads(line[8:])
                else:
                    print(line)
            if got is None:
                print(f"!! прогон {mode}:{th} не дал результата\n"
                      f"{res.stderr[-2000:]}")
                continue
            out.append(got)

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON: {args.json_out}")


if __name__ == "__main__":
    main()
