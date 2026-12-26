"""Командная строка: `runorm "текст"` или текст построчно со stdin.

Построчный режим — главный: нормализация нужна пачками, перед синтезом
целых файлов, и запускать питон на каждую строку заново значит грузить
модели заново. Здесь они грузятся один раз.
"""

import argparse
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="runorm",
        description="Нормализация русского текста перед синтезом речи.")
    ap.add_argument("text", nargs="*",
                    help="текст; без аргументов читает stdin построчно")
    ap.add_argument("--root", default=".",
                    help="каталог с models/ и data/ (по умолчанию текущий)")
    ap.add_argument("--model", choices=("base", "lite"), default=None,
                    help="модель: base (RuModernBERT ONNX, по умолчанию) или "
                         "lite (11 МБ INT8, только NumPy)")
    ap.add_argument("--no-ml", action="store_true",
                    help="только правила, без моделей")
    ap.add_argument("--threads", type=int, default=4,
                    help="потолок потоков (по умолчанию 4)")
    ap.add_argument("--decimal-style", choices=("full", "short"),
                    default="full",
                    help="full: «четыре целых шесть десятых»; "
                         "short: «четыре и шесть»")
    ap.add_argument("--no-celsius-scale", action="store_true",
                    help="«°C» читать как «градусов», без «цельсия»")
    ap.add_argument("--acronyms", choices=("keep", "phonetic", "expand"),
                    default="keep",
                    help="кириллические аббревиатуры: keep, phonetic, expand")
    ap.add_argument("--edits", action="store_true",
                    help="печатать правки: было, стало, правило")
    args = ap.parse_args(argv)

    from .pipeline import RUNorm
    policy = {"decimal_style": args.decimal_style,
              "celsius_scale": not args.no_celsius_scale,
              "acronyms": args.acronyms}
    rn = RUNorm(args.root, ml=not args.no_ml, model=args.model,
                threads=args.threads, policy=policy)

    def run(line):
        res = rn.norm(line)
        print(res.text)
        if args.edits:
            for e in res.edits:
                score = "" if getattr(e, "score", None) is None \
                    else f"\t{float(e.score):.3f}"
                print(f"  {e.before}\t->\t{e.after}\t{e.module}{score}",
                      file=sys.stderr)

    if args.text:
        run(" ".join(args.text))
        return 0
    for line in sys.stdin:
        line = line.rstrip("\n")
        if line.strip():
            run(line)
        else:
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
