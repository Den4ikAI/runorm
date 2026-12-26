# -*- coding: utf-8 -*-
"""Рендереры прочтений: детерминированная озвучка сущностей поверх numword.

Каждый рендерер возвращает СПИСОК прочтений-кандидатов (строк). Первый
элемент — дефолт политики; остальные — легальные варианты для скоринга.
Падеж/род приходят аргументами (их даёт классификатор), рендерер не гадает.
"""

import re

from .numword import (canon_case, cardinal, decimal, ordinal, pluralize,
                      scale_forms)

MONTHS_GENT = ["января", "февраля", "марта", "апреля", "мая", "июня",
               "июля", "августа", "сентября", "октября", "ноября", "декабря"]

DIGIT_WORDS = ["ноль", "один", "два", "три", "четыре", "пять", "шесть",
               "семь", "восемь", "девять"]

CURRENCIES = {
    "RUB": (("рубль", "рубля", "рублей"), ("копейка", "копейки", "копеек")),
    "USD": (("доллар", "доллара", "долларов"), ("цент", "цента", "центов")),
    "EUR": (("евро",) * 3, ("евроцент", "евроцента", "евроцентов")),
    "GBP": (("фунт", "фунта", "фунтов"), ("пенс", "пенса", "пенсов")),
    "UAH": (("гривна", "гривны", "гривен"), ("копейка", "копейки", "копеек")),
    "KZT": (("тенге",) * 3, ()),
}
SCALES = {"тыс": (1000, ("тысяча", "тысячи", "тысяч")),
          "млн": (10 ** 6, ("миллион", "миллиона", "миллионов")),
          "млрд": (10 ** 9, ("миллиард", "миллиарда", "миллиардов")),
          "трлн": (10 ** 12, ("триллион", "триллиона", "триллионов")),
          "квадрлн": (10 ** 15, ("квадриллион", "квадриллиона",
                                 "квадриллионов"))}


def by_digits(s):
    return " ".join(DIGIT_WORDS[int(ch)] for ch in s if ch.isdigit())


def read_pairs(num):
    """Номер модели парами разрядов: «1080» -> «десять восемьдесят».

    Разбивка зависит от ДЛИНЫ, и это не произвол, а узус:
      4 знака — пополам («1080» -> «десять восемьдесят»);
      3 знака — целиком числом («970» -> «девятьсот семьдесят»): пар
        там нет, и первая версия, отрезавшая цифру отдельно, давала
        «девять семьдесят» (на это указала псевдоразметка комментариев);
      5 знаков — два плюс три («12700» -> «двенадцать семьсот»), как и
        говорят про процессоры.
    «00» и «000» словом не читаются — только по цифрам.

    Жило внутри правила видеокарт; вынесено сюда, когда парами
    понадобилось читать и записи без маркера производителя: две копии
    одной разбивки разошлись бы при первой же правке.
    """
    if len(num) <= 3:
        chunks = [num]
    elif len(num) in (4, 5):
        chunks = [num[:2], num[2:]]
    else:
        chunks = [num[i:i + 2] for i in range(0, len(num), 2)]
    # ВЕДУЩИЙ НОЛЬ В ПАРЕ ОЗВУЧИВАЕТСЯ. int("06") == 6, и пара читалась
    # как «шесть»: «i3 6006U» -> «ай три шестьдесят шесть ю». Цифра
    # пропадала из ответа — а это не чтение, это другое число.
    return " ".join(by_digits(ch) if ch[0] == "0" else cardinal(int(ch))
                    for ch in chunks)


def render_integer(n, case="nomn", gender="masc", ordinal_=False,
                   plural=False, animate=False):
    fn = ordinal if ordinal_ else cardinal
    out = [fn(n, case=case, gender=gender, plural=plural, animate=animate)]
    if len(str(n)) >= 5:
        out.append(by_digits(str(n)))
    return out


def render_year(n, case="nomn"):
    """Год: порядковое без «одна» (так читают)."""
    return [ordinal(n, case=case, gender="masc")]


def render_decade(n, case="loct"):
    return [ordinal(n, case=case, plural=True)]


def render_date(day, month, year=None, case="gent"):
    """«пятого февраля [... года]»; все падежи дня (к 25-му -> дательный)."""
    out = []
    for c in dict.fromkeys([case, "gent", "nomn", "datv", "accs", "ablt", "loct"]):
        d = ordinal(day, case=c, gender="neut")
        s = f"{d} {MONTHS_GENT[month - 1]}"
        if year:
            s += f" {ordinal(year, case='gent', gender='masc')} года"
        out.append(s)
    return list(dict.fromkeys(out))


HOUR_FORMS = {"nomn": ("час", "часа", "часов"), "gent": ("часа", "часов", "часов"),
              "datv": ("часу", "часам", "часам"), "accs": ("час", "часа", "часов"),
              "ablt": ("часом", "часами", "часами"), "loct": ("часе", "часах", "часах")}


#: Формы «минута» и «секунда» по падежу — для чтения со словами.
MIN_FORMS = {"nomn": ("минута", "минуты", "минут")}
SEC_FORMS = {"nomn": ("секунда", "секунды", "секунд")}


def _two_digit(v, case, gender="femn"):
    """«07» -> «ноль семь», «47» -> «сорок семь»."""
    w = cardinal(v, case=case, gender=gender)
    return w if v >= 10 else f"ноль {w}"


def render_time(h, m, s=None, case="nomn"):
    cases = dict.fromkeys([case, "nomn", "gent", "datv", "accs", "loct"])
    if s is not None:
        # Секунды детектор ловил и клал в данные, а рендер их НЕ ЧИТАЛ:
        # «16:08:47» выходило «шестнадцать ноль восемь», и «:47» просто
        # исчезало из текста. Это порча, а на спортивном результате
        # («6:56:05») ещё и смена смысла. Варианты без секунд здесь не
        # порождаем вовсе — любой из них терял бы текст.
        out = []
        for c in cases:
            hh = cardinal(h, case=c)
            out.append(f"{hh} {_two_digit(m, c)} {_two_digit(s, c)}")
            out.append(
                f"{hh} {pluralize(h, HOUR_FORMS[c])} "
                f"{cardinal(m, case=c, gender='femn')} "
                f"{pluralize(m, MIN_FORMS.get(c, ('минуты', 'минут', 'минут')))} "
                f"{cardinal(s, case=c, gender='femn')} "
                f"{pluralize(s, SEC_FORMS.get(c, ('секунды', 'секунд', 'секунд')))}")
        return list(dict.fromkeys(out))
    out = []
    for c in cases:
        hh = cardinal(h, case=c)
        if m == 0:
            out.append(f"{hh} ноль-ноль")
            out.append(f"{hh} {pluralize(h, HOUR_FORMS[c])}")
            out.append(hh)  # «с семи до двадцати трёх»
        else:
            for g in ("masc", "femn"):
                mm = cardinal(m, case=c, gender=g) if m >= 10 \
                    else f"ноль {cardinal(m, case=c, gender=g)}"
                out.append(f"{hh} {mm}")
            mm = cardinal(m, case=c, gender="femn") if m >= 10 \
                else f"ноль {cardinal(m, case=c, gender='femn')}"
            out.append(f"{hh} {pluralize(h, HOUR_FORMS[c])} "
                       f"{cardinal(m, case=c, gender='femn')} "
                       f"{pluralize(m, ('минута', 'минуты', 'минут') if c == 'nomn' else ('минуты', 'минут', 'минут'))}")
    return list(dict.fromkeys(out))


#: порядок перебора падежей для списка кандидатов
ALL_CASES = ("nomn", "gent", "datv", "accs", "ablt", "loct")


def decimal_in_case(s, case="nomn", style="full"):
    """Полное чтение дроби в заданном падеже: «одной целой двух десятых».
    Нужно там, где падеж задан правилом (предлог), а не выбором модели.

    Склонение обеих частей и согласование числителя со знаменателем
    живут в numword.decimal() — здесь только совместимое имя.
    """
    return decimal(s, case=case, style=style)


#: Выше этого порога узусное «,5» перестаёт быть ПЕРВЫМ кандидатом.
#: Замер по эталону (data/synth/clean.jsonl, 306 однозначных вхождений
#: «N,5», см. docs/policy-decisions.md): при целой части 1 эталон читает
#: узусно в 79 случаях из 95, при 2–9 — ровно пополам (88 против 87), а
#: при 10 и больше читает дробью в 32 случаях из 36. Единственное место
#: в этой развилке, где данные дают устойчивый перевес, — именно верхняя
#: граница; её и закрепляем. Само чтение из списка кандидатов не
#: выбрасывается: «двенадцать с половиной» грамматично, просто не первое.
HALF_MAX_WHOLE = 10


def _half_reading(li, case, gender="masc"):
    """Узусное чтение «,5»: «полтора/полутора», «два с половиной».

    Склоняется только целая часть: «с половиной» — застывшая группа.
    Род нужен единице: «полторы секунды», «полторы тысячи» — при женском
    роде форма своя, и без неё выходило «полтора секунды».
    """
    if li == 1:
        if case in ("nomn", "accs"):
            return "полторы" if gender == "femn" else "полтора"
        return "полутора"
    return f"{cardinal(li, case=case, gender=gender)} с половиной"


def render_decimal(s, case="nomn", style="full", gender="masc"):
    """Прочтения дроби; out[0] — в ЗАПРОШЕННОМ падеже и стиле.

    Падеж приходит из контекста (предлог, глагольное управление) и
    склоняет ОБЕ части дроби: «трёх целых четырёх десятых», «трём целым
    четырём десятым», «одну целую две десятых».

    Стиль — решение политики decimal_style, а не модели, поэтому
    выбирает его ЭТА функция, одна для всех вызывающих. Список идёт
    блоками: сначала выбранное семейство во всех падежах (внутри —
    запрошенный падеж первым), затем узусное «,5», затем отвергнутое
    семейство, затем стиль «запятая». Так срез из начала списка не
    выводит из выбранного стиля, и вызывающему не нужно фильтровать
    кандидатов по подстроке.

    Всё, что идёт после out[0], — легальные варианты для скоринга
    читателем, а не ошибки.
    """
    case = canon_case(case)
    # Разряды в целой части пишут пробелом, в том числе неразрывным и
    # тонким: «131 990.00 pyб.». До этого int() на такой строке падал
    # с ValueError, то есть НА ЖИВОМ ТЕКСТЕ ПАДАЛ ВЕСЬ ВЫЗОВ norm(),
    # а не портилось одно чтение. Нашлось на девятнадцатой строке
    # комментариев из сети (tools/mine_wild.py).
    text = re.sub(r"[  \u202f\u2009]", "", str(s)).replace(",", ".")
    neg = text.startswith("-")
    left, _, right = text.lstrip("-").partition(".")
    if not left.isdigit() and left:
        # целая часть не число и после чистки: читать нечего, пусть
        # решает вызывающий — лучше пропустить сущность, чем упасть
        return []
    li = int(left or 0)
    rest = [c for c in ALL_CASES if c != case]
    chosen, rejected = (("short", "full") if style == "short"
                        else ("full", "short"))
    # «1,5» -> «полтора», «2,5» -> «два с половиной». При НУЛЕВОЙ целой
    # части так читать нельзя: «ноль с половиной» не по-русски (и в
    # эталоне «0,5» всегда «ноль целых пять десятых»). Отрицательные
    # тоже читаются полностью: «минус полтора» — не про дробь-значение.
    half = right == "5" and li >= 1 and not neg
    out = []
    # В школьном стиле узусное «,5» — дефолт («К двум с половиной
    # литрам»); в разговорном его перебивает чтение через «и». При
    # двузначной целой части первым идёт дробь: см. HALF_MAX_WHOLE.
    if half and chosen == "full" and li < HALF_MAX_WHOLE:
        out.append(_half_reading(li, case, gender))
    out.append(decimal(text, case=case, style=chosen))
    out += [decimal(text, case=c, style=chosen) for c in rest]
    if half:
        out += [_half_reading(li, c, gender) for c in ALL_CASES]
        if gender != "masc":
            out += [_half_reading(li, c) for c in ALL_CASES]
    out.append(decimal(text, case=case, style=rejected))
    out += [decimal(text, case=c, style=rejected) for c in rest]
    # Стиль «запятая»: ни одна политика его не выбирает, и первым
    # кандидатом он не встаёт. Нужен как легальный вариант оракулу
    # полноты (tools/eval_detector.py сверяет чтение по множеству).
    if right:
        ri = int(right)
        out.append(f"{cardinal(li)} запятая {cardinal(ri)}")
        out.append(f"{cardinal(li)} запятая {by_digits(right)}")
        if left in ("0",):
            out.append(f"ноль запятая {by_digits(right)}")
    return list(dict.fromkeys(out))


#: порядок разряда в таблицах numword.THOUSANDS
SCALE_ORDER = {"тыс": 1, "млн": 2, "млрд": 3, "трлн": 4}


def render_scale_fraction(s, scale, case="nomn", style="full"):
    """Дробь при слове разряда: «одной целой двух десятых миллиарда».

    Чтение и согласование разряда считаются вместе: форму разряда
    задаёт то, КАК прочитана дробь.
      * полное чтение — разрядом управляет знаменатель, и он всегда
        ставит родительный единственного, падеж фразы до разряда не
        доходит: «к одной целой двух десятых миллиардА»;
      * узусное «полтора» — числительное, и разряд при нём согласуется
        как при любом количественном: родительный единственного в
        им./вин. («полтора триллиона») и множественное в своём падеже
        в косвенных («полутора триллионов», «полутора миллионах»).

    Узус берём только при целой части 1: эталон при «1,5 + разряд»
    даёт «полтора/полутора» в 16 случаях из 16, а при прочих, наоборот,
    полное чтение («от €3,5 тысяч» -> «трёх целых пяти десятых тысячи
    евро», tests/golden/core.tsv).
    """
    case = canon_case(case)
    li = int(str(s).replace(",", ".").lstrip("-").partition(".")[0] or 0)
    head = render_decimal(s, case=case, style=style)[0]
    if li == 1 and head == _half_reading(1, case):
        f = scale_forms(SCALE_ORDER[scale], case)
        return f"{head} {f[1] if case in ('nomn', 'accs') else f[2]}"
    return f"{decimal(s, case=case, style=style)} {SCALES[scale][1][1]}"


#: Слово разряда в конце чтения числа: «пятьдесят тысяч», «один миллион».
#: При нём валютой управляет ОНО, и она стоит в родительном множественного
#: при любом падеже группы: «ограничен пятьюдесятью тысячами рублЕЙ», «к
#: семидесяти четырём тысячам долларОВ».
RE_SCALE_TAIL = re.compile(
    r"\b(?:тысяч|миллион|миллиард|триллион|квадриллион)\w*$", re.I)


def _money_word(n, forms, case, num_reading=""):
    """Форма валюты при числе n в падеже case.

    Счётная тройка даёт именительный, и в творительном выходило «с
    пятьюстами рублей», «располагаете ... рубля» — в эталоне таких
    двенадцать строк («рискнул тремястами рублями», «с сорока долларами
    сверху»).

    Раньше склонялся ТОЛЬКО творительный: остальные косвенные приходили
    от классификатора и у денег были ненадёжны («перевод 150 рублей» он
    считал дательным), а счётная форма совпадает с родительным
    множественного — то есть с самым частым верным ответом. С тех пор
    классификатор сменился дважды (разметка с эталона, затем пулинг по
    токенам числа), и ограничение проверено заново: на 796 строках
    корпуса с деньгами склонение всех косвенных даёт 668 против 665,
    сломанных нет. Отсюда «доллар равен тридцати рублЯМ» вместо
    «тридцати рублей» — ошибка, найденная на комментариях из сети.

    Несклоняемые («евро», «тенге») в таблице заданы тремя одинаковыми
    формами: их pymorphy склоняет как «тенг/тенга/тенгов», поэтому
    отдаём как есть.
    """
    if forms[0] == forms[1] == forms[2]:
        return forms[0]
    if RE_SCALE_TAIL.search(num_reading):
        return forms[2]
    if case == "nomn":
        return pluralize(n, forms)
    if case == "gent":
        # 1/21/... -> ед. род. («меньше одного доллара», не «одного доллар»);
        # 2+/11..14 -> мн. род. («от двух рублей», не «двух рубля»).
        n100, n10 = abs(int(n)) % 100, abs(int(n)) % 10
        return forms[1] if (n10 == 1 and n100 != 11) else forms[2]
    from .units import agree
    return agree(n, forms[0], case)


def render_money(amount_str, currency, scale=None, case="nomn"):
    cur = CURRENCIES.get(currency, CURRENCIES["RUB"])
    main_f, sub_f = cur
    s = amount_str.replace(" ", "").replace(" ", "").replace(",", ".")
    out = []
    if scale:
        mult, forms = SCALES[scale]
        if "." in s:
            for num in render_decimal(s, case=case):
                out.append(f"{num} {forms[1]} {main_f[2]}")
        else:
            n = int(s)
            # род и падеж масштаба — как у единицы меры: «одна тысяча
            # рублей», «с двадцатью одной тысячей рублей». pluralize()
            # даёт только счётную форму -> «один тысяча», «с двадцатью
            # одним тысяча».
            from .units import agree, gender_of
            lemma = forms[0]
            g = gender_of(lemma)
            for c in dict.fromkeys([case, "nomn", "gent", "accs"]):
                base = (f"{cardinal(n, case=c, gender=g)} "
                        f"{agree(n, lemma, c)} {main_f[2]}")
                out.append(base)
                if base.startswith("одна тысяча"):
                    out.append(base[5:])
        return list(dict.fromkeys(out))
    if "." in s:
        rub, kop = s.split(".")
        rub, kop = int(rub), int(kop[:2].ljust(2, "0"))
        nr = cardinal(rub, case=case)
        base = f"{nr} {_money_word(rub, main_f, case, nr)}"
        if kop and sub_f:
            kr = cardinal(kop, case=case, gender="femn")
            base += f" {kr} {_money_word(kop, sub_f, case, kr)}"
        out.append(base)
    else:
        n = int(s)
        for c in dict.fromkeys([case, "nomn", "gent", "accs", "datv", "ablt"]):
            nr = cardinal(n, case=c)
            base = f"{nr} {_money_word(n, main_f, c, nr)}"
            out.append(base)
            if base.startswith("одна тысяча"):
                out.append(base[5:])
    return list(dict.fromkeys(out))


def render_phone(digits):
    """Группировки телефона; политика по длине.

    Телефон — единственный код, который читают НЕ по цифрам: группы
    произносят числами, как их диктуют («плюс семь, четыреста девяносто
    пять, сто двадцать три, сорок пять, шестьдесят семь»). Формат
    выучен наизусть, записывать его по одной цифре никто не просит.
    """
    d = "".join(ch for ch in digits if ch.isdigit() or ch == "+")
    plus = d.startswith("+")
    d = d.lstrip("+")
    out = []
    if len(d) == 11:  # 8/7 XXX XXX-XX-XX
        head = "плюс семь" if plus or d[0] == "7" else "восемь"
        groups = [d[1:4], d[4:7], d[7:9], d[9:11]]
        out.append(head + " " + " ".join(_group(g) for g in groups))
    elif len(d) in (5, 6, 7):
        if len(d) % 2 == 1:
            groups = [d[:3]] + [d[i:i + 2] for i in range(3, len(d), 2)]
        else:
            groups = [d[i:i + 2] for i in range(0, len(d), 2)]
        out.append(" ".join(_group(g) for g in groups))
    else:
        # Прочие длины («(3842) 36-45-78» — десять цифр): группы берём
        # ровно те, которыми номер НАПИСАН. Угадывать их по длине нельзя:
        # код города бывает трёх-, четырёх- и пятизначным.
        groups = [g for g in re.split(r"\D+", digits) if g]
        if len(groups) >= 2:
            out.append(" ".join(_phone_group(g) for g in groups))
    out.append(by_digits(d))
    return list(dict.fromkeys(out))


def _phone_group(g):
    """Группа телефона: до трёх цифр — числом, четыре — парами.

    Четырёхзначный код города диктуют парами («3842» -> «тридцать восемь
    сорок два»), а не как «три тысячи восемьсот сорок два» — тот же узус,
    что у номера рейса в render_group_number."""
    if len(g) == 4 and g[0] != "0":
        return " ".join(_group(g[i:i + 2]) for i in (0, 2))
    return _group(g) if len(g) <= 3 else by_digits(g)


#: Буква в коде читается её НАЗВАНИЕМ: «RA123456789RU» -> «ар эй ...».
#: Для латиницы имена берём из pipeline.LETTER_EN (импорт ленивый, чтобы
#: не замыкать модули друг на друга), для кириллицы — здесь.
LETTER_CYR = {
    "А": "а", "Б": "бэ", "В": "вэ", "Г": "гэ", "Д": "дэ", "Е": "е",
    "Ё": "ё", "Ж": "жэ", "З": "зэ", "И": "и", "Й": "и краткое",
    "К": "ка", "Л": "эль", "М": "эм", "Н": "эн", "О": "о", "П": "пэ",
    "Р": "эр", "С": "эс", "Т": "тэ", "У": "у", "Ф": "эф", "Х": "ха",
    "Ц": "цэ", "Ч": "че", "Ш": "ша", "Щ": "ща", "Ы": "ы", "Э": "э",
    "Ю": "ю", "Я": "я", "Ъ": "твёрдый знак", "Ь": "мягкий знак",
}


def _code_letter(ch):
    from .pipeline import LETTER_EN
    if ch.upper() in LETTER_CYR:
        return LETTER_CYR[ch.upper()]
    return LETTER_EN.get(ch.lower(), ch.lower())


def render_code_segments(parts):
    """Код с разделителями: ПО ЦИФРАМ, разделитель — только граница слов.

    Эталоны проекта (codes_vs_counts.jsonl, gov.jsonl, publishing.jsonl)
    задают именно такое чтение: «СНИЛС 054-712-336 21» -> «ноль пять
    четыре семь один два три три шесть два один». Слова «дефис» в озвучке
    не появляется — его роль играет пауза на границе группы, а не минус.
    """
    words = []
    for p in parts:
        if p.isdigit():
            words.append(by_digits(p))
        else:
            words.append(" ".join(_code_letter(c) for c in p))
    joined = " ".join(w for w in words if w)
    return [joined, joined]


def render_code_alnum(raw):
    """Слитный буквенно-цифровой код: «RA123456789RU», VIN, IBAN.

    Буквы — названиями, цифры — по одной. Блоки не склеиваем: читающий
    диктует их подряд, пауз внутри такого кода на письме нет.
    """
    out = []
    for ch in raw:
        out.append(DIGIT_WORDS[int(ch)] if ch.isdigit() else _code_letter(ch))
    joined = " ".join(out)
    return [joined, joined]


def render_std_dot(parts, year=None):
    """Номер нормы через точки: «42.13330.2016», «62.01».

    Каждая часть — ЧИСЛОМ: номер стандарта называет класс вещей, и его
    произносят как число («ОКВЭД шестьдесят два ноль один», «СП сорок
    два тринадцать тысяч триста тридцать две тысячи шестнадцать»).
    Ведущий ноль слышен — он часть записи кода, а не разряд числа.
    """
    words = []
    for p in parts:
        if len(p) > 1 and p[0] == "0":
            words.append(f"ноль {cardinal(int(p))}" if int(p) else by_digits(p))
        else:
            words.append(cardinal(int(p)))
    alt = [by_digits(p) for p in parts]
    if year is not None:
        # Год редакции — тоже числом: «два сто пять девяносто пять».
        words.append(cardinal(int(year)))
        alt.append(cardinal(int(year)))
    joined = " ".join(words)
    return [joined, " ".join(alt)]


def render_std_dash(num, year):
    """«ГОСТ Р 52044-2003»: номер и год редакции, оба числом.

    Это НЕ диапазон: дефис здесь разделяет номер стандарта и год, а не
    границы интервала, поэтому «с ... по ...» тут неуместно.
    """
    joined = f"{cardinal(num)} {cardinal(year)}"
    return [joined, f"{by_digits(str(num))} {cardinal(year)}"]


def _group(g):
    n = int(g)
    if g.startswith("00"):
        return by_digits(g)
    if g.startswith("0"):
        return f"ноль {cardinal(n)}" if n else "ноль ноль"
    return cardinal(n)


def render_version(parts):
    """2.14.3 -> «два четырнадцать три»; длинные куски по цифрам."""
    def part(p):
        # ведущий ноль в двузначной части слышен: «24.04» -> «двадцать
        # четыре ноль четыре». cardinal(int("04")) терял его совсем.
        if len(p) == 2 and p[0] == "0":
            return f"ноль {cardinal(int(p[1]))}"
        return cardinal(int(p)) if len(p) <= 2 else by_digits(p)

    words = [part(p) for p in parts]
    joined = " ".join(words)
    return [joined, " ".join(by_digits(p) for p in parts)]


def render_group_number(s):
    """Номер группами цифр (рейс, борт, почтовый индекс).

    Узус диспетчерских объявлений: четыре цифры дробятся на пары
    («1333» -> «тринадцать тридцать три», «1008» -> «десять ноль восемь»),
    шесть — на три пары. Пара с ведущим нулём озвучивает ноль.
    Три цифры и короче парами не бьются — их читают числом
    («DP-203» -> «двести три»); ведущий ноль и там слышен
    («S7 047» -> «ноль сорок семь»).
    """
    pairs = [s[i:i + 2] for i in range(0, len(s), 2)]
    by_pairs = " ".join(_group(p) for p in pairs)
    if len(s) in (4, 6) and s[0] != "0":
        return [by_pairs, by_digits(s)]
    if s[0] == "0":
        # «0123» парами дало бы «ноль сто двадцать три» — там уже только цифры
        return ([_group(s), by_digits(s)] if len(s) <= 3
                else [by_digits(s), by_pairs])
    return [cardinal(int(s)), by_digits(s)]


def render_id_number(s):
    """Номера документов/заявок: по цифрам; короткие — группами."""
    out = [by_digits(s)]
    if len(s) <= 4:
        out.insert(0, cardinal(int(s)))
    return out


def render_roman(value, case="nomn", gender="masc", plural=False):
    return [ordinal(value, case=case, gender=gender, plural=plural),
            cardinal(value, case=case, gender=gender)]


def prep_s(word):
    """«с» или «со» перед словом: «со второго», но «с пятого».

    Беглый гласный обязателен перед стыком согласных «вт-», «вс-», «мн-»,
    «ст-» — иначе синтез произносит «с второго», чего в речи не бывает.
    Список закрыт теми началами, которые реально дают числительные.
    «ст» добавлено по эталону: «страницы СО сто шестидесятой». Слова
    «триста»/«двести» им не затронуты — они начинаются не на «ст».
    """
    return "со" if word[:2] in ("вт", "вс", "мн", "ст") else "с"


def render_range(a_readings, b_readings, style="dash"):
    out = []
    for a in a_readings[:1]:
        for b in b_readings[:1]:
            out.append(f"{a} {b}")
            out.append(f"{prep_s(a)} {a} по {b}")
            out.append(f"от {a} до {b}")
    return out


def render_percent(num_reading, value=None, case="nomn"):
    """«10%» -> «десять процентов»; в косвенном падеже — согласованно.

    Раньше форма всегда бралась счётной тройкой, то есть именительной, и
    при косвенном падеже группы выходило «с десятью процентов», «к пяти
    процента». «Процент» — такое же существительное, как единица меры,
    и склоняется вместе с числом.
    """
    if value is not None and float(value) == int(float(value)):
        from .units import agree
        return [f"{num_reading} {agree(int(float(value)), 'процент', case)}"]
    return [f"{num_reading} процента"]


def render_slash_fraction(num, den, case="nomn"):
    """3/4 -> «три четвёртых» (+падежи), адрес «5 дробь 2», статы «32 5»."""
    out = []
    for c in dict.fromkeys([case, "gent", "datv", "accs", "ablt", "loct"]):
        if num == 1:
            n_r = cardinal(1, case=c, gender="femn")
            d_r = ordinal(den, case=c, gender="femn")
        else:
            n_r = cardinal(num, case=c, gender="femn")
            d_case = "gent" if c in ("nomn", "accs") else c
            d_r = ordinal(den, case=d_case, gender="femn", plural=True)
        out.append(f"{n_r} {d_r}")
    for c in ("nomn", "gent", "datv", "accs", "ablt", "loct"):
        out.append(f"{cardinal(num, case=c)} дробь {cardinal(den)}")
    out.append(f"{cardinal(num)} {cardinal(den)}")
    out.append(f"{cardinal(num)} на {cardinal(den)}")
    if (num, den) == (1, 2):
        out += ["половина", "половины", "половине", "половину", "половиной"]
    return list(dict.fromkeys(out))


#: Лексикализованные доли: 1/2, 1/3, 2/3, 1/4, 3/4 при существительном
#: читаются существительным («две трети стакана»), а не прилагательным
#: («две третьих»). Узус, подтверждённый эталоном: при мере и при
#: исчисляемом существительном справа — только этот вариант.
LEX_FRACTION = {2: "половина", 3: "треть", 4: "четверть"}


def render_lexical_fraction(num, den, case="nomn"):
    """«2/3 стакана» -> «две трети», «1/2 ч. л.» -> «половину».

    Числитель даём только при den 3 и 4: «половина» самодостаточна
    («половину чайной ложки», не «одну половину»). Винительный у
    «четверти» эталон оставляет без числительного («четверть стакана»),
    у «трети» — с ним («одну треть стакана»); расхождение узуса
    воспроизводим как есть, выдумывать единообразие здесь не наше дело.
    """
    from .units import agree
    lemma = LEX_FRACTION.get(den)
    if lemma is None or not 1 <= num < den:
        return None
    # 3/4 ОСТАВЛЕНО прилагательным сознательно: синтетический эталон требует
    # «три четверти стакана», а tests/golden/core.tsv — «три четвёртых
    # стакана», и это прямое противоречие двух эталонов на одной и той же
    # фразе. Пока владелец не решил, какой узус считать нашим, правило
    # сюда не распространяем (см. docs/tail-map.md).
    if den == 4 and num > 1:
        return None
    if num == 1:
        from .units import _inflect
        form = _inflect(lemma, case, "sing")
        if den == 2 or (den == 4 and case == "accs"):
            return form
        return f"{cardinal(1, case=case, gender='femn')} {form}"
    return f"{cardinal(num, case=case, gender='femn')} {agree(num, lemma, case)}"


def render_dims(nums, unit=None, joiner="на"):
    """Размерная цепочка: «3×4 м» -> «три на четыре метра».

    Единица согласуется с ПОСЛЕДНИМ числом («три на четыре метра», но
    «три на шесть метров»), от него же берётся род числительного:
    «пятьдесят на две тонны». Падеж — именительный: размер при
    существительном — приложение («теплица три на шесть метров»),
    косвенного падежа ему не задаёт ни предлог перед носителем
    («на участке теплицу три на восемь метров»), ни что-либо ещё.

    Дробные части читаем полностью («три целых пять десятых на сорок
    пять»): «три с половиной на сорок пять» для размера — не узус.
    """
    from .units import agree, agree_fraction, gender_of
    g = gender_of(unit) if unit else "masc"
    words = []
    for i, s in enumerate(nums):
        if "." in s or "," in s:
            words.append(decimal_in_case(s.replace(",", "."), "nomn"))
        else:
            words.append(cardinal(int(s), case="nomn",
                                  gender=g if i == len(nums) - 1 else "masc"))
    out = f" {joiner} ".join(words)
    if unit:
        last = nums[-1]
        out += " " + (agree_fraction(unit, "gent")
                      if ("." in last or "," in last)
                      else agree(int(last), unit, "nomn"))
    return [out]


def render_power(base, exp, case="nomn"):
    """5^2 -> «пять в квадрате», 10^9 -> «десять в девятой степени»."""
    out = []
    for c in dict.fromkeys([case, "gent", "datv", "ablt", "loct"]):
        b = cardinal(base, case=c)
        if exp == 2:
            out.append(f"{b} в квадрате")
        elif exp == 3:
            out.append(f"{b} в кубе")
        out.append(f"{b} в {ordinal(exp, case='loct', gender='femn')} степени")
    return list(dict.fromkeys(out))


def render_season(a, b):
    """«2014/15» -> «две тысячи четырнадцать пятнадцать» (узус: вторая
    часть читается как написана, не разворачивается в полный год)."""
    out = [f"{cardinal(a)} {cardinal(b)}"]
    bb = b if b >= 1000 else (a // 100) * 100 + b
    for form in (cardinal, ordinal):
        try:
            out.append(f"{form(a)} {form(bb)}")
        except Exception:
            pass
    out.append(f"{cardinal(a)} {cardinal(b)}")
    out.append(f"{ordinal(a, case='loct')} {ordinal(bb, case='loct')}")
    return list(dict.fromkeys(out))


def render_zero_lead(digits):
    return [by_digits(digits), f"ноль {cardinal(int(digits))}" if digits[0] == "0"
            and len(digits) == 2 else by_digits(digits)]
