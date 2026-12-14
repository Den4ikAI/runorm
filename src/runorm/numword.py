# -*- coding: utf-8 -*-
"""Склонение русских числительных: таблицы всех шести падежей.

Порт движка Numbers2Words из RUNorm v1 (number_to_word.py) с чисткой:
  * имена падежей/родов — как у pymorphy (nomn/gent/datv/accs/ablt/loct,
    masc/femn/neut), чтобы метки классификатора шли сюда без переходника;
    короткие v1-алиасы (n/g/d/a/i/p, m/f) тоже принимаются;
  * множественное число — отдельный параметр, а не псевдо-род "p";
  * исправлено: "один миллион"/"один миллиард" не наследуют женский род
    от запрошенного рода единиц (v1 давал "одна миллион книг");
  * убраны остатки Python 2 и битые алиасы кириллических ключей.

Количественные склоняются пословно (две тысячи пятьюстами...), у порядковых
склоняется только последнее слово (две тысячи двадцать пятом).
"""

CASE_INDEX = {
    "nomn": 0, "gent": 1, "datv": 2, "accs": 3, "ablt": 4, "loct": 5,
    # v1-совместимые алиасы
    "n": 0, "nominative": 0,
    "g": 1, "genitive": 1,
    "d": 2, "dative": 2,
    "a": 3, "accusative": 3,
    "i": 4, "instrumental": 4,
    "p": 5, "prepositional": 5,
    # pymorphy-варианты вторых падежей
    "gen2": 1, "loc2": 5, "acc2": 3,
}

GENDER_INDEX = {
    "masc": 0, "m": 0, "masculine": 0,
    "femn": 1, "f": 1, "feminine": 1,
    "neut": 2, "neuter": 2,
}
PLURAL_INDEX = 3


def _element(classifier, case, gender, plural, animate):
    """Спуск по структуре [падеж][род|мн.ч.][одушевлённость]."""
    v = classifier[CASE_INDEX[case]]
    if isinstance(v, str):
        return v
    v = v[PLURAL_INDEX if plural else GENDER_INDEX[gender]]
    if isinstance(v, str):
        return v
    return v[0] if animate else v[1]


# ---------------------------------------------------------------------------
# Таблицы (данные v1, выверены)
# ---------------------------------------------------------------------------

ONES = {
    0: ['ноль', 'ноля', 'нолю', 'ноль', 'нолём', 'ноле'],
    1: [['один', 'одна', 'одно', 'одни'],
        ['одного', 'одной', 'одного', 'одних'],
        ['одному', 'одной', 'одному', 'одним'],
        [['одного', 'один'], 'одну', 'одно', ['одних', 'одни']],
        ['одним', 'одной', 'одним', 'одними'],
        ['одном', 'одной', 'одном', 'одних']],
    # Винительный собирательного различает одушевлённость так же, как
    # винительный количественного: «пригласил двоих», но «за двое суток».
    # Слот был строкой «двоих», и pluralia tantum (все они неодушевлённые)
    # получали форму лица: «за троих суток», «уже троих суток».
    2: [['два', 'две', 'два', 'двое'],
        ['двух'] * 3 + ['двоих'],
        ['двум'] * 3 + ['двоим'],
        [['двух', 'два'], ['двух', 'две'], 'два', ['двоих', 'двое']],
        ['двумя'] * 3 + ['двоими'],
        ['двух'] * 3 + ['двоих']],
    3: [['три'] * 3 + ['трое'],
        ['трёх'] * 3 + ['троих'],
        ['трём'] * 3 + ['троим'],
        [['трёх', 'три'], ['трёх', 'три'], 'три', ['троих', 'трое']],
        ['тремя'] * 3 + ['троими'],
        ['трёх'] * 3 + ['троих']],
    4: [['четыре'] * 3 + ['четверо'],
        ['четырёх'] * 3 + ['четверых'],
        ['четырём'] * 3 + ['четверым'],
        [['четырёх', 'четыре'], ['четырёх', 'четыре'], 'четыре',
         ['четверых', 'четверо']],
        ['четырьмя'] * 3 + ['четверыми'],
        ['четырёх'] * 3 + ['четверых']],
    5: ['пять', 'пяти', 'пяти', 'пять', 'пятью', 'пяти'],
    6: ['шесть', 'шести', 'шести', 'шесть', 'шестью', 'шести'],
    7: ['семь', 'семи', 'семи', 'семь', 'семью', 'семи'],
    8: ['восемь', 'восьми', 'восьми', 'восемь', 'восемью', 'восьми'],
    9: ['девять', 'девяти', 'девяти', 'девять', 'девятью', 'девяти'],
}

# порядковые: основа + группа окончаний (0: -ой, 1: -ый)
ONES_ORD_PREFIXES = {0: 'нулев', 1: 'перв', 2: 'втор', 4: 'четвёрт', 5: 'пят',
                     6: 'шест', 7: 'седьм', 8: 'восьм', 9: 'девят'}
ONES_ORD_POSTFIX_GROUPS = {0: 0, 1: 1, 2: 0, 4: 1, 5: 1, 6: 0, 7: 0, 8: 0, 9: 1}
CASE_POSTFIXES = [[{0: 'ой', 1: 'ый'}, 'ая', 'ое', 'ые'],
                  ['ого', 'ой', 'ого', 'ых'],
                  ['ому', 'ой', 'ому', 'ым'],
                  [['ого', {0: 'ой', 1: 'ый'}], 'ую', 'ое', ['ых', 'ые']],
                  ['ым', 'ой', 'ым', 'ыми'],
                  ['ом', 'ой', 'ом', 'ых']]


def _ord_cases(prefix, group):
    def pick(postfix):
        if isinstance(postfix, dict):
            return prefix + postfix[group]
        if isinstance(postfix, list):
            return [pick(p) for p in postfix]
        return prefix + postfix

    return [[pick(postfix) for postfix in case] for case in CASE_POSTFIXES]


def _ord_classifier(prefixes, groups):
    if isinstance(groups, int):
        groups = {num: groups for num in prefixes}
    return {num: _ord_cases(prefix, groups[num]) for num, prefix in prefixes.items()}


ONES_ORD = {
    3: [['третий', 'третья', 'третье', 'третьи'],
        ['третьего', 'третьей', 'третьего', 'третьих'],
        ['третьему', 'третьей', 'третьему', 'третьим'],
        [['третьего', 'третий'], 'третью', 'третье', ['третьих', 'третьи']],
        ['третьим', 'третьей', 'третьим', 'третьими'],
        ['третьем', 'третьей', 'третьем', 'третьих']],
}
ONES_ORD.update(_ord_classifier(ONES_ORD_PREFIXES, ONES_ORD_POSTFIX_GROUPS))

TENS_PREFIXES = {1: 'один', 2: 'две', 3: 'три', 4: 'четыр', 5: 'пят',
                 6: 'шест', 7: 'сем', 8: 'восем', 9: 'девят'}
TENS = {0: ['десять', 'десяти', 'десяти', 'десять', 'десятью', 'десяти']}
TENS.update({
    num: [prefix + postfix for postfix in
          ('надцать', 'надцати', 'надцати', 'надцать', 'надцатью', 'надцати')]
    for num, prefix in TENS_PREFIXES.items()
})

TENS_ORD_PREFIXES = {0: 'десят'}
TENS_ORD_PREFIXES.update({num: p + 'надцат' for num, p in TENS_PREFIXES.items()})
TENS_ORD = _ord_classifier(TENS_ORD_PREFIXES, 1)

TWENTIES = {
    2: ['двадцать', 'двадцати', 'двадцати', 'двадцать', 'двадцатью', 'двадцати'],
    3: ['тридцать', 'тридцати', 'тридцати', 'тридцать', 'тридцатью', 'тридцати'],
    4: ['сорок', 'сорока', 'сорока', 'сорок', 'сорока', 'сорока'],
    5: ['пятьдесят', 'пятидесяти', 'пятидесяти', 'пятьдесят', 'пятьюдесятью', 'пятидесяти'],
    6: ['шестьдесят', 'шестидесяти', 'шестидесяти', 'шестьдесят', 'шестьюдесятью', 'шестидесяти'],
    7: ['семьдесят', 'семидесяти', 'семидесяти', 'семьдесят', 'семьюдесятью', 'семидесяти'],
    8: ['восемьдесят', 'восьмидесяти', 'восьмидесяти', 'восемьдесят', 'восемьюдесятью', 'восьмидесяти'],
    9: ['девяносто', 'девяноста', 'девяноста', 'девяносто', 'девяноста', 'девяноста'],
}

TWENTIES_ORD_PREFIXES = {2: 'двадцат', 3: 'тридцат', 4: 'сороков',
                         5: 'пятидесят', 6: 'шестидесят', 7: 'семидесят',
                         8: 'восьмидесят', 9: 'девяност'}
TWENTIES_ORD = _ord_classifier(
    TWENTIES_ORD_PREFIXES, {2: 1, 3: 1, 4: 0, 5: 1, 6: 1, 7: 1, 8: 1, 9: 1})

HUNDREDS = {
    1: ['сто', 'ста', 'ста', 'сто', 'ста', 'ста'],
    2: ['двести', 'двухсот', 'двумстам', 'двести', 'двумястами', 'двухстах'],
    3: ['триста', 'трёхсот', 'трёмстам', 'триста', 'тремястами', 'трёхстах'],
    4: ['четыреста', 'четырёхсот', 'четырёмстам', 'четыреста', 'четырьмястами', 'четырёхстах'],
    5: ['пятьсот', 'пятисот', 'пятистам', 'пятьсот', 'пятьюстами', 'пятистах'],
    6: ['шестьсот', 'шестисот', 'шестистам', 'шестьсот', 'шестьюстами', 'шестистах'],
    7: ['семьсот', 'семисот', 'семистам', 'семьсот', 'семьюстами', 'семистах'],
    8: ['восемьсот', 'восьмисот', 'восьмистам', 'восемьсот', 'восемьюстами', 'восьмистах'],
    9: ['девятьсот', 'девятисот', 'девятистам', 'девятьсот', 'девятьюстами', 'девятистах'],
}

HUNDREDS_ORD = _ord_classifier(
    {num: (case[1] if num != 1 else 'сот') for num, case in HUNDREDS.items()}, 1)

THOUSANDS_PREFIXES = {2: 'миллион', 3: 'миллиард', 4: 'триллион',
                      5: 'квадриллион', 6: 'квинтиллион', 7: 'секстиллион',
                      8: 'септиллион', 9: 'октиллион', 10: 'нониллион'}
THOUSANDS = {
    1: [['тысяча', 'тысячи', 'тысяч'],
        ['тысячи', 'тысяч', 'тысяч'],
        ['тысяче', 'тысячам', 'тысячам'],
        ['тысячу', 'тысячи', 'тысяч'],
        ['тысячей', 'тысячами', 'тысячами'],
        ['тысяче', 'тысячах', 'тысячах']]
}
THOUSANDS.update({
    num: [[prefix + postfix for postfix in case] for case in
          [('', 'а', 'ов'), ('а', 'ов', 'ов'), ('у', 'ам', 'ам'),
           ('', 'а', 'ов'), ('ом', 'ами', 'ами'), ('е', 'ах', 'ах')]]
    for num, prefix in THOUSANDS_PREFIXES.items()
})

THOUSANDS_ORD_PREFIXES = {1: 'тысячн'}
THOUSANDS_ORD_PREFIXES.update({num: p + 'н' for num, p in THOUSANDS_PREFIXES.items()})
THOUSANDS_ORD = _ord_classifier(THOUSANDS_ORD_PREFIXES, 1)

NEGWORD = 'минус'
POINTWORD = ('целая', 'целых', 'целых')

#: Канонические имена падежей по индексу CASE_INDEX — чтобы принимать
#: короткие алиасы ('g', 'i') и всё равно выбирать по ключу-слову.
CANON_CASES = ('nomn', 'gent', 'datv', 'accs', 'ablt', 'loct')

#: «целая» — прилагательное при числительном, а не частица: склоняется
#: по падежу И по числу. При целой части на «1» (кроме 11) согласование
#: идёт в единственном женском («одна целая», «одной целой», «одну
#: целую»), иначе — в множественном («две целых», «двум целым», «двумя
#: целыми»). В им./вин. множественное стоит в счётной форме (род. мн.),
#: поэтому там «целых», а не «целые».
POINTWORD_CASES = {
    'nomn': ('целая', 'целых'),
    'gent': ('целой', 'целых'),
    'datv': ('целой', 'целым'),
    'accs': ('целую', 'целых'),
    'ablt': ('целой', 'целыми'),
    'loct': ('целой', 'целых'),
}


# ---------------------------------------------------------------------------
# Движок
# ---------------------------------------------------------------------------

def _split3(n):
    s = str(n)
    chunks = []
    while len(s) > 3:
        chunks.append(s[:len(s) % 3 or 3])
        s = s[len(s) % 3 or 3:]
    chunks.append(s)
    return [int(c) for c in chunks]


def pluralize(n, forms):
    """Выбор формы существительного при числе: (1, 2-4, 5-0)."""
    if n % 100 in (11, 12, 13, 14):
        return forms[2]
    if n % 10 == 1:
        return forms[0]
    if n % 10 in (2, 3, 4):
        return forms[1]
    return forms[2]


def _thousands(scale, case):
    return THOUSANDS[scale][CASE_INDEX[case]]


def _chunk_cardinal(words, h, t, o, scale, case, gender, plural, animate):
    if h > 0:
        words.append(_element(HUNDREDS[h], case, gender, plural, animate))
    if t > 1:
        words.append(_element(TWENTIES[t], case, gender, plural, animate))
    if t == 1:
        words.append(_element(TENS[o], case, gender, plural, animate))
    elif o > 0:
        if scale == 1:
            g = 'femn'       # тысячи женского рода: двадцать одна тысяча
        elif scale > 1:
            g = 'masc'       # миллионы и выше — мужского: один миллион
        else:
            g = gender
        words.append(_element(ONES[o], case, g, plural, animate))


def _chunk_ordinal(words, h, t, o, scale, case, gender, plural, animate):
    if h > 0:
        if t == 0 and o == 0:
            words.append(_element(HUNDREDS_ORD[h], case, gender, plural, animate))
        else:
            words.append(_element(HUNDREDS[h], 'nomn', 'masc', False, False))
    if t > 1:
        if o == 0:
            words.append(_element(TWENTIES_ORD[t], case, gender, plural, animate))
        else:
            words.append(_element(TWENTIES[t], 'nomn', 'masc', False, False))
    if t == 1:
        words.append(_element(TENS_ORD[o], case, gender, plural, animate))
    elif o > 0:
        if scale == 0:
            words.append(_element(ONES_ORD[o], case, gender, plural, animate))
        elif o == 1 and h == 0 and t == 0:
            pass  # "тысяча ..." в порядковом контексте года: без "одна"
        elif scale == 1:
            words.append(_element(ONES[o], 'nomn', 'femn', False, False))
        else:
            words.append(_element(ONES[o], 'nomn', 'masc', False, False))


def _chunk_ordinal_join(h, t, o, scale, case, gender, plural, animate):
    """Слитная форма: двухтысячный, стодвадцатипятимиллионный."""
    parts = []
    if h > 1:
        parts.append(_element(HUNDREDS[h], 'gent', 'masc', False, False))
    elif h == 1:
        parts.append(_element(HUNDREDS[1], 'nomn', 'masc', False, False))  # стО-, не стА-
    if t == 9:
        parts.append(_element(TWENTIES[9], 'nomn', 'masc', False, False))  # девяностО-
    elif t > 1:
        parts.append(_element(TWENTIES[t], 'gent', 'masc', False, False))
    if t == 1:
        parts.append(_element(TENS[o], 'gent', 'masc', False, False))
    elif o > 0:
        if o == 1 and t != 1:
            if not (t == 0 and h == 0):
                parts.append(_element(ONES[1], 'nomn', 'neut', False, False))  # одно-
        else:
            parts.append(_element(ONES[o], 'gent', 'masc', False, False))
    parts.append(_element(THOUSANDS_ORD[scale], case, gender, plural, animate))
    return ''.join(parts)


def _int2words(n, cardinal, case, gender, plural, animate):
    case = case if case in CASE_INDEX else 'nomn'
    if n < 0:
        return NEGWORD + ' ' + _int2words(-n, cardinal, case, gender, plural, animate)
    if n == 0:
        table = ONES if cardinal else ONES_ORD
        return _element(table[0], case, gender, plural, animate)

    chunks = _split3(n)
    top = len(chunks) - 1
    lowest_nonzero = top - max(i for i, c in enumerate(chunks) if c != 0)
    joined_ordinal = not cardinal and chunks[-1] == 0

    words = []
    for i, chunk in enumerate(chunks):
        scale = top - i
        if chunk == 0:
            continue
        h, t, o = chunk // 100, chunk // 10 % 10, chunk % 10
        if cardinal:
            _chunk_cardinal(words, h, t, o, scale, case, gender, plural, animate)
            if scale > 0:
                words.append(pluralize(chunk, _thousands(scale, case)))
        elif joined_ordinal and scale == lowest_nonzero:
            words.append(_chunk_ordinal_join(h, t, o, scale, case, gender, plural, animate))
        else:
            # не последний значащий кусок порядкового — количественные слова
            if scale == lowest_nonzero:
                _chunk_ordinal(words, h, t, o, scale, case, gender, plural, animate)
            else:
                _chunk_ordinal(words, h, t, o, 1 if scale == 1 else 2 if scale > 1 else 0,
                               'nomn', gender, False, False)
            if scale > 0:
                t_case = case if scale == lowest_nonzero else 'nomn'
                words.append(pluralize(chunk, _thousands(scale, t_case)))
    return ' '.join(words)


# ---------------------------------------------------------------------------
# Публичный API
# ---------------------------------------------------------------------------

def cardinal(n, case='nomn', gender='masc', plural=False, animate=False):
    """Количественное: cardinal(2543, 'ablt') -> 'двумя тысячами пятьюстами сорока тремя'."""
    return _int2words(int(n), True, case, gender, plural, animate)


def ordinal(n, case='nomn', gender='masc', plural=False, animate=False):
    """Порядковое: ordinal(2025, 'loct') -> 'две тысячи двадцать пятом'."""
    return _int2words(int(n), False, case, gender, plural, animate)


def join_prefix(n):
    """Соединительная основа числа для сложных слов: 25 -> 'двадцатипяти'.

    ПОЧЕМУ отдельная функция: в сложном слове («двадцатипятитонный»,
    «стопятидесятилетие») число стоит не в падеже фразы, а в застывшей
    родительной основе и пишется слитно со вторым корнем. Это та же
    основа, что у слитных порядковых («двухтысячный»), поэтому таблицы
    общие с _chunk_ordinal_join. None — основы нет (число от миллиона),
    вызывающий тогда читает число обычно.
    """
    n = int(n)
    if n <= 0:
        return None
    if n >= 1000:
        if n >= 10 ** 6:
            return None
        head = join_prefix(n // 1000) if n // 1000 > 1 else ''
        rest = n % 1000
        # «тысячелетие», «двухтысячелетие»: у КРУГЛЫХ тысяч перед корнем
        # стоит связанная основа «тысяче-».
        if not rest:
            return head + 'тысяче'
        # Некруглые («1500-летие») раньше давали None, и слово распадалось
        # на число и обрубок корня: «тысяча пятисотого-летие». При остатке
        # «тысяча» остаётся назывной формой, а остаток идёт своей
        # родительной основой: 1500 -> «тысячапятисот-» («тысячапятисотлетие»,
        # «тысячадевятисотлетний»).
        return head + 'тысяча' + join_prefix(rest)
    h, t, o = n // 100, n // 10 % 10, n % 10
    parts = []
    if h > 1:
        parts.append(_element(HUNDREDS[h], 'gent', 'masc', False, False))
    elif h == 1:
        parts.append(_element(HUNDREDS[1], 'nomn', 'masc', False, False))  # стО-
    if t == 9:
        parts.append(_element(TWENTIES[9], 'nomn', 'masc', False, False))  # девяностО-
    elif t > 1:
        parts.append(_element(TWENTIES[t], 'gent', 'masc', False, False))
    if t == 1:
        parts.append(_element(TENS[o], 'gent', 'masc', False, False))
    elif o == 1:
        parts.append(_element(ONES[1], 'nomn', 'neut', False, False))  # однО-
    elif o > 1:
        parts.append(_element(ONES[o], 'gent', 'masc', False, False))
    return ''.join(parts)


def canon_case(case):
    """Падеж к каноническому имени: 'g' -> 'gent', мусор -> 'nomn'."""
    return CANON_CASES[CASE_INDEX[case]] if case in CASE_INDEX else 'nomn'


def scale_forms(order, case='nomn'):
    """Формы слова разряда в падеже: (ед., 2-4, 5-0).

    scale_forms(2, 'loct') -> ('миллионе', 'миллионах', 'миллионах').
    order — как в THOUSANDS: 1 тысяча, 2 миллион, 3 миллиард,
    4 триллион. Нужно там, где разряд согласуется с числительным не в
    родительном («полутора миллионах»), а в падеже фразы: в SCALES
    лежит только тройка именительного.
    """
    return tuple(THOUSANDS[order][CASE_INDEX[canon_case(case)]])


def _sing_agree(n):
    """Согласуется ли счётное слово при n в ЕДИНСТВЕННОМ числе: 1, 21, 101…

    «одна целая», «двадцать одна сотая» — но «одиннадцать сотых».
    """
    return n % 10 == 1 and n % 100 != 11


def fraction_denominator(frac, ndigits, case='nomn'):
    """Знаменатель дроби, согласованный с числителем.

    Знаменатель — порядковое женского рода («десятая», «сотая»), и число
    у него задаёт ЧИСЛИТЕЛЬ: «одна десятая» (ед.ч.) против «две/пять
    десятых». В им./вин. множественное стоит в счётной форме, то есть в
    родительном («пять десятых»); в косвенных падежах счётной формы нет
    и знаменатель идёт в том же падеже, что числитель («двум десятым»,
    «двумя десятыми», «о двух десятых»).
    """
    c = canon_case(case)
    denom = 10 ** ndigits
    if _sing_agree(frac):
        return ordinal(denom, case=c, gender='femn')
    return ordinal(denom, case='gent' if c in ('nomn', 'accs') else c,
                   gender='femn', plural=True)


def decimal(value, case='nomn', style='full'):
    """Десятичная дробь во всех падежах.

    decimal('3.14')          -> 'три целых четырнадцать сотых'
    decimal('3,4', 'gent')   -> 'трёх целых четырёх десятых'
    decimal('3,4', 'datv')   -> 'трём целым четырём десятым'
    decimal('1,2', 'ablt')   -> 'одной целой двумя десятыми'

    Склоняются ОБЕ части: целая согласуется с «целая/целых», дробная —
    со знаменателем (см. fraction_denominator). style='short' даёт
    разговорное чтение «четыре и шесть десятых» (тоже склоняемое).

    value — str, чтобы не терять незначащие нули ('0.50' ->
    'пятьдесят сотых').
    """
    s = str(value).replace(',', '.').strip()
    c = canon_case(case)
    neg = s.startswith('-')
    if neg:
        s = s[1:]
    minus = NEGWORD + ' ' if neg else ''
    if '.' not in s:
        return minus + cardinal(int(s or 0), case=c)
    left, right = s.split('.')
    li, ri = int(left or 0), int(right)
    frac = (f"{cardinal(ri, case=c, gender='femn')} "
            f"{fraction_denominator(ri, len(right), c)}")
    if style == 'short':
        # разговорное: «четыре и шесть десятых». Целая часть здесь —
        # обычное числительное (мужского рода, при нём нет «целой»),
        # союз «и» не склоняется, дробная часть — та же конструкция.
        return f'{minus}{cardinal(li, case=c)} и {frac}'
    whole = POINTWORD_CASES[c][0 if _sing_agree(li) else 1]
    return f"{minus}{cardinal(li, case=c, gender='femn')} {whole} {frac}"
