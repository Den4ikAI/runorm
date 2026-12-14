# -*- coding: utf-8 -*-
import pytest

from runorm.numword import cardinal, decimal, ordinal


@pytest.mark.parametrize("n,kwargs,expected", [
    (1, {}, "один"),
    (1, {"gender": "femn"}, "одна"),
    (1, {"gender": "neut"}, "одно"),
    (1, {"plural": True}, "одни"),
    (2, {"gender": "femn"}, "две"),
    (2, {"case": "gent"}, "двух"),
    (2, {"case": "accs", "animate": True}, "двух"),
    (2, {"case": "accs"}, "два"),
    (1, {"case": "accs", "gender": "femn"}, "одну"),
    (5, {"case": "ablt"}, "пятью"),
    (8, {"case": "ablt"}, "восемью"),
    (11, {"case": "gent"}, "одиннадцати"),
    (17, {"case": "datv"}, "семнадцати"),
    (40, {"case": "gent"}, "сорока"),
    (50, {"case": "loct"}, "пятидесяти"),
    (90, {"case": "datv"}, "девяноста"),
    (100, {"case": "gent"}, "ста"),
    (300, {"case": "ablt"}, "тремястами"),
    (500, {"case": "datv"}, "пятистам"),
    (21, {"case": "accs", "gender": "femn"}, "двадцать одну"),
    (0, {}, "ноль"),
    (-7, {"case": "datv"}, "минус семи"),
    (1000, {}, "одна тысяча"),
    (2000, {}, "две тысячи"),
    (5000, {"case": "gent"}, "пяти тысяч"),
    (1000000, {}, "один миллион"),
    (5000000, {"case": "gent"}, "пяти миллионов"),
    (2543, {"case": "ablt"}, "двумя тысячами пятьюстами сорока тремя"),
    (1849, {}, "одна тысяча восемьсот сорок девять"),
])
def test_cardinal(n, kwargs, expected):
    assert cardinal(n, **kwargs) == expected


@pytest.mark.parametrize("n,kwargs,expected", [
    (1, {}, "первый"),
    (2, {"case": "loct"}, "втором"),
    (2, {"gender": "femn"}, "вторая"),
    (3, {"case": "gent"}, "третьего"),
    (3, {"gender": "femn", "case": "accs"}, "третью"),
    (8, {}, "восьмой"),
    (12, {"case": "gent"}, "двенадцатого"),
    (17, {}, "семнадцатый"),
    (40, {}, "сороковой"),
    (90, {"case": "loct", "plural": True}, "девяностых"),
    (100, {}, "сотый"),
    (300, {}, "трёхсотый"),
    (1000, {}, "тысячный"),
    (2000, {}, "двухтысячный"),
    (1000000, {}, "миллионный"),
    (2025, {"case": "loct"}, "две тысячи двадцать пятом"),
    (1849, {"case": "loct"}, "тысяча восемьсот сорок девятом"),
    (1961, {"case": "gent"}, "тысяча девятьсот шестьдесят первого"),
])
def test_ordinal(n, kwargs, expected):
    assert ordinal(n, **kwargs) == expected


@pytest.mark.parametrize("value,expected", [
    ("3.14", "три целых четырнадцать сотых"),
    ("1.5", "одна целая пять десятых"),
    ("0.1", "ноль целых одна десятая"),
    ("2,5", "две целых пять десятых"),
])
def test_decimal(value, expected):
    assert decimal(value) == expected


def test_case_aliases():
    # v1-алиасы и pymorphy-имена дают одно и то же
    assert cardinal(5, case="g") == cardinal(5, case="gent") == "пяти"
    assert ordinal(5, case="p") == ordinal(5, case="loct") == "пятом"
