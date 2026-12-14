# -*- coding: utf-8 -*-
"""Падеж десятичной дроби.

Дробь — не одно слово, а конструкция из двух согласованных групп:
«ЧИСЛИТЕЛЬНОЕ целая/целых + ЧИСЛИТЕЛЬНОЕ десятая/десятых». Падеж на неё
приходит извне (предлог, квазипредлог меры, глагольное управление), и
склоняться должны ОБЕ части:

    им.   три целых четыре десятых
    род.  трёх целых четырёх десятых
    дат.  трём целым четырём десятым
    вин.  три целых четыре десятых
    тв.   тремя целыми четырьмя десятыми
    предл. трёх целых четырёх десятых

Число у «целая» задаёт целая часть, у знаменателя — числитель, и задают
они его независимо: «пятью целыми ОДНОЙ десятой», «одной целой ПЯТЬЮ
десятыми». В им./вин. множественное стоит в счётной форме, то есть в
родительном («две целых пять десятых»), в косвенных падежах счётной
формы нет («двум целым пяти десятым»).
"""

import sys

import pytest

sys.path.insert(0, "src")
from runorm.numword import decimal, fraction_denominator  # noqa: E402
from runorm.pipeline import RUNorm  # noqa: E402
from runorm.renderers import (ALL_CASES, decimal_in_case,  # noqa: E402
                              render_decimal)


@pytest.fixture(scope="module")
def rn():
    return RUNorm(".", ml=True)


@pytest.fixture(scope="module")
def rn_short():
    """Тот же пайплайн с разговорным стилем дроби."""
    return RUNorm(".", ml=True, policy={"decimal_style": "short"})


# --- склонение обеих частей по всем падежам ------------------------------
@pytest.mark.parametrize("case,expect", [
    ("nomn", "три целых четыре десятых"),
    ("gent", "трёх целых четырёх десятых"),
    ("datv", "трём целым четырём десятым"),
    ("accs", "три целых четыре десятых"),
    ("ablt", "тремя целыми четырьмя десятыми"),
    ("loct", "трёх целых четырёх десятых"),
])
def test_all_cases_decline_both_parts(case, expect):
    assert decimal("3,4", case) == expect


# --- согласование числителя со знаменателем -----------------------------
@pytest.mark.parametrize("value,case,expect", [
    # числитель 1: знаменатель в ЕДИНСТВЕННОМ («одна десятая»), а не
    # в счётной форме — ровно та ошибка, что давала «одной десятых»
    ("1,1", "nomn", "одна целая одна десятая"),
    ("1,1", "gent", "одной целой одной десятой"),
    ("1,1", "datv", "одной целой одной десятой"),
    ("1,1", "accs", "одну целую одну десятую"),
    ("1,1", "ablt", "одной целой одной десятой"),
    ("1,1", "loct", "одной целой одной десятой"),
    # числитель 2: счётная форма в им./вин., свой падеж в косвенных
    ("1,2", "nomn", "одна целая две десятых"),
    ("1,2", "gent", "одной целой двух десятых"),
    ("1,2", "datv", "одной целой двум десятым"),
    ("1,2", "accs", "одну целую две десятых"),
    ("1,2", "ablt", "одной целой двумя десятыми"),
    ("1,2", "loct", "одной целой двух десятых"),
    # числитель 5
    ("1,5", "nomn", "одна целая пять десятых"),
    ("1,5", "gent", "одной целой пяти десятых"),
    ("1,5", "datv", "одной целой пяти десятым"),
    ("1,5", "ablt", "одной целой пятью десятыми"),
])
def test_numerator_agrees_with_denominator(value, case, expect):
    assert decimal(value, case) == expect


@pytest.mark.parametrize("value,case,expect", [
    # целая часть и числитель согласуются НЕЗАВИСИМО друг от друга
    ("5,1", "ablt", "пятью целыми одной десятой"),
    ("1,5", "ablt", "одной целой пятью десятыми"),
    ("5,1", "nomn", "пять целых одна десятая"),
    ("2,5", "datv", "двум целым пяти десятым"),
    ("21,1", "nomn", "двадцать одна целая одна десятая"),
    ("11,11", "nomn", "одиннадцать целых одиннадцать сотых"),
])
def test_whole_and_numerator_agree_independently(value, case, expect):
    assert decimal(value, case) == expect


@pytest.mark.parametrize("frac,ndigits,case,expect", [
    (1, 1, "nomn", "десятая"),
    (1, 1, "datv", "десятой"),
    (1, 2, "accs", "сотую"),
    (2, 1, "nomn", "десятых"),     # счётная форма = род. мн.
    (2, 1, "accs", "десятых"),     # в вин. тоже счётная, не «десятые»
    (2, 1, "datv", "десятым"),
    (5, 1, "ablt", "десятыми"),
    (11, 2, "nomn", "сотых"),      # 11 — не «одна», несмотря на цифру 1
    (21, 2, "nomn", "сотая"),
    (4, 4, "gent", "десятитысячных"),
])
def test_denominator_form(frac, ndigits, case, expect):
    assert fraction_denominator(frac, ndigits, case) == expect


# --- краевые значения целой части ---------------------------------------
@pytest.mark.parametrize("case,expect", [
    ("nomn", "ноль целых пять десятых"),
    ("gent", "ноля целых пяти десятых"),
    ("accs", "ноль целых пять десятых"),
])
def test_zero_whole_part(case, expect):
    """«0,5» — полное чтение: «ноль с половиной» не по-русски."""
    assert decimal("0,5", case) == expect


def test_zero_whole_part_never_reads_as_half():
    assert not any("половин" in c for c in render_decimal("0.5"))
    assert not any("половин" in c for c in render_decimal("0.5", "gent"))


@pytest.mark.parametrize("case,expect", [
    ("nomn", "минус три целых четыре десятых"),
    ("gent", "минус трёх целых четырёх десятых"),
    ("ablt", "минус тремя целыми четырьмя десятыми"),
])
def test_negative(case, expect):
    assert decimal("-3,4", case) == expect


def test_no_fraction_part_falls_back_to_cardinal():
    assert decimal("7", "gent") == "семи"
    assert decimal_in_case("7", "datv") == "семи"


def test_significant_zeros_are_kept():
    """Строка, а не float: «0,50» — пятьдесят сотых, не пять десятых."""
    assert decimal("0.50", "gent") == "ноля целых пятидесяти сотых"
    assert decimal("3,125", "gent") == "трёх целых ста двадцати пяти тысячных"


def test_nominative_reading_unchanged():
    """Старое поведение именительного — опорное, его ломать нельзя."""
    assert decimal("3.14") == "три целых четырнадцать сотых"
    assert decimal("2,5") == "две целых пять десятых"
    assert decimal("0.1") == "ноль целых одна десятая"


# --- render_decimal: падеж и стиль --------------------------------------
@pytest.mark.parametrize("case", ["nomn", "gent", "datv", "accs", "ablt",
                                  "loct"])
def test_render_decimal_first_candidate_is_in_requested_case(case):
    assert render_decimal("3,4", case)[0] == decimal("3,4", case)


def test_render_decimal_keeps_other_cases_as_candidates():
    """Прочие падежи остаются в списке — они для скоринга читателем."""
    cands = render_decimal("3,4", "gent")
    assert decimal("3,4", "nomn") in cands and decimal("3,4", "ablt") in cands


@pytest.mark.parametrize("case,expect", [
    ("nomn", "полтора"),
    ("accs", "полтора"),
    ("gent", "полутора"),
    ("datv", "полутора"),
])
def test_half_usage_declines(case, expect):
    """«1,5» -> «полтора/полутора»: узус «,5» тоже знает падеж."""
    assert render_decimal("1,5", case)[0] == expect


def test_half_usage_for_bigger_whole_part():
    assert render_decimal("2,5", "datv")[0] == "двум с половиной"
    assert render_decimal("2,5", "ablt")[0] == "двумя с половиной"


@pytest.mark.parametrize("case,expect", [
    ("nomn", "четыре и шесть десятых"),
    ("gent", "четырёх и шести десятых"),
    ("datv", "четырём и шести десятым"),
    ("ablt", "четырьмя и шестью десятыми"),
])
def test_short_style_declines_too(case, expect):
    """Разговорный стиль — тоже конструкция, и он тоже склоняется."""
    assert decimal("4,6", case, style="short") == expect
    assert render_decimal("4,6", case, style="short")[0] == expect


@pytest.mark.parametrize("chosen,rejected", [("short", "full"),
                                             ("full", "short")])
def test_style_chosen_family_comes_first_as_a_block(chosen, rejected):
    """Выбранное семейство идёт блоком: срез из начала не выводит из стиля.

    Именно на это опирается ветка decimal, где из кандидатов выбирает
    читатель: отбирать по подстроке « и » ненадёжно (в косвенных падежах
    это «четырёх и шести десятых»), а блок в начале списка — надёжно.
    """
    cands = render_decimal("4,6", "gent", style=chosen)
    mine = [decimal("4,6", c, style=chosen) for c in ALL_CASES]
    theirs = [decimal("4,6", c, style=rejected) for c in ALL_CASES]
    assert max(cands.index(c) for c in mine) \
        < min(cands.index(c) for c in theirs)


def test_case_aliases_accepted():
    assert decimal("3,4", "g") == decimal("3,4", "gent")
    assert render_decimal("3,4", "i")[0] == decimal("3,4", "ablt")


def test_unknown_case_falls_back_to_nominative():
    assert decimal("3,4", "voct") == decimal("3,4", "nomn")


# --- сквозные проверки пайплайна ----------------------------------------
@pytest.mark.parametrize("src,expect", [
    # процент: падеж от управителя и от предлога
    ("Доля не превышает 3,4 %.", "трёх целых четырёх десятых процента"),
    ("Инфляция замедлилась с 8,9 до 7,4%.",
     "до семи целых четырёх десятых процента"),
    ("Стоп-лосс он ставит на 1,8% ниже входа.",
     "на одну целую восемь десятых процента"),
    ("Доходность около 15,4% годовых.",
     "около пятнадцати целых четырёх десятых процента"),
    # мера с единицей
    ("Около 1,2 кг тыквы очистите и нарежьте.",
     "Около одной целой двух десятых килограмма"),
    ("Эвакуационные пути шириной менее 1,2 м не допускаются.",
     "менее одной целой двух десятых метра"),
    ("Планета потеплела на 1,2 °C.", "на одну целую две десятых градуса"),
    # деньги с разрядом
    ("Капитализация рынка вернулась к $3,2 трлн.",
     "к трём целым двум десятым триллиона долларов"),
    ("Выручка выросла до $1,2 млрд.",
     "до одной целой двух десятых миллиарда долларов"),
    # дробь с нулевой целой частью — и в назывной позиции именительный
    ("Перец пикируют в стаканчики объёмом 0,5 л.",
     "объёмом ноль целых пять десятых литра"),
    ("Комиссия 0,1%, плечо 10x.", "ноль целых одна десятая процента"),
    # диапазон с дробными границами
    ("Нормой считается диапазон 3,9–6,1 ммоль/л.",
     "от трёх целых девяти десятых до шести целых одной десятой"),
])
def test_pipeline_case(rn, src, expect):
    assert expect in rn.norm(src).text


def test_pipeline_zero_whole_part_is_not_half(rn):
    assert "половин" not in rn.norm("Отстрочите на 0,5 см от сгиба.").text


def test_pipeline_negative_fraction(rn):
    got = rn.norm("Прогноз: до −7,5 °C к утру.").text
    assert "до минус семи с половиной" in got


# --- политика decimal_style действует во ВСЕХ ветках --------------------
@pytest.mark.parametrize("src,full,short", [
    # голая дробь
    ("Вес 4,6.", "четыре целых шесть десятых", "четыре и шесть десятых"),
    # мера
    ("Получилось 4,6 литра.", "четыре целых шесть десятых литра",
     "четыре и шесть десятых литра"),
    # процент
    ("Ставка 4,6 %.", "четыре целых шесть десятых процента",
     "четыре и шесть десятых процента"),
    # деньги с разрядом (и падеж от предлога разом)
    ("Выручка выросла до $1,2 млрд.",
     "до одной целой двух десятых миллиарда долларов",
     "до одного и двух десятых миллиарда долларов"),
    # разряд без валюты
    ("Сеть обработала 1,4 млн транзакций.",
     "одна целая четыре десятых миллиона",
     "один и четыре десятых миллиона"),
    # дробь внутри диапазона
    ("Норма 3,9–6,1 ммоль/л.", "от трёх целых девяти десятых",
     "от трёх и девяти десятых"),
])
def test_decimal_style_policy_everywhere(rn, rn_short, src, full, short):
    assert full in rn.norm(src).text
    assert short in rn_short.norm(src).text


# --- дробь при слове разряда --------------------------------------------
@pytest.mark.parametrize("src,expect", [
    # «1,5 + разряд» эталон читает узусом, и разряд согласуется с
    # «полтора/полутора», а не стоит в застывшем родительном
    ("Сбербанк заработал 1,5 трлн ₽ чистой прибыли.",
     "полтора триллиона рублей"),
    ("Прибыль банка достигла €1,5 млрд.", "полутора миллиардов евро"),
    ("Министерство завершило год с 1,5 трлн ₽ дефицита.",
     "полутора триллионами рублей"),
    ("Речь о 1,5 млн.", "о полутора миллионах"),
    # прочие целые части — полное чтение, разряд в родительном ед.
    ("Цена от €3,5 тысяч.", "трёх целых пяти десятых тысячи евро"),
    ("Выручка выросла до $1,2 млрд.",
     "одной целой двух десятых миллиарда долларов"),
])
def test_pipeline_scale_fraction(rn, src, expect):
    assert expect in rn.norm(src).text


@pytest.mark.parametrize("value,case,expect", [
    ("1,5", "nomn", "полтора триллиона"),
    ("1,5", "gent", "полутора триллионов"),
    ("1,5", "ablt", "полутора триллионами"),
    ("1,5", "loct", "полутора триллионах"),
    ("2,5", "gent", "двух целых пяти десятых триллиона"),
    ("1,2", "datv", "одной целой двум десятым триллиона"),
])
def test_render_scale_fraction(value, case, expect):
    from runorm.renderers import render_scale_fraction
    assert render_scale_fraction(value, "трлн", case) == expect
