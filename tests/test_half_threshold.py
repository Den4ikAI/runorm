"""Порог узусного чтения «,5»: HALF_MAX_WHOLE.

Почему порог, а не правило: эталон синтетики на этой развилке
самопротиворечив (см. docs/policy-decisions.md, развилка 6). Устойчивый
перевес в данных есть ровно в одном месте — при двузначной целой части
эталон читает дробью 32 раза из 36. Это и закреплено: «двенадцать с
половиной» остаётся законным вариантом в списке кандидатов, но первым
идёт «двенадцать целых пять десятых».
"""

import sys

import pytest

sys.path.insert(0, "src")

from runorm.renderers import HALF_MAX_WHOLE, render_decimal  # noqa: E402


# --- малая целая часть: узусное чтение первое ---------------------------
@pytest.mark.parametrize("src,expect", [
    ("1.5", "полтора"),
    ("2.5", "два с половиной"),
    ("5.5", "пять с половиной"),
    ("9.5", "девять с половиной"),
])
def test_small_whole_part_reads_as_half(src, expect):
    assert render_decimal(src)[0] == expect


@pytest.mark.parametrize("case,expect", [
    ("gent", "двух с половиной"),
    ("datv", "двум с половиной"),
    ("ablt", "двумя с половиной"),
])
def test_small_whole_part_inflects(case, expect):
    assert render_decimal("2.5", case)[0] == expect


# --- двузначная целая часть: первой идёт дробь --------------------------
@pytest.mark.parametrize("src,expect", [
    ("10.5", "десять целых пять десятых"),
    ("12.5", "двенадцать целых пять десятых"),
    ("36.5", "тридцать шесть целых пять десятых"),
    ("120.5", "сто двадцать целых пять десятых"),
])
def test_big_whole_part_reads_as_fraction(src, expect):
    assert render_decimal(src)[0] == expect


def test_big_whole_part_keeps_half_as_candidate():
    """Чтение не выброшено: оно грамматично и нужно скорингу читателя."""
    cands = render_decimal("12.5")
    assert "двенадцать с половиной" in cands
    assert cands[0] != "двенадцать с половиной"


def test_threshold_boundary_is_ten():
    """Граница именно между 9 и 10, а не «где-то около»."""
    assert HALF_MAX_WHOLE == 10
    assert "половиной" in render_decimal(f"{HALF_MAX_WHOLE - 1}.5")[0]
    assert "половиной" not in render_decimal(f"{HALF_MAX_WHOLE}.5")[0]


# --- порог не отменяет прежних запретов --------------------------------
def test_zero_and_negative_unchanged():
    assert "половин" not in render_decimal("0.5")[0]
    assert render_decimal("-7.5")[0] == "минус семь целых пять десятых"


def test_non_half_fraction_unchanged():
    """Порог касается только «,5»; остальные дроби он не трогает."""
    assert render_decimal("12.4")[0] == "двенадцать целых четыре десятых"
    assert render_decimal("2.4")[0] == "две целых четыре десятых"


def test_short_style_unchanged_by_threshold():
    """В разговорном стиле узусного «,5» не было и до порога."""
    assert render_decimal("2.5", style="short")[0] == "два и пять десятых"
    assert render_decimal("12.5", style="short")[0] == \
        "двенадцать и пять десятых"
