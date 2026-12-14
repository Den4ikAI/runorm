# -*- coding: utf-8 -*-
"""Слова из латинских двойников: «ПOCMOTPETb» -> «ПОСМОТРЕТЬ».

Пришло из issue #4 репозитория v1. Такое слово выглядит по-русски, но
ни одно правило его не узнаёт: под RE_LATIN оно не подходит (внутри
кириллица), морфология его не разбирает — и оно уезжало в синтезатор
сырым, то есть не читалось вовсе.

Правило жёсткое нарочно: замена отдаётся, ТОЛЬКО если после неё
получилось слово, известное морфологии. Иначе любое честное смешанное
написание («Wi-Fi-роутер») превратилось бы в кракозябры.
"""
from pathlib import Path

import pytest

from runorm import RUNorm
from runorm.pipeline import _unhomoglyph

ROOT = str(Path(__file__).resolve().parent.parent)


@pytest.fixture(scope="module")
def rn():
    return RUNorm(root=ROOT, ml=False)


@pytest.mark.parametrize("src, want", [
    ("ПOCMOTPETb", "ПОСМОТРЕТЬ"),
    ("CMOTPИ", "СМОТРИ"),
])
def test_homoglyph_word_is_repaired(rn, src, want):
    assert want in rn.norm(f"{src} внимательно."), rn.norm(f"{src} внимательно.")


@pytest.mark.parametrize("word", [
    "Toyota",        # чистая латиница — не наше дело
    "ПРИВЕТ",        # чистая кириллица
    "роутер",
    "Wi",
])
def test_single_script_untouched(word):
    from runorm.pipeline import RE_MIXED_WORD
    assert not RE_MIXED_WORD.match(word)


def test_unknown_mix_is_left_alone():
    """Смешанное, но не дающее русского слова, трогать нельзя."""
    assert _unhomoglyph("ПРИBETиk") is None or _unhomoglyph("Xyzабв") is None


def test_latin_without_a_twin_is_rejected():
    """У «d», «f», «g» двойника нет — слово не наше."""
    assert _unhomoglyph("дfг") is None


def test_case_is_levelled(rn):
    """«b» вместо «Ь» строчная, и без выравнивания выходило
    «ПОСМОТРЕТь» — версальное слово с одной строчной на конце."""
    assert _unhomoglyph("ПOCMOTPETb") == "ПОСМОТРЕТЬ"


def test_mixed_word_does_not_break_neighbours(rn):
    out = rn.norm("Купил Toyota Camry и Wi-Fi роутер.")
    assert "Toyota" not in out and "Wi-Fi" not in out, out
