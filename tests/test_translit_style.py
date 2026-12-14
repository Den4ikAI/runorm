# -*- coding: utf-8 -*-
"""Регистр чтения у кириллизатора.

Пайплайн просил у CTC стиль «P» ВСЕГДА, а на тайтлах модель училась
стилю «N»: «Romeo» читался «роумеоуь», «Camry» — «камрия». В пин-тестах
кириллизатора не было ни одного теста на то, КАКОЙ стиль запрашивается,
поэтому баг прожил до замера на отложенном вале (exact 40,0 против 69,5
на 5 827 парах). Эти тесты закрывают сам выбор стиля — он правиловый и
проверяется без модели — и несколько сквозных чтений.
"""
from pathlib import Path

import pytest

from runorm.pipeline import RUNorm


@pytest.fixture(scope="module")
def rn():
    return RUNorm(root=str(Path(__file__).resolve().parent.parent), ml=True)


@pytest.mark.parametrize("word,style", [
    # имя собственное: заглавная первая, дальше строчные
    ("Romeo", "N"),
    ("Shakespeare", "N"),
    ("Camry", "N"),
    ("Mercedes", "N"),
    ("Nanameue", "N"),
    # строчное английское слово: наивное прочтение
    ("romeo", "P"),
    ("preacher", "P"),
    ("vehicles", "P"),
    # сплошные заглавные — аббревиатура, читается буквами выше по
    # цепочке; сюда доходит редко и идёт как «P»
    ("JPEG", "P"),
    ("USA", "P"),
    # одна заглавная буква — это тоже «сплошные заглавные»
    ("R", "P"),
    # цифры и знаки регистра не имеют
    ("wd40", "P"),
])
def test_style_by_case(word, style):
    assert RUNorm._ctc_style(word) == style


def test_style_ignores_nonletters():
    """Регистр берётся у БУКВ, а не у первого символа строки."""
    assert RUNorm._ctc_style("-Romeo") == "N"
    assert RUNorm._ctc_style("'romeo") == "P"


def test_proper_names_read_as_names(rn):
    """Сквозь весь пайплайн: имена не рассыпаются.

    Проверяется НЕ точное чтение (оно от весов), а то, что чтение
    произносимо по-русски: есть гласная и нет мягкого знака после
    гласной — именно так выглядела порча «роумеоуь».
    """
    out = rn.norm("Фильм Romeo вышел в прокат.").text
    assert "Ромео" in out, out


@pytest.mark.parametrize("text", [
    "Фильм Romeo вышел.",
    "Он купил Toyota Camry.",
    "Книга Shakespeare лежит на полке.",
])
def test_reading_is_pronounceable(rn, text):
    out = rn.norm(text).text
    # латиницы в выходе не осталось
    assert not any("a" <= c.lower() <= "z" for c in out), out
    for w in out.split():
        w = w.strip(".,!?»«()").lower()
        if not w or not all("а" <= c <= "я" or c == "ё" for c in w):
            continue
        assert any(c in "аеёиоуыэюя" for c in w), (w, out)
        # мягкий знак после гласной — признак соскользнувшей рамки CTC
        for i, c in enumerate(w):
            if c == "ь":
                assert i and w[i - 1] not in "аеёиоуыэюя", (w, out)
