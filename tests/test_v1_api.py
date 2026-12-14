# -*- coding: utf-8 -*-
"""Совместимость с API RUNorm v1.

Весь уже написанный людьми код зовёт пакет так:

    from runorm import RUNorm
    normalizer = RUNorm()
    normalizer.load(model_size="big", device="cpu", workdir="./cache")
    print(normalizer.norm(text))

В v2 загрузка переехала в конструктор, а `norm` стал возвращать разбор
вместо строки. Оба расхождения ломали бы старый код МОЛЧА: `print`
напечатал бы `Result(text=...)`, склейка со строкой упала бы. Поэтому
`Result` — наследник `str`, а `load` принимает старые аргументы.
"""

from pathlib import Path

import pytest

from runorm import RUNorm, Result

ROOT = str(Path(__file__).resolve().parent.parent)


@pytest.fixture(scope="module")
def rn():
    return RUNorm(root=ROOT, ml=False)


def test_v1_call_shape(rn):
    """Точная форма вызова из README v1."""
    out = rn.load(model_size="big", device="cpu").norm("Ему 21 год.")
    assert isinstance(out, str)
    assert out == "Ему двадцать один год."


def test_result_is_a_string(rn):
    r = rn.norm("Ему 21 год.")
    assert isinstance(r, str) and isinstance(r, Result)
    assert str(r) == r.text
    assert r + " Конец." == "Ему двадцать один год. Конец."
    assert r.upper().startswith("ЕМУ")
    assert f"{r}" == r.text
    assert "двадцать один" in r


def test_result_keeps_edits(rn):
    r = rn.norm("Ему 21 год.")
    assert r.edits and r.edits[0].before == "21"


def test_result_repr_is_not_a_trap():
    """repr не должен притворяться строкой — иначе отладка врёт."""
    r = Result("текст", [])
    assert repr(r).startswith("Result(")


def test_load_returns_self(rn):
    assert rn.load() is rn


def test_load_unknown_model_size_does_not_raise(rn):
    """У v2 размер один; старый аргумент принимается и игнорируется."""
    assert rn.load(model_size="small").norm("Ему 21 год.")


def test_normalize_is_an_alias(rn):
    assert rn.normalize("Ему 21 год.") == rn.norm("Ему 21 год.")


def test_empty_and_plain_text(rn):
    assert rn.norm("") == ""
    assert rn.norm("Просто текст.") == "Просто текст."
