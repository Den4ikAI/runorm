# -*- coding: utf-8 -*-
"""Тесты модели lite (`RUNorm(model="lite")` и алиас `fast=True`) + выбор base/lite."""

import pytest

from runorm import __main__ as cli
from runorm.pipeline import RUNorm


@pytest.fixture(scope="module")
def rn_lite():
    return RUNorm(".", ml=True, model="lite")


def test_lite_models_loaded(rn_lite):
    assert rn_lite.model == "lite"
    assert rn_lite.fast is True
    assert rn_lite.fast_clf is not None
    assert rn_lite.fast_reader is not None
    assert rn_lite.clf is None
    assert rn_lite.clf_onnx is None
    assert rn_lite.reader is None
    assert rn_lite.reader_onnx is None


def test_fast_alias_maps_to_lite():
    rn = RUNorm(".", ml=True, fast=True)
    assert rn.model == "lite"
    assert rn.fast is True
    assert rn.fast_clf is not None


def test_invalid_model_raises():
    with pytest.raises(ValueError, match="неизвестная модель"):
        RUNorm(".", ml=False, model="turbo")


def test_env_var_selects_lite(monkeypatch):
    monkeypatch.setenv("RUNORM_MODEL", "lite")
    rn = RUNorm(".", ml=True)
    assert rn.model == "lite"
    assert rn.fast_clf is not None


def test_load_switches_between_base_and_lite():
    rn = RUNorm(".", ml=False)
    rn.load(model_size="lite")
    assert rn.model == "lite"
    assert rn.fast_clf is not None
    assert "тысяча девятьсот сорок первом" in rn.norm("В 1941 г.").text
    rn.load(model="base")
    assert rn.model == "base"
    assert rn.clf_onnx is not None or rn.clf is not None


def test_cli_model_lite(capsys):
    rc = cli.main(["--root", ".", "--model", "lite", "В 1941 г."])
    assert rc == 0
    out = capsys.readouterr().out
    assert "тысяча девятьсот сорок первом году" in out


@pytest.mark.parametrize("src, want", [
    ("В 1941–1945 гг. завод работал.", "тысяча девятьсот сорок первом"),
    ("Погасите долг в размере 751 ₽.", "семисот пятидесяти одного рубля"),
    ("Температура упала до -15 °C.", "минус пятнадцати градусов"),
    ("Расстояние более 1,5 км.", "полутора километров"),
    ("Дозировка: 30 мг №20.", "тридцать миллиграммов двадцать штук в упаковке"),
    ("Ферма гордится 9 000 кг надоя.", "девятью тысячами килограммов"),
    ("Офис открыт пн–пт с 8:30 до 17:30.", "с понедельника по пятницу"),
    ("Просят по 3 000 ₽ за 1 га.", "по три тысячи рублей"),
    ("Карла IV в 1328 г.", "Карла Четвёртого в тысяча триста двадцать восьмом году"),
    ("Статья вышла в № 3 журнала.", "в номере три"),
    ("Код из СМС 4821.", "четыре восемь два один"),
    ("Квартира в дер. Ивановка.", "в деревне Ивановка"),
    ("Прошло 3 суток.", "трое суток"),
])
def test_lite_mode_quality(rn_lite, src, want):
    got = rn_lite.norm(src).text
    assert want in got, f"\nSRC : {src}\nWANT: {want}\nGOT : {got}"


def test_lite_mode_with_acronyms():
    rn = RUNorm(".", ml=True, model="lite", policy={"acronyms": "expand"})
    got = rn.norm("По данным МВД и ФСБ, соглашения СНГ действуют.").text
    assert "Министерства внутренних дел" in got
    assert "Федеральной службы безопасности" in got
    assert "Содружества Независимых Государств" in got
    got2 = rn.norm(
        "Пришли как-то ко мне в гости МВД, ГИБДД и ФСБ, "
        "чтобы 12.03.26 посмотреть на 12 ст. УК РФ"
    ).text
    assert "в гости Министерство внутренних дел," in got2
    assert "старшему" not in got2
    assert "статей Уголовного кодекса" in got2 or "статью Уголовного кодекса" in got2
