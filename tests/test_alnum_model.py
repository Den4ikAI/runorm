# -*- coding: utf-8 -*-
"""Слитное «цифры + латиница»: «1080TI», «13600KF», «1080p».

Класс записей, который НЕ ДЕТЕКТИРОВАЛСЯ вовсе: чередований два, и
правило артикула их пропускает (ему нужно четыре), а маркера
производителя слева нет, и правило моделей молчит. Цифры уходили в
синтезатор сырыми.

Проверки здесь — на поведение БЕЗ головы чтения, то есть на то, что
едет в прод по умолчанию: число читается числительным, буквы по
знакам. Выбор «парами или числом» проверяется отдельно, там, где
голова есть: см. tests/test_read_head.py.
"""

from pathlib import Path

import pytest

from runorm import RUNorm
from runorm.detector import detect


@pytest.fixture(scope="module")
def rn():
    return RUNorm(root=str(Path(__file__).resolve().parent.parent), ml=True)


@pytest.mark.parametrize("src, span", [
    ("У меня 1080TI и 32 гига", "1080TI"),
    ("Продал 3080Ti вчера", "3080Ti"),
    ("Взял 13600KF", "13600KF"),
    ("Смотрю в 1080p", "1080p"),
    ("Поставил 970EVO", "970EVO"),
])
def test_detected_at_all(src, span):
    """Главное: запись больше не проходит мимо детектора."""
    got = [e for e in detect(src) if e.etype == "alnum_model"]
    assert got, [(e.etype, e.text) for e in detect(src)]
    assert got[0].text == span


@pytest.mark.parametrize("src, nope", [
    # латинская единица — не модель: её читает правило единиц
    ("Диск на 512gb", "512gb"),
    ("Держит 60fps", "60fps"),
    ("Длина 20cm", "20cm"),
    # одиночная «x» — множитель, у него своё правило ПОЗЖЕ в списке;
    # без оговорки новое правило отбирало у него записи и читало
    # «двадцать пять экс» вместо «двадцати пяти икс»
    ("Плечо 25x на бирже", "25x"),
    ("Рост в 10x раз", "10x"),
    # английское наращение — порядковое, не модель
    ("Занял 2nd место", "2nd"),
])
def test_not_a_model(src, nope):
    got = [e for e in detect(src) if e.etype == "alnum_model"]
    assert not got, f"{nope} принято за модель: {[e.text for e in got]}"


@pytest.mark.parametrize("src, want", [
    # умолчание без головы — числом плюс буквы по знакам
    ("У меня 1080TI и 32 гига", "тысяча восемьдесят ти ай"),
    ("Взял 13600KF", "тринадцать тысяч шестьсот кей эф"),
    ("Смотрю в 1080p", "тысяча восемьдесят пи"),
])
def test_default_reading(rn, src, want):
    # Умолчание проверяется только в сборке БЕЗ головы: с головой
    # «1080TI» читается парами, и это не ошибка, а смысл её
    # подключения — см. tests/test_read_head.py.
    # Источников способа чтения ДВА: пятая голова в совместном
    # чекпойнте (один проход) и отдельная голова (второй проход).
    # Умолчание действует, только когда нет ни одного — проверка на
    # одну из них пропускала этот тест в сборке с совместным
    # чекпойнтом и честно падала.
    if (getattr(rn, "read_head", None) is not None
            or getattr(rn, "clf_has_read", False)):
        pytest.skip("способ чтения выбирает модель: умолчание не применяется")
    assert want in rn.norm(src).text


def test_no_raw_latin_left(rn):
    """В выходе не остаётся ни цифр, ни латиницы: для TTS это хуже
    любого чтения. Суффикс читается по знакам даже когда он словесный
    («970EVO» -> «...и ви оу»): словарь латиницы «EVO» не знает, а
    оставить его модулю латиницы нельзя — после правки он до неё уже
    не доходит."""
    got = rn.norm("Поставил 970EVO").text
    assert "970" not in got and "EVO" not in got, got


def test_multiplier_survives(rn):
    """Множитель не должен пострадать от нового правила."""
    got = rn.norm("Биржа подняла лимит плеча до 25x.").text
    assert "двадцати пяти икс" in got.lower(), got


@pytest.mark.parametrize("src, span", [
    # Строчная литера модели: до этого «GPT-4o» не детектировалось
    # ВООБЩЕ — правило кодов требовало заглавную, и запись уезжала в
    # синтезатор целиком, вместе с латиницей.
    ("GPT-4o вышла вчера", "4o"),
    ("iPhone 5s был неплох", "5s"),
    ("Llama-3b модель", "3b"),
])
def test_lowercase_model_letter(src, span):
    got = [e for e in detect(src) if e.etype == "code"]
    assert got and got[0].text == span, [(e.etype, e.text) for e in detect(src)]


@pytest.mark.parametrize("src", [
    # Без латинского имени слева строчная буква — не литера модели:
    # «5s» это пять секунд, и читать его кодом нельзя.
    "взял 5s",
    "подожди 5 s",
    "осталось 3m пути",
])
def test_lowercase_needs_latin_name(src):
    assert not [e for e in detect(src) if e.etype == "code"], src
