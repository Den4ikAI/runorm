# -*- coding: utf-8 -*-
"""Номера моделей железа и артикулы: чтение парами и по знакам.

Номер модели читается ПАРАМИ разрядов — «RTX 4090» -> «ар ти экс сорок
девяносто». Числом («четыре тысячи девяносто») он звучит как
количество, которым не является; узус выбран владельцем проекта.

Артикул, где буквы и цифры чередуются много раз («2CD3T66FWDV»),
читается по знакам: осмысленного числа внутри нет.

Обратная сторона важнее самих правил: год, давление, индекс и обычное
число не должны попадать ни под одно из них. Эти случаи проверены ниже
поимённо, потому что первая версия правила их и сломала — «Lexus RX
2017 г.в.» уехало в «двадцать семнадцать».
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from runorm.detector import detect  # noqa: E402
from runorm.pipeline import RUNorm  # noqa: E402

ROOT = str(Path(__file__).resolve().parent.parent)


@pytest.fixture(scope="module")
def rn():
    return RUNorm(root=ROOT, ml=True)


@pytest.mark.parametrize("src, want", [
    ("RTX 4090 вышла.", "сорок девяносто"),
    ("Видеокарта RTX 3080 подорожала.", "тридцать восемьдесят"),
    ("У меня RTX 3060 Ti.", "тридцать шестьдесят ти ай"),
    ("Видеокарта GTX 1080 Ti за 50к.", "десять восемьдесят ти ай"),
    # слитное написание читается так же
    ("GTX1080TI", "десять восемьдесят ти ай"),
    # буква с цифрой в маркере: «i7» -> «ай семь»
    ("Процессор i7-12700K греется.", "ай семь"),
])
def test_model_number_in_pairs(rn, src, want):
    assert want in rn.norm(src).text.lower()


@pytest.mark.parametrize("src, want", [
    ("модели HIKVISION 2CD3T66FWDV", "два цэ дэ три тэ шесть шесть"),
    ("Модель DS-2CD2143G0 в наличии.", "дэ эс два цэ дэ два один четыре три"),
])
def test_article_spelled_out(rn, src, want):
    assert want in rn.norm(src).text.lower()


@pytest.mark.parametrize("src, bad", [
    # ГОД после маркера модели — не номер: «две тысячи семнадцатого»
    ("Lexus RX 2017 г.в.", "двадцать семнадцать"),
    ("Audi Q5 2019 года выпуска.", "двадцать девятнадцать"),
    # давление, индекс и обычное число парами не читаются
    ("QNH 1013 гПа.", "десять тринадцать"),
    ("Индекс 630090.", "шестьдесят три"),
    ("Стоимость 1500 рублей.", "пятнадцать ноль ноль"),
    ("В 2016 году открыли музей.", "двадцать шестнадцать"),
])
def test_not_a_model_number(rn, src, bad):
    assert bad not in rn.norm(src).text.lower()


@pytest.mark.parametrize("src, etype", [
    # VIN и трек-номер специфичнее артикула и должны достаться
    # прежнему правилу, иначе VIN поехал бы по знакам
    ("VIN XTA210990T1234567.", "code_alnum"),
    ("Трек RA123456789RU получен.", "code_alnum"),
    ("модели HIKVISION 2CD3T66FWDV", "article"),
    ("RTX 4090 вышла.", "gpu_model"),
])
def test_entity_type(src, etype):
    assert etype in [e.etype for e in detect(src)]


@pytest.mark.parametrize("src", [
    # Цифры ОДНОЙ группой — номер осмысленный, артикулом не считаем
    "Видеокарта GTX1080TI в наличии.",
    "Стандарт ISO14001 действует.",
])
def test_single_digit_group_is_not_article(src):
    assert "article" not in [e.etype for e in detect(src)]
