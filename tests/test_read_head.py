# -*- coding: utf-8 -*-
"""Голова способа чтения: что меняется, когда она подключена.

Тесты пропускаются, если головы нет (`models/read_prod` отсутствует и
`RUNORM_READ_HEAD` не задан) — это НОРМАЛЬНОЕ состояние прода, пока
голова не промотирована. Так один набор тестов описывает обе сборки:
без головы работают пороги (tests/test_alnum_model.py), с головой —
проверки ниже.

Запуск:
    RUNORM_READ_HEAD=models/read_v3 pytest -q tests/test_read_head.py
"""

import os
from pathlib import Path

import pytest

from runorm import RUNorm

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def rn():
    rn = RUNorm(root=str(ROOT), ml=True)
    # Годится любой источник: пятая голова совместного чекпойнта (один
    # проход) или отдельная голова (второй). Проверки ниже про чтение,
    # а не про то, откуда оно взялось.
    if (getattr(rn, "read_head", None) is None
            and not getattr(rn, "clf_has_read", False)):
        pytest.skip("способ чтения выбирают пороги: ни совместного "
                    "чекпойнта, ни отдельной головы (" + (
                        os.environ.get("RUNORM_READ_HEAD")
                        or "models/read_prod не найден") + ")")
    return rn


@pytest.mark.parametrize("src, want", [
    # Номер модели — ПАРАМИ разрядов. Порогом это неотличимо от
    # разрешения экрана ниже: вид записи у них один в один.
    ("У меня 1080TI и 32 гига", "десять восемьдесят ти ай"),
    ("Продал 3080Ti вчера", "тридцать восемьдесят ти ай"),
    ("Взял 13600KF", "тринадцать шестьсот кей эф"),
])
def test_model_number_in_pairs(rn, src, want):
    assert want in rn.norm(src).text


@pytest.mark.parametrize("src, want", [
    # Разрешение экрана — ЧИСЛОМ, хотя написано как номер модели
    ("Смотрю в 1080p", "тысяча восемьдесят пи"),
    ("Запись в 2160p", "две тысячи сто шестьдесят пи"),
])
def test_resolution_as_number(rn, src, want):
    assert want in rn.norm(src).text


def test_cpu_model_not_a_quantity(rn):
    """«5600X» — номер процессора, а не количество. Правило читало его
    множителем: «пять тысяч шестьсот икс»."""
    got = rn.norm("Взял Ryzen 5 5600X за 15 тысяч").text
    assert "тысяч шестьсот икс" not in got, got


def test_multiplier_still_a_multiplier(rn):
    """Обратная сторона: настоящий множитель остаётся множителем.
    Отличает их только контекст — вид записи одинаковый."""
    got = rn.norm("Биржа подняла лимит плеча до 25x.").text.lower()
    assert "двадцати пяти икс" in got, got


@pytest.mark.parametrize("src, want", [
    # Номер документа: порядковое запрещено списком допустимых чтений,
    # а не отдельной проверкой. Голова, обученная на разговорной
    # ленте, сама читала «Заказ 1927» порядковым — в ленте
    # четырёхзначное число почти всегда год.
    ("Заказ 1927 готов!", "один девять два семь"),
    ("Заказ 12 готов.", "двенадцать"),
])
def test_doc_id_never_ordinal(rn, src, want):
    got = rn.norm(src).text
    assert want in got, got
    assert "седьмой" not in got and "двадцать седьм" not in got, got
