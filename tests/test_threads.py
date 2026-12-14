# -*- coding: utf-8 -*-
"""Сколько ядер занимать — три способа задать и их старшинство.

Препроцессор TTS не должен занимать машину целиком: torch по умолчанию
берёт ВСЕ ядра, и читатель на 64-ядерном хосте душил сам себя — при
нескольких параллельных прогонах нагрузка уходила за 800. Поэтому
умолчание четыре, а не «сколько есть».

Переменная окружения нужна тем, кто зовёт пакет не своим кодом: из
чужой обвязки до конструктора не дотянуться.
"""
import os
from pathlib import Path

import pytest

from runorm import RUNorm

ROOT = str(Path(__file__).resolve().parent.parent)


def test_default_is_four_not_all_cores():
    assert RUNorm(root=ROOT, ml=False).threads == 4


def test_explicit_wins(monkeypatch):
    monkeypatch.setenv("RUNORM_THREADS", "7")
    assert RUNorm(root=ROOT, ml=False, threads=2).threads == 2


def test_env_sets_default(monkeypatch):
    monkeypatch.setenv("RUNORM_THREADS", "3")
    assert RUNorm(root=ROOT, ml=False).threads == 3


def test_env_zero_means_all_cores(monkeypatch):
    monkeypatch.setenv("RUNORM_THREADS", "0")
    assert RUNorm(root=ROOT, ml=False).threads == (os.cpu_count() or 4)


@pytest.mark.parametrize("bad", ["", "abc", "-1", "3.5"])
def test_env_garbage_falls_back(monkeypatch, bad):
    """Мусор в переменной не должен ронять импорт пакета."""
    monkeypatch.setenv("RUNORM_THREADS", bad)
    assert RUNorm(root=ROOT, ml=False).threads == 4


def test_zero_and_negative_arguments_are_clamped():
    assert RUNorm(root=ROOT, ml=False, threads=0).threads == 1
    assert RUNorm(root=ROOT, ml=False, threads=-5).threads == 1


def test_load_accepts_threads():
    """У v1 такого аргумента не было — добавлен сверх него."""
    rn = RUNorm(root=ROOT, ml=False)
    assert rn.load(threads=2) is rn
    assert rn.threads == 2
