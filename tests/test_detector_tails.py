"""Хвосты сущностей: валюта и множитель не должны откусывать часть слова.

Баги, которые эти тесты ловят (все были в живом коде):
  «1500 рублей» -> «тысяча пятьсот рублей ЛЕЙ»   (руб| съедал префикс)
  «€3,5 тысяч»  -> «три евро пятьдесят … ЯЧ»     (тыс| съедал префикс)
Текст рвался посреди слова, то есть пользователь слышал мусор.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from runorm.detector import detect  # noqa: E402


def _ents(text):
    return [(e.text, e.etype, e.data.get("currency"), e.data.get("scale"))
            for e in detect(text)]


def _covers_whole_words(text):
    """Ни одна сущность не кончается и не начинается посреди слова."""
    for e in detect(text):
        if e.start > 0 and text[e.start - 1].isalpha() and text[e.start].isalpha():
            return False
        if e.end < len(text) and text[e.end - 1].isalpha() and text[e.end].isalpha():
            return False
    return True


class TestNoWordTruncation:
    def test_full_currency_words(self):
        for t in ("Заплатил 1500 рублей.", "Отдал 50 гривен.",
                  "Стоит 200 долларов.", "Дал 300 тенге.", "Цена 10 евро."):
            assert _covers_whole_words(t), t

    def test_full_multiplier_words(self):
        for t in ("Цена от €3,5 тысяч.", "Сумма 300 тысяч рублей",
                  "Это 2 миллиона людей", "Вложил 1,5 миллиарда"):
            assert _covers_whole_words(t), t

    def test_abbreviated_forms_still_attach(self):
        assert _ents("Цена 1500 руб.")[0][2] == "RUB"
        assert _ents("Стоит 200 грн.")[0][2] == "UAH"
        assert _ents("Около 5 тыс. человек")[0][3] == "тыс"
        assert _ents("Бюджет 4 млн.")[0][3] == "млн"

    def test_full_words_attach_as_money(self):
        assert _ents("Заплатил 1500 рублей.")[0][2] == "RUB"
        assert _ents("Отдал 50 гривен.")[0][2] == "UAH"
        assert _ents("Стоит 200 долларов.")[0][2] == "USD"

    def test_adjective_is_not_currency(self):
        # «5 рублевый билет» — прилагательное, не сумма
        assert _ents("Это 5 рублевый билет")[0][1] == "int"

    def test_multiplier_without_number_ignored(self):
        assert detect("В тысячах единиц") == []
        assert detect("Один из тысячи") == []


class TestPostalIndex:
    def test_trigger_makes_digits(self):
        for t in ("Индекс 630090.", "Мой почтовый 630090 там"):
            assert _ents(t)[0][1] == "zero_lead", t

    def test_no_trigger_stays_number(self):
        assert _ents("Заказ 630090 готов")[0][1] == "int"
        # «индекс» далеко слева — управления нет
        assert _ents("Индекс Доу-Джонса вырос до 630090 пунктов")[0][1] == "int"

    def test_only_six_digits(self):
        assert _ents("Индекс 6300901 неверный")[0][1] == "int"
        assert _ents("Индекс 63009 короткий")[0][1] == "int"
