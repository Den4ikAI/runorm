"""Словарь сокращений: живость ручных строк, парадигмы смыслов и
сокращения с точкой ВНУТРИ («и т. д.», «в т. ч.», «55 с.ш.»).

Главное, что здесь проверяется: правила обязаны ПРЕДЛОЖИТЬ нужную форму.
Модель не может выбрать то, чего нет в списке кандидатов, поэтому мёртвая
строка ручной таблицы (ключ выпал из словаря, форма не попала в парадигму)
— это не косметика, а потерянное раскрытие.
"""

import sys
from pathlib import Path

import pymorphy3
import pytest

sys.path.insert(0, "src")
from runorm.pipeline import RUNorm, _canon  # noqa: E402

MANUAL = Path("data/abbr_manual.tsv")

#: Предлагаемые/проверяемые строки, которых в общей таблице может ещё не
#: быть: таблица применяется централизованно, а механику надо проверить
#: здесь и сейчас. Подсовываем копию через отдельный корень.
EXTRA = """
тт\tтом
комн\tкомнатный
комн\tкомната
св\tсвятой
св\tсвыше
напр\tнапример
"""


def manual_lines(path=MANUAL):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        f = line.split("\t")
        if len(f) == 2:
            yield f[0], f[1]


@pytest.fixture(scope="module")
def morph():
    return pymorphy3.MorphAnalyzer()


@pytest.fixture(scope="module")
def rn():
    # модели здесь не нужны: проверяем словарь и правила, не выбор читателя
    return RUNorm(".", ml=False)


@pytest.fixture(scope="module")
def rn_extra(tmp_path_factory):
    """Пайплайн на копии данных: ручная таблица с дополнениями.

    Общий data/ только читаем — запись в него сломала бы другие прогоны,
    поэтому в tmp кладём симлинки на всё, кроме abbr_manual.tsv."""
    root = tmp_path_factory.mktemp("abbr_root")
    (root / "data").mkdir()
    for p in Path("data").iterdir():
        if p.name != MANUAL.name:
            (root / "data" / p.name).symlink_to(p.resolve())
    (root / "data" / MANUAL.name).write_text(
        MANUAL.read_text(encoding="utf-8") + EXTRA, encoding="utf-8")
    return RUNorm(str(root), ml=False)


# --- ручная таблица: ни одной мёртвой строки --------------------------
def test_manual_lemmas_are_initial_forms(morph):
    """Лемма смысла — начальная форма существительного или прилагательного,
    иначе pymorphy не развернёт парадигму. Исключение — неизменяемые слова
    («например»): у них парадигмы нет по природе, и они идут одной формой."""
    bad = []
    for key, lemma in manual_lines():
        p = next((x for x in morph.parse(lemma)
                  if x.tag.POS in ("NOUN", "ADJF") and x.normal_form == lemma),
                 None)
        if p is None:
            pos = {str(x.tag.POS) for x in morph.parse(lemma)}
            # неизменяемое слово — допустимо, изменяемое не в начальной
            # форме («заведующего» вместо «заведующий») — ошибка
            if pos & {"NOUN", "ADJF", "PRTF", "VERB", "INFN"}:
                bad.append((key, lemma, sorted(pos)))
    assert not bad, f"леммы не в начальной форме: {bad}"


def test_manual_lines_all_alive(rn):
    """Каждая строка таблицы реально доехала до словаря: ключ есть, и
    именно эта форма предложена читателю (или стоит как замена)."""
    dead = []
    for key, lemma in manual_lines():
        k = _canon(key)
        if lemma in (rn.abbr_ambig.get(k) or []):
            continue
        if rn.abbr_simple.get(k) == lemma:
            continue
        dead.append((key, lemma))
    assert not dead, f"строки не попали в словарь: {dead}"


def test_manual_paradigm_is_full(rn):
    """Парадигма смысла берётся целиком: падежи, которых нет в списке,
    модель выбрать не сможет («к д. 16» -> «дому»)."""
    for key, form in [("д", "дому"), ("т", "томах"), ("кв", "квартире"),
                      ("стр", "строению"), ("экз", "экземплярах")]:
        assert form in rn.abbr_ambig.get(key, []), f"{key}. -> {form}"


# --- новые смыслы: парадигма строится ---------------------------------
@pytest.mark.parametrize("key,form", [
    ("тт", "томах"), ("тт", "том"),
    ("комн", "комнатная"), ("комн", "комнате"),
    ("св", "святого"), ("св", "свыше"),
])
def test_extra_senses_expand(rn_extra, key, form):
    assert form in rn_extra.abbr_ambig.get(key, []), f"{key}. -> {form}"


def test_single_form_sense_is_deterministic(rn_extra):
    """Смысл без парадигмы («напр.» -> «например») не теряется: выбирать
    нечего, поэтому замена ставится детерминированно, а не через читателя."""
    assert rn_extra.abbr_fixed.get("напр") == "например"
    assert rn_extra.abbr_simple.get("напр") == "например"
    assert "напр" not in rn_extra.abbr_ambig
    assert "апример" in rn_extra.norm("Напр., можно взять такси.").text


def test_indeclinable_manual_sense_alive(rn):
    """«ш. Энтузиастов»: «шоссе» не склоняется, и строка таблицы раньше
    выпадала из словаря целиком — сокращение оставалось нераскрытым."""
    assert rn.abbr_simple.get("ш") == "шоссе"
    assert "шоссе" in rn.norm("Переехали на ш. Энтузиастов.").text


# --- точка ВНУТРИ сокращения ------------------------------------------
@pytest.mark.parametrize("src,want", [
    ("Купили хлеб, молоко и т. д.", "и так далее"),
    ("Нужны ручки, скрепки и т. п.", "и тому подобное"),
    ("В т. ч. двадцать детей.", "в том числе"),
    ("Это были дети, т. е. школьники.", "то есть"),
    ("Не пришёл, т. к. заболел.", "так как"),
    ("Это т. н. серая зона.", "так называемый"),
    ("И. о. директора подписал приказ.", "исполняющий обязанности"),
    ("См. также главу выше.", "смотри также"),
    ("Это II в. н. э.", "нашей эры"),
])
def test_dotted_inside_abbr(rn, src, want):
    # заглавная в начале фразы сохраняется правилом склейки, сравниваем без неё
    assert want in rn.norm(src).text.lower()


@pytest.mark.parametrize("src,want", [
    ("Координаты 55 с.ш. и 37 в.д.", "северной широты"),
    ("Координаты 55 с.ш. и 37 в.д.", "восточной долготы"),
    ("Точка 10 ю.ш. на карте.", "южной широты"),
    ("Метка 20 з.д. в журнале.", "западной долготы"),
    ("Широта 55° с. ш. по карте.", "северной широты"),
])
def test_coordinates(rn, src, want):
    assert want in rn.norm(src).text.lower()


def test_coordinates_need_number(rn):
    """Без числа слева «с. ш.» — это село и шоссе, а не широта."""
    out = rn.norm("Поворот на с. Шишкино и дальше по ш. Киевскому.").text
    assert "широты" not in out


def test_initials_are_not_acting_director(rn):
    """«И. О. Иванов» — инициалы: дальше фамилия с заглавной."""
    assert "исполняющий" not in rn.norm("Приказ подписал И. О. Иванов.").text


# --- инициалы вообще не сокращения ------------------------------------
@pytest.mark.parametrize("src", [
    "Поэт А. С. Пушкин жил здесь.",
    "Доклад прочёл В. И. Ленин.",
    "Письмо от П. Петрова.",
    "Статью написал М. Горький.",
])
def test_initials_untouched(rn, src):
    """Одиночная заглавная с точкой перед фамилией — инициал. Верного
    смысла для него в словаре нет вообще, поэтому раскрывать нельзя:
    «П. Петрова» давало «Переулка Петрова»."""
    assert rn.norm(src).text == src


@pytest.mark.parametrize("src,want", [
    ("Д. 5, кв. 12 — наш адрес.", "пять"),
    ("Живу в д. Ивановка.", "деревен"),
    ("В г. Москва тепло.", "г"),
])
def test_lowercase_and_numeric_still_expand(rn, src, want):
    """Защита инициалов не должна съесть настоящие сокращения: за ними
    идёт цифра или они написаны со строчной."""
    assert want in rn.norm(src).text.lower()


def test_sentence_dot_survives_multiword_abbr(rn):
    """Точка сокращения в конце текста возвращается: без неё TTS склеит
    фразы. Внутри текста не угадываем — после «к.м.н.» заглавная значит
    фамилию, а не новую фразу."""
    assert rn.norm("Купили хлеб и т. д.").text.endswith("далее.")
    assert rn.norm("Доклад читал к.м.н.").text.endswith("наук.")
    assert "наук Иванов" in rn.norm("Доклад читал к.м.н. Иванов.").text


@pytest.mark.parametrize("src,want", [
    ("Доклад читал к.м.н. Иванов.", "кандидат медицинских наук"),
    ("Доклад читал к. и. н. Петров.", "кандидат исторических наук"),
    ("Приехал д.т.н. Сидоров.", "доктор технических наук"),
    ("Приехал д. б. н. Орлов.", "доктор биологических наук"),
    ("Живём в п.г.т. Белый Яр.", "посёлок городского типа"),
    ("Продаю б/у ноутбук.", "бывший в употреблении"),
])
def test_degrees_and_more(rn, src, want):
    assert want in rn.norm(src).text.lower()


def test_degree_not_eaten_by_shorter_pattern(rn):
    """«д. т. н.» содержит в себе «т. н.»: длинный шаблон должен сработать
    первым, иначе получится «д. так называемый»."""
    for src in ("Приехал д.т.н. Сидоров.", "Приехал д. т. н. Сидоров."):
        assert "так называемый" not in rn.norm(src).text.lower()


@pytest.mark.parametrize("src,want", [
    ("Выучите § 12 к следующему уроку.", "параграф двенадцать"),
    ("Правило из § 15 нужно знать наизусть.", "из параграфа"),
    ("Орфограммы описаны в § 31.", "в параграфе"),
    ("К зачёту повторите §§ 5–7.", "параграфы"),
])
def test_paragraph_sign(rn, src, want):
    """«§» читается словом и точки не требует, как «№». Падеж даёт предлог
    слева, «§§» — множественное."""
    assert want in rn.norm(src).text.lower()


def test_capitalization_kept(rn):
    assert rn.norm("И т. д., и т. п.").text.startswith("И так далее")
