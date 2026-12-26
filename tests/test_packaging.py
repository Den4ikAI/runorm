"""Упаковка: словари едут в пакете, веса находятся по цепочке поиска.

Зачем эти тесты вообще. Переделка загрузки моделей — ровно тот тип
правки, который тихо роняет качество, не роняя тестов: если модель не
загрузилась, пайплайн молча отступает к правилам, остальные тесты
(они почти все на правилах) остаются зелёными, и просадку видно только
на eval_domains, да и то если присмотреться. Поэтому здесь проверяется
не вывод, а ФАКТ загрузки.

Второе: словари. После `pip install` рядом нет ни `root`, ни `data/`,
и пайплайн обязан собрать словари из самого пакета. Проверяется
запуском с `root`, в котором заведомо ничего нет.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, "src")
from runorm import assets  # noqa: E402
from runorm.labels import HEADS  # noqa: E402
from runorm.pipeline import RUNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

#: Файлы словарей, без которых правиловый режим неполон.
PACKAGED = ["latin_dict/latin.tsv", "latin_dict/manual.tsv",
            "latin_dict/english_ipa.tsv",
            "abbr_clf2/dict.json", "abbr_manual.tsv",
            "mined_train/abbr_pairs.tsv"]


def models_dir():
    """Каталог с полным набором весов или None."""
    return assets.find_models(ROOT, required=(RUNorm.CLF_DIRS,
                                              RUNorm.READER_DIRS))


# ----------------------------------------------------------- словари
@pytest.mark.parametrize("rel", PACKAGED)
def test_dict_in_package(rel):
    """Словарь лежит в пакете, а не только в рабочем data/."""
    assert assets.data_file(rel, root=None) is not None, rel


def test_dicts_load_without_root(tmp_path):
    """Пустой root: словари обязаны прийти из пакета.

    Это и есть установленное колесо: `root` указывает в каталог, где
    человек запустил команду, и там ничего нет.
    """
    rn = RUNorm(str(tmp_path), ml=False)
    pkg = RUNorm(root=None, ml=False)
    assert len(rn.latin) > 10000, "латинский словарь не прочитан"
    assert len(rn.abbr_ambig) > 300, "многосмысловые сокращения не прочитаны"
    assert rn.abbr_hyph and rn.abbr_fixed, "ручная таблица не прочитана"
    # Словари из пакета и словари из рабочего data/ должны совпадать.
    # Если этот тест упал — скорее всего пересобрали рабочий словарь и
    # не обновили копию в пакете: скопируйте изменённый файл из data/ в
    # src/runorm/data/ (список — PACKAGED выше). Иначе колесо будет
    # вести себя иначе, чем репозиторий, причём молча.
    dev = RUNorm(str(ROOT), ml=False)
    stale = "копия словаря в src/runorm/data/ разошлась с рабочим data/"
    assert rn.latin == dev.latin == pkg.latin, stale
    assert rn.abbr_ambig == dev.abbr_ambig == pkg.abbr_ambig, stale
    assert rn.abbr_simple == dev.abbr_simple == pkg.abbr_simple, stale
    # и всё это работает: числа разворачиваются, латиница читается
    assert rn.norm("Дом 5 кв. 12").text.startswith("Дом пять")
    assert "тойота" in rn.norm("Toyota").text.lower()


# ------------------------------------------------------------- модели
def test_models_actually_loaded():
    """ml=True при наличии весов обязан поднять И классификатор, И читателя.

    Падает, если загрузка сломалась: `reader is None` — это и есть та
    самая тихая просадка.
    """
    if models_dir() is None:
        pytest.skip("весов нет — проверять нечего")
    rn = RUNorm(str(ROOT), ml=True)
    assert rn.models_dir is not None
    assert rn.reader is not None or rn.reader_head_abbr_onnx is not None, \
        "читатель не загрузился ни в torch, ни в ONNX"
    assert rn.clf is not None or rn.clf_onnx is not None, \
        "классификатор не загрузился ни в torch, ни в ONNX"
    # Кириллизатор любой из двух: тэггер (новый, идёт первым) или CTC
    # (запасной). Проверяем, что НЕ НИ ОДНОГО, а не конкретный — иначе
    # тест пришлось бы править при каждой смене поколения весов.
    assert rn.tag is not None or rn.ctc is not None, \
        "кириллизатор не загрузился ни тэггером, ни CTC"


def test_models_found_via_env(monkeypatch, tmp_path):
    """RUNORM_MODELS бьёт всё остальное: так веса ищет установленный пакет."""
    base = models_dir()
    if base is None:
        pytest.skip("весов нет — проверять нечего")
    monkeypatch.setenv("RUNORM_MODELS", str(base))
    rn = RUNorm(str(tmp_path), ml=True)
    assert rn.models_dir == Path(str(base))
    assert rn.reader is not None or rn.reader_head_abbr_onnx is not None


def test_head_shapes_match_labels():
    """Форма голов в чекпойнте == длина списка метки.

    Расхождение здесь не падает при загрузке и не видно по логам:
    argmax просто начинает значить другое. Единственный способ
    заметить — сравнить размеры.
    """
    base = models_dir()
    if base is None:
        pytest.skip("весов нет — проверять нечего")
    torch = pytest.importorskip("torch")
    clf = next(base / n for n in RUNorm.CLF_DIRS
               if (base / n / "model.pt").exists())
    sd = torch.load(clf / "model.pt", weights_only=True, map_location="cpu")
    for head, vocab in HEADS.items():
        key = f"heads.{head}.weight"
        assert key in sd, f"в чекпойнте нет головы {head}"
        assert sd[key].shape[0] == len(vocab), head


def test_no_models_no_crash(monkeypatch, tmp_path):
    """Без весов и без сети — предупреждение и правила, а не трассировка.

    Для человека без GPU и без весов режим правил законный, и падать
    тут нельзя. Но и молчать нельзя: ml=True, работающий как ml=False,
    выглядит как потеря качества на пустом месте.
    """
    monkeypatch.setenv("RUNORM_NO_DOWNLOAD", "1")
    # Цепочку поиска подменяем целиком: в репозитории веса лежат рядом,
    # и иначе их не спрятать.
    monkeypatch.setattr(assets, "_candidates", lambda root=None: [tmp_path])
    with pytest.warns(UserWarning, match="Модели RUNorm не найдены"):
        rn = RUNorm(str(tmp_path), ml=True)
    assert rn.reader is None and rn.clf is None
    assert rn.norm("Дом 5 кв. 12").text.startswith("Дом пять")
