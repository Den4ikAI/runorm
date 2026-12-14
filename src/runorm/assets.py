"""Где лежат модели и словари.

Из репозитория RUNorm запускается из своего каталога, и всё находится
само: `models/` и `data/` лежат рядом. После `pip install runorm` рядом
ничего не лежит, и дальше судьба весов и словарей расходится:

* веса в колесо не кладутся (classifier + reader + токенизаторы весят
  сотни мегабайт, а PyPI этого не любит и ставить их всем подряд
  незачем) — путь к ним ищется по порядку и в последнюю очередь
  качается;
* словари КЛАДУТСЯ в пакет (`runorm/data/...`, около 2,5 МБ): без них
  правиловый режим перестаёт быть режимом — латиница не читается,
  сокращения не раскрываются, — а он законный способ пользоваться
  пакетом без GPU и без весов.

Порядок поиска весов намеренно такой, что явное указание бьёт всё
остальное: на машине с несколькими версиями моделей должен быть способ
сказать, какая именно нужна, не трогая код.
"""

import os
from pathlib import Path

#: Репозиторий с весами на Hugging Face. Один репозиторий со всеми
#: моделями в подкаталогах — ровно тот вид, которого ждёт
#: `ensure_models`: он качает по шаблонам «<имя модели>/*».
HF_REPO = os.environ.get("RUNORM_HF_REPO", "RUNorm/RUNorm_v2")

#: Куда класть скачанное, если не сказано иное.
DEFAULT_CACHE = Path(
    os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "runorm"


def _candidates(root=None):
    """Каталоги, где могут лежать модели, в порядке убывания приоритета."""
    out = []
    env = os.environ.get("RUNORM_MODELS")
    if env:
        out.append(Path(env).expanduser())
    if root:
        out.append(Path(root) / "models")
    # Запуск из исходников: src/runorm/assets.py -> корень репозитория.
    out.append(Path(__file__).resolve().parents[2] / "models")
    out.append(Path.cwd() / "models")
    out.append(DEFAULT_CACHE / "models")
    # Абсолютные и без повторов: этот список попадает в сообщение «искал
    # в...», а относительный «models» человеку ничего не говорит. При
    # root="." (значение по умолчанию) первые кандидаты совпадают с cwd,
    # и в сообщении это выглядело бы как путаница.
    seen, uniq = set(), []
    for p in out:
        a = Path(os.path.abspath(p))
        if a not in seen:
            seen.add(a)
            uniq.append(a)
    return uniq


def _group(item):
    """Элемент `required` -> список взаимозаменяемых имён."""
    return (item,) if isinstance(item, str) else tuple(item)


def find_models(root=None, required=()):
    """Первый каталог, где есть все `required` подкаталоги, иначе None.

    `required` — имена моделей, а не файлов: каталог с одним только
    классификатором не годится там, где нужен ещё и читатель, иначе
    пайплайн молча поднимется на запасных весах. Такое уже случалось
    при параллельной работе и стоило 70/73 -> 47/73 на golden, причём
    без единой ошибки в логе.

    Элементом `required` может быть и кортеж имён — тогда это «хотя бы
    одно из»: у классификатора и читателя есть ряд равноправных
    поколений весов (`case_clf_prod`, `case_clf_big`, ...), и годится
    любое, но каталог без НИ ОДНОГО читателя не годится всё равно.
    """
    for d in _candidates(root):
        try:
            if not d.is_dir():
                continue
        except OSError:
            continue
        if all(any((d / name).is_dir() for name in _group(item))
               for item in required):
            return d
    return None


def ensure_models(root=None, required=(), allow_download=None, extra=()):
    """Каталог с моделями; при отсутствии — скачать, если разрешено.

    Докачка по умолчанию включена, но требует и опубликованного
    репозитория, и установленного `huggingface_hub`. Молча качать
    сотни мегабайт на первом же вызове norm() — плохо, поэтому
    переменная RUNORM_NO_DOWNLOAD=1 выключает это насовсем.

    `required` — что ОБЯЗАНО быть в каталоге, чтобы он считался полным.
    `extra` — что ДОКАЧАТЬ сверх того, не делая обязательным. Разница
    не формальная: кириллизатор качать надо, но каталог без него
    забраковывать нельзя — у людей уже лежат наборы весов, собранные
    до его появления, и они обязаны продолжать работать.
    """
    hit = find_models(root, required)
    if hit is not None:
        return hit
    if allow_download is None:
        allow_download = os.environ.get("RUNORM_NO_DOWNLOAD", "") not in (
            "1", "true", "yes")
    if not allow_download:
        raise FileNotFoundError(
            "Модели RUNorm не найдены, докачка выключена "
            "(RUNORM_NO_DOWNLOAD). Искал в: "
            + ", ".join(str(p) for p in _candidates(root)))
    if not HF_REPO:
        raise FileNotFoundError(
            "Модели RUNorm не найдены, а репозиторий весов не задан. "
            "Укажите каталог с моделями через RUNORM_MODELS=/путь/к/models "
            "или имя репозитория через RUNORM_HF_REPO. Искал в: "
            + ", ".join(str(p) for p in _candidates(root)))
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise FileNotFoundError(
            "Модели RUNorm не найдены, а для докачки нужен huggingface_hub: "
            "pip install 'runorm[download]'") from exc
    dest = DEFAULT_CACHE / "models"
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Качаем все варианты каждой группы: какие поколения весов лежат в
    # репозитории, здесь неизвестно, а несуществующий шаблон просто ни
    # с чем не совпадёт.
    names = [n for item in tuple(required) + tuple(extra)
             for n in _group(item)]
    # Графы ONNX лежат ОТДЕЛЬНЫМ каталогом `onnx/`, и под шаблон
    # «<имя модели>/*» не подходят. Без них докачка молча приносила бы
    # только torch-веса, пайплайн вставал бы на запасной путь и работал
    # вдвое медленнее — без единой жалобы, потому что это законный
    # режим. Поэтому каталог графов запрашиваем явно.
    patterns = [f"{n}/*" for n in names] + ["onnx/*"]
    snapshot_download(repo_id=HF_REPO, local_dir=str(dest),
                      allow_patterns=patterns)
    return dest


# --------------------------------------------------------------- словари
def data_file(rel, root=None):
    """Словарь `rel` («latin_dict/latin.tsv») или None, если его нет.

    Сначала `root/data` — это рабочая копия разработчика: пересобрал
    словарь скриптом из tools, запустил, увидел результат. Потом копия
    в пакете: у установленного колеса никакого `root` рядом нет, и
    `root="."` (значение по умолчанию) указывает в случайный каталог,
    откуда человек запустил команду.

    Возвращает объект с методом `.open(encoding=...)`: из пакета это
    может быть не `Path`, а ресурс (importlib.resources), поэтому
    читать его надо через `.open()`, а не через `open(path)`.
    """
    if root is not None:
        p = Path(root) / "data" / rel
        try:
            if p.is_file():
                return p
        except OSError:
            pass
    from importlib.resources import files
    res = files(__package__).joinpath("data", *rel.split("/"))
    try:
        return res if res.is_file() else None
    except OSError:
        return None
