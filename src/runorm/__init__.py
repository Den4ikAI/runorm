"""RUNorm v2 — нормализация русского текста перед синтезом речи."""

__version__ = "2.0.2"

__all__ = ["RUNorm", "Result", "Edit", "__version__"]


def __getattr__(name):
    """Публичные имена — лениво.

    `from runorm import RUNorm` обязан работать: это единственное, что
    человеку нужно знать о пакете. Но тащить pipeline (и за ним
    pymorphy3 со словарями) на каждый `import runorm` — значит платить
    секунды за чтение `__version__`, поэтому импорт отложен до первого
    обращения.
    """
    if name in ("RUNorm", "Result", "Edit"):
        from . import pipeline
        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
