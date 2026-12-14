# -*- coding: utf-8 -*-
"""Голова способа чтения: загрузка и один вопрос «как это читать».

Отдельный модуль, потому что голова живёт в отдельном чекпойнте и
подключается к пайплайну независимо от голов грамматики: её можно
выключить переменной окружения и сравнить прогон с ней и без неё, не
трогая прод-веса слотов.

Загрузка торчевая. ONNX появится, когда голова докажет пользу на
сквозном прогоне: экспортировать граф раньше — это второй файл в
models/onnx, который надо держать в согласии с весами, и прошлый раз
такое рассогласование стоило нам месяцев работы «на ONNX» без ONNX.
"""

import json
import os
from pathlib import Path

from .labels import READ_HEADS, READ_TYPES

__all__ = ["ReadHead", "READ_TYPES"]


class ReadHead:
    def __init__(self, path, device="cpu", threads=1):
        import torch
        from transformers import AutoTokenizer

        from .nets import NumClassifier

        self.torch = torch
        self.path = Path(path)
        arch = self.path / "arch.json"
        pool = (json.loads(arch.read_text(encoding="utf-8")).get("pool")
                if arch.exists() else "num")
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.net = NumClassifier("deepvk/RuModernBERT-small", self.tok,
                                 pool=pool, heads=READ_HEADS)
        self.net.load_state_dict(torch.load(self.path / "model.pt",
                                            weights_only=True,
                                            map_location="cpu"))
        self.net.eval().to(device)
        self.device = device
        try:
            torch.set_num_threads(max(1, int(threads)))
        except Exception:
            pass

    @staticmethod
    def mark(text, start, end):
        return f"{text[:start]}<num>{text[start:end]}</num>{text[end:]}"

    def probs(self, items, max_len=96, batch=32):
        """items: [(text, start, end)] -> [{метка: вероятность}]."""
        torch = self.torch
        out = []
        for i in range(0, len(items), batch):
            chunk = [self.mark(t, s, e) for t, s, e in items[i:i + batch]]
            enc = self.tok(chunk, padding=True, truncation=True,
                           max_length=max_len, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                logits = self.net(enc)["read"].float()
            for row in logits.softmax(dim=1).tolist():
                out.append(dict(zip(READ_TYPES, row)))
        return out

    def predict(self, items, max_len=96, batch=32):
        """items -> [(метка, уверенность)]: argmax по ВСЕМ классам."""
        res = []
        for p in self.probs(items, max_len=max_len, batch=batch):
            lab = max(p, key=p.get)
            res.append((lab, p[lab]))
        return res

    def one(self, text, start, end):
        return self.predict([(text, start, end)])[0]

    def choose(self, text, start, end, allowed):
        """Максимум среди РАЗРЕШЁННЫХ способов — без порога уверенности.

        Так устроен весь движок: правило знает, какие чтения вообще
        возможны в этом месте, и предлагает их; модель только выбирает.
        Порог уверенности здесь был бы ещё одной подкрученной цифрой —
        ровно тем, от чего голова и затевалась. Если модель колеблется
        между двумя разрешёнными, любой её ответ лучше жребия по длине
        записи, а запрещённый ответ («Заказ 1927» порядковым) она
        физически не может дать: его нет в списке.
        """
        p = self.probs([(text, start, end)])[0]
        return max(allowed, key=lambda k: p.get(k, 0.0))


def load(base=None, device="cpu", threads=1):
    """Найти голову: RUNORM_READ_HEAD, иначе models/read_prod. None, если нет.

    Отсутствие головы — НОРМА, а не ошибка: пайплайн обязан работать на
    прежних порогах, иначе сравнить «с головой» и «без» нечем.
    """
    env = os.environ.get("RUNORM_READ_HEAD")
    if env in ("0", "off", "none"):
        return None
    d = Path(env) if env else (Path(base) / "read_prod" if base else None)
    if d is None or not (d / "model.pt").exists():
        return None
    return ReadHead(d, device=device, threads=threads)
