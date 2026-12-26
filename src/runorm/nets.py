# -*- coding: utf-8 -*-
"""Определения моделей: классификатор слотов, читатель, CTC-кириллизатор.

Жили в `tools/train_*.py`, а пайплайн добирался до них через
`sys.path.insert(root / "tools")`. Для запуска из репозитория это
работало, а в колесе — нет: `tools/` — инструменты разработки, в
дистрибутив они не входят, и установленный пакет остался бы без
архитектуры, хотя веса рядом. Поэтому архитектура переехала В ПАКЕТ, а
обучающие скрипты теперь импортируют её отсюда, а не наоборот.

ВАЖНО для чекпойнтов: `state_dict` опирается на ИМЕНА АТРИБУТОВ
(`backbone.*`, `heads.case.weight`, `layers.0.cross_attn.*`), а не на
имя класса или модуля. Поэтому переезд ничего не ломает, но
переименование поля сломает загрузку старых весов молча — с
`load_state_dict(strict=True)` она упадёт, а вот подмена порядка меток
(см. `labels.py`) не упадёт вовсе.

torch и transformers здесь импортируются на уровне модуля: модуль
нужен только в ML-режиме, а правиловый пайплайн его не трогает.
"""

import math

import torch
from torch import nn
from transformers import AutoModel

from .labels import HEADS

__all__ = ["HEADS", "NumClassifier", "Reader", "ReaderLayer", "CTCTranslit",
           "RoLayer", "rope", "enc_in", "enc_out", "decode",
           "LAT", "CYR", "IN_VOCAB", "OUT_VOCAB", "IN_IDX", "OUT_IDX",
           "EXPAND", "TagTranslit", "tag_enc_in", "tag_decode",
           "TAG_CHARS", "TAG_IN_VOCAB", "TAG_IN_IDX", "TAG_DELETE",
           "tag_enc_with"]


# ------------------------------------------------- классификатор слотов
class NumClassifier(nn.Module):
    """Четыре головы над вектором числа: тип, падеж, род, число.

    `pool` — откуда брать этот вектор:

      cls — нулевой токен [CLS]. Так было исторически, по аналогии с
        BERT. У ModernBERT [CLS] в словаре есть, но предобучение идёт
        ТОЛЬКО на маскированном языковом моделировании: задачи, которая
        учила бы [CLS] быть сводкой предложения, нет вовсе. Значит он
        приходит почти пустым, и собрать в него сведения о числе —
        работа, которую внимание делает заново при каждом дообучении.

      num — усреднение по токенам между «<num>» и «</num>». Позиция
        числа известна нам точно и бесплатно, поэтому тащить её через
        внимание в один общий вектор незачем. Заодно это разводит
        четыре головы: при общем [CLS] они тянут одно представление в
        разные стороны — разморозка верхних слоёв поднимала падеж и
        роняла тип (96,01 -> 95,50, см. docs/EXPERIMENTS.md §16).

    Маркеры в усреднение не входят: они указывают границу, а не несут
    смысла. Если маркеров в окне нет (их срезал truncation), отступаем
    к [CLS] — иначе маска пустая и среднее обращается в ноль.
    """

    def __init__(self, model_name, tokenizer, pool="cls", heads=None,
                 adapt=0):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.backbone.resize_token_embeddings(len(tokenizer))
        hidden = self.backbone.config.hidden_size
        self.pool = pool
        # `adapt` — лёгкие слои ПОВЕРХ бэкбона. Нужны там, где бэкбон
        # заморожен и чужой: один nn.Linear над CLS на замороженном
        # представлении не выучивает даже собственную обучающую выборку
        # на узких конструкциях (83,8% на дроби-операнде ПОСЛЕ обучения
        # на ней же, см. tools/train_classifier.py). Та же мысль, что у
        # `Reader`: тяжёлый контекст считается один раз и не трогается,
        # а под задачу подстраивается тонкая надстройка.
        #
        # В state_dict они появляются как `adapt.*`. Прежние чекпойнты
        # грузятся при adapt=0 без изменений.
        self.adapt = nn.ModuleList(
            RoLayer(hidden, self.backbone.config.num_attention_heads,
                    self.backbone.config.intermediate_size)
            for _ in range(adapt))
        # heads — словарь «имя -> словарь метки». По умолчанию четыре
        # слота грамматики (HEADS); способ чтения (READ_HEADS) живёт в
        # ОТДЕЛЬНОМ чекпойнте и передаётся сюда явно. Имена попадают в
        # state_dict как heads.<имя>.weight, поэтому прежние веса
        # грузятся в модель с heads=None без изменений.
        self.head_vocab = dict(HEADS if heads is None else heads)
        self.heads = nn.ModuleDict(
            {h: nn.Linear(hidden, len(vocab))
             for h, vocab in self.head_vocab.items()})
        # id маркеров держим в буфере, чтобы они ехали вместе с моделью
        # на устройство и сохранялись в state_dict рядом с весами
        self.register_buffer(
            "num_ids",
            torch.tensor([tokenizer.convert_tokens_to_ids("<num>"),
                          tokenizer.convert_tokens_to_ids("</num>")]),
            persistent=False)

    def _pool_num(self, h, ids):
        """Среднее по токенам строго между «<num>» и «</num>»."""
        # cumsum по ЦЕЛЫМ, а не по bool: сравнение даёт tensor(bool),
        # и ONNX такой CumSum не принимает — граф экспортируется без
        # единой жалобы, а при загрузке падает INVALID_GRAPH, после
        # чего пайплайн молча отступает на torch. Прод так и работал
        # без ONNX, пока это не нашлось замером скорости.
        opened = (ids == self.num_ids[0]).to(torch.int32).cumsum(1)
        closed = (ids == self.num_ids[1]).to(torch.int32).cumsum(1)
        inside = (opened > 0) & (closed == 0)  # обратно в bool для маски
        # сам открывающий маркер попадает в cumsum>0 — вычитаем его
        inside = inside & (ids != self.num_ids[0])
        m = inside.unsqueeze(-1).to(h.dtype)
        total = m.sum(1)
        pooled = (h * m).sum(1) / total.clamp(min=1)
        # строки без маркеров: берём [CLS], как раньше
        return torch.where(total > 0, pooled, h[:, 0])

    def forward(self, enc):
        h = self.backbone(**enc).last_hidden_state
        if len(self.adapt):
            pad = enc["attention_mask"] == 0
            for layer in self.adapt:
                h = layer(h, pad)
        out = h[:, 0] if self.pool == "cls" else self._pool_num(
            h, enc["input_ids"])
        return {h_: head(out) for h_, head in self.heads.items()}


# -------------------------------------------------------------- читатель
class ReaderLayer(nn.Module):
    """self-attn по кандидату -> cross-attn на контекст -> FFN."""

    def __init__(self, h, heads, ffn):
        super().__init__()
        self.ln1 = nn.LayerNorm(h)
        self.self_attn = nn.MultiheadAttention(h, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(h)
        self.cross_attn = nn.MultiheadAttention(h, heads, batch_first=True)
        self.ln3 = nn.LayerNorm(h)
        self.ff = nn.Sequential(nn.Linear(h, ffn), nn.GELU(), nn.Linear(ffn, h))

    def forward(self, x, x_pad, mem, mem_pad):
        a = self.ln1(x)
        x = x + self.self_attn(a, a, a, key_padding_mask=x_pad,
                               need_weights=False)[0]
        a = self.ln2(x)
        x = x + self.cross_attn(a, mem, mem, key_padding_mask=mem_pad,
                                need_weights=False)[0]
        return x + self.ff(self.ln3(x))


class Reader(nn.Module):
    """«Замороженный контекст + лёгкий читатель»: скор кандидата.

    Бэкбон кодирует предложение ОДИН раз (в проде этот проход общий с
    числовыми головами), кандидаты скорятся поверх его состояний.
    """

    def __init__(self, model_name, tok, layers=2, cand_states=False,
                 two_heads=False, two_stacks=False):
        super().__init__()
        self.cand_states = cand_states
        self.two_heads, self.two_stacks = two_heads, two_stacks
        self.backbone = AutoModel.from_pretrained(model_name)
        self.backbone.resize_token_embeddings(len(tok))
        h = self.backbone.config.hidden_size
        heads = self.backbone.config.num_attention_heads
        ffn = self.backbone.config.intermediate_size
        self.pos = nn.Embedding(16, h)
        self.layers = nn.ModuleList(ReaderLayer(h, heads, ffn) for _ in range(layers))
        self.score = nn.Linear(h, 1)
        if two_stacks:
            self.layers2 = nn.ModuleList(ReaderLayer(h, heads, ffn) for _ in range(layers))
        if two_heads:
            self.score2 = nn.Linear(h, 1)

    def encode_ctx(self, enc):
        return self.backbone(**enc).last_hidden_state

    def read(self, mem, mem_attn, enc_cand, gsize, tasks=None):
        mem = mem.repeat_interleave(gsize, dim=0)
        mem_pad = mem_attn.repeat_interleave(gsize, dim=0) == 0
        ids, attn = enc_cand["input_ids"], enc_cand["attention_mask"]
        if self.cand_states:
            x = self.backbone(**enc_cand).last_hidden_state
        else:
            x = self.backbone.get_input_embeddings()(ids)
        x = x + self.pos(torch.arange(ids.shape[1], device=ids.device))
        x_pad = attn == 0
        if tasks is None:
            tmask = torch.zeros(len(ids), dtype=torch.bool, device=ids.device)
        else:
            tmask = tasks.repeat_interleave(gsize).bool().to(ids.device)
        x1 = x
        for layer in self.layers:
            x1 = layer(x1, x_pad, mem, mem_pad)
        if self.two_stacks:
            x2 = x
            for layer in self.layers2:
                x2 = layer(x2, x_pad, mem, mem_pad)
            xf = torch.where(tmask.unsqueeze(-1).unsqueeze(-1), x2, x1)
        else:
            xf = x1
        m = attn.unsqueeze(-1).float()
        pooled = (xf * m).sum(1) / m.sum(1).clamp(min=1)
        s1 = self.score(pooled).squeeze(-1)
        if self.two_heads:
            s2 = self.score2(pooled).squeeze(-1)
            return torch.where(tmask, s2, s1)
        return s1

    def forward(self, enc_ctx, enc_cand, gsize, tasks=None):
        mem = self.encode_ctx(enc_ctx)
        return self.read(mem, enc_ctx["attention_mask"], enc_cand, gsize, tasks)


# ------------------------------------------------- CTC-кириллизатор
LAT = list(" abcdefghijklmnopqrstuvwxyz0123456789'-.&!")
CYR = list(" абвгдеёжзийклмнопрстуфхцчшщъыьэюя-")
IN_VOCAB = ["<pad>", "<N>", "<P>"] + LAT
OUT_VOCAB = ["<blank>"] + CYR
IN_IDX = {c: i for i, c in enumerate(IN_VOCAB)}
OUT_IDX = {c: i for i, c in enumerate(OUT_VOCAB)}
EXPAND = 3


def enc_in(text, style):
    ids = [IN_IDX[f"<{style}>"]]
    for ch in text.lower():
        ids += [IN_IDX.get(ch, IN_IDX[" "])] + [0] * (EXPAND - 1)
    return ids


def enc_out(text):
    return [OUT_IDX[ch] for ch in text.lower() if ch in OUT_IDX]


def rope(q, k):
    d = q.shape[-1]
    half = d // 2
    pos = torch.arange(q.shape[-2], device=q.device).float()
    freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, device=q.device).float() / half)
    ang = pos[:, None] * freqs[None, :]
    cos, sin = ang.cos(), ang.sin()

    def rot(t):
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], -1)
    return rot(q), rot(k)


class RoLayer(nn.Module):
    def __init__(self, d, heads, ffn):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))

    def forward(self, x, pad):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, -1)

        def split(t):
            return t.view(B, L, self.h, self.dk).transpose(1, 2)
        q, k, v = split(q), split(k), split(v)
        q, k = rope(q, k)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
        att = att.masked_fill(pad[:, None, None, :], float("-inf")).softmax(-1)
        x = x + self.o((att @ v).transpose(1, 2).reshape(B, L, D))
        return x + self.ff(self.ln2(x))


class CTCTranslit(nn.Module):
    """char-RoFormer, латиница -> русское чтение. Монотонно по построению."""

    def __init__(self, d=192, heads=6, ffn=512, layers=4):
        super().__init__()
        self.emb = nn.Embedding(len(IN_VOCAB), d)
        self.layers = nn.ModuleList(RoLayer(d, heads, ffn) for _ in range(layers))
        self.head = nn.Linear(d, len(OUT_VOCAB))

    def forward(self, X):
        pad = X == 0
        # pad-слоты получают эмбеддинг 0-токена — им и положено
        x = self.emb(X)
        for l in self.layers:
            x = l(x, pad & False)  # слоты расширения должны быть видимы
        return self.head(x)


def decode(logits, xl):
    out = []
    ids = logits.argmax(-1)
    for row, L in zip(ids, xl):
        prev, chars = 0, []
        for t in row[:L].tolist():
            if t != 0 and t != prev:
                chars.append(OUT_VOCAB[t])
            prev = t
        out.append("".join(chars))
    return out


# ------------------------------------------------- тэггер-кириллизатор
#
# Рецепт RUPhon (`/media/denis/work/ruphon`): выравнивание буква->кусок
# чтения считается ЗАРАНЕЕ (`tools/align_translit.py`), а модель решает
# чистую задачу классификации — метка на входной символ, и чтение
# получается склейкой меток. Отличия от CTC-кириллизатора рядом:
#
#   * нет ни blank, ни расширения входа: длина входа = длина слова, и
#     одна буква может выдать кусок в несколько символов («x» -> «кс»);
#   * РЕГИСТР сохранён отдельным признаком. CTC-вход приводился к
#     нижнему, и модель теряла сильнейший признак имени собственного:
#     заглавная буква. Стиль («N» имена / «P» фонетика) при этом
#     остаётся входом, но на обучении иногда заменяется на «<U>», чтобы
#     инференс без знания стиля не был вне распределения;
#   * выход закрыт инвентарём меток, поэтому «цепочка из ничего»
#     («роумеоуь») требует от модели согласованного ряда неверных
#     меток, а не одной соскользнувшей рамки.
TAG_CHARS = list(" abcdefghijklmnopqrstuvwxyz0123456789'-.&!/()")
TAG_IN_VOCAB = ["<pad>", "<N>", "<P>", "<U>", "<unk>"] + TAG_CHARS
TAG_IN_IDX = {c: i for i, c in enumerate(TAG_IN_VOCAB)}
TAG_DELETE = "_"


def tag_enc_with(text, style, idx):
    """(ids символов, биты регистра) по ЗАДАННОМУ словарю.

    Словарь входа вынесен наружу, потому что тем же тэггером читается
    не только латиница: в маршруте eng -> IPA -> rus на вход идут
    ФОНЕМЫ, приведённые к односимвольным кодам частной области. Алфавит
    другой, задача та же.
    """
    ids = [idx.get(f"<{style}>", idx["<U>"])]
    case = [0]
    for ch in text:
        ids.append(idx.get(ch.lower(), idx["<unk>"]))
        case.append(1 if ch.isupper() else 0)
    return ids, case


def tag_enc_in(text, style="U"):
    """(ids символов, биты регистра). Первая позиция — токен стиля."""
    return tag_enc_with(text, style, TAG_IN_IDX)


class TagTranslit(nn.Module):
    """char-RoFormer, метка чтения на каждую букву латиницы."""

    def __init__(self, n_labels, d=384, heads=8, ffn=1024, layers=6,
                 n_in=None):
        super().__init__()
        self.emb = nn.Embedding(n_in or len(TAG_IN_VOCAB), d)
        self.case = nn.Embedding(2, d)
        self.layers = nn.ModuleList(RoLayer(d, heads, ffn) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_labels)

    def forward(self, X, C):
        pad = X == 0
        x = self.emb(X) + self.case(C)
        for l in self.layers:
            x = l(x, pad)
        return self.head(self.ln(x))


def tag_decode(logits, lens, labels):
    """Склейка меток в чтение. Позиция 0 — токен стиля, её пропускаем."""
    ids = logits.argmax(-1)
    out = []
    for row, L in zip(ids, lens):
        parts = []
        for t in row[1:L].tolist():
            lab = labels[t]
            if lab != TAG_DELETE:
                parts.append(lab)
        out.append("".join(parts).strip())
    return out
