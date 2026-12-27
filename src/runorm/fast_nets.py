# -*- coding: utf-8 -*-
"""Быстрые дистиллированные модели RUNorm (pure-NumPy инференс, ~4 MB int8).

Две лёгкие нейросети, обученные дистилляцией из RuModernBERT-учителей:
  * `FastSlotNet` / `NumpySlotNet` — 4 грамматические головы (тип, падеж,
    род, число) для `_slots`, замена 132-мегабайтного `NumClassifier`.
  * `FastReaderNet` / `NumpyReaderNet` — контекстный скорер кандидатов
    (сокращения и способы чтения) для `_judge`, замена 157-мегабайтного
    `Reader`.

Инференс (`NumpySlotNet`, `NumpyReaderNet`) зависит ТОЛЬКО от `numpy`:
ни `torch`, ни `transformers`, ни `onnxruntime` не требуются.
"""

import math
import re
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from .labels import CASES, GENDERS, HEADS, NUMBERS, TYPES

# --------------------------------------------------------------- гиперпараметры
WIN_LEFT = 12
WIN_RIGHT = 12
WIN_LEN = WIN_LEFT + 1 + WIN_RIGHT  # 25
MID = WIN_LEFT                      # 12

# Размеры 5 морфологических хеш-таблиц (общие для PyTorch и NumPy)
BUCKETS = (65536, 8192, 2048, 4096, 64)
EMB_DIMS = (32, 16, 16, 16, 16)     # сумма = 96

CAND_LEN = 36
CHAR_VOCAB_STR = (
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
    " -.,/()+%₽$€£№°:"
)
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(CHAR_VOCAB_STR)}
CHAR_UNK = len(CHAR_VOCAB_STR) + 1
CHAR_VOCAB = CHAR_UNK + 1           # ~87

# Токенизация окна (слова, числа с наращениями/дробями, знаки препинания)
_RE_TOK = re.compile(
    r"\d+(?:[.,]\d+)?(?:-[а-яё]{1,4})?"
    r"|[А-Яа-яЁёA-Za-z]+(?:-[А-Яа-яЁёA-Za-z]+)*\.?"
    r"|[₽$€£№°%±×÷]"
    r"|[.,;:!?—–\-()«»\"'/]"
)
_RE_MARK = re.compile(r"<(?:num|abbr)>\s*(.*?)\s*</(?:num|abbr)>", re.S)


# --------------------------------------------------------------- хеши и фичи
def _h(s, buckets):
    """Быстрый детерминированный хеш в [1, buckets - 1] (0 — PAD)."""
    return (zlib.crc32(s.encode("utf-8")) % (buckets - 1)) + 1


def _num_class(tok):
    """Канонический грамматический класс числового токена для обобщения."""
    s = tok.replace(" ", "").replace("\u00a0", "").replace("\u2009", "").lower()
    if re.fullmatch(r"\d+[.,]\d+", s):
        return "<DEC_5>" if s.endswith(("5", "50")) else "<DEC>"
    m = re.fullmatch(r"(\d+)-?([а-яё]{1,4})", s)
    if m:
        tail = m.group(2)
        if tail in ("й", "ый", "ий", "ой"):
            return "<ORD_M_NOM>"
        if tail in ("я", "ая", "яя"):
            return "<ORD_F_NOM>"
        if tail in ("е", "ое", "ее", "ые", "ие"):
            return "<ORD_NE>"
        if tail in ("го", "ого", "его"):
            return "<ORD_GEN>"
        if tail in ("му", "ому", "ему"):
            return "<ORD_DAT>"
        if tail in ("м", "ым", "им", "ом", "ем"):
            return "<ORD_ML>"
        if tail in ("х", "ых", "их"):
            return "<ORD_PL>"
        if tail in ("ми", "ыми", "ими"):
            return "<ORD_INS>"
        if tail in ("ти", "мя", "ью", "ух", "ёх", "та", "и", "у"):
            return "<CARD_ADORN>"
        return f"<ORD_{tail[:2]}>"
    if re.fullmatch(r"\d+", s):
        if len(s) > 1 and s[0] == "0":
            return "<NUM_0LEAD>"
        n = int(s)
        if 1000 <= n <= 2199:
            return "<NUM_YEAR>"
        if n == 0:
            return "<NUM_0>"
        if n == 1:
            return "<NUM_1>"
        if n in (2, 3, 4):
            return "<NUM_234>"
        if n <= 31:
            return "<NUM_DAY>"
        if n in (10, 20, 30, 40, 50, 60, 70, 80, 90):
            return "<NUM_DECADE>"
        if n % 100 not in (11, 12, 13, 14):
            if n % 10 == 1:
                return "<NUM_X1>"
            if n % 10 in (2, 3, 4):
                return "<NUM_X234>"
        return "<NUM_BIG>" if n >= 10000 else "<NUM_MANY>"
    return None


def _shape_id(tok, is_target=False):
    """Структурная форма токена в [1, 63] (0 — PAD)."""
    base = 32 if is_target else 0
    if not tok:
        return 0
    s = tok.replace(" ", "").replace("\u00a0", "")
    if re.fullmatch(r"\d+", s):
        if len(s) > 1 and s[0] == "0":
            sh = 1
        elif len(s) == 1:
            sh = 2 if s == "1" else (3 if s in "234" else 4)
        elif len(s) == 2:
            sh = 5 if int(s) <= 31 else 6
        elif len(s) == 3:
            sh = 7
        elif len(s) == 4 and 1000 <= int(s) <= 2199:
            sh = 8
        else:
            sh = 9
    elif re.fullmatch(r"\d+[.,]\d+", s):
        sh = 10
    elif re.fullmatch(r"\d+-?[а-яё]{1,4}", s.lower()):
        sh = 11
    elif re.fullmatch(r"[IVXLCDM]{1,8}", s):
        sh = 12
    elif tok in (",", ";"):
        sh = 13
    elif tok in (".", "!", "?", "…"):
        sh = 14
    elif tok in (":", "—", "–", "-"):
        sh = 15
    elif tok in ("(", ")", "«", "»", '"'):
        sh = 16
    elif tok in ("₽", "$", "€", "£", "%", "°", "№"):
        sh = 17
    elif tok.endswith(".") and len(tok) <= 6:
        sh = 18
    elif tok.isupper() and len(tok) >= 2:
        sh = 19
    elif tok[0].isupper() and any(c.islower() for c in tok[1:]):
        sh = 20
    elif tok.isascii() and tok.isalpha():
        sh = 21
    elif tok.islower():
        sh = 22
    else:
        sh = 23
    return base + sh


def _tok_feats(tok, is_target=False):
    """5 целочисленных признаков токена."""
    if not tok:
        return (0, 0, 0, 0, 0)
    nc = _num_class(tok)
    low = tok.lower().replace("ё", "е")
    if nc is not None:
        f0 = _h(nc, BUCKETS[0])
        # Для наращений/дробей хвост несёт падежную информацию!
        raw_clean = low.replace(" ", "")
        f1 = _h(raw_clean[-4:], BUCKETS[1])
        f2 = _h(raw_clean[-2:], BUCKETS[2])
        f3 = _h(nc, BUCKETS[3])
    else:
        core = low.rstrip(".") or low
        f0 = _h(low, BUCKETS[0])
        f1 = _h(core[-4:], BUCKETS[1])
        f2 = _h(core[-2:], BUCKETS[2])
        f3 = _h(core[:3], BUCKETS[3])
    f4 = _shape_id(tok, is_target=is_target)
    return (f0, f1, f2, f3, f4)


def encode_window(marked):
    """Помеченная строка `<num> X </num>` или `<abbr> X </abbr>` -> int32 (25, 5)."""
    m = _RE_MARK.search(marked)
    if m:
        left_s = marked[max(0, m.start() - 160):m.start()]
        tgt_s = m.group(1).strip()
        right_s = marked[m.end():m.end() + 160]
    else:
        left_s, tgt_s, right_s = marked[:120], "", marked[120:240]

    ltoks = _RE_TOK.findall(left_s)[-WIN_LEFT:]
    rtoks = _RE_TOK.findall(right_s)[:WIN_RIGHT]

    out = np.zeros((WIN_LEN, 5), dtype=np.int32)
    off = WIN_LEFT - len(ltoks)
    for idx, t in enumerate(ltoks):
        out[off + idx] = _tok_feats(t, is_target=False)
    if tgt_s:
        out[MID] = _tok_feats(tgt_s, is_target=True)
    for idx, t in enumerate(rtoks):
        out[MID + 1 + idx] = _tok_feats(t, is_target=False)
    return out


def encode_cand(cand):
    """Строка-кандидат -> (char_ids int32 (36,), word_feats int32 (4,))."""
    s = cand.strip().lower()
    cids = np.zeros(CAND_LEN, dtype=np.int32)
    for i, ch in enumerate(s[:CAND_LEN]):
        cids[i] = CHAR_TO_ID.get(ch, CHAR_UNK)
    ws = [w for w in re.findall(r"[а-яёa-z0-9-]+", s.replace("ё", "е")) if w]
    w_first = ws[0] if ws else ""
    w_last = ws[-1] if ws else ""
    wf = np.array([
        _h(w_first, BUCKETS[0]) if w_first else 0,
        _h(w_last, BUCKETS[0]) if w_last else 0,
        _h(w_last[-4:], BUCKETS[1]) if w_last else 0,
        _h(w_last[-2:], BUCKETS[2]) if w_last else 0,
    ], dtype=np.int32)
    return cids, wf


# ----------------------------------------------------------- общие слои (Torch)
def _rope_tables(seq_len, dk):
    half = dk // 2
    pos = np.arange(seq_len, dtype=np.float32)
    freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / half)
    ang = pos[:, None] * freqs[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def _build_torch_classes():
    import torch
    from torch import nn
    import torch.nn.functional as F

    class RMSNorm(nn.Module):
        def __init__(self, d, eps=1e-5):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class FastRoBlock(nn.Module):
        """RoPE Multi-Head Attention + Pre-RMSNorm + GELU FFN."""

        def __init__(self, d=192, heads=4, ffn=512, dropout=0.05):
            super().__init__()
            self.h = heads
            self.dk = d // heads
            self.n1 = RMSNorm(d)
            self.qkv = nn.Linear(d, 3 * d)
            self.o = nn.Linear(d, d)
            self.n2 = RMSNorm(d)
            self.f1 = nn.Linear(d, ffn)
            self.f2 = nn.Linear(ffn, d)
            self.drop = nn.Dropout(dropout)
            cos, sin = _rope_tables(WIN_LEN, self.dk)
            self.register_buffer("cos", torch.from_numpy(cos), persistent=False)
            self.register_buffer("sin", torch.from_numpy(sin), persistent=False)

        def forward(self, x, pad_mask):
            B, L, D = x.shape
            q, k, v = self.qkv(self.n1(x)).chunk(3, -1)
            q = q.view(B, L, self.h, self.dk).transpose(1, 2)
            k = k.view(B, L, self.h, self.dk).transpose(1, 2)
            v = v.view(B, L, self.h, self.dk).transpose(1, 2)
            half = self.dk // 2
            cos = self.cos[:L][None, None, :, :]
            sin = self.sin[:L][None, None, :, :]
            q = torch.cat([q[..., :half] * cos - q[..., half:] * sin,
                           q[..., :half] * sin + q[..., half:] * cos], -1)
            k = torch.cat([k[..., :half] * cos - k[..., half:] * sin,
                           k[..., :half] * sin + k[..., half:] * cos], -1)
            att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
            att = att.masked_fill(pad_mask[:, None, None, :], -1e4).softmax(-1)
            out = (att @ v).transpose(1, 2).reshape(B, L, D)
            x = x + self.drop(self.o(out))
            x = x + self.drop(self.f2(F.gelu(self.f1(self.n2(x)))))
            return x

    class FastContextEncoder(nn.Module):
        """5 хеш-таблиц -> GLU-Conv1d(k=3) -> 2 слоя RoPE-Transformer -> 256."""

        def __init__(self, d=192, heads=4, ffn=512, layers=2, out_dim=256,
                     dropout=0.05):
            super().__init__()
            self.tables = nn.ModuleList(
                nn.Embedding(b, ed, padding_idx=0)
                for b, ed in zip(BUCKETS, EMB_DIMS)
            )
            in_d = sum(EMB_DIMS)
            self.in_proj = nn.Linear(in_d, d)
            self.in_norm = RMSNorm(d)
            # Локальная GLU-свёртка (k=3) смешивает предлоги и окончания
            self.conv = nn.Conv1d(d, 2 * d, kernel_size=3, padding=1)
            self.blocks = nn.ModuleList(
                FastRoBlock(d, heads, ffn, dropout) for _ in range(layers)
            )
            self.final_norm = RMSNorm(d)
            self.attn_pool = nn.Linear(d, 1)
            self.place1 = nn.Linear(6 * d, out_dim)
            self.place_norm = RMSNorm(out_dim)
            self.drop = nn.Dropout(dropout)

        def encode_seq(self, ids):
            # ids: (B, 25, 5) -> (x: (B, 25, d), pad_mask: (B, 25))
            pad_mask = ids[:, :, 0] == 0
            x = torch.cat([t(ids[:, :, i]) for i, t in enumerate(self.tables)], -1)
            x = F.gelu(self.in_norm(self.in_proj(x)))
            c = self.conv(x.transpose(1, 2)).transpose(1, 2)
            ca, cb = c.chunk(2, -1)
            x = x + ca * torch.sigmoid(cb)
            for blk in self.blocks:
                x = blk(x, pad_mask)
            x = self.final_norm(x)
            return x, pad_mask

        def pool_seq(self, x, pad_mask):
            w = self.attn_pool(x).squeeze(-1).masked_fill(pad_mask, -1e4).softmax(-1)
            pooled = (x * w.unsqueeze(-1)).sum(1)
            span_cat = torch.cat([
                x[:, MID - 2], x[:, MID - 1], x[:, MID],
                x[:, MID + 1], x[:, MID + 2], pooled,
            ], -1)
            return self.drop(F.gelu(self.place_norm(self.place1(span_cat))))

        def forward(self, ids):
            x, pad_mask = self.encode_seq(ids)
            return self.pool_seq(x, pad_mask)

    class FastSlotNet(nn.Module):
        """Быстрый классификатор слотов (тип, падеж, род, число)."""

        def __init__(self, d=192, heads=4, ffn=512, layers=2, out_dim=256,
                     dropout=0.05):
            super().__init__()
            self.enc = FastContextEncoder(d, heads, ffn, layers, out_dim, dropout)
            self.heads = nn.ModuleDict({
                h: nn.Linear(out_dim, len(vocab))
                for h, vocab in HEADS.items()
            })

        def forward(self, ids):
            q = self.enc(ids)
            return {h: head(q) for h, head in self.heads.items()}

    class FastReaderNet(nn.Module):
        """Быстрый контекстный скорер кандидатов (задачи abbr=0 и reading=1).

        При `xattn=True` (по умолчанию в v2.2+) каждый кандидат делает
        полноценный Multi-Head Cross-Attention ко всем 25 токенам контекста
        (K, V считаются один раз на контекст) + Pre-RMSNorm FFN.
        """

        def __init__(self, d=192, heads=4, ffn=512, layers=2, out_dim=256,
                     cand_ch=128, inter_dim=128, dropout=0.05, xattn=False):
            super().__init__()
            self.d = d
            self.heads = heads
            self.dk = d // heads
            self.use_xattn = bool(xattn)
            self.enc = FastContextEncoder(d, heads, ffn, layers, out_dim, dropout)
            self.proj_abbr = nn.Linear(out_dim, d)
            self.proj_read = nn.Linear(out_dim, d)
            self.q_norm = RMSNorm(d)
            # Энкодер кандидата: char-CNN + словарно-суффиксные фичи
            self.char_emb = nn.Embedding(CHAR_VOCAB, 48, padding_idx=0)
            self.c_conv1 = nn.Conv1d(48, cand_ch, kernel_size=5, padding=2)
            self.c_conv2 = nn.Conv1d(cand_ch, cand_ch, kernel_size=5, padding=2)
            self.c_w_emb = nn.Embedding(BUCKETS[0], 32, padding_idx=0)
            self.c_s4_emb = nn.Embedding(BUCKETS[1], 16, padding_idx=0)
            self.c_s2_emb = nn.Embedding(BUCKETS[2], 16, padding_idx=0)
            self.c_proj = nn.Linear(cand_ch * 3 + 32 + 32 + 16 + 16, d)
            self.c_norm = RMSNorm(d)
            self.c_bias_abbr = nn.Linear(d, 1)
            self.c_bias_read = nn.Linear(d, 1)
            if self.use_xattn:
                # Полноценный Multi-Head Cross-Attention: кандидаты -> все 25 токенов окна
                self.xa_nq = RMSNorm(d)
                self.xa_nkv = RMSNorm(d)
                self.xa_q = nn.Linear(d, d)
                self.xa_kv = nn.Linear(d, 2 * d)
                self.xa_o = nn.Linear(d, d)
                self.xa_nf = RMSNorm(d)
                self.xa_f1 = nn.Linear(d, ffn)
                self.xa_f2 = nn.Linear(ffn, d)
                self.xa_drop = nn.Dropout(dropout)
                self.inter1 = nn.Linear(4 * d, inter_dim)
            else:
                # Hadamard MLP взаимодействие [q, v, q * v] -> inter_dim -> 1
                self.inter1 = nn.Linear(3 * d, inter_dim)
            self.inter_norm = RMSNorm(inter_dim)
            self.inter_abbr = nn.Linear(inter_dim, 1)
            self.inter_read = nn.Linear(inter_dim, 1)
            self.scale = 1.0 / math.sqrt(d)

        def encode_ctx_full(self, ids, tasks):
            mem, pad_mask = self.enc.encode_seq(ids)
            q0 = self.enc.pool_seq(mem, pad_mask)
            qa = self.proj_abbr(q0)
            qr = self.proj_read(q0)
            t = tasks.bool().unsqueeze(-1)
            q = self.q_norm(torch.where(t, qr, qa))
            return q, mem, pad_mask

        def encode_ctx(self, ids, tasks):
            q, _, _ = self.encode_ctx_full(ids, tasks)
            return q

        def encode_cands(self, cids, wf):
            # cids: (N, 36), wf: (N, 4)
            mask = (cids != 0).float()
            lengths = mask.sum(1).clamp(min=1.0)
            x = self.char_emb(cids).transpose(1, 2)            # (N, 48, 36)
            x = F.gelu(self.c_conv1(x)) * mask.unsqueeze(1)
            x = F.gelu(self.c_conv2(x)) * mask.unsqueeze(1)
            mean_p = x.sum(-1) / lengths.unsqueeze(-1)
            max_p = x.masked_fill(mask.unsqueeze(1) == 0, -1e4).max(-1).values
            last_idx = (lengths.long() - 1).clamp(min=0)
            last_p = x[torch.arange(len(cids), device=cids.device), :, last_idx]
            w_cat = torch.cat([
                self.c_w_emb(wf[:, 0]),
                self.c_w_emb(wf[:, 1]),
                self.c_s4_emb(wf[:, 2]),
                self.c_s2_emb(wf[:, 3]),
            ], -1)
            v = torch.cat([mean_p, max_p, last_p, w_cat], -1)
            return self.c_norm(self.c_proj(v))

        def score_from_ctx(self, q, mem, pad_mask, v3, ba, br, tasks):
            # q: (G, d), mem: (G, L, d), pad_mask: (G, L), v3: (G, K, d)
            q3 = q.unsqueeze(1).expand_as(v3)
            dots = (q3 * v3).sum(-1) * self.scale              # (G, K)
            if self.use_xattn:
                G, K, D = v3.shape
                L = mem.shape[1]
                # Cross-attention: Q от кандидатов, K/V от всех токенов контекста
                aq = self.xa_q(self.xa_nq(v3)).view(G, K, self.heads, self.dk).transpose(1, 2)
                ak, av = self.xa_kv(self.xa_nkv(mem)).chunk(2, -1)
                ak = ak.view(G, L, self.heads, self.dk).transpose(1, 2)
                av = av.view(G, L, self.heads, self.dk).transpose(1, 2)
                att = (aq @ ak.transpose(-1, -2)) / math.sqrt(self.dk)
                att = att.masked_fill(pad_mask[:, None, None, :], -1e4).softmax(-1)
                ao = (att @ av).transpose(1, 2).reshape(G, K, D)
                x_ctx = v3 + self.xa_drop(self.xa_o(ao))
                x_ctx = x_ctx + self.xa_drop(
                    self.xa_f2(F.gelu(self.xa_f1(self.xa_nf(x_ctx)))))
                cat = torch.cat([q3, v3, x_ctx, q3 * x_ctx], -1)
            else:
                cat = torch.cat([q3, v3, q3 * v3], -1)
            h = F.gelu(self.inter_norm(self.inter1(cat)))
            ia = self.inter_abbr(h).squeeze(-1)
            ir = self.inter_read(h).squeeze(-1)
            t = tasks.bool().unsqueeze(-1)
            return dots + torch.where(t, br + ir, ba + ia)

        def forward(self, ids, tasks, cids, wf, gsize):
            # ids: (G, 25, 5), tasks: (G,), cids: (G*K, 36), wf: (G*K, 4)
            q, mem, pad_mask = self.encode_ctx_full(ids, tasks)
            v = self.encode_cands(cids, wf)                    # (G*K, d)
            G = len(ids)
            v3 = v.view(G, gsize, -1)
            ba = self.c_bias_abbr(v).view(G, gsize)
            br = self.c_bias_read(v).view(G, gsize)
            return self.score_from_ctx(q, mem, pad_mask, v3, ba, br, tasks)

    return FastSlotNet, FastReaderNet


# Ленивый экспорт Torch-классов (чтобы инференс не импортировал torch!)
def get_torch_models():
    return _build_torch_classes()


# ----------------------------------------------------------- INT8 экспорт (.npz)
def export_int8_npz(state_dict, out_path):
    """Квантует 2D/3D матрицы весов по строкам в int8 + fp16 scale -> .npz."""
    arrays = {}
    for k, t in state_dict.items():
        arr = t.detach().cpu().float().numpy()
        if arr.ndim >= 2 and arr.size >= 256:
            orig_shape = arr.shape
            flat = arr.reshape(orig_shape[0], -1)
            scale = np.max(np.abs(flat), axis=1) / 127.0
            scale = np.where(scale == 0, 1.0, scale).astype(np.float16)
            q = np.clip(np.round(flat / scale[:, None].astype(np.float32)),
                        -127, 127).astype(np.int8).reshape(orig_shape)
            arrays[k + ".q"] = q
            arrays[k + ".s"] = scale
        else:
            arrays[k] = arr.astype(np.float32)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **arrays)
    return out_path


def _load_npz(path):
    """Загружает .npz: вычислительные матрицы распаковывает в f32,
    крупные таблицы эмбеддингов держит в int8 (O(1) распаковка на вызов)."""
    weights = {}
    emb_q = {}
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        for k in z.files:
            if k.endswith(".s"):
                continue
            if k.endswith(".q"):
                base = k[:-2]
                q = z[k]
                s = z[base + ".s"].astype(np.float32)
                # Крупные хеш-таблицы (> 2000 строк) держим в int8 в RAM
                if q.ndim == 2 and q.shape[0] >= 2000:
                    emb_q[base] = (q, s)
                else:
                    sh = (q.shape[0],) + (1,) * (q.ndim - 1)
                    weights[base] = np.ascontiguousarray(
                        q.astype(np.float32) * s.reshape(sh))
            else:
                weights[k] = np.ascontiguousarray(z[k].astype(np.float32))
    return weights, emb_q


# ----------------------------------------------------------- чистый NumPy раннер
def _gelu(x):
    a = np.abs(x) * 0.7071067811865476
    t = 1.0 / (1.0 + 0.3275911 * a)
    q = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
          - 0.284496736) * t + 0.254829592) * t
    return 0.5 * x * (1.0 + np.sign(x) * (1.0 - q * np.exp(-a * a)))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _softmax(x, axis=-1):
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def _rmsnorm(x, w, eps=1e-5):
    return x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w


class _NumpyContextEncoder:
    def __init__(self, weights, emb_q, prefix="enc."):
        self.w = weights
        self.eq = emb_q
        self.p = prefix
        # Предподготовим 2D-ядро для k=3 свёртки: (2*d, 3*d)
        cw = weights[prefix + "conv.weight"]  # (2*d, d, 3)
        self.d = cw.shape[1]
        self.conv_mat = np.ascontiguousarray(
            cw.transpose(0, 2, 1).reshape(2 * self.d, 3 * self.d).T)
        self.conv_b = weights[prefix + "conv.bias"]
        self.n_layers = 0
        while f"{prefix}blocks.{self.n_layers}.qkv.weight" in weights:
            self.n_layers += 1
        self.heads = 4
        self.dk = self.d // self.heads
        self.cos, self.sin = _rope_tables(WIN_LEN, self.dk)
        self.inv_sqrt_dk = 1.0 / math.sqrt(self.dk)
        # Транспонированные веса для быстрого BLAS matmul
        self._wt = {k: np.ascontiguousarray(v.T)
                    for k, v in weights.items() if v.ndim == 2}

    def _emb(self, key, idx):
        if key in self.eq:
            q, s = self.eq[key]
            return q[idx].astype(np.float32) * s[idx][..., None]
        return self.w[key][idx]

    def _lin(self, x, name):
        k = self.p + name
        return x @ self._wt[k + ".weight"] + self.w[k + ".bias"]

    def encode_seq(self, ids):
        # ids: (B, 25, 5) -> (x: (B, 25, d), pad_mask: (B, 25))
        B, L, _ = ids.shape
        pad_mask = ids[:, :, 0] == 0
        xs = [self._emb(f"{self.p}tables.{i}.weight", ids[:, :, i])
              for i in range(5)]
        x = np.concatenate(xs, axis=-1)
        x = _gelu(_rmsnorm(self._lin(x, "in_proj"),
                           self.w[self.p + "in_norm.weight"]))
        # GLU Conv1d (k=3, padding=1)
        xp = np.pad(x, ((0, 0), (1, 1), (0, 0)))
        win3 = np.concatenate((xp[:, :-2], x, xp[:, 2:]), axis=-1)
        c = win3 @ self.conv_mat + self.conv_b
        x = x + c[:, :, :self.d] * _sigmoid(c[:, :, self.d:])
        half = self.dk // 2
        cos = self.cos[:L][None, None, :, :]
        sin = self.sin[:L][None, None, :, :]
        for li in range(self.n_layers):
            bp = f"blocks.{li}."
            xn = _rmsnorm(x, self.w[self.p + bp + "n1.weight"])
            qkv = self._lin(xn, bp + "qkv")
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(B, L, self.heads, self.dk).transpose(0, 2, 1, 3)
            k = k.reshape(B, L, self.heads, self.dk).transpose(0, 2, 1, 3)
            v = v.reshape(B, L, self.heads, self.dk).transpose(0, 2, 1, 3)
            q1, q2 = q[..., :half], q[..., half:]
            k1, k2 = k[..., :half], k[..., half:]
            q = np.concatenate((q1 * cos - q2 * sin, q1 * sin + q2 * cos), axis=-1)
            k = np.concatenate((k1 * cos - k2 * sin, k1 * sin + k2 * cos), axis=-1)
            att = np.matmul(q, k.transpose(0, 1, 3, 2)) * self.inv_sqrt_dk
            att = np.where(pad_mask[:, None, None, :], -1e4, att)
            att = _softmax(att, axis=-1)
            out = np.matmul(att, v).transpose(0, 2, 1, 3).reshape(B, L, self.d)
            x = x + self._lin(out, bp + "o")
            xn2 = _rmsnorm(x, self.w[self.p + bp + "n2.weight"])
            x = x + self._lin(_gelu(self._lin(xn2, bp + "f1")), bp + "f2")
        x = _rmsnorm(x, self.w[self.p + "final_norm.weight"])
        return x, pad_mask

    def pool_seq(self, x, pad_mask):
        aw = self._lin(x, "attn_pool")[..., 0]
        aw = np.where(pad_mask, -1e4, aw)
        aw = _softmax(aw, axis=-1)
        pooled = (x * aw[..., None]).sum(axis=1)
        span_cat = np.concatenate((
            x[:, MID - 2], x[:, MID - 1], x[:, MID],
            x[:, MID + 1], x[:, MID + 2], pooled,
        ), axis=-1)
        return _gelu(_rmsnorm(self._lin(span_cat, "place1"),
                              self.w[self.p + "place_norm.weight"]))

    def forward(self, ids):
        x, pad_mask = self.encode_seq(ids)
        return self.pool_seq(x, pad_mask)


class NumpySlotNet:
    """Pure-NumPy инференс дистиллированного классификатора слотов."""

    def __init__(self, path):
        self.w, self.eq = _load_npz(path)
        self.enc = _NumpyContextEncoder(self.w, self.eq, prefix="enc.")
        self._heads = {
            h: (np.ascontiguousarray(self.w[f"heads.{h}.weight"].T),
                self.w[f"heads.{h}.bias"])
            for h in ("ntype", "case", "gender", "number")
        }

    def predict_logits(self, marked_list):
        ids = np.stack([encode_window(s) for s in marked_list], axis=0)
        q = self.enc.forward(ids)
        return {h: q @ wt + b for h, (wt, b) in self._heads.items()}

    def predict_slots(self, marked_list):
        lg = self.predict_logits(marked_list)
        nt = lg["ntype"].argmax(-1)
        cs = lg["case"].argmax(-1)
        gn = lg["gender"].argmax(-1)
        nb = lg["number"].argmax(-1)
        return [(TYPES[int(nt[i])], CASES[int(cs[i])],
                 GENDERS[int(gn[i])], NUMBERS[int(nb[i])], None)
                for i in range(len(marked_list))]


class NumpyReaderNet:
    """Pure-NumPy инференс дистиллированного скорера кандидатов."""

    def __init__(self, path):
        self.w, self.eq = _load_npz(path)
        self.enc = _NumpyContextEncoder(self.w, self.eq, prefix="enc.")
        self.d = self.enc.d
        self.scale = 1.0 / math.sqrt(self.d)
        self._wt = {k: np.ascontiguousarray(v.T)
                    for k, v in self.w.items() if v.ndim == 2}
        # Ядра char-CNN (k=5, padding=2): (out, in, 5) -> (5*in, out)
        c1 = self.w["c_conv1.weight"]
        c2 = self.w["c_conv2.weight"]
        self.c1_mat = np.ascontiguousarray(
            c1.transpose(0, 2, 1).reshape(c1.shape[0], -1).T)
        self.c1_b = self.w["c_conv1.bias"]
        self.c2_mat = np.ascontiguousarray(
            c2.transpose(0, 2, 1).reshape(c2.shape[0], -1).T)
        self.c2_b = self.w["c_conv2.bias"]
        self._cand_cache = {}

    def _emb(self, key, idx):
        if key in self.eq:
            q, s = self.eq[key]
            return q[idx].astype(np.float32) * s[idx][..., None]
        return self.w[key][idx]

    def _conv1d_k5(self, x, mat, bias):
        # x: (N, L, C)
        xp = np.pad(x, ((0, 0), (2, 2), (0, 0)))
        win5 = np.concatenate(
            (xp[:, :-4], xp[:, 1:-3], x, xp[:, 3:-1], xp[:, 4:]), axis=-1)
        return win5 @ mat + bias

    def _encode_cands_uncached(self, cands):
        cids_l, wf_l = zip(*(encode_cand(c) for c in cands))
        cids = np.stack(cids_l, axis=0)
        wf = np.stack(wf_l, axis=0)
        mask = (cids != 0).astype(np.float32)
        lengths = np.maximum(mask.sum(axis=1), 1.0)
        x = self._emb("char_emb.weight", cids)                 # (N, 36, 48)
        x = _gelu(self._conv1d_k5(x, self.c1_mat, self.c1_b)) * mask[..., None]
        x = _gelu(self._conv1d_k5(x, self.c2_mat, self.c2_b)) * mask[..., None]
        mean_p = x.sum(axis=1) / lengths[:, None]
        max_p = np.where(mask[..., None] == 0, -1e4, x).max(axis=1)
        last_idx = np.clip(lengths.astype(np.int32) - 1, 0, CAND_LEN - 1)
        last_p = x[np.arange(len(cids)), last_idx]
        w_cat = np.concatenate((
            self._emb("c_w_emb.weight", wf[:, 0]),
            self._emb("c_w_emb.weight", wf[:, 1]),
            self._emb("c_s4_emb.weight", wf[:, 2]),
            self._emb("c_s2_emb.weight", wf[:, 3]),
        ), axis=-1)
        v = np.concatenate((mean_p, max_p, last_p, w_cat), axis=-1)
        v = _rmsnorm(v @ self._wt["c_proj.weight"] + self.w["c_proj.bias"],
                     self.w["c_norm.weight"])
        ba = (v @ self._wt["c_bias_abbr.weight"] + self.w["c_bias_abbr.bias"])[:, 0]
        br = (v @ self._wt["c_bias_read.weight"] + self.w["c_bias_read.bias"])[:, 0]
        return v, ba, br

    def _get_cands(self, cands):
        miss = [c for c in cands if c not in self._cand_cache]
        if miss:
            if len(self._cand_cache) > 8192:
                self._cand_cache.clear()
            vs, bas, brs = self._encode_cands_uncached(miss)
            for c, v, ba, br in zip(miss, vs, bas, brs):
                self._cand_cache[c] = (v, float(ba), float(br))
        vs = np.stack([self._cand_cache[c][0] for c in cands], axis=0)
        ba = np.array([self._cand_cache[c][1] for c in cands], dtype=np.float32)
        br = np.array([self._cand_cache[c][2] for c in cands], dtype=np.float32)
        return vs, ba, br

    def score(self, marked, cands, task=1):
        """Скоры (np.ndarray float32 формы (len(cands),)) для одного вопроса."""
        ids = encode_window(marked)[None, :, :]
        mem_b, pad_b = self.enc.encode_seq(ids)
        q0 = self.enc.pool_seq(mem_b, pad_b)[0]
        pkey = "proj_read" if task else "proj_abbr"
        q = _rmsnorm(q0 @ self._wt[pkey + ".weight"] + self.w[pkey + ".bias"],
                     self.w["q_norm.weight"])
        vs, ba, br = self._get_cands(cands)
        out = (vs @ q) * self.scale + (br if task else ba)
        if "xa_q.weight" in self.w:
            # Полноценный Multi-Head Cross-Attention: K, V от 25 токенов считаются 1 раз
            mem = mem_b[0]                                     # (25, d)
            pad_m = pad_b[0]                                   # (25,)
            K, D = vs.shape
            L = mem.shape[0]
            H = self.enc.heads
            dk = self.enc.dk
            aq = (_rmsnorm(vs, self.w["xa_nq.weight"])
                  @ self._wt["xa_q.weight"] + self.w["xa_q.bias"])
            aq = aq.reshape(K, H, dk).transpose(1, 0, 2)       # (H, K, dk)
            akv = (_rmsnorm(mem, self.w["xa_nkv.weight"])
                   @ self._wt["xa_kv.weight"] + self.w["xa_kv.bias"])
            ak, av = np.split(akv, 2, axis=-1)
            ak = ak.reshape(L, H, dk).transpose(1, 0, 2)       # (H, 25, dk)
            av = av.reshape(L, H, dk).transpose(1, 0, 2)       # (H, 25, dk)
            att = np.matmul(aq, ak.transpose(0, 2, 1)) * self.enc.inv_sqrt_dk
            att = np.where(pad_m[None, None, :], -1e4, att)
            att = _softmax(att, axis=-1)
            ao = np.matmul(att, av).transpose(1, 0, 2).reshape(K, D)
            x_ctx = vs + (ao @ self._wt["xa_o.weight"] + self.w["xa_o.bias"])
            xf = _rmsnorm(x_ctx, self.w["xa_nf.weight"])
            xf = _gelu(xf @ self._wt["xa_f1.weight"] + self.w["xa_f1.bias"])
            x_ctx = x_ctx + (xf @ self._wt["xa_f2.weight"] + self.w["xa_f2.bias"])
            q_rep = np.broadcast_to(q[None, :], vs.shape)
            cat = np.concatenate((q_rep, vs, x_ctx, q_rep * x_ctx), axis=-1)
            h = _gelu(_rmsnorm(cat @ self._wt["inter1.weight"] + self.w["inter1.bias"],
                               self.w["inter_norm.weight"]))
            ikey = "inter_read" if task else "inter_abbr"
            out = out + (h @ self._wt[ikey + ".weight"] + self.w[ikey + ".bias"])[:, 0]
        elif "inter1.weight" in self.w:
            q_rep = np.broadcast_to(q[None, :], vs.shape)
            cat = np.concatenate((q_rep, vs, q_rep * vs), axis=-1)
            h = _gelu(_rmsnorm(cat @ self._wt["inter1.weight"] + self.w["inter1.bias"],
                               self.w["inter_norm.weight"]))
            ikey = "inter_read" if task else "inter_abbr"
            out = out + (h @ self._wt[ikey + ".weight"] + self.w[ikey + ".bias"])[:, 0]
        return out
