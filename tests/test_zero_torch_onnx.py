# -*- coding: utf-8 -*-
"""Тесты zero-torch / zero-transformers инференса (ONNX + pure-Python ByteBPE)."""

import subprocess
import sys

import pytest

from runorm.bpe import ByteBPE


def test_byte_bpe_special_tokens_and_batch():
    tok = ByteBPE("models/case_clf_prod")
    ids = tok.encode("В <num> 1941 </num> г.")
    assert tok.added["<num>"] in ids
    assert tok.added["</num>"] in ids
    batch = tok(["В <num> 5 </num> доме.", "Цена в <num> 100 </num> ₽."],
                max_length=32)
    assert batch["input_ids"].shape[0] == 2
    assert batch["input_ids"].shape == batch["attention_mask"].shape
    assert int(batch["input_ids"][0, 0]) == tok.cls_id


@pytest.mark.parametrize("model_name", ["base", "lite"])
def test_zero_torch_and_transformers_at_runtime(model_name):
    """Ни модель base (ONNX), ни lite (NumPy) не импортируют torch/transformers даже на OOV латинице."""
    code = f"""
import sys
sys.path.insert(0, "src")
from runorm.pipeline import RUNorm
rn = RUNorm(".", ml=True, model={model_name!r})
out = rn.norm("Рэпер Xzibit купил Chromebook за 1 500 ₽ в 2025 г., с. Ивановка.").text
assert "тысячу пятьсот рублей" in out, out
assert "две тысячи двадцать пятом году" in out, out
assert "torch" not in sys.modules, "torch unexpectedly imported!"
assert "transformers" not in sys.modules, "transformers unexpectedly imported!"
assert "tokenizers" not in sys.modules, "tokenizers unexpectedly imported!"
"""
    res = subprocess.run([sys.executable, "-c", code],
                         capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_modernbert_onnx_no_nan_on_padded_long_sequences():
    """Батч с паддингом длиннее полуокна ModernBERT (128) не должен давать NaN."""
    import numpy as np
    from runorm.pipeline import RUNorm

    rn = RUNorm(".", ml=True)
    texts = [
        "В <num> 5 </num> доме.",
        "Длинный текст для проверки скользящего окна сто двадцать восемь " * 20
        + "около <num> 42 </num> метров.",
    ]
    for tok, sess in ((rn.tok_c, rn.clf_onnx), (rn.tok_r, rn.reader_onnx)):
        assert sess is not None
        enc = tok(texts, padding=True, truncation=True, max_length=200,
                  return_tensors="np")
        assert enc["input_ids"].shape[1] > 150
        outs = sess.run(None, {"input_ids": enc["input_ids"],
                               "attention_mask": enc["attention_mask"]})
        for arr in outs:
            assert not np.isnan(arr).any(), "NaN in ModernBERT ONNX on padded len>128!"
