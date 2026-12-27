# -*- coding: utf-8 -*-
"""Тесты целостности ONNX-графов, lite-весов и их метаданных (arch/labels).

Ловят рассинхрон между ONNX-графом и его JSON-словарями/метками (например,
когда обновлён `onnx/tag_translit.onnx`, но забыли `tag_translit/labels.json`
или `arch.json`), а также проверяют, что OOV-кириллизатор выдаёт вменяемый
русский текст, а не сдвинутые по индексам метки.

Перед релизом можно дополнительно проверить 100% совпадение всех весов с HF:
    RUNORM_CHECK_HF=1 .venv/bin/python -m pytest tests/test_onnx_integrity.py
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, "src")
from runorm import assets  # noqa: E402
from runorm.bpe import tag_decode_np, tag_enc_with  # noqa: E402
from runorm.labels import HEADS  # noqa: E402
from runorm.pipeline import RUNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def _need(rel):
    p = MODELS / rel
    if not p.exists():
        pytest.skip(f"нет локального файла {p}")
    return p


@pytest.fixture(scope="module")
def rn_base():
    if assets.find_models(ROOT, required=(RUNorm.CLF_DIRS,
                                          RUNorm.READER_DIRS)) is None:
        pytest.skip("нет локальных весов base")
    return RUNorm(str(ROOT), ml=True, model="base")


# --------------------------------------------------------- tag_translit ONNX
def test_tag_translit_onnx_matches_arch_and_labels(rn_base):
    """tag_translit.onnx обязан совпадать по числу меток и алфавиту с JSON."""
    np = pytest.importorskip("numpy")
    _need("onnx/tag_translit.onnx")
    arch_p = _need("tag_translit/arch.json")
    labels_p = _need("tag_translit/labels.json")

    assert rn_base.tag is not None and rn_base.tag[0] == "onnx"
    _, sess, _, _, _, idx, labels = rn_base.tag
    arch = json.loads(arch_p.read_text(encoding="utf-8"))
    labels_disk = json.loads(labels_p.read_text(encoding="utf-8"))
    assert labels == labels_disk

    # 1. Число выходных классов ONNX == len(labels.json)
    out_dim = sess.get_outputs()[0].shape[-1]
    assert out_dim == len(labels), (
        f"Рассинхрон tag_translit.onnx ({out_dim}) и labels.json ({len(labels)})"
    )

    # 2. Весь in_vocab из arch.json валидно проходит через embedding-слой ONNX
    all_ids = np.array([list(range(len(arch["in_vocab"])))], dtype=np.int64)
    all_case = np.zeros_like(all_ids)
    logits = sess.run(None, {"ids": all_ids, "case": all_case})[0]
    assert logits.shape == (1, len(arch["in_vocab"]), len(labels))
    assert not np.isnan(logits).any()

    # 3. Контрольные OOV-слова должны читаться вменяемо, без сдвига индексов
    checks = {
        "Desensitization": "дезенситиз",
        "Reprocessing": "репроцесс",
        "Chromebook": "хром",
    }
    for word, must_contain in checks.items():
        ids, case = tag_enc_with(word, "U", idx)
        lg = sess.run(None, {
            "ids": np.array([ids], dtype=np.int64),
            "case": np.array([case], dtype=np.int64),
        })[0]
        got = tag_decode_np(lg, [len(ids)], labels)[0]
        assert re.fullmatch(r"[а-яё \-]+", got), f"{word} -> {got!r}"
        assert must_contain in got, f"{word} -> {got!r} (ждали {must_contain!r})"


def test_tag_translit_rejects_mismatched_labels_json(tmp_path):
    """Если labels.json в кэше от другой версии, _load_tag обязан отклонить ONNX."""
    onnx_src = _need("onnx/tag_translit.onnx")
    arch_src = _need("tag_translit/arch.json")
    labels_src = _need("tag_translit/labels.json")

    mroot = tmp_path / "models"
    (mroot / "onnx").mkdir(parents=True)
    (mroot / "tag_translit").mkdir(parents=True)
    os.symlink(onnx_src, mroot / "onnx/tag_translit.onnx")
    (mroot / "tag_translit/arch.json").write_text(
        arch_src.read_text(encoding="utf-8"), encoding="utf-8")
    # Имитируем старый labels.json с другим числом меток (+50 лишних)
    bad_labels = json.loads(labels_src.read_text(encoding="utf-8")) + ["я"] * 50
    (mroot / "tag_translit/labels.json").write_text(
        json.dumps(bad_labels, ensure_ascii=False), encoding="utf-8")

    rn = RUNorm(str(tmp_path), ml=False)
    with pytest.warns(UserWarning, match="рассинхрон"):
        rn._load_tag(mroot)
    assert rn.tag is None


# ----------------------------------------------- classifier & reader ONNX
def test_classifier_onnx_outputs_match_heads(rn_base):
    """Имена и размерности голов classifier.onnx совпадают с labels.HEADS."""
    _need("onnx/classifier.onnx")
    assert rn_base.clf_onnx is not None
    outs = {o.name: o.shape[-1] for o in rn_base.clf_onnx.get_outputs()}
    for head in ("ntype", "case", "gender", "number"):
        assert head in outs, f"В classifier.onnx нет выхода {head}"
        expected = len(HEADS[head])
        assert outs[head] == expected, (
            f"classifier.onnx[{head}]={outs[head]}, а в HEADS {expected}"
        )


def test_reader_onnx_backbone_and_heads_compatible(rn_base):
    """Скрытая размерность reader_bb.onnx совпадает со входами обеих голов."""
    _need("onnx/reader_bb.onnx")
    _need("onnx/reader_head_abbr.onnx")
    _need("onnx/reader_head_read.onnx")
    assert rn_base.reader_onnx is not None
    assert rn_base.reader_head_abbr_onnx is not None
    assert rn_base.reader_head_read_onnx is not None

    bb_dim = rn_base.reader_onnx.get_outputs()[0].shape[-1]
    for name, sess in (("abbr", rn_base.reader_head_abbr_onnx),
                       ("read", rn_base.reader_head_read_onnx)):
        ins = {i.name: i.shape[-1] for i in sess.get_inputs()}
        assert ins["cand_h"] == bb_dim, f"{name}.cand_h={ins['cand_h']} != {bb_dim}"
        assert ins["mem"] == bb_dim, f"{name}.mem={ins['mem']} != {bb_dim}"


# ----------------------------------------------------------- lite INT8 npz
def test_lite_npz_matches_heads():
    """Веса lite (`lite_v2/*.npz` с Cross-Attention) целы и совпадают с HEADS."""
    _need("lite_v2/fast_clf.npz")
    _need("lite_v2/fast_reader.npz")
    rn = RUNorm(str(ROOT), ml=True, model="lite")
    assert rn.fast_clf is not None and rn.fast_reader is not None
    assert "xa_q.weight" in rn.fast_reader.w, "Ожидались веса lite_v2 с Cross-Attention"
    for head, vocab in HEADS.items():
        if head in rn.fast_clf._heads:
            wt, b = rn.fast_clf._heads[head]
            assert wt.shape[1] == len(vocab), f"fast_clf[{head}]={wt.shape[1]} != {len(vocab)}"
            assert b.shape[0] == len(vocab)


# ---------------------------------------------- end-to-end OOV regression
def test_oov_latin_phrase_no_gibberish(rn_base):
    """Регрессия бага 4PDA: длинные OOV-слова не превращаются в кашу меток."""
    src = "Eye Movement Desensitization and Reprocessing"
    out = rn_base.norm(src).text
    assert "Мувмент" in out
    assert "энд" in out
    assert "Дезенситиз" in out
    assert "Репроцесс" in out
    assert not re.search(r"[ьъ][аоуыэяёюи]", out.lower()), f"каша в выходе: {out!r}"


# ----------------------------------------------- pre-release HF sync check
@pytest.mark.skipif(
    os.environ.get("RUNORM_CHECK_HF") != "1",
    reason="сетевая сверка с HF (запускать перед релизом: RUNORM_CHECK_HF=1)",
)
def test_hf_repo_matches_local_models():
    """Каждый файл весов/конфигов в RUNorm/RUNorm_v2 совпадает по SHA256 с локальным."""
    hf = pytest.importorskip("huggingface_hub")
    api = hf.HfApi()
    info = api.repo_info(assets.HF_REPO, files_metadata=True)
    mismatches = []
    for s in info.siblings:
        rel = s.rfilename
        if rel in (".gitattributes", "README.md"):
            continue
        lp = MODELS / rel
        if not lp.exists():
            continue
        if s.lfs and s.lfs.get("sha256"):
            loc_sha = hashlib.sha256(lp.read_bytes()).hexdigest()
            if loc_sha != s.lfs["sha256"]:
                mismatches.append(f"{rel}: sha256 mismatch")
        else:
            hp = Path(hf.hf_hub_download(assets.HF_REPO, rel, force_download=True))
            if hp.read_bytes() != lp.read_bytes():
                mismatches.append(f"{rel}: content mismatch")
    assert not mismatches, "Рассинхрон локальных models/ и HF:\n" + "\n".join(mismatches)
