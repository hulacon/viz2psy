"""oasis: weights validation, the head, and the trainer's split and plumbing. No backbone is loaded."""

import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from viz2psy.models import oasis

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_oasis.py"


@pytest.fixture(scope="module")
def trainer():
    spec = importlib.util.spec_from_file_location("train_oasis", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path, **override):
    fields = dict(W=np.full((oasis.EMBED_DIM, 2), [0.01, -0.01]), b=np.array([4.0, 3.0]), alpha=np.ones(2),
                  columns=np.array(oasis.FEATURE_NAMES), backbone=np.array(oasis.BACKBONE),
                  format_version=np.array(oasis.WEIGHTS_FORMAT), trained_on=np.array(json.dumps({"data": "x"})))
    fields.update(override)
    np.savez(path, **fields)
    return path


def test_missing_weights_fail_loudly_before_the_backbone(monkeypatch, tmp_path):
    monkeypatch.setenv(oasis.WEIGHTS_ENV, str(tmp_path / "absent.npz"))
    m = oasis.OasisModel(device="cpu")
    monkeypatch.setattr(m, "load_backbone", lambda: pytest.fail("backbone loaded first"))
    with pytest.raises(FileNotFoundError, match="train_oasis.py"):
        m.load()


@pytest.mark.parametrize("override, match", [
    ({"backbone": np.array("ViT-B-32/laion2b_s34b_b79k")}, "trained on"),
    ({"format_version": np.array("0")}, "format"),
    ({"columns": np.array(["oasis_arousal", "oasis_valence"])}, "columns"),
    ({"W": np.zeros((512, 2))}, "do not fit"),
])
def test_mismatched_weights_are_refused(tmp_path, override, match):
    with pytest.raises(ValueError, match=match):
        oasis.read_weights(_write(tmp_path / "w.npz", **override))


def test_head_and_record(monkeypatch, tmp_path):
    p = _write(tmp_path / "w.npz")
    monkeypatch.setenv(oasis.WEIGHTS_ENV, str(p))
    m = oasis.OasisModel(device="cpu")
    m.load_head()
    emb = np.ones((1, oasis.EMBED_DIM))
    np.testing.assert_allclose(m.apply_embeddings(emb), [[4 + 7.68, 3 - 7.68]])
    assert m.backbone_model == "vitl14" and m.head_columns == oasis.FEATURE_NAMES
    assert m.describe_preprocessing()["probe"]["weights_file"] == "w.npz"


def _themes():
    themes = [f"Dog {i}" for i in range(1, 31)] + [f"Thing{chr(65 + i)} {j}" for i in range(20) for j in (1, 2, 3)]
    return themes, ["Animal" if t.startswith("Dog") else "Object" for t in themes]


def test_split_never_divides_a_series(trainer):
    themes, cats = _themes()
    held = trainer.hold_out(themes, cats, 0.2, seed=0)
    sides = {}
    for t, h in zip(themes, held):
        sides.setdefault(trainer.series(t), set()).add(bool(h))
    assert all(len(s) == 1 for s in sides.values())
    assert sides["Dog"] == {False}  # one series is the whole category: it cannot be a fifth of it
    assert held[[c == "Object" for c in cats]].mean() == pytest.approx(0.2)
    assert (held == trainer.hold_out(themes, cats, 0.2, seed=0)).all()


def test_fit_recovers_a_linear_map_and_lists_the_held_out(trainer, tmp_path):
    pytest.importorskip("word2psy.norms.experiential")
    themes, cats = _themes()
    rng = np.random.default_rng(0)
    latent = rng.standard_normal((len(themes), 2))
    emb = latent @ rng.standard_normal((2, oasis.EMBED_DIM)) + 1e-3 * rng.standard_normal((len(themes), oasis.EMBED_DIM))
    lines = ['"","Theme","Category","Valence_mean","Arousal_mean"']
    lines += [f'"I{i}","{t} ","{c}",{4 + v[0]},{4 + v[1]}' for i, (t, c, v) in enumerate(zip(themes, cats, latent))]
    z = tmp_path / "OASIS.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("OASIS.csv", "\n".join(lines))
    np.savez(tmp_path / "emb.npz", emb=emb.astype(np.float32), image=np.array(themes))
    out = tmp_path / "w.npz"
    assert trainer.main(["fit", "--oasis-zip", str(z), "--embeddings", str(tmp_path / "emb.npz"),
                         "--write-weights", str(out)]) == 0
    w = oasis.read_weights(out)
    held = [themes.index(t) for t in w["held_out"]]
    assert held and json.loads(str(w["trained_on"]))["n_images"] == len(themes) - len(held)
    np.testing.assert_allclose(emb[held] @ w["W"] + w["b"], 4 + latent[held], atol=0.1)
