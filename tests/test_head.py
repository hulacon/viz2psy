"""`viz2psy head`: a probe head applied to a stored backbone table, on CPU.

No backbone is run here. A synthetic ``vitl14`` table with a real viz2psy
sidecar stands in for a stored one, and the heads' weights are written locally
(context_affect, experiential) or initialised at random (aesthetics).
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from viz2psy import head
from viz2psy.exceptions import Viz2PsyError
from viz2psy.metadata import MetadataBuilder
from viz2psy.models import aesthetics as ae
from viz2psy.models import context_affect as ca
from viz2psy.models import experiential as ex
from viz2psy.models import vitl14 as vl

RNG = np.random.default_rng(0)


def _unit(n):
    x = RNG.standard_normal((n, ca.EMBED_DIM))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _backbone(tmp_path, n=7, keys=None, emb=None, models=("vitl14",), checkpoint=None, name="vitl14.csv"):
    """A stored vitl14 table and its sidecar, as viz2psy writes them."""
    emb = _unit(n) if emb is None else emb
    keys = keys if keys is not None else pd.DataFrame({"filename": [f"img_{i:02d}.png" for i in range(n)]})
    df = pd.concat([keys.reset_index(drop=True), pd.DataFrame(emb, columns=vl.FEATURE_NAMES)], axis=1)
    path = tmp_path / name
    df.to_csv(path, index=False)
    meta = MetadataBuilder()
    meta.set_input_images([tmp_path / f for f in df.iloc[:, 0].astype(str)])
    meta.set_device("cuda:0")
    for m in models:
        meta.add_model(m, list(vl.FEATURE_NAMES), 1.0)
    if checkpoint is not None:
        meta.models["vitl14"]["checkpoint"] = checkpoint
    meta.set_output(path, rows=len(df), columns=len(df.columns))
    meta.save(path)
    return path, df


def _ca_weights(tmp_path, monkeypatch):
    W, b = RNG.standard_normal((ca.EMBED_DIM, 2)), RNG.standard_normal(2)
    p = tmp_path / "ca.npz"
    np.savez(p, W=W, b=b, lag_sec=np.array([1.0, 1.5]), alpha=np.array([10.0, 100.0]),
             columns=np.array(ca.FEATURE_NAMES), backbone=np.array(ca.BACKBONE),
             format_version=np.array(ca.WEIGHTS_FORMAT), trained_on=np.array(json.dumps({"dataset": "VEATIC"})))
    monkeypatch.setenv(ca.WEIGHTS_ENV, str(p))
    return W, b


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_context_affect_head_is_the_folded_map_on_the_stored_floats(tmp_path, monkeypatch):
    W, b = _ca_weights(tmp_path, monkeypatch)
    bb, df = _backbone(tmp_path)
    out = head.run_head("context_affect", bb, tmp_path / "out" / "context_affect.csv", quiet=True)
    got = pd.read_csv(out, float_precision="round_trip")
    assert list(got.columns) == ["filename", *ca.FEATURE_NAMES]
    assert got["filename"].tolist() == df["filename"].tolist()
    stored = pd.read_csv(bb, float_precision="round_trip")[list(vl.FEATURE_NAMES)].to_numpy()
    np.testing.assert_array_equal(got[list(ca.FEATURE_NAMES)].to_numpy(), stored @ W + b)


def test_the_sidecar_copies_the_backbone_input_and_names_the_table(tmp_path, monkeypatch):
    _ca_weights(tmp_path, monkeypatch)
    bb, _ = _backbone(tmp_path)
    out = head.run_head("context_affect", bb, tmp_path / "context_affect.csv", quiet=True)
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    bmeta = json.loads(bb.with_suffix(".meta.json").read_text())
    assert meta["input"] == bmeta["input"]
    assert meta["index_column"] == bmeta["index_column"]
    assert list(meta["models"]) == ["context_affect"]
    assert meta["models"]["context_affect"]["checkpoint"] == ca.ContextAffectModel.checkpoint
    assert meta["models"]["context_affect"]["preprocessing"]["probe"]["weights_sha256"]
    assert meta["device"] == "cpu"
    bk = meta["backbone"]
    assert bk["model"] == "vitl14" and bk["sha256"] == _sha(bb) and bk["rows"] == 7
    assert bk["checkpoint"] == vl.ViTL14Model.checkpoint and bk["device"] == "cuda:0"
    assert meta["output"]["rows"] == 7


def test_experiential_head_emits_its_weights_columns(tmp_path, monkeypatch):
    cols = ex.FEATURE_NAMES[:3]
    W, b = RNG.standard_normal((ca.EMBED_DIM, 3)), RNG.standard_normal(3)
    p = tmp_path / "ex.npz"
    np.savez(p, W=W, b=b, alpha=np.ones(3), columns=np.array(cols), backbone=np.array(ca.BACKBONE),
             format_version=np.array(ex.WEIGHTS_FORMAT), trained_on=np.array("{}"))
    monkeypatch.setenv(ex.WEIGHTS_ENV, str(p))
    bb, _ = _backbone(tmp_path)
    got = pd.read_csv(head.run_head("experiential", bb, tmp_path / "ex.csv", quiet=True),
                      float_precision="round_trip")
    assert list(got.columns) == ["filename", *cols]
    stored = pd.read_csv(bb, float_precision="round_trip")[list(vl.FEATURE_NAMES)].to_numpy()
    np.testing.assert_array_equal(got[list(cols)].to_numpy(), stored @ W + b)


def test_aesthetics_head_runs_the_mlp_in_float32(tmp_path, monkeypatch):
    torch.manual_seed(0)
    mlp = ae._AestheticHead().eval()

    def fake_load_head(self):
        self._head = mlp

    monkeypatch.setattr(ae.AestheticsModel, "load_head", fake_load_head)
    bb, _ = _backbone(tmp_path)
    got = pd.read_csv(head.run_head("aesthetics", bb, tmp_path / "ae.csv", quiet=True),
                      float_precision="round_trip")
    stored = pd.read_csv(bb, float_precision="round_trip")[list(vl.FEATURE_NAMES)].to_numpy()
    with torch.no_grad():
        want = mlp(torch.as_tensor(stored, dtype=torch.float32)).numpy().astype(np.float64)[:, 0]
    np.testing.assert_array_equal(got["aesthetics_score"].to_numpy(), want)


def test_video_set_keys_are_kept_in_order(tmp_path, monkeypatch):
    W, b = _ca_weights(tmp_path, monkeypatch)
    keys = pd.DataFrame({"stimulus_id": ["b", "b", "a", "a"], "time": [0.0, 0.5, 0.0, 0.5]})
    bb, _ = _backbone(tmp_path, n=4, keys=keys)
    got = pd.read_csv(head.run_head("context_affect", bb, tmp_path / "ca.csv", quiet=True))
    assert got[["stimulus_id", "time"]].equals(keys)


def test_the_cli_dispatches_head(tmp_path, monkeypatch):
    from viz2psy import cli

    _ca_weights(tmp_path, monkeypatch)
    bb, _ = _backbone(tmp_path)
    monkeypatch.setattr("sys.argv", ["viz2psy", "head", "context_affect", str(bb), "-o",
                                     str(tmp_path / "ca.csv"), "--quiet"])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 0
    assert (tmp_path / "ca.meta.json").is_file()


def test_heads_declare_the_backbone_and_the_backbone_does_not():
    assert ca.ContextAffectModel.backbone_model == "vitl14"
    assert ex.ExperientialModel.backbone_model == "vitl14"
    assert ae.AestheticsModel.backbone_model == "vitl14"
    assert vl.ViTL14Model.backbone_model is None


@pytest.mark.parametrize("model", ["vitl14", "llstat"])
def test_a_model_that_is_not_a_head_is_refused(tmp_path, model):
    bb, _ = _backbone(tmp_path)
    with pytest.raises(Viz2PsyError, match="not a head"):
        head.run_head(model, bb, tmp_path / "x.csv", quiet=True)


def _refused(tmp_path, monkeypatch, bb, match):
    _ca_weights(tmp_path, monkeypatch)
    out = tmp_path / "refused.csv"
    with pytest.raises(Viz2PsyError, match=match):
        head.run_head("context_affect", bb, out, quiet=True)
    assert not out.exists() and not out.with_suffix(".meta.json").exists()


def test_no_sidecar_is_refused(tmp_path, monkeypatch):
    bb, _ = _backbone(tmp_path)
    bb.with_suffix(".meta.json").unlink()
    _refused(tmp_path, monkeypatch, bb, "no sidecar")


def test_a_sidecar_of_another_model_is_refused(tmp_path, monkeypatch):
    bb, _ = _backbone(tmp_path, models=("vitl14", "llstat"))
    _refused(tmp_path, monkeypatch, bb, "exactly one model")


def test_another_checkpoint_is_refused(tmp_path, monkeypatch):
    bb, _ = _backbone(tmp_path, checkpoint="ViT-L-14/laion2b_s32b_b82k")
    _refused(tmp_path, monkeypatch, bb, "checkpoint")


def test_missing_embedding_columns_are_refused(tmp_path, monkeypatch):
    bb, df = _backbone(tmp_path)
    df.drop(columns=[vl.FEATURE_NAMES[5]]).to_csv(bb, index=False)
    _refused(tmp_path, monkeypatch, bb, "in order")


def test_a_row_count_the_sidecar_did_not_record_is_refused(tmp_path, monkeypatch):
    bb, df = _backbone(tmp_path)
    df.iloc[:-1].to_csv(bb, index=False)
    _refused(tmp_path, monkeypatch, bb, "sidecar records")


def test_a_missing_embedding_value_is_refused(tmp_path, monkeypatch):
    emb = _unit(7)
    emb[3, 10] = np.nan
    bb, _ = _backbone(tmp_path, emb=emb)
    _refused(tmp_path, monkeypatch, bb, "non-finite")
