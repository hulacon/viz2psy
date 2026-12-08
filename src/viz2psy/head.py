"""`viz2psy head`: apply a probe head to a stored backbone table, on CPU.

A probe head (``context_affect``, ``experiential``, ``oasis``, ``aesthetics``) is a small
map on a frozen backbone's embedding. Its model class names that backbone in
``backbone_model`` (``vitl14``). Scoring the images runs the backbone once per
head; once a ``vitl14`` table is stored, any head on it is a CPU pass instead:

    viz2psy head context_affect cell/vitl14.csv -o cell/context_affect.csv

The output is an ordinary viz2psy table and sidecar. The table keeps the
backbone table's key columns (every column that is not an embedding column)
and their order. The sidecar copies the backbone sidecar's ``input`` and
``index_column`` verbatim, because the head read exactly the frames the
backbone scored (framing included). It adds a ``backbone`` block naming the
table it read (path and sha256) and that table's model, checkpoint, package
version and device; ``device`` is the head's own.

Refused, loudly and with nothing written: a model that is not a head; a
backbone table without its sidecar, or whose sidecar is not exactly one model
(the head's backbone) at that backbone's checkpoint; embedding columns other
than the backbone's, in its order; a row count that disagrees with the
sidecar's; and any missing embedding value.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

from viz2psy.exceptions import Viz2PsyError


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _backbone_columns(backbone_model: str) -> tuple[str, ...]:
    from viz2psy.cli import _load_model_class

    cls = _load_model_class(backbone_model)
    mod = sys.modules[cls.__module__]
    names = getattr(mod, "FEATURE_NAMES", None)
    if not names:
        raise Viz2PsyError(f"backbone {backbone_model} declares no FEATURE_NAMES")
    return tuple(names)


def read_backbone(path: Path, backbone_model: str):
    """The backbone table, its sidecar, its key columns and its ``(n, d)`` embeddings.

    Every check in the module docstring runs here, before any head is loaded.
    """
    import numpy as np
    import pandas as pd

    from viz2psy.cli import _load_model_class

    path = Path(path)
    if not path.is_file():
        raise Viz2PsyError(f"backbone table {path} does not exist")
    meta_path = path.with_suffix(".meta.json")
    if not meta_path.is_file():
        raise Viz2PsyError(f"backbone table {path} has no sidecar ({meta_path.name}); a head reads only "
                           "a table whose provenance is recorded")
    meta = json.loads(meta_path.read_text())
    models = meta.get("models") or {}
    if list(models) != [backbone_model]:
        raise Viz2PsyError(f"{meta_path}: holds models {sorted(models)}; a head reads a table of exactly "
                           f"one model, its backbone {backbone_model!r}")
    want = _load_model_class(backbone_model).checkpoint
    have = models[backbone_model].get("checkpoint")
    if have != want:
        raise Viz2PsyError(f"{meta_path}: {backbone_model} checkpoint {have!r}; this head reads {want!r}")
    # round_trip: the parser's default is not exact, and the head must see the stored floats.
    df = pd.read_csv(path, float_precision="round_trip")
    emb_cols = _backbone_columns(backbone_model)
    prefix = f"{backbone_model}_"
    found = tuple(c for c in df.columns if c.startswith(prefix))
    if found != emb_cols:
        raise Viz2PsyError(f"{path}: embedding columns {len(found)} ({found[:2]}...) are not {backbone_model}'s "
                           f"{len(emb_cols)} in order")
    rows = (meta.get("output") or {}).get("rows")
    if rows is not None and int(rows) != len(df):
        raise Viz2PsyError(f"{path}: {len(df)} rows, its sidecar records {rows}; the table changed after "
                           "it was written")
    emb = df[list(emb_cols)].to_numpy(dtype=np.float64)
    if not np.isfinite(emb).all():
        bad = int((~np.isfinite(emb)).any(axis=1).sum())
        raise Viz2PsyError(f"{path}: {bad} row(s) hold a missing or non-finite embedding value; "
                           f"{backbone_model} declares none")
    keys = df[[c for c in df.columns if not c.startswith(prefix)]]
    return keys, emb, meta


def run_head(model_name: str, backbone_path: Path, output: Path, *, quiet: bool = False) -> Path:
    """Apply ``model_name``'s head to ``backbone_path``; write ``output`` and its sidecar."""
    import pandas as pd

    from viz2psy.cli import MODEL_REGISTRY, _load_model_class
    from viz2psy.metadata import MetadataBuilder, get_model_version

    if model_name not in MODEL_REGISTRY:
        raise Viz2PsyError(f"unknown model {model_name!r}")
    cls = _load_model_class(model_name)
    backbone_model = getattr(cls, "backbone_model", None)
    if not backbone_model:
        raise Viz2PsyError(f"{model_name} is not a head on a stored backbone (it declares no backbone_model); "
                           "score it on images instead")
    keys, emb, bmeta = read_backbone(backbone_path, backbone_model)
    sha = file_sha256(Path(backbone_path))

    model = cls(device="cpu")
    start = time.time()
    model.load_head()
    out = model.apply_embeddings(emb)
    columns = list(model.head_columns)
    if out.shape != (len(keys), len(columns)):
        raise Viz2PsyError(f"{model_name}: head returned {out.shape}, expected {(len(keys), len(columns))}")
    elapsed = time.time() - start

    df = pd.concat([keys.reset_index(drop=True), pd.DataFrame(out, columns=columns)], axis=1)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    meta = MetadataBuilder()
    meta.input_info = copy.deepcopy(bmeta.get("input") or {})
    meta.index_column = bmeta.get("index_column")
    meta.set_device("cpu")
    meta.add_model(model_name, columns, elapsed)
    bentry = bmeta["models"][backbone_model]
    meta.backbone = {
        "model": backbone_model,
        "path": str(Path(backbone_path).resolve()),
        "sha256": sha,
        "rows": len(keys),
        "checkpoint": bentry.get("checkpoint"),
        "package_version": bentry.get("package_version") or bentry.get("version"),
        "extractor_version": bmeta.get("extractor_version"),
        "device": bmeta.get("device"),
        **({"device_name": bmeta["device_name"]} if bmeta.get("device_name") else {}),
        "head_package_version": get_model_version(model_name),
    }
    meta.set_output(output, rows=len(df), columns=len(df.columns))
    meta_path = meta.save(output)
    if not quiet:
        print(f"[{model_name}] head on {backbone_model} table {backbone_path}: {len(df)} rows in {elapsed:.1f}s "
              f"-> {output} (+ {meta_path.name})")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="viz2psy head",
        description="Apply a probe head to a stored backbone table (e.g. vitl14.csv), on CPU.",
    )
    parser.add_argument("model", help="the head (a model that declares backbone_model, e.g. context_affect)")
    parser.add_argument("backbone", type=Path, help="the backbone table (with its .meta.json beside it)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="output CSV (sidecar beside it)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    try:
        run_head(args.model, args.backbone, args.output, quiet=args.quiet)
    except (Viz2PsyError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0
