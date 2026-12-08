#!/usr/bin/env python3
"""Train the ``oasis`` probe: OASIS images -> mean valence and arousal ratings.

Developer script. Its weights are not package data (see
``viz2psy.models.oasis``), so a user who wants the model runs it once.

Data
----
``OASIS.zip`` from the OASIS project on OSF (https://osf.io/6pnd7/, "Stimulus
set"), read in place: ``images/<Theme>.jpg`` and ``OASIS.csv`` (one row per
image with ``Theme``, ``Category``, ``Valence_mean``, ``Arousal_mean``).

Images come in numbered series ("Dog 1" ... "Dog 31"). The series is the group
for every split here: images of one series never sit on both sides.

Subcommands
-----------
embed   The exact runtime path (``OasisModel.load_backbone`` + ``embed_batch``)
        over every image. Writes one ``.npz``: ``emb`` (float32, n x 768) and
        ``image`` (the theme).
fit     Holds out ``--holdout`` of the series within each category (seeded),
        then fits one ridge per rating on the rest (word2psy's ``fit_probes``:
        alpha by 5-fold CV grouped by series). Writes the weights, with the
        held-out images listed in ``held_out``.

The held-out images are not scored here, and nothing encodes a pass bar.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

TARGETS = ("Valence_mean", "Arousal_mean")  # order of viz2psy.models.oasis.FEATURE_NAMES


def series(theme: str) -> str:
    """``Dog 12`` -> ``Dog``."""
    return re.sub(r"\s*\d+$", "", theme.strip())


def read_ratings(zf: zipfile.ZipFile):
    import pandas as pd

    df = pd.read_csv(io.BytesIO(zf.read("OASIS.csv")))
    df["Theme"] = df["Theme"].str.strip()
    if df["Theme"].duplicated().any() or df[list(TARGETS)].isna().any().any():
        raise SystemExit("OASIS.csv: duplicated themes or missing ratings")
    return df.set_index("Theme").sort_index()


def hold_out(themes: list[str], categories: list[str], share: float, seed: int) -> np.ndarray:
    """True for held-out images: whole series, drawn within category until ``share`` of its images is reached.

    A series that spans categories is drawn with the category of its first image.
    """
    home: dict[str, str] = {}
    size: dict[str, int] = {}
    for t, c in zip(themes, categories):
        home.setdefault(series(t), c)
        size[series(t)] = size.get(series(t), 0) + 1
    rng = np.random.default_rng(seed)
    out: set[str] = set()
    for c in sorted(set(home.values())):
        members = sorted(s for s in home if home[s] == c)
        target, got = share * sum(size[s] for s in members), 0
        for s in rng.permutation(members):
            if got + size[s] <= target:  # a series too large for what is left is passed over
                out.add(str(s))
                got += size[s]
    return np.array([series(t) in out for t in themes])


def cmd_embed(a) -> int:
    from PIL import Image

    from viz2psy.models.oasis import OasisModel

    zf = zipfile.ZipFile(a.oasis_zip)
    themes = list(read_ratings(zf).index)
    files = {Path(n).stem.strip(): n for n in zf.namelist()
             if n.startswith("images/") and n.lower().endswith(".jpg")}
    missing = [t for t in themes if t not in files]
    if missing:
        raise SystemExit(f"rated images missing from the zip: {missing[:5]}")
    m = OasisModel(device=a.device)
    m.load_backbone()
    embs = [m.embed_batch([Image.open(io.BytesIO(zf.read(files[t]))) for t in themes[i:i + a.batch]])
            for i in range(0, len(themes), a.batch)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        np.savez(f, emb=np.vstack(embs).astype(np.float32), image=np.array(themes))
    print(f"wrote {a.out}: {len(themes)} images")
    return 0


def cmd_fit(a) -> int:
    try:
        from word2psy.norms.experiential import fit_probes
    except ImportError as e:
        raise SystemExit(f"this script fits with word2psy >= 0.14.0 ({e})") from e
    import viz2psy
    from viz2psy.models import oasis

    ratings = read_ratings(zipfile.ZipFile(a.oasis_zip))
    with np.load(a.embeddings, allow_pickle=False) as z:
        emb, image = z["emb"].astype(np.float64), [str(t) for t in z["image"]]
    if emb.shape[1] != oasis.EMBED_DIM or sorted(image) != sorted(ratings.index):
        raise SystemExit(f"{a.embeddings}: does not match OASIS.csv or the backbone's {oasis.EMBED_DIM} dimensions")
    ratings = ratings.loc[image]
    held = hold_out(image, list(ratings["Category"]), a.holdout, a.seed)
    groups = np.array([series(t) for t in image])
    fit = fit_probes(emb[~held], ratings[list(TARGETS)].to_numpy(np.float64)[~held], groups=groups[~held])
    trained_on = {
        "data": "OASIS (Kurdi et al. 2017), mean ratings over all raters", "citation": oasis.CITATION,
        "oasis_zip_sha256": hashlib.sha256(Path(a.oasis_zip).read_bytes()).hexdigest(),
        "embeddings_sha256": hashlib.sha256(Path(a.embeddings).read_bytes()).hexdigest(),
        "n_images": int((~held).sum()), "n_series": int(len(set(groups[~held]))),
        "held_out_images": int(held.sum()), "held_out_series": int(len(set(groups[held]))),
        "holdout": f"{a.holdout} of each category's images, whole series, seed {a.seed}",
        "alpha_selection": "5-fold CV grouped by series, seed 0, pooled SSE",
        "viz2psy": viz2psy.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    a.write_weights.parent.mkdir(parents=True, exist_ok=True)
    with open(a.write_weights, "wb") as f:
        np.savez(f, format_version=np.array(oasis.WEIGHTS_FORMAT), backbone=np.array(oasis.BACKBONE),
                 columns=np.array(oasis.FEATURE_NAMES), W=fit["W"], b=fit["b"], alpha=fit["alpha"],
                 held_out=np.array(sorted(t for t, h in zip(image, held) if h), dtype=str),
                 trained_on=np.array(json.dumps(trained_on)))
    oasis.read_weights(a.write_weights)  # the file the model will read must validate
    edge = [c for c, e in zip(oasis.FEATURE_NAMES, fit["alpha_at_edge"]) if e]
    print(f"wrote {a.write_weights}: {(~held).sum()} images trained, {held.sum()} held out"
          + (f"; alpha at a grid edge for {edge}" if edge else ""))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed", help="ViT-L-14 embeddings of the OASIS images")
    e.add_argument("--oasis-zip", required=True, type=Path)
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--batch", type=int, default=64)
    e.add_argument("--device", default=None)
    f = sub.add_parser("fit", help="ridge probes -> weights file")
    f.add_argument("--oasis-zip", required=True, type=Path)
    f.add_argument("--embeddings", required=True, type=Path)
    f.add_argument("--holdout", type=float, default=0.2)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--write-weights", required=True, type=Path)
    a = ap.parse_args(argv)
    return {"embed": cmd_embed, "fit": cmd_fit}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
