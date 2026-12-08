"""Normative affect — the valence and arousal viewers report for an image.

A linear (ridge) map from the L2-normalised CLIP ViT-L/14 (OpenAI) image
embedding to the mean valence and arousal ratings of OASIS (Kurdi, Lozano &
Banaji, 2017): 900 colour photographs of people, animals, objects and scenes,
each rated on 1-7 scales by about 100 US adults recruited online in 2015.

What it reads is the image's average effect on such viewers, on photographs.
``context_affect`` reads what an on-screen character is inferred to feel, and
``emonet`` gives emotion-category probabilities. It is not one viewer's response.

Weights are not shipped: OASIS is free for research use and names no licence
that covers redistribution. Build them with ``scripts/train_oasis.py``; they are
read from :func:`weights_path` (``$VIZ2PSY_OASIS_WEIGHTS``, else
``<torch hub dir>/viz2psy/``). The trainer holds out a share of the image themes,
and the weights file lists the held-out images.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from .base import SQUASH_RECORD
from .context_affect import BACKBONE, EMBED_DIM, ContextAffectModel, sha256

#: The emitted columns, in the order of the weights' output dimension.
FEATURE_NAMES = ("oasis_valence", "oasis_arousal")

WEIGHTS_ENV = "VIZ2PSY_OASIS_WEIGHTS"
WEIGHTS_NAME = "oasis_v1.npz"
WEIGHTS_FORMAT = "1"

CITATION = (
    "Kurdi, B., Lozano, S., & Banaji, M. R. (2017). Introducing the Open Affective "
    "Standardized Image Set (OASIS). Behavior Research Methods, 49(2), 457-470."
)


def weights_path() -> Path:
    """``$VIZ2PSY_OASIS_WEIGHTS``, else the shared torch hub cache."""
    env = os.environ.get(WEIGHTS_ENV)
    if env:
        return Path(env)
    return Path(torch.hub.get_dir()) / "viz2psy" / WEIGHTS_NAME


def read_weights(path: Path) -> dict:
    """Load and validate a weights file written by ``scripts/train_oasis.py``.

    Raises ``FileNotFoundError`` naming the path and how to build it.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"oasis weights not found at {path}. Build them with scripts/train_oasis.py "
            f"(OASIS images and ratings, research use) and point ${WEIGHTS_ENV} at the file, "
            f"or place it at <torch hub dir>/viz2psy/{WEIGHTS_NAME}."
        )
    with np.load(path, allow_pickle=False) as z:
        w = {k: z[k] for k in z.files}
    fmt = str(w.get("format_version", ""))
    if fmt != WEIGHTS_FORMAT:
        raise ValueError(f"{path}: weights format {fmt!r}, expected {WEIGHTS_FORMAT!r}")
    if str(w["backbone"]) != BACKBONE:
        raise ValueError(f"{path}: trained on {w['backbone']!s}, this model loads {BACKBONE}")
    if tuple(str(c) for c in w["columns"]) != FEATURE_NAMES:
        raise ValueError(f"{path}: columns {list(w['columns'])} != {list(FEATURE_NAMES)}")
    if w["W"].shape != (EMBED_DIM, len(FEATURE_NAMES)) or w["b"].shape != (len(FEATURE_NAMES),):
        raise ValueError(f"{path}: W {w['W'].shape} / b {w['b'].shape} do not fit "
                         f"{EMBED_DIM} -> {len(FEATURE_NAMES)}")
    return w


def _label(dim: str, low: str, high: str) -> dict[str, str]:
    return {
        "LongName": f"Normative {dim}",
        "Description": (
            f"The {dim} viewers report for the image on average (1 = {low}, 7 = {high}): a ridge "
            f"probe on frozen CLIP {BACKBONE} image embeddings, trained on the mean ratings of OASIS "
            "photographs (Kurdi et al. 2017; US adults recruited online). Linear output, not clipped"),
    }


class OasisModel(ContextAffectModel):
    """Mean viewer valence / arousal of an image (OASIS probe on CLIP ViT-L/14)."""

    name = "oasis"
    checkpoint = f"{BACKBONE}+oasis_v1"
    labels = {
        "default": {"interpretability": "nameable", "derivation": "probe", "derived_from": BACKBONE},
        "columns": {
            "oasis_valence": _label("valence", "very negative", "very positive"),
            "oasis_arousal": _label("arousal", "very low", "very high"),
        },
    }

    @staticmethod
    def describe_preprocessing() -> dict:
        """The input transform and the probe it feeds, as recorded in the sidecar."""
        rec = {**SQUASH_RECORD,
               "then": "the model's own transform: resize to its input size, then centre "
                       "crop (removes nothing on a square); L2-normalised CLIP ViT-L/14 "
                       "embedding into the oasis ridge head"}
        path = weights_path()
        if path.is_file():
            w = read_weights(path)
            rec["probe"] = {
                "weights_file": path.name,
                "weights_sha256": sha256(path),
                "alpha": dict(zip(FEATURE_NAMES, map(float, w["alpha"]))),
                "trained_on": json.loads(str(w["trained_on"])),
            }
        else:
            rec["probe"] = {"weights_file": None, "note": f"no weights at {path}"}
        return rec

    def load_head(self) -> None:
        w = read_weights(weights_path())
        self._W, self._b = w["W"], w["b"]

    @property
    def head_columns(self) -> tuple[str, ...]:
        return FEATURE_NAMES
