"""LAION Aesthetics wrapper — aesthetic quality prediction.

An MLP on top of CLIP ViT-L/14 embeddings, trained on human aesthetic
ratings (SAC + LAION-Logos + AVA). Produces a single score on an
approximate 1–10 scale.

Architecture from: github.com/christophschuhmann/improved-aesthetic-predictor
"""

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from .base import SQUASH_RECORD, BaseModel, squash_to_square

_CLIP_MODEL = "ViT-L-14"
_CLIP_PRETRAINED = "openai"
_EMBED_DIM = 768
FEATURE_NAMES = ("aesthetics_score",)

_WEIGHTS_URL = (
    "https://github.com/christophschuhmann/"
    "improved-aesthetic-predictor/raw/main/"
    "sac+logos+ava1-l14-linearMSE.pth"
)


class _AestheticHead(nn.Module):
    """MLP head matching the pretrained weight keys (layers.N.*)."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(_EMBED_DIM, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.layers(x)


class AestheticsModel(BaseModel):
    """LAION Aesthetics Predictor V2.

    Predicts aesthetic quality as a single float (~1–10 scale)
    using an MLP head on CLIP ViT-L/14 embeddings.
    """

    name = "aesthetics"
    checkpoint = f"{_CLIP_MODEL}/{_CLIP_PRETRAINED}+sac+logos+ava1-l14-linearMSE"
    #: ``viz2psy head`` applies the MLP to a stored ``vitl14`` table (same squash,
    #: transform and L2-normalised embedding as :meth:`_embed`).
    backbone_model = "vitl14"
    # A probe: the MLP head is trained on human aesthetic ratings over a frozen
    # CLIP ViT-L-14 (OpenAI weights) image embedding. derived_from names that
    # backbone in the same {model}/{pretrained} form clip's checkpoint uses.
    labels = {
        "default": {
            "interpretability": "nameable",
            "derivation": "probe",
            "derived_from": f"{_CLIP_MODEL}/{_CLIP_PRETRAINED}",
            "LongName": "Aesthetic quality",
            "Description": "Predicted aesthetic rating (approximately 1-10) from the LAION "
                           "aesthetic predictor: an MLP trained on human ratings (SAC, "
                           "LAION-Logos, AVA) over frozen CLIP ViT-L-14 embeddings",
        },
        "columns": {},
    }

    def __init__(self, device: str | None = None):
        super().__init__(device=device)
        self._clip_model = None
        self._preprocess = None
        self._head = None

    @staticmethod
    def describe_preprocessing() -> dict:
        """The input transform, as recorded in the sidecar (framing D2: squash)."""
        return {**SQUASH_RECORD, "then": "the model's own transform: resize to its input size, then centre crop (removes nothing on a square); CLIP ViT-L/14 embedding into the LAION aesthetic head"}

    def load_backbone(self) -> None:
        """Load only the CLIP backbone (the embedding path ``vitl14`` stores)."""
        import open_clip  # here, not at module scope: a head applied on CPU never needs it

        clip_model, _, preprocess = open_clip.create_model_and_transforms(
            _CLIP_MODEL, pretrained=_CLIP_PRETRAINED,
        )
        self._clip_model = clip_model.eval().to(self.device)
        self._preprocess = preprocess
        # BaseModel.to() moves self.model, so alias the clip model.
        self.model = self._clip_model

    def load_head(self) -> None:
        """Load only the aesthetic MLP (``viz2psy head`` reads stored embeddings)."""
        self._head = _AestheticHead()
        state_dict = torch.hub.load_state_dict_from_url(
            _WEIGHTS_URL, map_location=self.device,
        )
        self._head.load_state_dict(state_dict)
        self._head = self._head.eval().to(self.device)

    def load(self) -> None:
        self.load_backbone()
        self.load_head()

    @property
    def head_columns(self) -> tuple[str, ...]:
        return FEATURE_NAMES

    def apply_embeddings(self, embeddings) -> np.ndarray:
        """``(n, 768)`` L2-normalised embeddings -> ``(n, 1)`` scores; the MLP runs in
        float32, as on the scoring path."""
        x = torch.as_tensor(np.asarray(embeddings, dtype=np.float32), device=self.device)
        with torch.no_grad():
            return self._head(x).cpu().numpy().astype(np.float64)

    def _embed(self, batch: torch.Tensor) -> torch.Tensor:
        """Get L2-normalized CLIP embeddings."""
        with torch.no_grad():
            features = self._clip_model.encode_image(batch)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.float()

    def predict(self, image: Image.Image) -> dict[str, float]:
        x = self._preprocess(squash_to_square(image.convert("RGB"))).unsqueeze(0).to(self.device)
        emb = self._embed(x)
        with torch.no_grad():
            score = self._head(emb).item()
        return {"aesthetics_score": score}

    def predict_batch(self, images: list[Image.Image]) -> list[dict[str, float]]:
        tensors = [self._preprocess(squash_to_square(img.convert("RGB"))) for img in images]
        batch = torch.stack(tensors).to(self.device)
        emb = self._embed(batch)
        with torch.no_grad():
            scores = self._head(emb).squeeze(1).tolist()
        return [{"aesthetics_score": s} for s in scores]
