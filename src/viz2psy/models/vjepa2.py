"""V-JEPA 2 ViT-L video embeddings (Assran et al., 2025): 1,024 dimensions. Video only.

A self-supervised video encoder trained to predict masked spatio-temporal
regions in its own feature space. Each row embeds ``WINDOW_SEC`` of video
centred on its timestamp: ``N_FRAMES`` frames evenly spaced over the window,
the encoder's last layer averaged over every space-time token.

At either end of the video the window is moved inside it, not padded, so an
edge row reads real frames that are not centred on it. A video shorter than
the window has no full window, and scores NaN.

Every frame is squashed to the network's square input, so the whole picture is
seen at any aspect ratio (the framing rule's stage 1).
"""

from pathlib import Path

import numpy as np
from PIL import Image

from viz2psy.exceptions import Viz2PsyError
from viz2psy.models.base import BaseModel

HUB_ID = "facebook/vjepa2-vitl-fpc64-256"
REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"
EMBED_DIM = 1024
INPUT_PX = 256
WINDOW_SEC = 2.0
N_FRAMES = 16
BATCH = 16
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)

FEATURE_NAMES = [f"vjepa2_{i:04d}" for i in range(EMBED_DIM)]


class VJEPA2Model(BaseModel):
    """Mean-pooled V-JEPA 2 ViT-L embedding of the 2 s around each timestamp."""

    name = "vjepa2"
    checkpoint = f"{HUB_ID}@{REVISION[:12]}"
    video_only = True
    nulls = {c: {"means": "undefinable",
                 "when": f"the video is shorter than the {WINDOW_SEC:g} s window, or the timestamp is past "
                         "its last frame"}
             for c in FEATURE_NAMES}
    labels = {
        "default": {
            "interpretability": "opaque",
            "derivation": "embedding",
            "window_sec": WINDOW_SEC, "window_align": "centred",
            "Description": f"One dimension of the V-JEPA 2 ViT-L embedding of the {WINDOW_SEC:g} s of video "
                           "around the timestamp (last layer, mean over space-time tokens)",
        },
        "columns": {},
    }

    @staticmethod
    def describe_preprocessing() -> dict:
        """The input transform, as recorded in the sidecar."""
        return {"square": f"squash to {INPUT_PX} x {INPUT_PX} px (the whole picture; aspect not kept)",
                "interpolation": "area",
                "frames": f"{N_FRAMES}, evenly spaced over the window",
                "window_sec": WINDOW_SEC,
                "edges": "window moved inside the video",
                "precision": "float16 on CUDA, float32 elsewhere"}

    def load(self) -> None:
        import torch
        from transformers import VJEPA2Model as Encoder

        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = Encoder.from_pretrained(HUB_ID, revision=REVISION, dtype=self.dtype).eval().to(self.device)

    def predict(self, image: Image.Image) -> dict[str, float]:
        raise Viz2PsyError("vjepa2 is a video-only model (it embeds a window of frames); run it on a video input")

    def predict_video(self, video_path: str | Path, times: list[float], quiet: bool = False,
                      stage0=None) -> list[dict[str, float]]:
        """Score the video at the given timestamps (one dict per timestamp)."""
        from viz2psy.video import get_video_info, iter_video_frames, shown_frames

        info = get_video_info(Path(video_path))
        n = len(shown_frames(Path(video_path)))  # the end windows are moved inside: needs the true last frame
        windows = [window_frames(t, info["fps"], n) for t in times]
        nan = dict.fromkeys(FEATURE_NAMES, float("nan"))
        rows: list[dict[str, float]] = [nan] * len(times)
        # Windows overlap: keep a decoded frame only until the last window that reads it is embedded.
        order = sorted((i for i, w in enumerate(windows) if w is not None), key=lambda i: windows[i][-1])
        frames: dict[int, np.ndarray] = {}
        batch: list[int] = []
        source = iter_video_frames(Path(video_path), {f for i in order for f in windows[i]}, stage0)

        def flush():
            for i, z in zip(batch, self.embed(np.stack([[frames[f] for f in windows[i]] for i in batch]))):
                rows[i] = dict(zip(FEATURE_NAMES, map(float, z)))
            batch.clear()

        seen, exhausted = -1, False
        for k, i in enumerate(order):
            while seen < windows[i][-1] and not exhausted:
                got = next(source, None)
                if got is None:
                    exhausted = True
                else:
                    seen, frames[got[0]] = got[0], squash(got[1])
            if any(f not in frames for f in windows[i]):
                continue  # the stream ended before its declared frame count
            batch.append(i)
            if len(batch) == BATCH:
                flush()
                oldest = windows[order[k + 1]][0] if k + 1 < len(order) else seen  # starts rise with ends
                for f in [f for f in frames if f < oldest]:
                    del frames[f]
        if batch:
            flush()
        return rows

    def embed(self, clips: np.ndarray) -> np.ndarray:
        """``(n, frames, height, width, rgb)`` uint8 clips to ``(n, 1024)``."""
        import torch

        x = torch.from_numpy(clips).to(self.device).float().div_(255.0)
        x = (x - x.new_tensor(_MEAN)) / x.new_tensor(_STD)
        with torch.inference_mode():
            out = self.model(pixel_values_videos=x.permute(0, 1, 4, 2, 3).to(self.dtype), skip_predictor=True)
        return out.last_hidden_state.float().mean(dim=1).cpu().numpy()


def squash(frame_bgr: np.ndarray) -> np.ndarray:
    """The whole picture at the network's square input, RGB uint8."""
    import cv2

    small = cv2.resize(np.ascontiguousarray(frame_bgr), (INPUT_PX, INPUT_PX), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def window_frames(t: float, fps: float, frame_count: int) -> list[int] | None:
    """Native indices of the frames on screen at the window's sample times, or None without a full window.

    Samples sit at the centres of ``N_FRAMES`` equal parts of the window, which is centred on ``t`` and
    moved inside the video where it would leave it.
    """
    from viz2psy.video import frame_index

    duration = frame_count / fps
    if duration < WINDOW_SEC or frame_index(t, fps) >= frame_count:
        return None
    start = min(max(t - WINDOW_SEC / 2, 0.0), duration - WINDOW_SEC)
    return [min(frame_index(start + (k + 0.5) * WINDOW_SEC / N_FRAMES, fps), frame_count - 1)
            for k in range(N_FRAMES)]
