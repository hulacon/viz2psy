"""Motion energy: a pyramid of spatio-temporal Gabor filters, pooled over position.

The motion-energy model of Adelson & Bergen (1985) as used for natural movies
by Nishimoto et al. (2011), computed with the Gallant lab's ``pymoten``. Each
filter is a drifting Gabor with a direction, a spatial frequency (cycles per
picture height) and a temporal frequency (Hz); its energy is the root of the
summed squares of a quadrature pair. Video only. ``pymoten`` defines the
filters; the projection runs here, batched, on this model's device.

What each row holds. ``pymoten``'s default pyramid (temporal frequencies 0, 2
and 4 Hz; spatial frequencies 0, 2, 4, 8 and 16; 8 directions, or 4
orientations where the temporal frequency is 0) tiles the picture, so its
filter count changes with the aspect ratio. Here each energy is averaged over
the filters that differ only in position, leaving 83 columns that mean the
same thing on every picture:

``moten_tf{Hz}_sf{cycles per picture height}_d{degrees}``

Directions are the stimulus's: 0 is rightward motion and 90 is upward. They are
``pymoten``'s labels turned by 180 degrees. Its documentation gives the same
convention, but its projection convolves in time, which reverses each filter's
drift: in pymoten 0.1.3 a rightward bar drives the filters labelled 180.

Units. Each filter is divided by the sum of its spatial and temporal envelopes,
so an energy is a contrast amplitude in L* units that does not grow with the
frame rate or the picture's size. Columns are ``log(1 + energy)`` of the
position mean: compressed after pooling, not filter by filter.

Input. Stage 0's picture, as CIE L* (0-100), resized to 96 px tall. Filters are
built at the video's own frame rate (to the nearest whole number), so no frame
is repeated or dropped to reach a fixed rate; above ``MAX_FPS`` every n-th
frame is read. Temporal filters span 2/3 s.

Time. A row averages the responses in the ``BIN_SEC`` centred on its
timestamp, so it reads ``WINDOW_SEC`` of video around it. Only responses whose
whole filter lies inside the video are used: at either end the bin is moved to
the nearest such responses, not padded. A video shorter than the filter has
none, and scores NaN.

A hard cut inside the window is a broadband transient. It is real visual
change and is left in, as in ``motion``.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from viz2psy.exceptions import VideoError, Viz2PsyError
from viz2psy.models.base import BaseModel

WORK_HEIGHT = 96
MAX_FPS = 31.0  # above this, every n-th frame
FILTER_SEC = 2 / 3  # pymoten's default temporal width
BIN_SEC = 0.5
WINDOW_SEC = round(FILTER_SEC + BIN_SEC, 2)
CHUNK_SEC = 60.0  # responses are computed in overlapping chunks to bound memory

TEMPORAL_HZ = (0, 2, 4)
SPATIAL = (0, 2, 4, 8, 16)
DIRECTIONS = (0, 45, 90, 135, 180, 225, 270, 315)


def _columns() -> dict[tuple[int, int, int], str]:
    out = {}
    for tf in TEMPORAL_HZ:
        for sf in SPATIAL:
            dirs = (0,) if sf == 0 else DIRECTIONS[:4] if tf == 0 else DIRECTIONS
            for d in dirs:
                out[tf, sf, d] = f"moten_tf{tf}_sf{sf:02d}_d{d:03d}"
    return out


COLUMNS = _columns()
FEATURE_NAMES = list(COLUMNS.values())


def _describe(tf: int, sf: int, d: int) -> str:
    if sf == 0:
        what = "uniform field, static" if tf == 0 else f"uniform field flickering at {tf} Hz"
    elif tf == 0:
        what = f"static grating, {sf} cycles per picture height, drift axis {d} degrees"
    else:
        what = f"{sf} cycles per picture height drifting at {tf} Hz towards {d} degrees (0 right, 90 up)"
    return f"log(1 + motion energy in L* units), mean over position: {what}"


class MotenModel(BaseModel):
    """Position-pooled motion energy (pymoten's default Gabor pyramid)."""

    name = "moten"
    checkpoint = None  # analytic
    video_only = True
    nulls = {c: {"means": "undefinable",
                 "when": f"the video is shorter than one temporal filter ({FILTER_SEC:.2f} s), or the "
                         "timestamp is past its last frame"}
             for c in FEATURE_NAMES}
    labels = {
        "default": {"interpretability": "nameable", "derivation": "formula",
                    "window_sec": WINDOW_SEC, "window_align": "centred"},
        "columns": {c: {"Description": _describe(*k)} for k, c in COLUMNS.items()},
    }

    @staticmethod
    def describe_preprocessing() -> dict:
        """The input transform, as recorded in the sidecar."""
        return {"resize": f"CIE L* (0-100), {WORK_HEIGHT} px tall (aspect kept)", "interpolation": "area",
                "frame_rate": f"native; every n-th frame above {MAX_FPS:g} fps",
                "pyramid": "pymoten's default: 0/2/4 Hz, 0/2/4/8/16 cycles per picture height, 8 directions",
                "units": "log(1 + mean energy), energy over the filter's envelope (L* units)",
                "pooling": f"mean over position; mean over {BIN_SEC} s centred on the row, moved inside the "
                           "video at its ends",
                "window_sec": WINDOW_SEC}

    def __init__(self, device: str | None = None):
        super().__init__(device=device)
        self._bank = None

    def load(self) -> None:
        import moten
        import moten.core
        import moten.pyramids

        self.model = moten

    def to(self, device):
        self.device, self._bank = device, None
        return self

    def predict(self, image: Image.Image) -> dict[str, float]:
        raise Viz2PsyError("moten is a video-only model (its filters span time); run it on a video input")

    def predict_video(self, video_path: str | Path, times: list[float], quiet: bool = False,
                      stage0=None) -> list[dict[str, float]]:
        """Score the video at the given timestamps (one dict per timestamp)."""
        from viz2psy.video import get_video_info, iter_video_frames, shown_frames

        info = get_video_info(Path(video_path))
        step = max(1, int(np.ceil(info["fps"] / MAX_FPS)))
        fps = info["fps"] / step
        frames = [luminance(f) for _, f in iter_video_frames(Path(video_path), range(0, len(shown_frames(Path(video_path))), step), stage0)]
        if not frames:
            raise VideoError(video_path, "no frame could be decoded")
        return self.score(np.stack(frames), fps, times)

    def score(self, lum: np.ndarray, fps: float, times: list[float]) -> list[dict[str, float]]:
        """Rows at ``times`` from a ``(frames, height, width)`` L* movie sampled at ``fps``."""
        energy, first = self.energy(lum, fps)
        last = first + len(energy) - 1
        rows = []
        for t in times:
            if not len(energy) or int(t * fps + 1e-6) >= len(lum):
                rows.append(dict.fromkeys(FEATURE_NAMES, float("nan")))
                continue
            a, b = bin_samples(t, fps, first, last)
            rows.append(dict(zip(FEATURE_NAMES, map(float, np.log1p(energy[a - first:b - first + 1].mean(axis=0))))))
        return rows

    def energy(self, lum: np.ndarray, fps: float) -> tuple[np.ndarray, int]:
        """``(samples, 83)`` position-mean energies in L* units, and the frame the first one is centred on.

        Only responses whose whole temporal filter lies inside ``lum``.
        """
        import torch

        bank = self._filters(lum.shape[1:], int(round(fps)))
        width = bank["temporal"].shape[-1]
        n_out = len(lum) - width + 1
        first = width - int(np.ceil(width / 2))
        out = np.empty((max(n_out, 0), len(COLUMNS)))
        chunk = max(1, int(CHUNK_SEC * fps))
        with torch.inference_mode():
            for a in range(0, n_out, chunk):
                m = min(chunk, n_out - a)
                x = torch.from_numpy(np.ascontiguousarray(lum[a:a + m + width - 1], dtype=np.float32)).to(self.device)
                s, c = (x.flatten(1) @ g.T for g in bank["spatial"])  # (frames, filters), one quadrature pair
                s, c = (v.unfold(0, width, 1) for v in (s, c))  # (samples, filters, width)
                ts, tc = bank["temporal"]
                e = torch.hypot((s * tc + c * ts).sum(-1), (c * tc - s * ts).sum(-1))
                out[a:a + m] = (e @ bank["pool"]).cpu().numpy()
        return out, first

    def _filters(self, vhsize: tuple[int, int], fps: int) -> dict:
        """pymoten's default pyramid for a picture size and frame rate, normalised, on this device (last one kept)."""
        import torch

        if self._bank is not None and self._bank["key"] == (vhsize, fps):
            return self._bank
        filters = self.model.pyramids.MotionEnergyPyramid(
            stimulus_vhsize=vhsize, stimulus_fps=fps, temporal_frequencies=list(TEMPORAL_HZ),
            spatial_frequencies=list(SPATIAL), spatial_directions=list(DIRECTIONS)).filters
        spatial, temporal = [], []
        for a in range(0, len(filters), 64):
            ss, sc, ts, tc = (np.asarray(v) for v in self.model.core.mk_3d_gabor_batched(vhsize, filters[a:a + 64]))
            spatial.append((np.stack([ss, sc]) / np.hypot(ss, sc).sum(1)[:, None]).astype(np.float32))
            temporal.append((np.stack([ts, tc]) / np.hypot(ts, tc).sum(1)[:, None])[..., ::-1].astype(np.float32))
        index = {k: i for i, k in enumerate(COLUMNS)}
        pool = np.zeros((len(filters), len(COLUMNS)), dtype=np.float32)
        for i, f in enumerate(filters):
            pool[i, index[column_key(f)]] = 1.0
        to = lambda v: torch.from_numpy(np.ascontiguousarray(v)).to(self.device)  # noqa: E731
        self._bank = {"key": (vhsize, fps), "spatial": to(np.concatenate(spatial, 1)),
                      "temporal": to(np.concatenate(temporal, 1)), "pool": to(pool / pool.sum(axis=0))}
        return self._bank


def column_key(f: dict) -> tuple[int, int, int]:
    """The column a pymoten filter belongs to, by the direction of motion that drives it (module docstring)."""
    tf, sf, d = int(f["temporal_freq"]), int(f["spatial_freq"]), int(f["direction"])
    return tf, sf, (d + 180) % 360 if tf and sf else d


def luminance(frame_bgr: np.ndarray) -> np.ndarray:
    """CIE L* (0-100, float32) at ``WORK_HEIGHT`` px tall, aspect kept."""
    import cv2

    h, w = frame_bgr.shape[:2]
    size = (max(1, round(w * WORK_HEIGHT / h)), WORK_HEIGHT)
    small = cv2.resize(np.ascontiguousarray(frame_bgr), size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)[..., 0]


def bin_samples(t: float, fps: float, first: int, last: int) -> tuple[int, int]:
    """First and last sample of the ``BIN_SEC`` centred on ``t``, moved inside ``[first, last]``."""
    n = max(1, int(round(BIN_SEC * fps)))
    n = min(n, last - first + 1)
    a = int(round(t * fps - (n - 1) / 2))
    a = min(max(a, first), last - n + 1)
    return a, a + n - 1
