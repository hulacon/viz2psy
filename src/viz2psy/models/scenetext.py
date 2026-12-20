"""Scene-text amount, size, position and content — OpenCV Zoo PP-OCRv3 + CRNN.

How much written text a picture carries, where it sits, and whether it reads
as letters or digits: the visual-word-form contrast that a face or object
detector does not see. Detection is PaddleOCR's PP-OCRv3 English DB detector
and recognition the English CRNN, both as ONNX checkpoints from OpenCV Zoo
(Apache-2.0; 2.4 MB and 34 MB), run through ``cv2.dnn``. They are downloaded on
first use to ``~/.cache/viz2psy/`` and verified by SHA-256, so, as with
``faces``, no new Python dependency.

Detection scale. Every picture is resized (bilinear, aspect kept) so its long
side is ``LONG_SIDE`` px, then padded on the right and bottom to a multiple of
32 (the DB network's stride) with mid gray. Areas and positions are fractions of
the resized picture, not of the padding, so they do not depend on the input's
pixel count.

Calibration. The DB binary threshold, unclip ratio and region-score threshold,
and the rule that a region counts only when the recognizer reads it, were chosen
by a calibration against COCO-Text v2 human text boxes on COCO photographs. Image
level, precision was scored against images with any human-marked text (illegible
text is still text) and recall against images with legible text. Settings were
tuned on one half of the images and checked once on the other half. OpenCV Zoo's
defaults (binary 0.3, region score 0.5, unclip 2.0, no reading rule) flag many
textures as text.

A region counts only when the CRNN reads at least one character from it at mean
confidence >= ``REC_THRESHOLD``. A detected region the recognizer cannot read
is dropped from every column.

A region is one line or word of text as a quadrilateral. DB expands each
region by the unclip ratio, so boxes are somewhat larger than the glyphs.

Per image:

- ``scenetext_count`` — detected text regions
- ``scenetext_total_area`` — area of the union of the regions, as a fraction of the
  image (overlaps counted once)
- ``scenetext_max_area`` — the largest region, as a fraction of the image
- ``scenetext_center_dist`` — area-weighted mean distance of region centres from the
  image centre, over the half-diagonal (0 = centred); NaN when no text
- ``scenetext_char_count`` — characters (a–z, 0–9) the CRNN reads in regions whose
  mean character confidence is at least ``REC_THRESHOLD``
- ``scenetext_letter_fraction`` — share of those characters that are letters, not
  digits; NaN when none is read
- ``scenetext_mean_conf`` — mean detection score of the regions; NaN when no text

A picture with no text scores count 0, areas 0.0 and 0 characters: an explicit
result, not missing data. Only the position, letter share and score are NaN.

Domain. The recognizer reads Latin letters and digits, case-folded; other
scripts are detected (they count toward the areas) but read as noise. Small,
curved or strongly rotated text is missed more often than large horizontal text.
"""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from viz2psy.exceptions import ModelLoadError
from viz2psy.models.base import BaseModel

_CACHE = Path.home() / ".cache" / "viz2psy"
# opencv_zoo distributes via Git LFS; this is the LFS media endpoint.
_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
DETECTOR = {
    "name": "text_detection_en_ppocrv3_2023may.onnx",
    "url": _ZOO + "text_detection_ppocr/text_detection_en_ppocrv3_2023may.onnx",
    "sha256": "03f550c6b406fda8bf54bd8327815f6c7e2edd98cea02348c93d879254366587",
}
RECOGNIZER = {
    "name": "text_recognition_CRNN_EN_2021sep.onnx",
    "url": _ZOO + "text_recognition_crnn/text_recognition_CRNN_EN_2021sep.onnx",
    "sha256": "a84b1f6e11a65c2d733cb0cc1f014aae3f99051e3f11447dc282faa678eee544",
}
CHARSET = "0123456789abcdefghijklmnopqrstuvwxyz"  # the EN CRNN's 36 classes after blank

LONG_SIDE = 736  # detection input: long side in px, bilinear, aspect kept; then padded to /32
BINARY_THRESHOLD = 0.2   # calibrated (module docstring); OpenCV Zoo default 0.3
POLYGON_THRESHOLD = 0.9  # region score; calibrated; default 0.5
UNCLIP_RATIO = 1.5       # calibrated; default 2.0
MAX_CANDIDATES = 200
REC_THRESHOLD = 0.5  # mean per-character confidence for a region to count (and its characters)
_REC_SIZE = (100, 32)  # CRNN input (w, h), fixed

FEATURE_NAMES = [
    "scenetext_count",
    "scenetext_total_area",
    "scenetext_max_area",
    "scenetext_center_dist",
    "scenetext_char_count",
    "scenetext_letter_fraction",
    "scenetext_mean_conf",
]

_WHEN = f"(PP-OCRv3 DB, long side {LONG_SIDE} px)"


class SceneTextModel(BaseModel):
    """Scene-text statistics via OpenCV Zoo PP-OCRv3 (detection) and CRNN (recognition)."""

    name = "scenetext"
    nulls = {
        "scenetext_center_dist": {"means": "undefined", "when": f"no text region detected {_WHEN}"},
        "scenetext_letter_fraction": {"means": "undefined",
                                 "when": f"no character read at mean confidence >= {REC_THRESHOLD}"},
        "scenetext_mean_conf": {"means": "undefined", "when": f"no text region detected {_WHEN}"},
    }
    checkpoint = "opencv_zoo/text_detection_en_ppocrv3_2023may+text_recognition_CRNN_EN_2021sep"
    labels = {
        "default": {
            "interpretability": "nameable",
            "derivation": "trained-on-labels",
        },
        "columns": {
            "scenetext_count": {"Description": "Number of text regions (lines or words) detected by "
                                          f"PP-OCRv3 DB on the picture resized to a long side of {LONG_SIDE} px "
                                          "and read by the CRNN (calibrated settings)"},
            "scenetext_total_area": {"Description": "Area of the union of the text regions as a fraction of "
                                               "the image (DB regions are expanded around the glyphs)"},
            "scenetext_max_area": {"Description": "Largest text region's area as a fraction of the image"},
            "scenetext_center_dist": {"Description": "Area-weighted mean distance of text-region centres from "
                                                "the image centre, over the half-diagonal"},
            "scenetext_char_count": {"Description": "Letters and digits read by the CRNN in regions whose mean "
                                               f"character confidence is >= {REC_THRESHOLD}; Latin script only"},
            "scenetext_letter_fraction": {"Description": "Share of the characters read that are letters rather "
                                                    "than digits"},
            "scenetext_mean_conf": {"Description": "Mean detection score of the text regions"},
        },
    }

    def __init__(self, weights_dir: Path | None = None, device: str | None = None):
        super().__init__(device=device)  # cv2.dnn on CPU; kept for interface parity
        self.weights_dir = Path(weights_dir) if weights_dir else _CACHE

    @staticmethod
    def describe_preprocessing() -> dict:
        """The input transform and detector settings, as recorded in the sidecar."""
        return {"resize": f"long side {LONG_SIDE} px, bilinear (cv2.INTER_LINEAR), aspect kept; "
                          "padded right/bottom to a multiple of 32 with gray 127",
                "binary_threshold": BINARY_THRESHOLD, "polygon_threshold": POLYGON_THRESHOLD,
                "unclip_ratio": UNCLIP_RATIO, "max_candidates": MAX_CANDIDATES,
                "recognition_threshold": REC_THRESHOLD,
                "region_rule": "kept only when at least one character is read at the recognition threshold",
                "calibration": "COCO-Text v2 human text boxes on COCO photographs (module docstring)",
                "recognition_input": "region warped to 100 x 32 px, grayscale"}

    def load(self) -> None:
        import cv2

        det_path = self._ensure(DETECTOR)
        rec_path = self._ensure(RECOGNIZER)
        self._cv2 = cv2
        self.detector = cv2.dnn_TextDetectionModel_DB(cv2.dnn.readNet(str(det_path)))
        self.detector.setBinaryThreshold(BINARY_THRESHOLD)
        self.detector.setPolygonThreshold(POLYGON_THRESHOLD)
        self.detector.setUnclipRatio(UNCLIP_RATIO)
        self.detector.setMaxCandidates(MAX_CANDIDATES)
        self.detector.setInputMean((123.675, 116.28, 103.53))
        self.detector.setInputScale(1.0 / 255.0 / np.array([0.229, 0.224, 0.225]))
        self.recognizer = cv2.dnn.readNet(str(rec_path))
        self.model = self.detector  # BaseModel convention: a loaded model is not None

    def _ensure(self, spec: dict) -> Path:
        """Download a checkpoint if not cached; always verify SHA-256."""
        path = self.weights_dir / spec["name"]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {spec['name']} to {path} ...")
            import urllib.request

            urllib.request.urlretrieve(spec["url"], path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != spec["sha256"]:
            raise ModelLoadError(
                self.name,
                f"checkpoint hash mismatch at {path}: got {digest}, expected {spec['sha256']}. "
                f"Delete the file to re-download (a ~130-byte file is the Git-LFS pointer, "
                f"not the model).",
            )
        return path

    def predict(self, image: Image.Image) -> dict[str, float]:
        cv2 = self._cv2
        bgr = np.asarray(image.convert("RGB"))[..., ::-1].copy()
        img, w, h = resize_long_side_padded(bgr, LONG_SIDE, cv2)
        self.detector.setInputSize((img.shape[1], img.shape[0]))
        quads, scores = self.detector.detect(img)
        quads = [np.asarray(q, dtype=np.float32).reshape(4, 2) for q in quads]
        scores = [float(s) for s in np.asarray(scores).ravel()] if len(quads) else []
        reads = [self._read(img, q) for q in quads]
        quads, scores, reads = keep_readable(quads, scores, reads)
        return text_stats(quads, scores, reads, w, h, cv2)

    def _read(self, img: np.ndarray, quad: np.ndarray) -> tuple[str, float]:
        """CRNN on one region: (text, mean per-character confidence)."""
        cv2 = self._cv2
        rw, rh = _REC_SIZE
        target = np.array([[0, rh - 1], [0, 0], [rw - 1, 0], [rw - 1, rh - 1]], dtype=np.float32)
        warp = cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, target), _REC_SIZE)
        gray = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
        self.recognizer.setInput(cv2.dnn.blobFromImage(gray, size=_REC_SIZE, mean=127.5,
                                                       scalefactor=1 / 127.5))
        return ctc_decode(self.recognizer.forward())


def resize_long_side_padded(img: np.ndarray, long: int, cv2) -> tuple[np.ndarray, int, int]:
    """Resize so the long side is ``long`` px (bilinear, aspect kept), then pad right/bottom
    with gray 127 to multiples of 32. Returns (padded image, resized width, resized height)."""
    h, w = img.shape[:2]
    k = long / max(h, w)
    rw, rh = int(round(w * k)), int(round(h * k))
    out = img if (rw, rh) == (w, h) else cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    pw, ph = -(-rw // 32) * 32, -(-rh // 32) * 32
    if (pw, ph) != (rw, rh):
        out = cv2.copyMakeBorder(out, 0, ph - rh, 0, pw - rw, cv2.BORDER_CONSTANT,
                                 value=(127, 127, 127))
    return out, rw, rh


def keep_readable(quads, scores, reads):
    """The calibrated region rule: keep a region only when the CRNN reads at least one
    character from it at mean confidence >= ``REC_THRESHOLD``."""
    k = [i for i, (t, c) in enumerate(reads) if t and np.isfinite(c) and c >= REC_THRESHOLD]
    return [quads[i] for i in k], [scores[i] for i in k], [reads[i] for i in k]


def ctc_decode(logits: np.ndarray) -> tuple[str, float]:
    """Greedy CTC decode of a (T, 1, 37) CRNN output: (text, mean confidence of kept characters).

    Class 0 is the blank; repeats are collapsed. Confidence is the softmax probability of
    each kept character; NaN when nothing is read.
    """
    x = np.asarray(logits, dtype=np.float64).reshape(logits.shape[0], -1)
    p = np.exp(x - x.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    best = p.argmax(1)
    chars, confs, prev = [], [], 0
    for t, c in enumerate(best):
        if c != 0 and c != prev:
            chars.append(CHARSET[c - 1])
            confs.append(p[t, c])
        prev = c
    return "".join(chars), (float(np.mean(confs)) if confs else float("nan"))


def text_stats(quads, scores, reads, w: int, h: int, cv2) -> dict[str, float]:
    """The seven statistics from detected regions.

    quads: list of 4x2 vertex arrays in resized-image pixels; scores: detection scores;
    reads: (text, confidence) per region; w, h: the resized image (padding excluded).
    """
    n = len(quads)
    if n == 0:
        return {"scenetext_count": 0.0, "scenetext_total_area": 0.0, "scenetext_max_area": 0.0,
                "scenetext_center_dist": float("nan"), "scenetext_char_count": 0.0,
                "scenetext_letter_fraction": float("nan"), "scenetext_mean_conf": float("nan")}

    quads = [np.clip(np.asarray(q, dtype=np.float64).reshape(4, 2), [0, 0], [w, h]) for q in quads]
    areas = np.array([abs(cv2.contourArea(q.astype(np.float32))) for q in quads]) / (w * h)
    mask = np.zeros((h, w), np.uint8)
    for q in quads:  # one call per region: fillPoly on a list XORs overlaps (even-odd)
        cv2.fillConvexPoly(mask, np.round(q).astype(np.int32), 1)
    centers = np.array([q.mean(0) for q in quads])
    dist = np.hypot(centers[:, 0] - w / 2.0, centers[:, 1] - h / 2.0) / (np.hypot(w, h) / 2.0)
    weights = areas if areas.sum() > 0 else np.ones(n)

    text = "".join(t for t, c in reads if t and np.isfinite(c) and c >= REC_THRESHOLD)
    letters = sum(ch.isalpha() for ch in text)
    return {
        "scenetext_count": float(n),
        "scenetext_total_area": float(mask.mean()),
        "scenetext_max_area": float(areas.max()),
        "scenetext_center_dist": float(np.average(dist, weights=weights)),
        "scenetext_char_count": float(len(text)),
        "scenetext_letter_fraction": float(letters / len(text)) if text else float("nan"),
        "scenetext_mean_conf": float(np.mean(scores)),
    }
