"""Scene-text model tests.

The statistics (text_stats) and the CTC decode are pure numpy/cv2 against
hand-built regions and logits. The detector integration renders text with
cv2.putText as a deterministic asset; the two ONNX checkpoints (2.4 MB + 34 MB)
download to ~/.cache/viz2psy/ on first use.
"""

import math

import cv2
import numpy as np
import pytest

from viz2psy.models.scenetext import (
    CHARSET,
    FEATURE_NAMES,
    LONG_SIDE,
    REC_THRESHOLD,
    SceneTextModel,
    ctc_decode,
    keep_readable,
    resize_long_side_padded,
    text_stats,
)

W, H = 200, 100
HALF_DIAG = math.hypot(W, H) / 2


def _quad(x, y, w, h):
    """Axis-aligned region as DB returns it: bottom-left, top-left, top-right, bottom-right."""
    return np.array([[x, y + h], [x, y], [x + w, y], [x + w, y + h]], np.float32)


def _nan_keys(row):
    return {k for k, v in row.items() if isinstance(v, float) and math.isnan(v)}


class TestTextStats:
    def test_no_text_is_explicit_zero_not_nan(self):
        s = text_stats([], [], [], W, H, cv2)
        assert list(s) == FEATURE_NAMES
        assert s["scenetext_count"] == 0.0
        assert s["scenetext_total_area"] == 0.0
        assert s["scenetext_max_area"] == 0.0
        assert s["scenetext_char_count"] == 0.0
        assert _nan_keys(s) == {"scenetext_center_dist", "scenetext_letter_fraction",
                                "scenetext_mean_conf"}

    def test_single_centred_region(self):
        s = text_stats([_quad(80, 40, 40, 20)], [0.9], [("ab12", 0.9)], W, H, cv2)
        assert s["scenetext_count"] == 1.0
        assert s["scenetext_max_area"] == pytest.approx(800 / (W * H))
        assert s["scenetext_total_area"] == pytest.approx(800 / (W * H), rel=0.1)  # raster edges
        assert s["scenetext_center_dist"] == pytest.approx(0.0, abs=1e-9)
        assert s["scenetext_char_count"] == 4.0
        assert s["scenetext_letter_fraction"] == pytest.approx(0.5)
        assert s["scenetext_mean_conf"] == pytest.approx(0.9)

    def test_union_counts_overlap_once(self):
        a, b = _quad(20, 20, 40, 40), _quad(40, 20, 40, 40)  # overlap 20 x 40
        s = text_stats([a, b], [0.8, 0.6], [("", float("nan")), ("", float("nan"))], W, H, cv2)
        assert s["scenetext_total_area"] == pytest.approx(2400 / (W * H), rel=0.1)
        assert s["scenetext_mean_conf"] == pytest.approx(0.7)

    def test_centre_distance_is_area_weighted(self):
        # small region at the centre, large region 50 px right of it
        small, big = _quad(95, 45, 10, 10), _quad(130, 30, 40, 40)
        s = text_stats([small, big], [0.9, 0.9], [("", float("nan"))] * 2, W, H, cv2)
        expect = (100 * 0 + 1600 * 50 / HALF_DIAG) / 1700
        assert s["scenetext_center_dist"] == pytest.approx(expect)

    def test_low_confidence_reads_do_not_count(self):
        s = text_stats([_quad(10, 10, 30, 10)], [0.9], [("abc", REC_THRESHOLD - 0.01)], W, H, cv2)
        assert s["scenetext_char_count"] == 0.0
        assert math.isnan(s["scenetext_letter_fraction"])

    def test_regions_are_clipped_to_the_image(self):
        s = text_stats([_quad(-50, -50, 100, 100)], [0.9], [("", float("nan"))], W, H, cv2)
        assert s["scenetext_max_area"] == pytest.approx(2500 / (W * H))


class TestKeepReadable:
    def test_drops_unread_and_low_confidence_regions(self):
        q = [_quad(0, 0, 10, 10), _quad(20, 0, 10, 10), _quad(40, 0, 10, 10), _quad(60, 0, 10, 10)]
        reads = [("ab", 0.9), ("", float("nan")), ("c", REC_THRESHOLD - 0.01), ("7", REC_THRESHOLD)]
        kq, ks, kr = keep_readable(q, [0.91, 0.92, 0.93, 0.94], reads)
        assert ks == [0.91, 0.94]
        assert [r[0] for r in kr] == ["ab", "7"]
        assert len(kq) == 2

    def test_nothing_readable_is_no_text(self):
        kq, ks, kr = keep_readable([_quad(0, 0, 10, 10)], [0.95], [("", float("nan"))])
        s = text_stats(kq, ks, kr, W, H, cv2)
        assert s["scenetext_count"] == 0.0 and math.isnan(s["scenetext_mean_conf"])


class TestNulls:
    @pytest.mark.parametrize("quads, reads, expect", [
        ([], [], {"scenetext_center_dist", "scenetext_letter_fraction", "scenetext_mean_conf"}),
        ([_quad(10, 10, 30, 10)], [("", float("nan"))], {"scenetext_letter_fraction"}),
        ([_quad(10, 10, 30, 10)], [("a1", 0.9)], set()),
    ])
    def test_every_nan_is_declared(self, quads, reads, expect):
        from viz2psy.metadata import declared_nulls

        s = text_stats(quads, [0.9] * len(quads), reads, W, H, cv2)
        nan = _nan_keys(s)
        assert nan == expect
        assert nan <= set(declared_nulls("scenetext")) <= set(FEATURE_NAMES)


class TestCtcDecode:
    def _logits(self, classes, sharp=10.0):
        x = np.zeros((len(classes), 1, len(CHARSET) + 1))
        for t, c in enumerate(classes):
            x[t, 0, c] = sharp
        return x

    def test_collapses_repeats_and_drops_blanks(self):
        a, b = CHARSET.index("a") + 1, CHARSET.index("b") + 1
        text, conf = ctc_decode(self._logits([0, a, a, 0, a, b, b, 0]))
        assert text == "aab"
        assert 0.99 < conf <= 1.0

    def test_all_blank_reads_nothing(self):
        text, conf = ctc_decode(self._logits([0, 0, 0]))
        assert text == "" and math.isnan(conf)


class TestResize:
    @pytest.mark.parametrize("h, w, resized, padded", [
        (425, 425, (736, 736), (736, 736)),     # NSD square, upsampled
        (360, 640, (414, 736), (416, 736)),     # 16:9, padded to /32
        (1080, 720, (736, 491), (736, 512)),    # portrait
    ])
    def test_long_side_and_padding(self, h, w, resized, padded):
        img = np.zeros((h, w, 3), np.uint8)
        out, rw, rh = resize_long_side_padded(img, LONG_SIDE, cv2)
        assert (rh, rw) == resized
        assert out.shape[:2] == padded


@pytest.fixture(scope="module")
def model():
    m = SceneTextModel(device="cpu")
    m.load()  # downloads the checkpoints on a cold cache
    return m


def _rendered(text, size=(640, 240)):
    from PIL import Image

    img = np.full((size[1], size[0], 3), 255, np.uint8)
    cv2.putText(img, text, (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 0, 0), 8, cv2.LINE_AA)
    return Image.fromarray(img)


class TestSceneTextModel:
    def test_rendered_word_is_found_and_read(self, model):
        s = model.predict(_rendered("HELLO"))
        assert s["scenetext_count"] >= 1.0
        assert s["scenetext_total_area"] > 0.0
        assert s["scenetext_char_count"] >= 4.0
        assert s["scenetext_letter_fraction"] > 0.75
        assert not math.isnan(s["scenetext_center_dist"])

    def test_rendered_digits_read_as_digits(self, model):
        s = model.predict(_rendered("2026"))
        assert s["scenetext_char_count"] >= 3.0
        assert s["scenetext_letter_fraction"] < 0.25

    def test_blank_image_has_no_text(self, model):
        from PIL import Image

        s = model.predict(Image.new("RGB", (320, 240), (128, 128, 128)))
        assert s["scenetext_count"] == 0.0
        assert s["scenetext_total_area"] == 0.0
        assert math.isnan(s["scenetext_mean_conf"])

    def test_areas_do_not_depend_on_pixel_count(self, model):
        small = model.predict(_rendered("HELLO").resize((320, 120)))
        large = model.predict(_rendered("HELLO").resize((1280, 480)))
        assert small["scenetext_total_area"] == pytest.approx(large["scenetext_total_area"], rel=0.15)

    def test_preprocessing_records_settings(self):
        pre = SceneTextModel.describe_preprocessing()
        assert str(LONG_SIDE) in pre["resize"]
        assert pre["recognition_threshold"] == REC_THRESHOLD

    def test_hash_mismatch_names_the_fix(self, tmp_path):
        from viz2psy.exceptions import ModelLoadError

        (tmp_path / "text_detection_en_ppocrv3_2023may.onnx").write_bytes(b"not an onnx file")
        with pytest.raises(ModelLoadError, match="hash mismatch"):
            SceneTextModel(weights_dir=tmp_path, device="cpu").load()

    def test_registered_and_checkpointed(self):
        from viz2psy.cli import MODEL_REGISTRY
        from viz2psy.metadata import get_model_contract

        assert "scenetext" in MODEL_REGISTRY
        checkpoint, _ = get_model_contract("scenetext")
        assert "ppocrv3" in checkpoint and "CRNN_EN" in checkpoint
