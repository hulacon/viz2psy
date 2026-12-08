"""Motion-energy tests: drifting gratings of known direction and speed, offline."""

import numpy as np
import pytest

pytest.importorskip("moten")

from viz2psy.cli import VIDEO_ONLY_MODELS  # noqa: E402
from viz2psy.models import moten as mod  # noqa: E402

from test_motion import square_frame, write_video  # noqa: E402

HEIGHT = mod.WORK_HEIGHT


def grating(direction, sf=4, tf=2, fps=24.0, seconds=2.0, aspect=1.5):
    """L* movie: a full-contrast grating drifting towards ``direction`` degrees (0 right, 90 up)."""
    w = round(HEIGHT * aspect)
    y, x = np.mgrid[0:HEIGHT, 0:w] / HEIGHT
    th = np.deg2rad(direction)
    along = x * np.cos(th) - y * np.sin(th)  # image rows run downward
    t = np.arange(int(round(seconds * fps))) / fps
    return (50 + 50 * np.sin(2 * np.pi * (sf * along[None] - tf * t[:, None, None]))).astype(np.float32)


def drifting(row):
    """Energies (compression undone) of the filters that have a direction of motion."""
    return {k: np.expm1(v) for k, v in row.items() if "_tf0" not in k and "_sf00" not in k}


@pytest.fixture(scope="module")
def model():
    m = mod.MotenModel(device="cpu")
    m.load()
    return m


def test_inventory():
    assert len(mod.FEATURE_NAMES) == len(set(mod.FEATURE_NAMES)) == 83
    assert "moten" in VIDEO_ONLY_MODELS


@pytest.mark.parametrize("direction", [0, 90, 225])
def test_the_matching_filter_wins(model, direction):
    row = drifting(model.score(grating(direction, sf=4, tf=2), 24.0, [1.0])[0])
    assert max(row, key=row.get) == f"moten_tf2_sf04_d{direction:03d}"
    opposite = f"moten_tf2_sf04_d{(direction + 180) % 360:03d}"
    assert row[f"moten_tf2_sf04_d{direction:03d}"] > 3 * row[opposite]


def test_faster_drift_moves_to_the_faster_filters(model):
    slow, fast = (model.score(grating(0, tf=tf), 24.0, [1.0])[0] for tf in (2, 4))
    assert slow["moten_tf2_sf04_d000"] > slow["moten_tf4_sf04_d000"]
    assert fast["moten_tf4_sf04_d000"] > fast["moten_tf2_sf04_d000"]


@pytest.mark.parametrize("change", [{"fps": 25.0}, {"fps": 30.0}, {"aspect": 1.0}, {"aspect": 2.4}])
def test_values_do_not_depend_on_frame_rate_or_aspect(model, change):
    base = model.score(grating(0), 24.0, [1.0])[0]["moten_tf2_sf04_d000"]
    other = model.score(grating(0, **change), change.get("fps", 24.0), [1.0])[0]["moten_tf2_sf04_d000"]
    assert np.expm1(other) == pytest.approx(np.expm1(base), rel=0.1)


def test_energies_are_pymotens(model):
    """Each column is the position mean of pymoten's own energies over their envelopes."""
    from moten import core, pyramids

    movie = np.random.default_rng(1).uniform(0, 100, (30, HEIGHT, 120)).astype(np.float64)
    ours, first = model.energy(movie, 24.0)
    pyramid = pyramids.MotionEnergyPyramid(stimulus_vhsize=movie.shape[1:], stimulus_fps=24)
    key = (4, 8, 90)
    chosen = [f for f in pyramid.filters
              if mod.column_key(f) == key]
    theirs = np.asarray(core.project_stimulus(movie, chosen, output_nonlinearity=lambda x: x, dtype="float64"))
    ss, sc, ts, tc = core.mk_3d_gabor_batched(movie.shape[1:], chosen)
    theirs = (theirs / (np.hypot(ss, sc).sum(1) * np.hypot(ts, tc).sum(1))).mean(1)
    column = list(mod.COLUMNS).index(key)
    np.testing.assert_allclose(ours[:, column], theirs[first:first + len(ours)], rtol=2e-2)  # pymoten drops pixels under 0.001


def test_chunks_do_not_change_values(model, monkeypatch):
    movie = np.random.default_rng(0).uniform(0, 100, (72, HEIGHT, 96)).astype(np.float32)
    times = [0.0, 1.0, 1.5, 2.9]
    whole = model.score(movie, 24.0, times)
    monkeypatch.setattr(mod, "CHUNK_SEC", 0.7)
    for a, b in zip(whole, model.score(movie, 24.0, times)):
        assert list(a.values()) == pytest.approx(list(b.values()), rel=1e-4)


def test_edges_use_supported_responses_only(model):
    """A steady grating scores the same at the video's ends as in its middle: nothing is padded."""
    rows = model.score(grating(0, seconds=3.0), 24.0, [0.0, 1.5, 2.95])
    key = "moten_tf2_sf04_d000"
    assert rows[0][key] == pytest.approx(rows[1][key], rel=0.02)
    assert rows[2][key] == pytest.approx(rows[1][key], rel=0.02)


def test_nulls_are_the_declared_ones(model):
    short = model.score(grating(0, seconds=0.3), 24.0, [0.0])[0]
    past = model.score(grating(0), 24.0, [5.0])[0]
    for row in (short, past):
        assert {k for k, v in row.items() if np.isnan(v)} == set(mod.MotenModel.nulls) == set(mod.FEATURE_NAMES)


def test_video_file_direction(model, tmp_path):
    video = write_video(tmp_path / "pan.mp4", [square_frame(20 + 4 * i, 100) for i in range(48)])
    row = model.predict_video(video, [1.0], quiet=True)[0]
    right, left = (sum(v for k, v in row.items() if k.endswith(d) and "_tf0" not in k) for d in ("d000", "d180"))
    assert right > left


def test_bin_stays_inside_the_supported_range():
    assert mod.bin_samples(0.0, 24.0, 9, 60) == (9, 20)
    assert mod.bin_samples(1.0, 24.0, 9, 60) == (18, 29)
    assert mod.bin_samples(9.0, 24.0, 9, 60) == (49, 60)
    assert mod.bin_samples(0.0, 24.0, 9, 10) == (9, 10)
