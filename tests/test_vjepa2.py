"""V-JEPA 2 wrapper tests: windows and frame routing offline, the real encoder marked heavy."""

import numpy as np
import pytest

from viz2psy.cli import VIDEO_ONLY_MODELS
from viz2psy.exceptions import Viz2PsyError
from viz2psy.models import vjepa2 as mod
from viz2psy.video import get_video_info, iter_video_frames, shown_frames

from test_motion import write_video

FPS = 24


def numbered_video(path, n):
    """Frame i is uniform grey at level 2 * i."""
    return write_video(path, [np.full((240, 320, 3), 2 * i, np.uint8) for i in range(n)])


class Recorder(mod.VJEPA2Model):
    """The wrapper without the encoder: an embedding is the grey level of each sampled frame."""

    def embed(self, clips):
        assert clips.shape[1:] == (mod.N_FRAMES, mod.INPUT_PX, mod.INPUT_PX, 3)
        out = np.zeros((len(clips), mod.EMBED_DIM))
        out[:, :mod.N_FRAMES] = clips.mean(axis=(2, 3, 4))
        return out


def test_video_only():
    assert "vjepa2" in VIDEO_ONLY_MODELS
    with pytest.raises(Viz2PsyError, match="video-only"):
        mod.VJEPA2Model(device="cpu").predict(None)


def test_window_is_centred_and_moved_inside_the_video():
    n = 10 * FPS
    middle = mod.window_frames(5.0, FPS, n)
    assert len(middle) == mod.N_FRAMES
    assert np.mean(middle) / FPS == pytest.approx(5.0, abs=1 / FPS)
    first, last = mod.window_frames(0.0, FPS, n), mod.window_frames(9.9, FPS, n)
    assert first == mod.window_frames(1.0, FPS, n) and first[0] >= 0
    assert last == mod.window_frames(9.0, FPS, n) and last[-1] < n


def test_no_full_window_is_none():
    assert mod.window_frames(0.5, FPS, FPS) is None
    assert mod.window_frames(11.0, FPS, 10 * FPS) is None
    assert mod.window_frames(1.0, FPS, 2 * FPS) is not None


@pytest.mark.parametrize("batch", [1, 3, 16])
def test_each_row_gets_its_own_frames(tmp_path, monkeypatch, batch):
    """Frame eviction between batches never drops or swaps a frame, whatever order the times come in."""
    monkeypatch.setattr(mod, "BATCH", batch)
    n = 4 * FPS + 24
    video = numbered_video(tmp_path / "v.mp4", n)
    times = [2.5, 0.0, 4.5, 1.0, 3.0, 2.0, 1.5, 4.0]
    rows = Recorder(device="cpu").predict_video(video, times, quiet=True)
    for t, row in zip(times, rows):
        seen = np.array([row[c] for c in mod.FEATURE_NAMES[:mod.N_FRAMES]])
        want = 2.0 * np.array(mod.window_frames(t, FPS, n))
        assert np.abs(seen - want).max() < 5  # codec noise; frames in a window are >= 6 levels apart


def test_end_windows_use_the_streams_length_not_the_containers(tmp_path):
    """A segment cut with its timestamps kept declares a duration that runs from 0."""
    import av

    path, n = tmp_path / "late.mkv", 4 * FPS
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = 320, 240, "yuv420p"
        for i in range(n):
            frame = av.VideoFrame.from_ndarray(np.full((240, 320, 3), 2 * i, np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                packet.pts += round(100 / packet.time_base)
                packet.dts += round(100 / packet.time_base)
                out.mux(packet)
        for packet in stream.encode():
            packet.pts += round(100 / packet.time_base)
            packet.dts += round(100 / packet.time_base)
            out.mux(packet)
    assert get_video_info(path)["frame_count"] > 2 * n  # the trap is there
    assert shown_frames(path).tolist() == list(range(n))
    inside, last, past = Recorder(device="cpu").predict_video(path, [3.0, 3.5, 4.5], quiet=True)
    assert last == inside and not np.isnan(last["vjepa2_0000"])
    assert np.isnan(past["vjepa2_0000"])


def test_variable_rate_frames_follow_the_clock(tmp_path):
    """A held picture stays on screen for its ticks; later frames do not slide earlier."""
    import av

    path, hold, n = tmp_path / "vfr.mkv", 12, 48
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = 320, 240, "yuv420p"
        stream.codec_context.max_b_frames = 0
        for i in range(n):
            frame = av.VideoFrame.from_ndarray(np.full((240, 320, 3), 4 * i, np.uint8), format="rgb24")
            frame.pts = i if i < 24 else i + hold  # frame 23 is held for half a second more
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    fps = get_video_info(path)["fps"]
    shown = shown_frames(path)
    got = {i: f.mean() / 4 for i, f in iter_video_frames(path, range(len(shown)))}
    assert len(got) == len(shown)
    for t in (0.5, 1.25, 1.4, 2.0, 2.4):  # seconds on the film's clock
        tick = round(t * FPS)
        want = tick if tick < 24 else max(23, tick - hold)
        assert got[int(t * fps + 1e-6)] == pytest.approx(want, abs=1.5)


def test_nulls_are_the_declared_ones(tmp_path):
    short = Recorder(device="cpu").predict_video(numbered_video(tmp_path / "s.mp4", FPS), [0.5], quiet=True)[0]
    long = Recorder(device="cpu").predict_video(numbered_video(tmp_path / "l.mp4", 60), [1.0, 99.0], quiet=True)
    assert not any(np.isnan(v) for v in long[0].values())
    for row in (short, long[1]):
        assert {k for k, v in row.items() if np.isnan(v)} == set(mod.VJEPA2Model.nulls) == set(mod.FEATURE_NAMES)


@pytest.mark.heavy
def test_real_encoder():
    model = mod.VJEPA2Model(device="cpu")
    model.load()
    clips = np.random.default_rng(0).integers(0, 255, (1, mod.N_FRAMES, mod.INPUT_PX, mod.INPUT_PX, 3), np.uint8)
    z = model.embed(clips)
    assert z.shape == (1, mod.EMBED_DIM) and np.isfinite(z).all() and z.std() > 0
