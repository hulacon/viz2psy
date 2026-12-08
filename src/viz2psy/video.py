"""Video frame extraction utilities."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import psutil
from PIL import Image
from tqdm import tqdm

from .exceptions import VideoError

# Common video file extensions
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"}


def is_video_file(path: Path) -> bool:
    """Check if a path is a video file based on extension."""
    return path.suffix.lower() in VIDEO_EXTENSIONS


def get_video_info(video_path: Path) -> dict:
    """Get video metadata.

    Returns
    -------
    dict
        Keys: fps, frame_count, duration, width, height, pixel_aspect
        (the stream's sample aspect ratio, see :func:`get_pixel_aspect`)
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise VideoError(video_path, "file not found")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoError(video_path, "could not open video file")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise VideoError(video_path, "could not determine video frame rate")
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frame_count / fps if fps > 0 else 0
        return {
            "fps": fps,
            "frame_count": frame_count,
            "duration": duration,
            "width": width,
            "height": height,
            "pixel_aspect": get_pixel_aspect(video_path),
        }
    finally:
        cap.release()


def get_pixel_aspect(video_path: Path) -> float:
    """The video stream's sample (pixel) aspect ratio; 1.0 when undeclared.

    Frames are decoded at their stored size, so an anamorphic source (e.g.
    720 x 480 at 8:9, displayed 4:3) reaches the models squeezed. Only
    ``saliency`` corrects for it (it resizes to the display aspect); the other
    models score stored pixels.
    """
    import av

    try:
        with av.open(str(video_path)) as container:
            sar = container.streams.video[0].sample_aspect_ratio
    except av.error.FFmpegError as e:
        raise VideoError(video_path, f"could not read the sample aspect ratio: {e}") from e
    return float(sar) if sar else 1.0


#: Leading frames checked for the interlaced flag.
_INTERLACE_PROBE_FRAMES = 8

#: A clip whose decoded frames are mostly a single uniform colour is refused
#: rather than scored. OpenCV's FFmpeg backend returns ``ok=True`` with a
#: blank frame when it cannot convert an interlaced frame ("Cannot convert
#: interlaced to progressive frames"), and every model then scores that one
#: image at every timestamp -- valid output, silently void.
MAX_BLANK_FRAME_FRACTION = 0.5

#: The other face of the same failure: a decoder that hands back one stale,
#: non-uniform picture for every request. A clip of at least
#: ``MIN_FRAMES_FOR_FROZEN_CHECK`` sampled frames in which more than this
#: share are bit-identical to the previous sampled frame is refused. Real
#: footage carries codec noise between samples 0.5 s apart; a clip that
#: genuinely never changes is an image, and should be scored as one.
MAX_FROZEN_FRAME_FRACTION = 0.9
MIN_FRAMES_FOR_FROZEN_CHECK = 10


def is_interlaced(video_path: Path, n_probe: int = _INTERLACE_PROBE_FRAMES) -> bool:
    """True when any of the stream's leading frames is flagged interlaced."""
    import av

    try:
        with av.open(str(video_path)) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if frame.interlaced_frame:
                    return True
                if i + 1 >= n_probe:
                    break
    except av.error.FFmpegError as e:
        raise VideoError(video_path, f"could not probe for interlacing: {e}") from e
    return False


def iter_native_frames(video_path: Path, indices):
    """Yield ``(index, rgb_uint8_array)`` for the requested native frame indices.

    For interlaced sources, which OpenCV cannot decode (see
    ``MAX_BLANK_FRAME_FRACTION``). Decodes sequentially with PyAV through
    FFmpeg's ``yadif`` deinterlacer in ``send_frame`` mode -- one output frame
    per input frame, so output index ``n`` is native frame ``n``, the same
    index ``cap.set(CAP_PROP_POS_FRAMES, n)`` addresses. Indices are yielded
    in increasing order; indices past the end of the stream are not yielded.
    """
    import av

    wanted = sorted({int(i) for i in indices if int(i) >= 0})
    if not wanted:
        return
    want, last = set(wanted), wanted[-1]
    n = 0

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        graph = av.filter.Graph()
        src = graph.add_buffer(template=stream)
        yadif = graph.add("yadif", "mode=send_frame:parity=auto:deint=all")
        sink = graph.add("buffersink")
        src.link_to(yadif)
        yadif.link_to(sink)
        graph.configure()

        def drain():
            nonlocal n
            while True:
                try:
                    out = graph.pull()
                except (av.BlockingIOError, av.EOFError):
                    return
                if n in want:
                    yield n, out.to_ndarray(format="rgb24")
                n += 1

        for frame in container.decode(stream):
            graph.push(frame)
            yield from drain()
            if n > last:
                return
        graph.push(None)  # flush yadif's one-frame lookahead
        yield from drain()


def shown_frames(video_path: Path) -> np.ndarray:
    """For each tick ``n`` of the video's nominal frame rate, the stream frame on screen at ``n / fps``.

    The identity for a constant-rate stream. It differs where the stream's own
    timestamps do: a variable-rate file, dropped frames, a late second frame.
    Its length is the video's true length in ticks. ``get_video_info``'s count
    is the container's duration times the rate, which is too large when the
    stream does not start at time 0 (a segment cut with its timestamps kept).

    Read from the packets; nothing is decoded. Interlaced sources keep the
    identity: every model reads them by stream index (:func:`iter_native_frames`).
    """
    import av

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        base = float(stream.time_base)
        stamps = [None if p.pts is None else p.pts * base
                  for p in container.demux(stream) if p.size and not p.is_discard]
    if not stamps or any(t is None for t in stamps) or is_interlaced(video_path):
        return np.arange(len(stamps))
    times = np.sort(np.array(stamps, dtype=np.float64))
    times -= times[0]
    fps = get_video_info(video_path)["fps"]
    ticks = np.arange(int(times[-1] * fps + 0.5) + 1)
    # Half a tick of tolerance: container timestamps are rounded (1 ms in Matroska).
    return np.searchsorted(times, (ticks + 0.5) / fps, side="right") - 1


def iter_video_frames(video_path: Path, indices, stage0=None):
    """Yield ``(index, bgr_uint8_array)`` for the requested ticks of the nominal frame rate, in order.

    Tick ``n`` is the picture on screen at ``n / fps`` (:func:`shown_frames`).
    One sequential decode (no seeking), for models that read many frames per
    timestamp. Interlaced sources go through :func:`iter_native_frames`.
    ``stage0`` (:class:`viz2psy.framing.Stage0`) is applied to every frame
    yielded. Ticks past the end of the stream are not yielded.
    """
    shown = shown_frames(video_path)
    wanted = sorted({int(i) for i in indices if 0 <= int(i) < len(shown)})
    if not wanted:
        return
    prepare = stage0.apply if stage0 is not None else (lambda f: f)
    if is_interlaced(video_path):
        for i, rgb in iter_native_frames(video_path, wanted):
            yield i, prepare(rgb)[..., ::-1]
        return
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoError(video_path, "could not open video file")
    try:
        at, picture = -1, None
        for n in wanted:
            if shown[n] != at:
                while at < shown[n]:
                    if not cap.grab():
                        return
                    at += 1
                ok, frame = cap.retrieve()
                if not ok:
                    return
                picture = prepare(frame)
            yield n, picture
    finally:
        cap.release()


def sample_times(duration: float, frame_interval: float) -> list[float]:
    """Sample times 0, interval, 2*interval, ... <= duration.

    Computed as ``i * interval``, not by accumulating ``t += interval``, whose
    rounding error (0.1 * 10 -> 0.9999999999999999) shifted samples a frame.
    """
    n = int(duration / frame_interval + 1e-9) + 1
    return [round(i * frame_interval, 9) for i in range(n)]


def frame_index(t: float, fps: float) -> int:
    """Index of the frame on screen at time ``t``: floor(t * fps).

    The epsilon absorbs float error in ``t * fps`` (2.3 * 25 is 57.49999...),
    which plain truncation turned into the previous frame.
    """
    return int(t * fps + 1e-6)


def estimate_memory_usage(video_info: dict, frame_interval: float) -> int:
    """Estimate memory usage in bytes for extracted frames.

    Assumes RGB images (3 bytes per pixel) plus some overhead.
    """
    n_frames = int(video_info["duration"] / frame_interval) + 1
    bytes_per_frame = video_info["width"] * video_info["height"] * 3
    # Add ~50% overhead for PIL objects and processing
    return int(n_frames * bytes_per_frame * 1.5)


def get_available_memory() -> int:
    """Get available system memory in bytes."""
    return psutil.virtual_memory().available


def _save_frame(image: Image.Image, directory: Path, t: float, fmt: str) -> Path:
    """Write one frame as ``frame_<t>.<fmt>``: JPEG at quality 85 (lossy), or
    PNG at compress level 1 (lossless; fast to write, larger on disk)."""
    if fmt not in ("jpg", "png"):
        raise ValueError(f"frame format must be 'jpg' or 'png', not {fmt!r}")
    path = directory / f"frame_{t:.3f}.{fmt}"
    image.save(path, **({"quality": 85} if fmt == "jpg" else {"compress_level": 1}))
    return path


def extract_frames(
    video_path: Path,
    frame_interval: float = 0.5,
    save_dir: Path | None = None,
    quiet: bool = False,
    frame_format: str = "jpg",
    view_dir: Path | None = None,
    view_format: str = "jpg",
    stage0=None,
) -> list[tuple[float, Image.Image | Path]]:
    """Extract frames from a video at specified time intervals.

    Parameters
    ----------
    video_path : Path
        Path to the video file.
    frame_interval : float
        Time between frames in seconds (default: 0.5).
    save_dir : Path, optional
        If provided, save frames to this directory and return paths instead of
        PIL Images. Useful for large videos to avoid memory issues.
    quiet : bool
        Suppress progress output.
    frame_format : str
        Image format for saved frames: ``"jpg"`` (default) or ``"png"``.
        JPEG is lossy (quality 85): do not score a model on the returned
        paths unless this is ``"png"``.
    view_dir : Path, optional
        Also write a viewing copy of each frame here, in ``view_format``.
        Viewing copies are never returned, so what the caller scores is
        unaffected by their format.
    view_format : str
        ``"jpg"`` (default) or ``"png"``, for ``view_dir``.
    stage0 : viz2psy.framing.Stage0, optional
        The framing rule's stage 0 (bar crop + square pixels), applied to
        every decoded frame before anything else sees it: the returned frames,
        the viewing copies and the blank/frozen checks.

    Returns
    -------
    list of (time, frame)
        Each entry is (timestamp_in_seconds, PIL.Image or Path).

    Raises
    ------
    VideoError
        If more than ``MAX_BLANK_FRAME_FRACTION`` of the decoded frames are a
        single uniform colour (a decode failure, not a stimulus).

    Progressive sources are read with OpenCV, unchanged. Interlaced sources
    are deinterlaced and read with PyAV (``iter_native_frames``) at the same
    native frame indices.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise VideoError(video_path, "file not found")

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    if view_dir:
        view_dir = Path(view_dir)
        view_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    n_blank = n_frozen = 0
    previous = None
    for t, frame_rgb in iter_frames(video_path, frame_interval, quiet=quiet):
        if stage0 is not None:
            frame_rgb = stage0.apply(frame_rgb)
        n_blank += int(frame_rgb.min() == frame_rgb.max())
        n_frozen += int(previous is not None and np.array_equal(frame_rgb, previous))
        previous = frame_rgb
        pil_image = Image.fromarray(frame_rgb)

        if view_dir:
            _save_frame(pil_image, view_dir, t, view_format)
        if save_dir:
            frames.append((t, _save_frame(pil_image, save_dir, t, frame_format)))
        else:
            frames.append((t, pil_image))

    if frames and n_blank / len(frames) > MAX_BLANK_FRAME_FRACTION:
        raise VideoError(
            video_path,
            f"{n_blank} of {len(frames)} decoded frames are a single uniform colour; "
            "refusing to score them (a decode failure, e.g. an interlaced source "
            "the decoder could not convert)",
        )
    if (len(frames) >= MIN_FRAMES_FOR_FROZEN_CHECK
            and n_frozen / (len(frames) - 1) > MAX_FROZEN_FRAME_FRACTION):
        raise VideoError(
            video_path,
            f"{n_frozen} of {len(frames) - 1} sampled frames are bit-identical to the "
            "previous one; refusing to score a frozen decode (if the video really "
            "never changes, score it as an image)",
        )
    return frames


def iter_frames(video_path: Path, frame_interval: float = 0.5, quiet: bool = True):
    """Yield ``(time, rgb_uint8_array)`` at ``sample_times(duration, frame_interval)``.

    The one decode path for video: :func:`extract_frames` scores these frames
    and :mod:`viz2psy.framing` measures bars on them, so a framing box is in
    the coordinates of the frames the models see. Progressive sources are
    read with OpenCV; interlaced sources are deinterlaced and read with PyAV
    (``iter_native_frames``) at the same native frame indices. Stops at the
    first timestamp the decoder cannot deliver. No blank/frozen checks here:
    those are :func:`extract_frames`' refusals.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise VideoError(video_path, "file not found")

    interlaced = is_interlaced(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoError(video_path, "could not open video file")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise VideoError(video_path, "could not determine video frame rate")
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0

        timestamps = sample_times(duration, frame_interval)
        iterator = timestamps if quiet else tqdm(timestamps, desc="Extracting frames")

        if interlaced:
            decoded = iter_native_frames(video_path, (frame_index(t, fps) for t in timestamps))
            pending = next(decoded, None)

        for t in iterator:
            frame_num = frame_index(t, fps)
            if interlaced:
                while pending is not None and pending[0] < frame_num:
                    pending = next(decoded, None)
                if pending is None or pending[0] != frame_num:
                    break
                frame_rgb = pending[1]
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                if not ret:
                    break
                # Convert BGR (OpenCV) to RGB (PIL)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            yield t, frame_rgb
    finally:
        cap.release()


def extract_frames_to_temp(
    video_path: Path,
    frame_interval: float = 0.5,
    quiet: bool = False,
    view_dir: Path | None = None,
    view_format: str = "jpg",
    stage0=None,
) -> tuple[list[tuple[float, Path]], tempfile.TemporaryDirectory]:
    """Extract frames to a temporary directory as lossless PNG, for scoring.

    Returns the frames list and the TemporaryDirectory object (caller must
    keep a reference to prevent cleanup). Before 0.15.0 this took a
    ``frame_format`` and defaulted to JPEG q85, so models scored a lossy copy.

    Parameters
    ----------
    video_path : Path
        Path to the video file.
    frame_interval : float
        Time between frames in seconds.
    quiet : bool
        Suppress progress output.
    view_dir, view_format, stage0
        As in ``extract_frames``.

    Returns
    -------
    frames : list of (time, Path)
    temp_dir : tempfile.TemporaryDirectory
        Keep a reference to prevent automatic cleanup.
    """
    temp_dir = tempfile.TemporaryDirectory(prefix="viz2psy_frames_")
    frames = extract_frames(
        video_path,
        frame_interval=frame_interval,
        save_dir=Path(temp_dir.name),
        quiet=quiet,
        frame_format="png",
        view_dir=view_dir,
        view_format=view_format,
        stage0=stage0,
    )
    return frames, temp_dir
