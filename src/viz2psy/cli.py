#!/usr/bin/env python3
"""CLI for scoring images, videos, and HDF5 bricks with viz2psy models.

Examples
--------
    # List available models
    viz2psy --list-models

    # Single model on images
    viz2psy resmem photo.jpg

    # Multiple models on images
    viz2psy resmem clip emonet images/*.png -o scores.csv

    # All models on images
    viz2psy --all images/*.png -o scores.csv

    # Score video frames (default: every 0.5s)
    viz2psy resmem movie.mp4 -o scores.csv

    # Custom frame interval
    viz2psy resmem movie.mp4 --frame-interval 1.0 -o scores.csv

    # Save extracted frames to disk (for large videos)
    viz2psy resmem movie.mp4 --save-frames ./frames -o scores.csv

    # Several short videos in one call (model loaded once; rows keyed
    # stimulus_id + time; one sidecar with input.type "video_set")
    viz2psy resmem clips/*.mp4 --id-pattern 'ext-corpus-{stem}' -o scores.csv

    # Score HDF5 image brick (e.g., NSD dataset)
    viz2psy resmem data.hdf5 -o scores.csv

    # HDF5 with slice and dataset selection
    viz2psy resmem data.hdf5 --dataset imgBrick --start 0 --end 1000 -o scores.csv

    # List datasets in HDF5 file
    viz2psy --list-datasets data.hdf5

    # Apply a probe head to a stored backbone table, on CPU (no images read)
    viz2psy head context_affect cell/vitl14.csv -o cell/context_affect.csv
"""

import argparse
import importlib
import sys
from pathlib import Path

from viz2psy.exceptions import (
    DeviceError,
    ImageLoadError,
    InferenceError,
    ModelLoadError,
    VideoError,
    Viz2PsyError,
)

# Lazy model registry: maps name -> (module_path, class_name, description).
MODEL_REGISTRY = {
    "resmem": ("viz2psy.models.resmem", "ResMemModel", "Image memorability (0-1)"),
    "emonet": ("viz2psy.models.emonet", "EmoNetModel", "20 emotion category probabilities"),
    "clip": ("viz2psy.models.clip", "CLIPModel", "512-dim CLIP ViT-B-32 embeddings"),
    "ebind": ("viz2psy.models.ebind", "EBindModel", "1024-dim EBind image embeddings (shared space with word2psy/aud2psy)"),
    "caption": ("viz2psy.models.caption", "CaptionModel", "Natural language image captions (BLIP)"),
    "caption_vlm": ("viz2psy.models.caption_vlm", "CaptionVLMModel", "One-sentence frame captions from a prompted VLM (Qwen3-VL-8B-Instruct)"),
    "gist": ("viz2psy.models.gist", "GISTModel", "512-dim Gabor spatial envelope features"),
    "llstat": ("viz2psy.models.llstat", "LLStatModel", "17 low-level image statistics"),
    "saliency": ("viz2psy.models.saliency", "SaliencyModel", "576-dim fixation density grid"),
    "dinov2": ("viz2psy.models.dinov2", "DINOv2Model", "768-dim DINOv2 ViT-B/14 embeddings"),
    "aesthetics": ("viz2psy.models.aesthetics", "AestheticsModel", "Aesthetic quality score (1-10)"),
    "context_affect": ("viz2psy.models.context_affect", "ContextAffectModel", "Context-inferred valence + arousal (VEATIC probe on CLIP ViT-L-14; weights built locally)"),
    "experiential": ("viz2psy.models.experiential", "ExperientialModel", "Binder et al. (2016) experiential attributes of the depicted object (THINGS probe on CLIP ViT-L-14; weights built locally)"),
    "oasis": ("viz2psy.models.oasis", "OasisModel", "Mean viewer valence and arousal of an image (OASIS probe on CLIP ViT-L-14; weights built locally)"),
    "vitl14": ("viz2psy.models.vitl14", "ViTL14Model", "768-dim CLIP ViT-L-14 (OpenAI) embeddings, the backbone context_affect and experiential read"),
    "places": ("viz2psy.models.places", "PlacesModel", "365 scene + 102 attribute probabilities"),
    "yolo": ("viz2psy.models.yolo", "YOLOModel", "80 object counts + 5 summary statistics"),
    "motion": ("viz2psy.models.motion", "MotionModel", "7 optical-flow motion statistics (video only)"),
    "moten": ("viz2psy.models.moten", "MotenModel", "83 motion energies, Gabor pyramid pooled over position (pymoten; video only)"),
    "vjepa2": ("viz2psy.models.vjepa2", "VJEPA2Model", "1024-dim V-JEPA 2 ViT-L embeddings of the 2 s around each timestamp (video only)"),
    "faces": ("viz2psy.models.faces", "FacesModel", "5 face count/size/configuration statistics (YuNet)"),
    "scenetext": ("viz2psy.models.scenetext", "SceneTextModel", "7 scene-text amount/size/position/content statistics (PP-OCRv3 + CRNN)"),
    "pose": ("viz2psy.models.pose", "PoseModel", "8 statistics of people's position in depth, facing and pair arrangement (RT-DETR, ViTPose+, Depth Anything V2)"),
    "depth": ("viz2psy.models.depth", "DepthModel", "6 scene-layout statistics from monocular relative depth (Depth Anything V2 small)"),
    "vgg19": ("viz2psy.models.vgg19", "VGG19Model", "15,656 layerwise VGG19 channel means (19 layers pre-ReLU @224 px + 4 block outputs post-ReLU @112 px)"),
}

# Models that read the video itself (temporal structure) rather than the
# extracted frame grid. They error on still-image inputs.
VIDEO_ONLY_MODELS = {"motion", "moten", "vjepa2"}


def _reject_video_only(models: list[str], input_kind: str) -> None:
    offenders = [m for m in models if m in VIDEO_ONLY_MODELS]
    if offenders:
        raise Viz2PsyError(
            f"{', '.join(offenders)}: video-only model(s) — they read "
            f"several frames per row, and {input_kind} carry no temporal structure. "
            f"Drop the model(s) or run on a video input."
        )


def _load_model_class(name: str):
    """Dynamically import and return a model class."""
    module_path, class_name, _ = MODEL_REGISTRY[name]
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def list_models():
    """Print available models and their descriptions."""
    print("Available models:\n")
    for name, (_, _, desc) in MODEL_REGISTRY.items():
        print(f"  {name:12s}  {desc}")
    print()


def _parse_models_and_inputs(args: list[str]) -> tuple[list[str], list[Path]]:
    """Separate model names from input paths in positional arguments."""
    models = []
    inputs = []

    for arg in args:
        if arg in MODEL_REGISTRY and not inputs:
            # It's a model name (and we haven't started seeing inputs yet)
            models.append(arg)
        else:
            # It's an input path (image or video)
            inputs.append(Path(arg))

    return models, inputs


def _format_bytes(n_bytes: int) -> str:
    """Format bytes as human-readable string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TB"


def is_hdf5_file(path: Path) -> bool:
    """Check if a file is an HDF5 file."""
    return path.suffix.lower() in (".h5", ".hdf5")


def list_datasets(hdf5_path: Path) -> None:
    """Print datasets in an HDF5 file."""
    import h5py

    print(f"Datasets in {hdf5_path}:\n")
    with h5py.File(hdf5_path, "r") as f:
        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                shape_str = " x ".join(str(d) for d in obj.shape)
                print(f"  {name}: [{shape_str}] {obj.dtype}")
        f.visititems(visitor)
    print()


def _find_image_dataset(hdf5_path: Path, dataset_name: str | None) -> str:
    """Find the image dataset in an HDF5 file."""
    import h5py
    import numpy as np

    with h5py.File(hdf5_path, "r") as f:
        if dataset_name:
            if dataset_name not in f:
                print(f"Error: Dataset '{dataset_name}' not found in {hdf5_path}", file=sys.stderr)
                list_datasets(hdf5_path)
                sys.exit(1)
            return dataset_name

        # Auto-detect: look for common names or 4D uint8 arrays
        common_names = ["imgBrick", "images", "stimuli", "data"]
        for name in common_names:
            if name in f:
                return name

        # Find first 4D uint8 dataset
        for name in f.keys():
            ds = f[name]
            if isinstance(ds, h5py.Dataset) and len(ds.shape) == 4 and ds.dtype == np.uint8:
                return name

        print("Error: Could not auto-detect image dataset. Use --dataset to specify.", file=sys.stderr)
        list_datasets(hdf5_path)
        sys.exit(1)


def _clear_gpu_memory():
    """Clear GPU memory if available."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:
        pass


def _process_single_model_images(
    model_name: str,
    image_paths: list[Path],
    batch_size: int,
    device: str | None,
    quiet: bool,
) -> tuple[str, list[dict], list[str], float, str]:
    """Worker function to process images with a single model.

    Returns (model_name, scores_list, feature_names, elapsed, device_used).
    """
    import time
    from tqdm import tqdm
    from viz2psy.utils import load_image

    model_cls = _load_model_class(model_name)
    model = model_cls(device=device) if device else model_cls()

    if not quiet:
        print(f"[{model_name}] Loading on {model.device}...")
    model.load()
    device_used = str(model.device)

    start_time = time.time()
    all_scores = []

    iterator = range(0, len(image_paths), batch_size)
    if not quiet:
        iterator = tqdm(iterator, desc=model_name, position=0, leave=True)

    for batch_start in iterator:
        batch_paths = image_paths[batch_start : batch_start + batch_size]
        images = [load_image(p) for p in batch_paths]
        scores_list = model.predict_batch(images)
        all_scores.extend(scores_list)

    elapsed = time.time() - start_time
    feature_names = list(all_scores[0].keys()) if all_scores else []

    return (model_name, all_scores, feature_names, elapsed, device_used)


def _video_model(model_name: str, device: str | None):
    """A model for video frames. Frames reach it after stage 0 (bars cropped,
    pixels squared; :class:`viz2psy.framing.Stage0`), so every model, saliency
    included, runs at square pixels (``pixel_aspect`` 1)."""
    model_cls = _load_model_class(model_name)
    return model_cls(device=device) if device else model_cls()


def _process_single_model_video(
    model_name: str,
    image_paths: list[Path],
    batch_size: int,
    device: str | None,
    quiet: bool,
) -> tuple[str, list[dict], list[str], float, str]:
    """Worker function to process video frames with a single model.

    Frames are passed as paths (saved to disk). Returns same as images worker.
    """
    import time
    from tqdm import tqdm
    from viz2psy.utils import load_image

    model = _video_model(model_name, device)

    if not quiet:
        print(f"[{model_name}] Loading on {model.device}...")
    model.load()
    device_used = str(model.device)

    # Load images from paths
    images = [load_image(p) for p in image_paths]

    start_time = time.time()
    all_scores = []

    iterator = range(0, len(images), batch_size)
    if not quiet:
        iterator = tqdm(iterator, desc=model_name, position=0, leave=True)

    for batch_start in iterator:
        batch = images[batch_start : batch_start + batch_size]
        scores_list = model.predict_batch(batch)
        all_scores.extend(scores_list)

    elapsed = time.time() - start_time
    feature_names = list(all_scores[0].keys()) if all_scores else []

    return (model_name, all_scores, feature_names, elapsed, device_used)


def _process_single_model_hdf5(
    model_name: str,
    hdf5_path: Path,
    dataset_name: str,
    start_idx: int,
    end_idx: int,
    batch_size: int,
    device: str | None,
    quiet: bool,
) -> tuple[str, list[dict], list[str], float, str]:
    """Worker function to process HDF5 images with a single model.

    Each worker opens the HDF5 file independently.
    """
    import time
    import h5py
    from PIL import Image
    from tqdm import tqdm

    model_cls = _load_model_class(model_name)
    model = model_cls(device=device) if device else model_cls()

    if not quiet:
        print(f"[{model_name}] Loading on {model.device}...")
    model.load()
    device_used = str(model.device)

    start_time = time.time()
    all_scores = []

    with h5py.File(hdf5_path, "r") as f:
        dataset = f[dataset_name]

        iterator = range(start_idx, end_idx, batch_size)
        if not quiet:
            n_batches = (end_idx - start_idx + batch_size - 1) // batch_size
            iterator = tqdm(iterator, desc=model_name, total=n_batches, unit="batch")

        for batch_start in iterator:
            batch_end = min(batch_start + batch_size, end_idx)
            batch_arrays = dataset[batch_start:batch_end]
            batch_images = [Image.fromarray(arr, mode="RGB") for arr in batch_arrays]
            scores_list = model.predict_batch(batch_images)
            all_scores.extend(scores_list)

    elapsed = time.time() - start_time
    feature_names = list(all_scores[0].keys()) if all_scores else []

    return (model_name, all_scores, feature_names, elapsed, device_used)


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _mps_available() -> bool:
    try:
        import torch
        return torch.backends.mps.is_available()
    except ImportError:
        return False


def _process_hdf5(
    hdf5_path: Path,
    dataset_name: str,
    models: list[str],
    output_path: Path,
    batch_size: int = 32,
    start_idx: int = 0,
    end_idx: int | None = None,
    device: str | None = None,
    quiet: bool = False,
    metadata=None,
    parallel: bool = False,
):
    """Process an HDF5 image brick with multiple models."""
    _reject_video_only(models, "an HDF5 image brick")
    import time

    import h5py
    import numpy as np
    import pandas as pd
    from PIL import Image
    from tqdm import tqdm

    # Get dataset info first
    with h5py.File(hdf5_path, "r") as f:
        dataset = f[dataset_name]
        n_total = dataset.shape[0]
        img_shape = dataset.shape[1:3]

        if end_idx is None:
            end_idx = n_total
        end_idx = min(end_idx, n_total)
        n_to_process = end_idx - start_idx

    # Set metadata input info
    if metadata:
        metadata.set_input_hdf5(hdf5_path, dataset_name, start_idx, end_idx)

    if not quiet:
        print(f"HDF5 file: {hdf5_path}")
        print(f"Dataset: {dataset_name}")
        print(f"Total images: {n_total:,} @ {img_shape[0]}x{img_shape[1]}")
        print(f"Processing: indices {start_idx:,} to {end_idx:,} ({n_to_process:,} images)")
        print(f"Output: {output_path}")
        print()

    if parallel and len(models) > 1:
        # Parallel execution: one process per model
        from concurrent.futures import ProcessPoolExecutor, as_completed

        if not quiet:
            print(f"Running {len(models)} models in parallel...")

        futures = {}
        with ProcessPoolExecutor(max_workers=len(models)) as executor:
            for model_name in models:
                future = executor.submit(
                    _process_single_model_hdf5,
                    model_name,
                    hdf5_path,
                    dataset_name,
                    start_idx,
                    end_idx,
                    batch_size,
                    device,
                    quiet,
                )
                futures[future] = model_name

            # Collect results
            results = {}
            for future in as_completed(futures):
                model_name = futures[future]
                try:
                    name, scores, feature_names, elapsed, device_used = future.result()
                    results[name] = (scores, feature_names, elapsed, device_used)
                    if not quiet:
                        rate = n_to_process / elapsed if elapsed > 0 else 0
                        print(f"[{name}] Completed in {elapsed:.1f}s ({rate:.1f} img/s)")
                except Exception as e:
                    raise InferenceError(model_name, str(e)) from e

        # Build result DataFrame
        all_results = {"image_idx": list(range(start_idx, end_idx))}
        for model_name in models:
            scores, feature_names, elapsed, device_used = results[model_name]

            if metadata and metadata.device is None:
                metadata.set_device(device_used)

            for feat_name in feature_names:
                all_results[feat_name] = [r[feat_name] for r in scores]

            if metadata:
                metadata.add_model(model_name, feature_names, elapsed)

        return pd.DataFrame(all_results)

    # Sequential execution (original behavior)
    all_results = {"image_idx": list(range(start_idx, end_idx))}

    with h5py.File(hdf5_path, "r") as f:
        dataset = f[dataset_name]

        for model_name in models:
            # Load model
            model_cls = _load_model_class(model_name)
            model = model_cls(device=device) if device else model_cls()

            if not quiet:
                print(f"Loading {model.name} on {model.device}...")
            try:
                model.load()
            except Exception as e:
                raise ModelLoadError(model_name, str(e)) from e

            # Track device for metadata
            if metadata and metadata.device is None:
                metadata.set_device(str(model.device))

            # Get feature dimensions by running on one image
            test_img = Image.fromarray(dataset[start_idx], mode="RGB")
            test_result = model.predict(test_img)
            feature_names = list(test_result.keys())
            n_features = len(feature_names)

            if not quiet:
                print(f"  Features: {n_features}")

            # Process in batches
            start_time = time.time()
            model_scores = []

            iterator = range(start_idx, end_idx, batch_size)
            if not quiet:
                n_batches = (end_idx - start_idx + batch_size - 1) // batch_size
                iterator = tqdm(iterator, desc=model_name, total=n_batches, unit="batch")

            for batch_start in iterator:
                batch_end = min(batch_start + batch_size, end_idx)

                # Load batch of images
                batch_arrays = dataset[batch_start:batch_end]
                batch_images = [Image.fromarray(arr, mode="RGB") for arr in batch_arrays]

                # Score batch
                try:
                    results = model.predict_batch(batch_images)
                except Exception as e:
                    raise InferenceError(model_name, str(e)) from e
                model_scores.extend(results)

            # Add to results dict
            for feat_name in feature_names:
                all_results[feat_name] = [r[feat_name] for r in model_scores]

            elapsed = time.time() - start_time
            if not quiet and n_to_process > 0:
                rate = n_to_process / elapsed
                print(f"  Completed: {n_to_process:,} images in {elapsed:.1f}s ({rate:.1f} img/s)")
                print()

            # Record model metadata
            if metadata:
                metadata.add_model(model_name, feature_names, elapsed)

            # Clean up GPU memory
            del model
            _clear_gpu_memory()

    return pd.DataFrame(all_results)


def _process_video(
    video_path: Path,
    models: list[str],
    frame_interval: float,
    save_frames: Path | None,
    batch_size: int,
    device: str | None,
    quiet: bool,
    metadata=None,
    parallel: bool = False,
    frame_format: str = "jpg",
    framing_table: Path | None = None,
):
    """Process a video file and return a DataFrame with time-based scores.

    Every frame first goes through the framing rule's stage 0
    (:func:`viz2psy.framing.stage0_for`): the bar box from ``framing_table``
    is cropped and the pixels are squared. Without a table nothing is
    cropped, the pixels are still squared, and the sidecar says so.
    """
    from viz2psy.framing import stage0_for
    from viz2psy.pipeline import score_images
    from viz2psy.video import (
        extract_frames,
        extract_frames_to_temp,
        estimate_memory_usage,
        get_available_memory,
        get_video_info,
    )

    video_info = get_video_info(video_path)
    stage0 = stage0_for(video_path, framing_table)
    if not quiet:
        print(f"Video: {video_path.name}")
        print(f"  Duration: {video_info['duration']:.1f}s, "
              f"Resolution: {video_info['width']}x{video_info['height']}, "
              f"FPS: {video_info['fps']:.1f}")
        c = stage0.crop
        print(f"  Stage 0: {'framing table' if framing_table else 'no framing table'}; "
              f"crop L{c['left']} R{c['right']} T{c['top']} B{c['bottom']}, "
              f"pixel aspect {stage0.sar:.4f} -> picture {stage0.active_wh[0]}x{stage0.active_wh[1]}")

    # Check memory usage
    estimated_mem = estimate_memory_usage(video_info, frame_interval)
    available_mem = get_available_memory()

    n_frames = int(video_info["duration"] / frame_interval) + 1
    if not quiet:
        print(f"  Frames to extract: {n_frames} (every {frame_interval}s)")
        print(f"  Estimated memory: {_format_bytes(estimated_mem)}")

    # Models always score the decoded frames. Saved frames (--save-frames) are
    # viewing copies in the requested format and are never read back for
    # scoring, because JPEG q85 moves some models' features to r ~ .95. When
    # frames must go to disk (parallel workers, or memory pressure), the
    # scoring copies are lossless PNG.
    parallel_run = parallel and len(models) > 1
    memory_tight = estimated_mem > available_mem * 0.8
    to_disk = parallel_run or memory_tight
    if save_frames and not quiet:
        print(f"  Saving {frame_format} frames for viewing to: {save_frames}")
    if memory_tight and not quiet:
        print(f"  Warning: Estimated memory ({_format_bytes(estimated_mem)}) "
              f"exceeds 80% of available ({_format_bytes(available_mem)})")
    if to_disk and not quiet:
        print("  Scoring from lossless PNG frames on disk"
              + (" (parallel workers)" if parallel_run else ""))

    if metadata:
        metadata.set_input_video(video_path, frame_interval, n_frames, save_frames,
                                 frame_format=frame_format,
                                 frame_cache="png" if to_disk else "memory",
                                 stage0=stage0.record())

    temp_dir = None
    if to_disk and save_frames and frame_format == "png":
        # The viewing copies are already lossless: score from them.
        frames = extract_frames(video_path, frame_interval=frame_interval,
                                save_dir=save_frames, quiet=quiet, frame_format="png",
                                stage0=stage0)
    elif to_disk:
        frames, temp_dir = extract_frames_to_temp(
            video_path, frame_interval=frame_interval, quiet=quiet,
            view_dir=save_frames, view_format=frame_format, stage0=stage0,
        )
    else:
        frames = extract_frames(video_path, frame_interval=frame_interval,
                                quiet=quiet, view_dir=save_frames,
                                view_format=frame_format, stage0=stage0)

    try:
        # Extract times and images/paths
        times = [t for t, _ in frames]
        images_or_paths = [img for _, img in frames]

        # Video-only models read the video directly, scored on the same
        # timestamp list so their rows align with the per-frame models'.
        motion_names = [m for m in models if m in VIDEO_ONLY_MODELS]
        models = [m for m in models if m not in VIDEO_ONLY_MODELS]
        video_results = {}  # name -> (scores, elapsed)
        for model_name in motion_names:
            import time as _time

            model_cls = _load_model_class(model_name)
            model = model_cls(device=device) if device else model_cls()
            if not quiet:
                print(f"Loading {model.name} model (video-only) ...")
            try:
                model.load()
            except Exception as e:
                raise ModelLoadError(model_name, str(e)) from e
            t0 = _time.time()
            try:
                scores = model.predict_video(video_path, times, quiet=quiet, stage0=stage0)
            except Exception as e:
                raise InferenceError(model_name, str(e)) from e
            video_results[model_name] = (scores, _time.time() - t0)

        def _merge_video_results(result_df):
            import pandas as pd

            for model_name, (scores, elapsed) in video_results.items():
                scores_df = pd.DataFrame(scores)
                for col in scores_df.columns:
                    result_df[col] = scores_df[col]
                if metadata:
                    metadata.add_model(model_name, list(scores_df.columns), elapsed)
            return result_df

        # Parallel execution with frames on disk
        if parallel_run:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            import pandas as pd

            frame_paths = list(images_or_paths)  # These are paths

            if not quiet:
                print(f"Running {len(models)} models in parallel...")

            futures = {}
            with ProcessPoolExecutor(max_workers=len(models)) as executor:
                for model_name in models:
                    future = executor.submit(
                        _process_single_model_video,
                        model_name,
                        frame_paths,
                        batch_size,
                        device,
                        quiet,
                    )
                    futures[future] = model_name

                # Collect results
                results = {}
                for future in as_completed(futures):
                    model_name = futures[future]
                    try:
                        name, scores, feature_names, elapsed, device_used = future.result()
                        results[name] = (scores, feature_names, elapsed, device_used)
                        if not quiet:
                            print(f"[{name}] Completed in {elapsed:.1f}s")
                    except Exception as e:
                        raise InferenceError(model_name, str(e)) from e

            # Build result DataFrame
            result_df = pd.DataFrame({"time": times})
            for model_name in models:
                scores, feature_names, elapsed, device_used = results[model_name]

                if metadata and metadata.device is None:
                    metadata.set_device(device_used)

                scores_df = pd.DataFrame(scores)
                for col in scores_df.columns:
                    result_df[col] = scores_df[col]

                if metadata:
                    metadata.add_model(model_name, feature_names, elapsed)

            return _merge_video_results(result_df)

        # Sequential execution (original behavior)
        # If we have paths (lossless PNG), load them as PIL images for scoring
        if to_disk:
            from viz2psy.utils import load_image
            images = [load_image(p) for p in images_or_paths]
        else:
            images = images_or_paths

        # Run each model
        import pandas as pd
        import time
        result_df = pd.DataFrame({"time": times})

        for model_name in models:
            model = _video_model(model_name, device)

            if not quiet:
                print(f"Loading {model.name} model on {model.device} ...")
            try:
                model.load()
            except Exception as e:
                raise ModelLoadError(model_name, str(e)) from e

            # Track device for metadata
            if metadata and metadata.device is None:
                metadata.set_device(str(model.device))

            # Score images in batches
            from tqdm import tqdm
            start_time = time.time()
            all_scores = []
            iterator = range(0, len(images), batch_size)
            if not quiet:
                iterator = tqdm(iterator, desc=model.name)

            for batch_start in iterator:
                batch = images[batch_start : batch_start + batch_size]
                try:
                    scores_list = model.predict_batch(batch)
                except Exception as e:
                    raise InferenceError(model_name, str(e)) from e
                all_scores.extend(scores_list)

            elapsed = time.time() - start_time

            # Add scores to result DataFrame
            scores_df = pd.DataFrame(all_scores)
            feature_names = list(scores_df.columns)
            for col in scores_df.columns:
                result_df[col] = scores_df[col]

            # Record model metadata
            if metadata:
                metadata.add_model(model_name, feature_names, elapsed)

        return _merge_video_results(result_df)

    finally:
        # Clean up temp directory if used
        if temp_dir is not None:
            temp_dir.cleanup()



def _process_video_set(
    video_paths: list[Path],
    stimulus_ids: list[str],
    models: list[str],
    frame_interval: float,
    batch_size: int,
    device: str | None,
    quiet: bool,
    metadata=None,
    framing_table: Path | None = None,
):
    """Score several videos in one call: each model is loaded once and run
    over every video in turn, so short clips do not pay a model load each.

    Each video goes through stage 0 exactly as :func:`_process_video` does
    (frames decoded, cropped to the table's box, pixels squared; lossless PNG
    only under memory pressure). Every video must be scored under one framing
    rule. Returns one frame with rows keyed (``stimulus_id``, ``time``), in
    input order. No viewing copies are written.
    """
    import time as _time

    import pandas as pd
    from tqdm import tqdm

    from viz2psy.framing import RULE_RECORD_KEYS, stage0_for
    from viz2psy.video import (
        estimate_memory_usage,
        extract_frames,
        extract_frames_to_temp,
        get_available_memory,
        get_video_info,
    )
    from viz2psy.utils import load_image

    # Stage 0 for every video first, so a video missing from the table fails
    # before any model loads.
    stage0s = [stage0_for(p, framing_table) for p in video_paths]
    rules = {tuple(s.record()[k] for k in RULE_RECORD_KEYS) for s in stage0s}
    if len(rules) != 1:
        raise VideoError(f"{len(video_paths)} videos", "the videos do not share one framing rule")
    available = get_available_memory()
    to_disk = [estimate_memory_usage(get_video_info(p), frame_interval) > available * 0.8
               for p in video_paths]
    if not quiet:
        print(f"Video set: {len(video_paths)} videos, frames every {frame_interval}s, "
              f"{'framing table' if framing_table else 'no framing table'}")

    def decode(i):
        """(times, images) for video i after stage 0, and a temp dir to clean up."""
        if to_disk[i]:
            frames, tmp = extract_frames_to_temp(video_paths[i], frame_interval=frame_interval,
                                                 quiet=True, stage0=stage0s[i])
            return [t for t, _ in frames], [load_image(f) for _, f in frames], tmp
        frames = extract_frames(video_paths[i], frame_interval=frame_interval, quiet=True,
                                stage0=stage0s[i])
        return [t for t, _ in frames], [f for _, f in frames], None

    times_by_video: list[list[float] | None] = [None] * len(video_paths)
    columns: dict[str, list] = {}
    for model_name in models:
        video_only = model_name in VIDEO_ONLY_MODELS
        if video_only:
            model_cls = _load_model_class(model_name)
            model = model_cls(device=device) if device else model_cls()
        else:
            model = _video_model(model_name, device)
        if not quiet:
            print(f"Loading {model.name} model on {model.device} ...")
        try:
            model.load()
        except Exception as e:
            raise ModelLoadError(model_name, str(e)) from e
        if metadata and metadata.device is None:
            metadata.set_device(str(model.device))

        t0 = _time.time()
        scores: list[dict] = []
        iterator = range(len(video_paths))
        if not quiet:
            iterator = tqdm(iterator, desc=model.name, unit="video")
        for i in iterator:
            times, images, tmp = decode(i)
            try:
                if times_by_video[i] is None:
                    times_by_video[i] = times
                elif times != times_by_video[i]:
                    raise VideoError(str(video_paths[i]),
                                     "decoded a different frame grid on a second pass")
                try:
                    if video_only:
                        scores.extend(model.predict_video(video_paths[i], times, quiet=True,
                                                          stage0=stage0s[i]))
                    else:
                        for b in range(0, len(images), batch_size):
                            scores.extend(model.predict_batch(images[b:b + batch_size]))
                except Exception as e:
                    raise InferenceError(model_name, f"{video_paths[i]}: {e}") from e
            finally:
                if tmp is not None:
                    tmp.cleanup()
        elapsed = _time.time() - t0

        scores_df = pd.DataFrame(scores)
        for col in scores_df.columns:
            columns[col] = scores_df[col].tolist()
        if metadata:
            metadata.add_model(model_name, list(scores_df.columns), elapsed)

    result_df = pd.DataFrame({
        "stimulus_id": [sid for sid, ts in zip(stimulus_ids, times_by_video) for _ in ts],
        "time": [t for ts in times_by_video for t in ts],
        **columns,
    })

    if metadata:
        videos = []
        for path, sid, s0, ts, disk in zip(video_paths, stimulus_ids, stage0s,
                                           times_by_video, to_disk):
            rec = s0.record()
            videos.append({"path": str(Path(path).resolve()), "stimulus_id": sid,
                           "n_frames": len(ts), "frame_cache": "png" if disk else "memory",
                           **{k: v for k, v in rec.items() if k not in RULE_RECORD_KEYS}})
        rule = stage0s[0].record()
        metadata.set_input_video_set(
            videos, frame_interval,
            {"frame_source": "raw decode", **{k: rule[k] for k in RULE_RECORD_KEYS}})
    return result_df


def _process_images(
    image_paths: list[Path],
    models: list[str],
    batch_size: int,
    device: str | None,
    quiet: bool,
    metadata=None,
    parallel: bool = False,
):
    """Process image files and return a DataFrame."""
    _reject_video_only(models, "still images")
    import time
    import pandas as pd
    from viz2psy.pipeline import score_images

    # Set metadata input info
    if metadata:
        metadata.set_input_images(image_paths)

    if parallel and len(models) > 1:
        # Parallel execution: one process per model
        from concurrent.futures import ProcessPoolExecutor, as_completed

        if not quiet:
            print(f"Running {len(models)} models in parallel...")

        futures = {}
        with ProcessPoolExecutor(max_workers=len(models)) as executor:
            for model_name in models:
                future = executor.submit(
                    _process_single_model_images,
                    model_name,
                    image_paths,
                    batch_size,
                    device,
                    quiet,
                )
                futures[future] = model_name

            # Collect results as they complete
            results = {}
            for future in as_completed(futures):
                model_name = futures[future]
                try:
                    name, scores, feature_names, elapsed, device_used = future.result()
                    results[name] = (scores, feature_names, elapsed, device_used)
                    if not quiet:
                        print(f"[{name}] Completed in {elapsed:.1f}s")
                except Exception as e:
                    raise InferenceError(model_name, str(e)) from e

        # Build result DataFrame using concat to avoid fragmentation
        dfs_to_concat = [pd.DataFrame({"filename": [p.name for p in image_paths]})]
        for model_name in models:
            scores, feature_names, elapsed, device_used = results[model_name]

            # Track device for metadata
            if metadata and metadata.device is None:
                metadata.set_device(device_used)

            # Collect scores DataFrame
            dfs_to_concat.append(pd.DataFrame(scores))

            # Record model metadata
            if metadata:
                metadata.add_model(model_name, feature_names, elapsed)

        return pd.concat(dfs_to_concat, axis=1)

    # Sequential execution (original behavior)
    result_df = None
    for model_name in models:
        model_cls = _load_model_class(model_name)
        model = model_cls(device=device) if device else model_cls()

        start_time = time.time()
        df = score_images(model, image_paths, batch_size=batch_size, quiet=quiet)
        elapsed = time.time() - start_time

        # Track device for metadata (after model.load() inside score_images)
        if metadata and metadata.device is None:
            metadata.set_device(str(model.device))

        # Extract feature names (all columns except filename)
        feature_names = [c for c in df.columns if c != "filename"]

        # Record model metadata
        if metadata:
            metadata.add_model(model_name, feature_names, elapsed)

        if result_df is None:
            result_df = df
        else:
            # Align by position: every model scores the same image_paths in
            # order. Not a merge on `filename` -- that is the basename, and
            # inputs sharing one (sub-01/x.png, sub-02/x.png) cross-joined.
            score_cols = [c for c in df.columns if c != "filename"]
            result_df = pd.concat([result_df, df[score_cols]], axis=1)

    return result_df


def _generate_visualizations(
    output_path: Path,
    result_df,
    metadata,
    input_type: str,
    video_path: Path | None = None,
    frames_dir: Path | None = None,
    hdf5_path: Path | None = None,
    hdf5_dataset: str | None = None,
    image_paths: list[Path] | None = None,
    quiet: bool = False,
):
    """Generate dashboard HTML file after processing."""
    import pandas as pd
    try:
        from viz2psy.viz.dashboard import create_dashboard
    except ImportError as e:
        # plotly is a core dependency; this covers an install that lacks it
        # anyway. Any other missing module is a real break.
        if not (getattr(e, "name", "") or "").startswith("plotly"):
            raise
        print(f"Note: dashboard skipped ({e}). Install plotly "
              "for it, or pass --no-viz.", file=sys.stderr)
        return
    from viz2psy.viz.sidecar import load_sidecar, UnifiedImageResolver

    sidecar = load_sidecar(output_path)

    # Create image resolver based on input type
    image_resolver = None
    try:
        resolver_kwargs = {
            "csv_path": output_path,
            "sidecar": sidecar,
        }
        if video_path:
            resolver_kwargs["video_path"] = video_path
        if frames_dir:
            resolver_kwargs["frames_dir"] = frames_dir
        if hdf5_path:
            resolver_kwargs["hdf5_path"] = hdf5_path
        if image_paths:
            # Use parent of first image as image_root
            resolver_kwargs["image_root"] = image_paths[0].parent

        image_resolver = UnifiedImageResolver(**resolver_kwargs)
    except Exception as e:
        if not quiet:
            print(f"Note: Could not set up image resolver for viz: {e}")

    # Generate dashboard (includes browsable viewer)
    dashboard_path = output_path.parent / f"{output_path.stem}_dashboard.html"
    try:
        html = create_dashboard(
            result_df,
            sidecar=sidecar,
            image_resolver=image_resolver,
            width=900,
            height=600,
            max_thumbnails=1000,
        )
        with open(dashboard_path, "w") as f:
            f.write(html)
        if not quiet:
            print(f"Dashboard saved to {dashboard_path}")
    except Exception as e:
        if not quiet:
            print(f"Note: Could not generate dashboard: {e}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "sidecar":
        from viz2psy.sidecar import main as sidecar_main

        sys.exit(sidecar_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "framing":
        from viz2psy.framing import main as framing_main

        sys.exit(framing_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "head":
        from viz2psy.head import main as head_main

        sys.exit(head_main(sys.argv[2:]))
    parser = argparse.ArgumentParser(
        description="Extract psychological/perceptual features from images, videos, or HDF5 bricks.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
               "  viz2psy resmem photo.jpg\n"
               "  viz2psy resmem clip images/*.png -o scores.csv\n"
               "  viz2psy --all images/*.png -o all_scores.csv\n"
               "  viz2psy resmem movie.mp4 --frame-interval 0.5 -o scores.csv\n"
               "  viz2psy resmem data.hdf5 --start 0 --end 1000 -o scores.csv\n"
               "  viz2psy --list-datasets data.hdf5\n"
               "  viz2psy --list-models",
    )
    parser.add_argument(
        "args",
        nargs="*",
        help="Model name(s) followed by image/video paths.",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Save results to this CSV (prints to stdout if omitted).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of images per forward pass (default: 32).",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        default=None,
        help="Device for inference (default: auto-detect). Use 'mps' for Apple Silicon GPU.",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output.",
    )
    parser.add_argument(
        "--stimulus-id",
        default=None,
        help=(
            "Constant stimulus_id value for the output rows (single-stimulus "
            "runs: video or HDF5). Default: filename stem per image, or the "
            "input file's stem for video/HDF5."
        ),
    )
    parser.add_argument(
        "--id-pattern",
        default=None,
        help=(
            "Per-row stimulus_id for HDF5 bricks, as a format string over the "
            "brick index: {idx} is the 0-based image_idx, {idx1} the 1-based "
            "one (e.g. 'ext-nsd-{idx1:06d}'). Overrides --stimulus-id for "
            "HDF5 input. For several videos in one call, a format string over "
            "each file's {stem} (e.g. 'ext-corpus-{stem}'; default: the stem). "
            "Ignored for images and a single video."
        ),
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all available models.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available models and exit.",
    )
    # Video-specific options
    parser.add_argument(
        "--frame-interval",
        type=float,
        default=0.5,
        help="Time between extracted frames in seconds (default: 0.5).",
    )
    parser.add_argument(
        "--save-frames",
        type=Path,
        default=None,
        help="Save viewing copies of the video frames to this directory. Default: auto "
             "(derives from output path). Models never score these copies.",
    )
    parser.add_argument(
        "--no-save-frames",
        action="store_true",
        help="Do not save video frames to disk. Frames will be extracted on-the-fly for visualization.",
    )
    parser.add_argument(
        "--frame-format",
        choices=["jpg", "png"],
        default="jpg",
        help="Image format for saved video frames (default: jpg). JPEG is ~7x smaller than PNG. "
             "Viewing copies only: models always score the decoded frames.",
    )
    parser.add_argument(
        "--framing-table",
        type=Path,
        default=None,
        help="A reviewed framing table (`viz2psy framing finalize`). Each video frame is cropped "
             "to the table's bar box and resized to square pixels before any model sees it; a "
             "video missing from the table is an error. Without it, pixels are still squared "
             "and nothing is cropped (recorded in the sidecar's input.framing).",
    )
    # HDF5-specific options
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default=None,
        help="HDF5 dataset name (auto-detected if not specified).",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start index for HDF5 processing (default: 0).",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="End index for HDF5 processing (default: all images).",
    )
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="List datasets in HDF5 file and exit.",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Skip generating HTML visualizations (dashboard and browse viewer).",
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Run multiple models in parallel (one process per model). Useful with --all.",
    )

    args = parser.parse_args()

    if args.list_models:
        list_models()
        sys.exit(0)

    # Parse positional arguments into models and inputs
    models, inputs = _parse_models_and_inputs(args.args)

    # Handle --list-datasets (needs at least one input file)
    if args.list_datasets:
        if not inputs:
            print("Error: No HDF5 file provided.", file=sys.stderr)
            sys.exit(1)
        if not is_hdf5_file(inputs[0]):
            print(f"Error: {inputs[0]} is not an HDF5 file.", file=sys.stderr)
            sys.exit(1)
        list_datasets(inputs[0])
        sys.exit(0)

    # Handle --all flag
    if args.all:
        if models:
            print("Error: Cannot specify both --all and model names.", file=sys.stderr)
            sys.exit(1)
        models = list(MODEL_REGISTRY.keys())

    if not models:
        parser.print_help()
        sys.exit(1)

    if not inputs:
        print("Error: No input files provided.", file=sys.stderr)
        sys.exit(1)

    # Validate model names
    invalid = [m for m in models if m not in MODEL_REGISTRY]
    if invalid:
        print(f"Error: Unknown model(s): {', '.join(invalid)}", file=sys.stderr)
        print(f"Available models: {', '.join(MODEL_REGISTRY.keys())}", file=sys.stderr)
        sys.exit(1)

    # Detect input type and route accordingly
    from viz2psy.video import is_video_file
    from viz2psy.metadata import MetadataBuilder

    # Initialize metadata builder (only save if output is specified; HDF5
    # input always writes, to a default path when -o is absent)
    writes_output = args.output or (len(inputs) == 1 and is_hdf5_file(inputs[0]))
    metadata = MetadataBuilder() if writes_output else None

    # Track input info for viz generation
    input_type = None
    video_path = None
    frames_dir = None
    hdf5_path = None
    hdf5_dataset = None
    image_paths = None

    try:
        if len(inputs) == 1 and is_hdf5_file(inputs[0]):
            # HDF5 processing
            if args.save_frames:
                print("Warning: --save-frames is only used with video input.", file=sys.stderr)
            if args.frame_interval != 0.5:
                print("Warning: --frame-interval is only used with video input.", file=sys.stderr)
            if args.framing_table:
                print("Warning: --framing-table is only used with video input.", file=sys.stderr)

            hdf5_path = inputs[0]
            if not hdf5_path.exists():
                print(f"Error: File not found: {hdf5_path}", file=sys.stderr)
                sys.exit(1)

            dataset_name = _find_image_dataset(hdf5_path, args.dataset)

            # Default output path for HDF5
            output_path = args.output
            if output_path is None:
                output_path = hdf5_path.with_name(hdf5_path.stem + "_scores.csv")

            input_type = "hdf5_brick"
            hdf5_path = inputs[0]
            hdf5_dataset = dataset_name

            result_df = _process_hdf5(
                hdf5_path=hdf5_path,
                dataset_name=dataset_name,
                models=models,
                output_path=output_path,
                batch_size=args.batch_size,
                start_idx=args.start,
                end_idx=args.end,
                device=args.device,
                quiet=args.quiet,
                metadata=metadata,
                parallel=args.parallel,
            )
            # Override output path for HDF5 (it has default)
            args.output = output_path

        elif len(inputs) == 1 and is_video_file(inputs[0]):
            # Video processing
            if args.dataset:
                print("Warning: --dataset is only used with HDF5 input.", file=sys.stderr)
            if args.start != 0 or args.end is not None:
                print("Warning: --start/--end are only used with HDF5 input.", file=sys.stderr)

            input_type = "video"
            video_path = inputs[0]

            # Determine save_frames directory
            # Default: save frames alongside output (unless --no-save-frames)
            save_frames_dir = args.save_frames
            if save_frames_dir is None and not args.no_save_frames:
                # Auto-derive from output path
                if args.output:
                    # e.g., output.csv -> output_frames/
                    save_frames_dir = args.output.parent / (args.output.stem + "_frames")
                else:
                    # e.g., video.mp4 -> video_frames/
                    save_frames_dir = inputs[0].parent / (inputs[0].stem + "_frames")

            frames_dir = save_frames_dir

            result_df = _process_video(
                video_path=video_path,
                models=models,
                frame_interval=args.frame_interval,
                save_frames=save_frames_dir,
                batch_size=args.batch_size,
                device=args.device,
                quiet=args.quiet,
                metadata=metadata,
                parallel=args.parallel,
                frame_format=args.frame_format,
                framing_table=args.framing_table,
            )
        elif len(inputs) > 1 and any(is_video_file(p) for p in inputs):
            # Several videos in one call: each model loaded once for all of them
            not_video = [str(p) for p in inputs if not is_video_file(p)]
            if not_video:
                print(f"Error: a call takes several videos or several images, not both; "
                      f"not a video: {', '.join(not_video[:3])}", file=sys.stderr)
                sys.exit(1)
            if args.save_frames:
                print("Error: --save-frames is not supported for several videos in one call; "
                      "score one video per call to keep viewing copies.", file=sys.stderr)
                sys.exit(1)
            if args.parallel:
                print("Error: --parallel is not supported for several videos in one call.",
                      file=sys.stderr)
                sys.exit(1)
            if args.stimulus_id is not None:
                print("Error: --stimulus-id gives every row one id; for several videos use "
                      "--id-pattern (e.g. 'ext-corpus-{stem}').", file=sys.stderr)
                sys.exit(1)
            for flag, used in (("--dataset", args.dataset),
                               ("--start/--end", args.start != 0 or args.end is not None)):
                if used:
                    print(f"Warning: {flag} is only used with HDF5 input.", file=sys.stderr)
            missing = [str(p) for p in inputs if not p.exists()]
            if missing:
                print(f"Error: File not found: {', '.join(missing[:3])}", file=sys.stderr)
                sys.exit(1)

            pattern = args.id_pattern or "{stem}"
            try:
                stimulus_ids = [pattern.format(stem=p.stem) for p in inputs]
            except (KeyError, IndexError) as e:
                print(f"Error: --id-pattern for videos takes {{stem}} only ({e}).", file=sys.stderr)
                sys.exit(1)
            dupes = sorted({s for s in stimulus_ids if stimulus_ids.count(s) > 1})
            if dupes:
                print(f"Error: two videos would share a stimulus_id: {', '.join(dupes[:3])}",
                      file=sys.stderr)
                sys.exit(1)

            input_type = "video_set"
            result_df = _process_video_set(
                video_paths=inputs,
                stimulus_ids=stimulus_ids,
                models=models,
                frame_interval=args.frame_interval,
                batch_size=args.batch_size,
                device=args.device,
                quiet=args.quiet,
                metadata=metadata,
                framing_table=args.framing_table,
            )
        else:
            # Image processing
            if args.save_frames or args.no_save_frames:
                print("Warning: --save-frames/--no-save-frames are only used with video input.", file=sys.stderr)
            if args.frame_format != "jpg":
                print("Warning: --frame-format is only used with video input.", file=sys.stderr)
            if args.frame_interval != 0.5:
                print("Warning: --frame-interval is only used with video input.", file=sys.stderr)
            if args.framing_table:
                print("Warning: --framing-table is only used with video input.", file=sys.stderr)
            if args.dataset:
                print("Warning: --dataset is only used with HDF5 input.", file=sys.stderr)
            if args.start != 0 or args.end is not None:
                print("Warning: --start/--end are only used with HDF5 input.", file=sys.stderr)

            input_type = "image_folder"
            image_paths = inputs

            result_df = _process_images(
                image_paths=image_paths,
                models=models,
                batch_size=args.batch_size,
                device=args.device,
                quiet=args.quiet,
                metadata=metadata,
                parallel=args.parallel,
            )

        # Canonical stimulus identity (Contract B convention §4.1):
        # filename stem per image row; the input file's stem for video/HDF5
        # (where `time` / `image_idx` disambiguates rows).
        if "stimulus_id" not in result_df.columns:
            if args.id_pattern is not None and "image_idx" in result_df.columns:
                # One brick, many stimuli: a corpus-namespaced id per row
                # (Contract B: ids must be the corpus's own, never the file's).
                sid = [
                    args.id_pattern.format(idx=int(i), idx1=int(i) + 1)
                    for i in result_df["image_idx"]
                ]
            elif args.stimulus_id is not None:
                sid = args.stimulus_id
            elif "filename" in result_df.columns:
                sid = [Path(str(f)).stem for f in result_df["filename"]]
            else:
                source = video_path or hdf5_path
                sid = source.stem if source is not None else None
            if sid is not None:
                result_df.insert(0, "stimulus_id", sid)

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            result_df.to_csv(args.output, index=False)

            # Save metadata sidecar
            metadata.set_output(args.output, len(result_df), len(result_df.columns))
            meta_path = metadata.save(args.output)

            if not args.quiet:
                print(f"Saved {len(result_df)} rows to {args.output}")
                print(f"Metadata saved to {meta_path}")

            # Generate visualizations (unless --no-viz)
            if not args.no_viz and input_type == "video_set":
                if not args.quiet:
                    print("Note: no dashboard for several videos in one call.")
            elif not args.no_viz:
                if not args.quiet:
                    print()
                _generate_visualizations(
                    output_path=args.output,
                    result_df=result_df,
                    metadata=metadata,
                    input_type=input_type,
                    video_path=video_path,
                    frames_dir=frames_dir,
                    hdf5_path=hdf5_path,
                    hdf5_dataset=hdf5_dataset,
                    image_paths=image_paths,
                    quiet=args.quiet,
                )
        else:
            print(result_df.to_string(index=False))

    except DeviceError as e:
        print(f"Error: {e}", file=sys.stderr)
        print(f"Available devices: cpu"
              + (", cuda" if _cuda_available() else "")
              + (", mps" if _mps_available() else ""),
              file=sys.stderr)
        sys.exit(1)
    except ImageLoadError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except VideoError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except ModelLoadError as e:
        print(f"Error: {e}", file=sys.stderr)
        print("Check your internet connection and available disk space.", file=sys.stderr)
        sys.exit(1)
    except InferenceError as e:
        print(f"Error: {e}", file=sys.stderr)
        print("Try reducing --batch-size or using --device cpu.", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    except OSError as e:
        print(f"Error writing output: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
