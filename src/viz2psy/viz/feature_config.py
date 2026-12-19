"""Feature-to-visualization mapping configuration.

Defines which visualization types are appropriate for each model's output,
enabling smart defaults in the CLI and automatic visualization suggestions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class FeatureConfig:
    """Configuration for a model's feature visualization options."""

    # Model name (matches MODEL_REGISTRY key)
    name: str

    # Human-readable description
    description: str

    # Feature type classification
    feature_type: Literal["scalar", "named_distribution", "embedding", "spatial"]

    # Number of output dimensions
    n_dims: int

    # Visualization appropriateness
    timeseries: bool = False
    mds_clustering: bool = False
    trajectories: bool = False

    # Special handling options
    timeseries_mode: Literal["all", "top_k", "aggregate", "none"] = "none"
    top_k: int = 5  # For top_k mode

    # Column patterns for matching
    column_patterns: list[str] = field(default_factory=list)

    # Scalar feature names (for models with named outputs)
    scalar_features: list[str] = field(default_factory=list)


# Feature configurations for all viz2psy models
FEATURE_CONFIGS: dict[str, FeatureConfig] = {
    "resmem": FeatureConfig(
        name="resmem",
        description="Image memorability (0-1)",
        feature_type="scalar",
        n_dims=1,
        timeseries=True,
        mds_clustering=False,
        trajectories=False,
        timeseries_mode="all",
        column_patterns=["resmem_memorability"],
        scalar_features=["resmem_memorability"],
    ),
    "aesthetics": FeatureConfig(
        name="aesthetics",
        description="Aesthetic quality score (1-10)",
        feature_type="scalar",
        n_dims=1,
        timeseries=True,
        mds_clustering=False,
        trajectories=False,
        timeseries_mode="all",
        column_patterns=["aesthetics_score"],
        scalar_features=["aesthetics_score"],
    ),
    "emonet": FeatureConfig(
        name="emonet",
        description="20 emotion category probabilities",
        feature_type="named_distribution",
        n_dims=20,
        timeseries=True,
        mds_clustering=True,
        trajectories=True,
        timeseries_mode="top_k",
        top_k=5,
        # Emonet columns carry the emonet_ prefix
        column_patterns=["emonet_*"],
        scalar_features=[
            "emonet_adoration", "emonet_aesthetic_appreciation",
            "emonet_amusement", "emonet_anxiety", "emonet_awe",
            "emonet_boredom", "emonet_confusion", "emonet_craving",
            "emonet_disgust", "emonet_empathic_pain", "emonet_entrancement",
            "emonet_excitement", "emonet_fear", "emonet_horror",
            "emonet_interest", "emonet_joy", "emonet_romance",
            "emonet_sadness", "emonet_sexual_desire", "emonet_surprise",
        ],
    ),
    "llstat": FeatureConfig(
        name="llstat",
        description="17 low-level image statistics",
        feature_type="named_distribution",
        n_dims=17,
        timeseries=True,
        mds_clustering=True,
        trajectories=True,
        timeseries_mode="all",
        # llstat columns carry the llstat_ prefix
        column_patterns=["llstat_*"],
        scalar_features=[
            "llstat_luminance_mean", "llstat_luminance_std",
            "llstat_rms_contrast",
            "llstat_r_mean", "llstat_r_std", "llstat_g_mean", "llstat_g_std",
            "llstat_b_mean", "llstat_b_std",
            "llstat_lab_l_mean", "llstat_lab_a_mean", "llstat_lab_b_mean",
            "llstat_saturation_mean",
            "llstat_hf_energy", "llstat_lf_energy",
            "llstat_edge_density",
            "llstat_colorfulness",
        ],
    ),
    "places": FeatureConfig(
        name="places",
        description="365 scene + 102 attribute probabilities",
        feature_type="named_distribution",
        n_dims=467,
        timeseries=True,
        mds_clustering=True,
        trajectories=True,
        timeseries_mode="top_k",
        top_k=5,
        column_patterns=["places_*", "sunattr_*"],
        scalar_features=[],  # Too many to list, use patterns
    ),
    "yolo": FeatureConfig(
        name="yolo",
        description="80 object counts + 5 summary statistics",
        feature_type="named_distribution",
        n_dims=85,
        timeseries=True,
        mds_clustering=True,
        trajectories=True,
        timeseries_mode="top_k",
        top_k=10,
        # yolo_ prefix for object classes and summary stats
        column_patterns=["yolo_*"],
        scalar_features=[
            "yolo_object_count", "yolo_category_count", "yolo_object_coverage",
            "yolo_largest_object_ratio", "yolo_mean_confidence",
        ],
    ),
    "clip": FeatureConfig(
        name="clip",
        description="512-dim CLIP ViT-B-32 embeddings",
        feature_type="embedding",
        n_dims=512,
        timeseries=False,
        mds_clustering=True,
        trajectories=True,
        timeseries_mode="none",
        column_patterns=["clip_*"],
        scalar_features=[],
    ),
    "gist": FeatureConfig(
        name="gist",
        description="512-dim Gabor spatial envelope features",
        feature_type="embedding",
        n_dims=512,
        timeseries=False,
        mds_clustering=True,
        trajectories=True,
        timeseries_mode="none",
        column_patterns=["gist_*"],
        scalar_features=[],
    ),
    "dinov2": FeatureConfig(
        name="dinov2",
        description="768-dim DINOv2 ViT-B/14 embeddings",
        feature_type="embedding",
        n_dims=768,
        timeseries=False,
        mds_clustering=True,
        trajectories=True,
        timeseries_mode="none",
        column_patterns=["dinov2_*"],
        scalar_features=[],
    ),
    "vitl14": FeatureConfig(
        name="vitl14",
        description="768-dim CLIP ViT-L-14 (OpenAI) embeddings",
        feature_type="embedding",
        n_dims=768,
        timeseries=False,
        mds_clustering=True,
        trajectories=True,
        timeseries_mode="none",
        column_patterns=["vitl14_*"],
        scalar_features=[],
    ),
    "saliency": FeatureConfig(
        name="saliency",
        description="576-dim fixation density grid (24x24)",
        feature_type="spatial",
        n_dims=576,
        timeseries=True,  # Via aggregates
        mds_clustering=True,
        trajectories=True,
        timeseries_mode="aggregate",
        column_patterns=["saliency_*"],
        scalar_features=[],  # aggregates are computed: dashboard._saliency_summary
    ),
    "ebind": FeatureConfig(
        name="ebind",
        description="1024-dim EBind cross-modal embeddings",
        feature_type="embedding",
        n_dims=1024,
        mds_clustering=True,
        trajectories=True,
        column_patterns=["ebind_*"],
    ),
    "experiential": FeatureConfig(
        name="experiential",
        description="Experiential attributes of the depicted object (0-6)",
        feature_type="named_distribution",
        n_dims=65,  # up to 65: the attributes the weights hold
        timeseries=True,
        mds_clustering=True,
        trajectories=True,
        timeseries_mode="top_k",
        top_k=5,
        column_patterns=["experiential_*"],
    ),
    "context_affect": FeatureConfig(
        name="context_affect",
        description="Valence and arousal read from context",
        feature_type="scalar",
        n_dims=2,
        timeseries=True,
        timeseries_mode="all",
        column_patterns=["context_affect_*"],
        scalar_features=["context_affect_valence", "context_affect_arousal"],
    ),
    "depth": FeatureConfig(
        name="depth",
        description="6 scene-layout statistics from monocular depth",
        feature_type="named_distribution",
        n_dims=6,
        timeseries=True,
        mds_clustering=True,
        trajectories=True,
        timeseries_mode="all",
        column_patterns=["depth_*"],
        scalar_features=[
            "depth_fg_fraction", "depth_openness", "depth_iqr", "depth_skew",
            "depth_edge_density", "depth_center_near",
        ],
    ),
    "oasis": FeatureConfig(
        name="oasis",
        description="Mean viewer valence and arousal (1-7)",
        feature_type="scalar",
        n_dims=2,
        timeseries=True,
        timeseries_mode="all",
        column_patterns=["oasis_*"],
        scalar_features=["oasis_valence", "oasis_arousal"],
    ),
    "vjepa2": FeatureConfig(
        name="vjepa2",
        description="1024-dim V-JEPA 2 video embeddings",
        feature_type="embedding",
        n_dims=1024,
        mds_clustering=True,
        trajectories=True,
        column_patterns=["vjepa2_*"],
    ),
    "moten": FeatureConfig(
        name="moten",
        description="83 motion energies (direction x spatial x temporal frequency)",
        feature_type="embedding",
        n_dims=83,
        mds_clustering=True,
        trajectories=True,
        column_patterns=["moten_*"],
    ),
    # No projection, as for faces: most columns are missing without a pair.
    "pose": FeatureConfig(
        name="pose",
        description="8 statistics of people's position, facing and pair arrangement",
        feature_type="scalar",
        n_dims=8,
        timeseries=True,
        timeseries_mode="all",
        column_patterns=["pose_*"],
        scalar_features=[
            "pose_count", "pose_body_visible", "pose_nearest_distance", "pose_facing_camera",
            "pose_pair_distance", "pose_pair_depth_gap", "pose_pair_facing", "pose_facing_max",
        ],
    ),
    # No projection: the distances are missing on images with no face (or
    # only one), so most rows would sit at imputed values.
    "faces": FeatureConfig(
        name="faces",
        description="5 face count, size and layout statistics",
        feature_type="scalar",
        n_dims=5,
        timeseries=True,
        timeseries_mode="all",
        column_patterns=["faces_*"],
        scalar_features=[
            "faces_count", "faces_total_area", "faces_max_area",
            "faces_center_dist", "faces_mutual_dist",
        ],
    ),
    # No projection, for the same reason as faces: position, letter share and
    # score are missing on pictures with no text.
    "scenetext": FeatureConfig(
        name="scenetext",
        description="7 scene-text amount, size, position and content statistics",
        feature_type="scalar",
        n_dims=7,
        timeseries=True,
        timeseries_mode="all",
        column_patterns=["scenetext_*"],
        scalar_features=[
            "scenetext_count", "scenetext_total_area", "scenetext_max_area",
            "scenetext_center_dist", "scenetext_char_count",
            "scenetext_letter_fraction", "scenetext_mean_conf",
        ],
    ),
}

#: Columns that are one dimension of something larger, not a score to read by
#: itself: they stay out of the image viewer's "Scores" panel.
NOT_SCORES = (
    "clip_", "gist_", "dinov2_", "vitl14_", "vgg19_", "ebind_", "vjepa2_", "moten_",
    "saliency_", "places_", "sunattr_", "yolo_",
)


def get_timeseries_features(df_columns: list[str]) -> list[str]:
    """Get columns appropriate for timeseries visualization.

    Returns scalar features and top-k candidates from named distributions.
    Excludes high-dimensional embeddings.
    """
    timeseries_cols = []

    for config in FEATURE_CONFIGS.values():
        if not config.timeseries:
            continue

        if config.timeseries_mode == "all":
            # Include all matching columns
            for pattern in config.column_patterns:
                import fnmatch
                for col in df_columns:
                    if fnmatch.fnmatch(col, pattern) and col not in timeseries_cols:
                        timeseries_cols.append(col)

        elif config.timeseries_mode == "top_k":
            # Include named scalars if present
            for feat in config.scalar_features:
                if feat in df_columns and feat not in timeseries_cols:
                    timeseries_cols.append(feat)

    return timeseries_cols


def get_mds_features(df_columns: list[str]) -> dict[str, list[str]]:
    """Get column groups appropriate for MDS/clustering visualization.

    Returns dict mapping model name to list of columns.
    """
    mds_groups = {}

    for config in FEATURE_CONFIGS.values():
        if not config.mds_clustering:
            continue

        matching_cols = []
        for pattern in config.column_patterns:
            import fnmatch
            for col in df_columns:
                if fnmatch.fnmatch(col, pattern):
                    matching_cols.append(col)

        if len(matching_cols) >= 2:  # Need at least 2 dims for MDS
            mds_groups[config.name] = matching_cols

    return mds_groups


def get_trajectory_features(df_columns: list[str]) -> dict[str, list[str]]:
    """Get column groups appropriate for trajectory/animation visualization.

    Returns dict mapping model name to list of columns.
    Best for temporal/sequential data.
    """
    traj_groups = {}

    for config in FEATURE_CONFIGS.values():
        if not config.trajectories:
            continue

        matching_cols = []
        for pattern in config.column_patterns:
            import fnmatch
            for col in df_columns:
                if fnmatch.fnmatch(col, pattern):
                    matching_cols.append(col)

        if len(matching_cols) >= 2:
            traj_groups[config.name] = matching_cols

    return traj_groups


def detect_models_in_dataframe(df_columns: list[str]) -> list[str]:
    """Detect which viz2psy models produced columns in a DataFrame."""
    detected = []

    for config in FEATURE_CONFIGS.values():
        for pattern in config.column_patterns:
            import fnmatch
            for col in df_columns:
                if fnmatch.fnmatch(col, pattern):
                    if config.name not in detected:
                        detected.append(config.name)
                    break

    return detected


def get_visualization_recommendations(df_columns: list[str]) -> dict:
    """Get visualization recommendations for a DataFrame.

    Returns a dict with recommended visualizations and the features to use.
    """
    detected_models = detect_models_in_dataframe(df_columns)
    timeseries_features = get_timeseries_features(df_columns)
    mds_groups = get_mds_features(df_columns)
    trajectory_groups = get_trajectory_features(df_columns)

    recommendations = {
        "detected_models": detected_models,
        "timeseries": {
            "available": len(timeseries_features) > 0,
            "features": timeseries_features,
            "description": "Scalar features over time/sequence",
        },
        "mds_clustering": {
            "available": len(mds_groups) > 0,
            "groups": mds_groups,
            "description": "2D projection to visualize similarity structure",
        },
        "trajectories": {
            "available": len(trajectory_groups) > 0,
            "groups": trajectory_groups,
            "description": "Animated state-space evolution (requires sequential data)",
        },
    }

    return recommendations


# Summary table for documentation/CLI help
VISUALIZATION_MATRIX = """
Model        | Timeseries | MDS/Cluster | Trajectories | Notes
-------------|------------|-------------|--------------|-------------------------------
resmem       | Yes        | No          | No           | Single scalar (resmem_memorability)
aesthetics   | Yes        | No          | No           | Single scalar (1-10)
emonet       | Top-5      | Yes         | Yes          | 20 emotions, emotional state evolution
llstat       | Yes        | Yes         | Yes          | 17 interpretable visual stats
places       | Top-5      | Yes         | Yes          | 467 scene/attribute probs
yolo         | Top-10     | Yes         | Yes          | Object counts + summary stats
clip         | No         | Yes         | Yes          | 512-dim semantic embeddings
gist         | No         | Yes         | Yes          | 512-dim spatial frequency
dinov2       | No         | Yes         | Yes          | 768-dim visual semantics
saliency     | Aggregate  | Yes         | Yes          | 576-dim attention grid (centre x, y and spread over time)
vitl14       | No         | Yes         | Yes          | 768-dim visual semantics
ebind        | No         | Yes         | Yes          | 1024-dim cross-modal embeddings
experiential | Top-5      | Yes         | Yes          | Binder attributes, 0-6
context_affect | Yes      | No          | No           | Valence, arousal
depth        | Yes        | Yes         | Yes          | 6 scene-layout stats
faces        | Yes        | No          | No           | Count, size, layout (NaN without faces)
oasis        | Yes        | No          | No           | Viewer valence, arousal (1-7)
vjepa2       | No         | Yes         | Yes          | 1024-dim video embeddings
moten        | No         | Yes         | Yes          | 83 motion energies
pose         | Yes        | No          | No           | People in depth, facing (NaN without people)
"""
