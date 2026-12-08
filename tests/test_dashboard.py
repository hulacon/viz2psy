"""Dashboard projection panels: degrade on bad data, never on a broken call."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("plotly")
pytest.importorskip("sklearn")

from viz2psy.viz import dashboard


@pytest.fixture
def emonet_df():
    rng = np.random.default_rng(0)
    cols = [f"emonet_e{i:02d}" for i in range(5)]
    return pd.DataFrame(rng.random((10, 5)), columns=cols)


PANELS = [
    lambda df: dashboard._create_cluster_trace(df, "emonet", np.arange(len(df))),
    lambda df: dashboard._create_trajectory_trace(df, "emonet", np.arange(len(df))),
    lambda df: dashboard._create_trajectory_animated(df, "emonet", np.arange(len(df))),
]


@pytest.mark.parametrize("panel", PANELS)
def test_broken_projection_call_is_not_swallowed(monkeypatch, emonet_df, panel):
    # The sklearn MDS kwarg rename surfaces as a TypeError. `except Exception`
    # turned that into a warning plus an empty panel: a broken dashboard that
    # looks like a model without enough data.
    def broken(*a, **k):
        raise TypeError("__init__() got an unexpected keyword argument 'metric'")

    monkeypatch.setattr(dashboard, "compute_projection", broken)
    with pytest.raises(TypeError):
        panel(emonet_df)


@pytest.mark.parametrize("panel", PANELS)
def test_insufficient_data_still_degrades(emonet_df, panel):
    # compute_projection raises ValueError for < 3 rows; that panel is skipped.
    with pytest.warns(UserWarning, match="failed"):
        result = panel(emonet_df.head(2))
    assert not result[0]


@pytest.fixture
def all_models_df():
    rng = np.random.default_rng(0)
    n = 12
    cols = {"filename": [f"img{i:02d}.png" for i in range(n)]}
    for m in ("resmem_memorability", "context_affect_valence", "context_affect_arousal",
              "depth_iqr", "depth_openness", "faces_count", "experiential_vision",
              "experiential_sound", *(f"ebind_{i:04d}" for i in range(6)),
              *(f"vitl14_{i:03d}" for i in range(6)), "vgg19_conv1_1_0000",
              *(f"saliency_{x:02d}_{y:02d}" for y in range(4) for x in range(4))):
        cols[m] = rng.random(n)
    return pd.DataFrame(cols)


def test_every_scored_model_is_in_the_menu(all_models_df):
    models = dashboard.detect_models_in_dataframe(list(all_models_df.columns))
    assert {"ebind", "experiential", "context_affect", "depth", "faces"} <= set(models)
    html = dashboard.create_dashboard(all_models_df)
    for m in models:
        assert f'value="{m}"' in html


def test_scores_panel_holds_scores_not_embedding_dimensions(all_models_df):
    from viz2psy.viz.interactive import single_image

    row = all_models_df.iloc[0]
    available = single_image._get_available_features(row)
    scores = single_image._extract_panel_data(row, "scalars", available)["labels"]
    assert sorted(scores) == ["context_affect_arousal", "context_affect_valence",
                              "depth_iqr", "depth_openness", "faces_count",
                              "resmem_memorability"]
    exp = single_image._extract_panel_data(row, "experiential", available)
    assert set(exp["labels"]) == {"vision", "sound"}
    assert exp["values"] == sorted(exp["values"], reverse=True)


def test_saliency_over_time_is_centre_and_spread():
    cols = [f"saliency_{x:02d}_{y:02d}" for y in range(4) for x in range(4)]
    df = pd.DataFrame(0.0, index=range(3), columns=cols)
    df.loc[0, "saliency_03_00"] = 1.0                      # top right
    df.loc[1, ["saliency_00_03", "saliency_03_03"]] = 0.5  # the bottom corners
    df.loc[2] = 1 / 16                                     # uniform
    raw, rolling = dashboard._create_timeseries_trace(df, "saliency", np.arange(3), "Index")
    assert len(raw) == len(rolling) == 3
    got = {t.name: np.asarray(t.y) for t in raw}
    np.testing.assert_allclose(got["saliency_center_x"], [0.875, 0.5, 0.5])
    np.testing.assert_allclose(got["saliency_center_y"], [0.125, 0.875, 0.5])
    np.testing.assert_allclose(got["saliency_spread"], [0, 0.375, np.sqrt(2 * 0.078125)],
                               atol=1e-7)


def test_page_numbers_are_shortened():
    got = dashboard._numpy_to_python({"y": np.array([[1 / 3]]), "n": np.int64(3), "t": 1234.25})
    assert got == {"y": [[0.3333333]], "n": 3, "t": 1234.25}


def test_image_viewer_opens_on_the_clicked_row(all_models_df):
    import base64
    import re

    class NoImages:
        detected_input_type = None

        def resolve(self, df, idx):
            return None

    html = dashboard.create_dashboard(all_models_df, image_resolver=NoImages())
    # the opening row is written into the window, not sent to it on a timer
    assert r"<head><script>window.startFrame = ${rowIdx};<\/script>" in html
    viewer = base64.b64decode(re.search(r'browsableViewerB64 = "([^"]+)"', html)[1]).decode()
    assert viewer.count("<head>") == 1
    assert "jumpToFrame(wantedFrame)" in viewer
    assert "Plotly.animate('" not in viewer      # plotly's autoplay call


def test_llstat_ranges_fit_what_the_model_emits():
    from PIL import Image

    from viz2psy.models.llstat import LLStatModel
    from viz2psy.viz.interactive.single_image import FEATURE_RANGES

    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))
    model = LLStatModel()
    model.load()
    for name, value in model.predict(img).items():
        if name.endswith("_mean") and "lab" not in name and "saturation" not in name:
            lo, hi = FEATURE_RANGES[name]
            assert 0.3 < (value - lo) / (hi - lo) < 0.7, name
