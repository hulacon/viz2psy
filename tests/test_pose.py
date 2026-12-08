"""Pose geometry on bodies projected from known positions and directions, offline."""

import numpy as np
import pytest
from PIL import Image

from viz2psy.models import pose as mod

W, H = 1280, 720


def person(x, z, toward, eye=0.0, hide=()):
    """COCO keypoints of a body at ground position (x, z) facing the unit (x, z) direction ``toward``."""
    f = np.array(toward, float) / np.hypot(*toward)
    left = np.array([-f[1], f[0]])  # facing the camera (0, -1), the left hand is at +x
    kp = np.zeros((17, 3))
    for joint, (a, down, forward) in zip(mod.UPPER, mod.BODY):
        gx, gz = np.array([x, z]) + a * left + forward * f
        kp[joint] = [W / 2 + mod.FOCAL * H * gx / gz, H / 2 + mod.FOCAL * H * (eye + down) / gz, 0.9]
    kp[list(hide), 2] = 0.0
    return kp


def depth_for(people):
    """Depth map holding each person's z in their column band."""
    d = np.full((H // 4, W // 4), 10.0)
    for kp, z in people:
        u = kp[list(mod.UPPER), 0] / 4
        d[:, max(int(u.min()) - 2, 0):int(u.max()) + 3] = z
    return d


def score(*people):
    kps = [person(x, z, f) for x, z, f in people]
    return mod.pose_stats(len(kps), kps, depth_for([(k, p[1]) for k, p in zip(kps, people)]), W, H)


@pytest.mark.parametrize("angle", range(0, 360, 30))
def test_facing_recovers_the_direction(angle):
    th = np.deg2rad(angle)
    want = np.array([np.sin(th), -np.cos(th)])
    assert mod.facing(person(0.0, 4.0, want)) @ want > np.cos(np.deg2rad(12))


def test_face_to_face_and_back_to_back():
    facing = score((-0.6, 3.0, (1, 0)), (0.6, 3.0, (-1, 0)))
    backs = score((-0.6, 3.0, (-1, 0)), (0.6, 3.0, (1, 0)))
    assert facing["pose_pair_facing"] > 0.9 and facing["pose_facing_max"] > 0.9
    assert backs["pose_pair_facing"] < -0.9 and backs["pose_facing_max"] < -0.9
    for row in (facing, backs):
        assert row["pose_pair_distance"] == pytest.approx(1.2, rel=0.1)
        assert row["pose_pair_depth_gap"] == pytest.approx(0.0, abs=0.05)


def test_depth_separates_people_who_are_adjacent_in_the_picture():
    row = score((-0.4, 3.0, (0, -1)), (0.8, 6.0, (0, -1)))
    assert row["pose_pair_depth_gap"] == pytest.approx(3.0, rel=0.05)
    assert row["pose_pair_distance"] == pytest.approx(np.hypot(1.2, 3.0), rel=0.05)
    assert row["pose_nearest_distance"] == pytest.approx(np.hypot(0.4, 3.0), rel=0.05)


def test_facing_camera_holds_away_from_the_picture_centre():
    for x in (-1.5, 0.0, 1.5):
        assert score((x, 3.0, (-x, -3.0)))["pose_facing_camera"] > 0.95
        assert score((x, 3.0, (x, 3.0)))["pose_facing_camera"] < -0.95


def test_one_member_looking_away_is_not_mutual():
    row = score((-0.6, 3.0, (1, 0)), (0.6, 3.0, (1, 0)))
    assert abs(row["pose_pair_facing"]) < 0.1 and row["pose_facing_max"] < -0.9


def test_values_do_not_depend_on_resolution():
    people = [(-0.6, 3.0, (1, 0)), (0.6, 3.5, (-1, 0))]
    kps = [person(*p) for p in people]
    depth = depth_for([(k, p[1]) for k, p in zip(kps, people)])
    small = [k * [0.5, 0.5, 1] for k in kps]
    a, b = mod.pose_stats(2, kps, depth, W, H), mod.pose_stats(2, small, depth, W // 2, H // 2)
    assert list(a.values()) == pytest.approx(list(b.values()), rel=1e-6)


def nans(row):
    return {k for k, v in row.items() if np.isnan(v)}


def test_nulls_are_the_declared_ones():
    nobody = mod.pose_stats(0, [], [], W, H)
    assert nobody["pose_count"] == 0.0 and nans(nobody) == set(mod.PoseModel.nulls)
    pairs = {"pose_pair_distance", "pose_pair_depth_gap", "pose_pair_facing", "pose_facing_max"}
    assert nans(score((0.0, 3.0, (0, -1)))) == pairs
    assert nans(score((-0.6, 3.0, (1, 0)), (0.6, 3.0, (-1, 0)))) == set()
    headless = [person(x, 3.0, (0, -1), hide=mod.HEAD) for x in (-0.6, 0.6)]
    row = mod.pose_stats(2, headless, np.full((90, 160), 3.0), W, H)
    assert nans(row) == {"pose_facing_camera", "pose_pair_facing", "pose_facing_max"}
    unseen = np.zeros((1, 17, 3))
    assert nans(mod.pose_stats(1, unseen, np.ones((9, 16)), W, H)) == set(mod.PoseModel.nulls) - {"pose_body_visible"}


def test_select_people_drops_small_and_duplicate_boxes():
    big, dup, other, tiny = [0, 0, 300, 700], [5, 5, 300, 700], [600, 100, 800, 700], [900, 0, 950, 50]
    out = mod.select_people(np.array([tiny, other, dup, big], float), W, H)
    assert out.tolist() == [big, other]
    assert mod.select_people(np.empty((0, 4)), W, H).shape == (0, 4)


def test_batch_rows_stay_with_their_images(monkeypatch):
    m = mod.PoseModel(device="cpu")
    boxes = [np.empty((0, 4)), np.array([[0, 0, 100, 700.0]] * 2), np.empty((0, 4)), np.array([[0, 0, 100, 700.0]])]
    monkeypatch.setattr(m, "detect", lambda ims: boxes)
    monkeypatch.setattr(m, "keypoints", lambda ims, b: [np.stack([person(i - 0.5, 3.0, (0, -1)) for i in range(len(x))])
                                                        for x in b])
    monkeypatch.setattr(m, "depth", lambda ims: [np.full((90, 160), 3.0) for _ in ims])
    rows = m.predict_batch([Image.new("RGB", (W, H))] * 4)
    assert [r["pose_count"] for r in rows] == [0, 2, 0, 1]
    assert [np.isnan(r["pose_pair_distance"]) for r in rows] == [True, False, True, True]


@pytest.mark.heavy
def test_real_networks_on_an_empty_picture():
    m = mod.PoseModel(device="cpu")
    m.load()
    assert m.predict(Image.new("RGB", (320, 240), "grey"))["pose_count"] == 0.0
    kp = m.keypoints([Image.new("RGB", (320, 240))], [np.array([[0, 0, 100, 200.0], [50, 0, 200, 220]])])
    assert kp[0].shape == (2, 17, 3)
    assert 0 < m.depth([Image.new("RGB", (320, 240))])[0].max() <= 20
