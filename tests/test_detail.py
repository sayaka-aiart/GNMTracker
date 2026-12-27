"""Deterministic v0.2 checks with synthetic head-space landmarks. No device I/O."""

import json

import cv2
import numpy as np
import pytest

from src.calibration import GAZE, Calibrator, Profile, gaze_channels
from src.detail import (
    BLINK,
    IRIS,
    JAW,
    LIP_BOTTOM,
    LIP_TOP,
    LOWER,
    SEAL,
    UPPER,
    LocalDetail,
    PriorCache,
    check_layout,
)
from src.outputs import INDEX, Motion
from src.paths import MODELS


@pytest.mark.parametrize("model", ["edge", "large"])
def test_layout(model):
    meta = json.loads((MODELS / "engines" / model / "metadata.json").read_text(encoding="utf8"))
    ids = np.array(meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"])
    check_layout(ids)
    with pytest.raises(ValueError):
        check_layout(ids[::-1])


def facial_points(
    lids=(8.0, 8.0), gap=0.0, roll=0.0, yaw=0.0, noisy=None, iris=(0.0, 0.0), pupil_noise=0.0013
):
    # 1 mm / pixel projected at z=0.6m with f=600px. Known roll, yaw and physical gap.
    R = np.diag([1.0, -1.0, -1.0]) @ cv2.Rodrigues(np.array([0.0, yaw, roll]))[0]
    K = np.array([[600.0, 0, 300], [0, 600, 240], [0, 0, 1.0]])
    local = np.zeros((729, 3))
    pivots = np.zeros((4, 3))
    for i, x in enumerate([0.03, -0.03]):
        pivots[2 + i] = [x, 0, -0.013]
        local[UPPER[i], 0] = local[LOWER[i], 0] = x
        local[UPPER[i], 1] = 0.0005 * lids[i]
        local[LOWER[i], 1] = -0.0005 * lids[i]
        a = np.arange(8) * np.pi / 4
        local[IRIS[i], 0] = x + 0.005 * np.cos(a)
        local[IRIS[i], 1] = 0.005 * np.sin(a)
    local[LIP_TOP, 1] = -0.060
    local[LIP_BOTTOM, 1] = -0.060 - gap * 0.001
    center = np.array([0.0, 0.0, 0.6])
    xyz = local @ R.T + center
    # Project observed iris vertices using an independently generated rotation.
    for i, eye in enumerate(IRIS):
        j = 2 + i
        rot = cv2.Rodrigues(np.array([*iris, 0.0]))[0]
        local[eye] = (local[eye] - pivots[j]) @ rot.T + pivots[j]
    observed = local @ R.T + center
    pts = observed[:, :2] / observed[:, 2:] * 600 + K[:2, 2]
    sig = np.full(729, 0.004)
    sig[IRIS] = pupil_noise
    valid = np.ones(729, dtype=bool)
    if noisy is not None:
        valid[noisy] = False
        pts[noisy] = 0.0
    detail = LocalDetail(pts, sig, valid, 0.004, K, xyz, R)
    return detail, pivots, center


def apply(detail, jaw=0.0, seal=0.0, pitch=0.0):
    eyes = np.zeros((2, 3))
    eyes[:, 0] = pitch
    blend = Motion.rest().blend
    blend[JAW], blend[SEAL] = jaw, seal
    detail.apply(blend, eyes)
    return blend


@pytest.mark.parametrize("roll,yaw", [(0.0, 0.0), (0.65, 0.0), (-0.41, 0.4), (0.23, -0.55)])
def test_wink_and_contact_are_in_head_space(roll, yaw):
    detail, _, _ = facial_points((1.0, 8.0), 3.0, roll, yaw)
    assert detail.lids == pytest.approx([1.0, 8.0], abs=0.015)
    assert detail.mouth == pytest.approx(3.0, abs=0.015)
    b = apply(detail)
    assert b[BLINK[0]] > 0.94 and b[BLINK[1]] < 0.05
    assert 0.025 < b[JAW] < 0.1


def test_blink_evidence_and_occlusion():
    iris_visible = facial_points((3.4, 3.4))[0]
    iris_hidden = facial_points((3.4, 3.4), pupil_noise=0.004)[0]
    assert apply(iris_visible)[BLINK[0]] < 0.4 < apply(iris_hidden)[BLINK[0]]
    assert apply(iris_visible, pitch=25)[BLINK[0]] < apply(iris_visible)[BLINK[0]]
    missing = facial_points((0.0, 0.0), 20.0, noisy=np.r_[UPPER.ravel(), LIP_TOP])[0]
    assert not apply(missing).any()
    partial = facial_points((8.0, 8.0), 4.0, noisy=np.r_[UPPER[0, 0], LIP_TOP[0]])[0]
    assert partial.mouth == pytest.approx(4.0) and partial.lids[0] == pytest.approx(8.0)


def test_lip_contact_is_distinct_from_jaw_drop():
    gap = np.array([0.0, 0.5, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 20.0, 30.0])
    measured = [apply(facial_points(gap=g)[0])[JAW] for g in gap]
    assert measured[0] == measured[1] == 0.0
    assert np.all(np.diff(measured[1:]) > 0)
    contact = apply(facial_points(gap=0.0)[0], jaw=0.27)
    assert contact[JAW] == pytest.approx(0.27) and contact[SEAL] > 0.25
    assert apply(facial_points(gap=9.0)[0], jaw=0.27, seal=0.21)[SEAL] < 0.21


@pytest.mark.parametrize("angles", [(0.09, 0.13), (-0.12, 0.06), (0.02, -0.04)])
def test_iris_solver_recovers_direction_without_writing_back_to_prior(angles):
    detail, piv, center = facial_points(iris=angles, roll=0.3, yaw=-0.4)
    prior = np.zeros((4, 3), dtype="f")
    rot = detail.eye_rotations(prior, piv, center, True)
    assert np.all(prior == 0.0)
    assert np.allclose(rot[2:, :2], angles, atol=0.035)
    closed, _, _ = facial_points((0.8, 1.0), iris=angles)
    assert not closed.eye_rotations(prior, piv, center, False).any()


def test_ipsilateral_wink_holds_gaze_even_if_blink_output_disabled():
    m = Motion.rest()
    m.pose[6:] = [3.0, 5.0, 0.0, -6.0, 14.0, 0.0]
    profile = Profile(smooth=0, strength=100)
    profile.gains[BLINK[0]] = 0
    c = Calibrator(profile)
    first = c.step(m, 0.0)[0]
    assert first.blend[INDEX["eyeLookUpLeft"]] == pytest.approx(0.4)
    assert first.blend[INDEX["eyeLookOutLeft"]] == pytest.approx(0.4)
    assert first.blend[INDEX["eyeLookInRight"]] == pytest.approx(5 / 30)
    m.blend[BLINK[0]] = 1.0
    m.pose[[7, 10]] = -15.0
    second = c.step(m, 0.03)[0]
    assert second.pose[10] == 14.0 and second.pose[7] == -15.0
    assert np.allclose(second.blend[GAZE[0]], first.blend[GAZE[0]])
    m.blend[BLINK[0]] = 0.0
    assert c.step(m, 0.06)[0].pose[10] == -15.0


def test_center_before_sign_split_and_never_send_opposing_directions():
    m = Motion.rest()
    m.pose[6:] = [5, 11, 0, -3, -7, 0]
    neutral = np.r_[m.blend, m.pose].tolist()
    c = Calibrator(Profile(neutral=neutral, strength=100))
    assert not c.step(m, 0.0)[0].blend[GAZE].any()
    for i, delta in enumerate([6, -6, 3, -1, 1, -2]):
        m.pose[6:] = np.array(neutral[58:]) + delta
        frame = c.step(m, (i + 1) / 60)[0]
        assert np.allclose(frame.blend[GAZE], gaze_channels(frame.pose[6:].reshape(2, 3)[::-1]))
        assert not frame.blend[GAZE].reshape(-1, 2).prod(1).any()


@pytest.mark.parametrize("hz", [20, 30, 60])
def test_short_blink_and_mouth_response(hz):
    c = Calibrator(Profile(strength=100))
    c.step(Motion.rest(), 0.0)
    m = Motion.rest()
    m.blend[BLINK[0]] = 1.0
    m.blend[JAW] = 0.08
    m.pose[7] = 12.0
    frame = c.step(m, 1 / hz)[0]
    assert frame.blend[BLINK[0]] > 0.98 and not frame.blend[BLINK[1]]
    assert frame.blend[JAW] > 0.064 and frame.pose[7] > 9.0
    frame = c.step(Motion.rest(), 2 / hz)[0]
    assert frame.blend[BLINK[0]] < 0.02 and frame.blend[JAW] < 0.023


def test_cache_guards_and_fast_local_motion():
    cache = PriorCache()
    v = np.ones(729, dtype=bool)
    p = np.zeros((729, 2))

    def use(pts=p, stamp=0.033):
        return cache.reusable(pts, v, 200, 0.004, stamp)

    assert not use()
    cache.remember(object(), p, 0.0)
    assert use(p + 0.2) and not use(p + 8)
    assert not use(stamp=0.15) and not use(stamp=0.0)
    for region in [UPPER[1], LOWER[0], IRIS[0], LIP_TOP, LIP_BOTTOM, [135]]:
        moved = p.copy()
        moved[region, 1] += 3.0
        assert not use(moved)
    v[UPPER[0, 0]] = False
    assert not use()
    v[:] = True
    cache.age = 2
    assert not use()
    cache.clear()
    assert not use()
