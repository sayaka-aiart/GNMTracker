"""Causal tongue recovery in the camera frame, before calibration and output routing."""

import numpy as np
import pytest

from src import openxr, tongue
from src.outputs import INDEX, Motion
from src.response import reflect
from src.tracker import Tracker
from src.vmc import SHARED_TONGUE, Settings, Stream


def frame(
    t,
    stamp,
    *,
    extension=0.0,
    x=0.0,
    depth=0.04,
    gap=0.2,
    roll=0.0,
    scale=1.0,
    dark=False,
    invalid=None,
    vertical=0.0,
):
    m = Motion.rest()
    m.blend[tongue.OUT] = extension
    m.blend[INDEX["mouthDimpleRight"]] = 0.34
    m.xr = np.zeros(len(openxr.NAMES))
    m.xr[tongue.UP] = vertical
    m.xr[0] = 0.38
    pts = np.zeros((729, 2))
    a, b = np.cos(roll), np.sin(roll)
    pts[tongue.LANDMARKS] = np.array(
        [
            [-0.5, 0],
            [0.5, 0],
            [0, 0],
            [0, gap],
            [0, gap + 0.2],
            [x - 0.13, gap],
            [x + 0.13, gap],
            [x, gap + depth],
        ]
    ) @ np.array([[a, b], [-b, a]]) * (100 * scale) + [120, 100]
    vis = np.ones(729, bool)
    sigma = np.full(729, 0.006)
    if invalid == "cropped":
        vis[393] = False
    elif invalid == "uncertain":
        sigma[393] = 0.08
    elif invalid == "invalid":
        pts[226, 1] = np.nan
    elif invalid == "edge":
        pts[[226, 233, 137], 0] = 235
        pts[393, 0] += 57.5
    im = np.full((220, 240, 3), 185, np.uint8)
    if dark:
        im[107:119] = 20
    t.apply(m.blend, m.xr, pts, sigma, vis, stamp, im)
    assert m.blend[INDEX["mouthDimpleRight"]] == 0.34 and m.xr[0] == 0.38
    return m


@pytest.mark.parametrize("fps", [24, 30, 60, 120])
def test_current_tip_can_reverse_during_drop_without_extending_timeout(fps):
    t = tongue.Tongue()
    assert frame(t, 0, x=0.2).blend[tongue.OUT] == 0
    frame(t, 1, extension=0.8, x=0.2)
    right = frame(t, 1 + 1 / fps, x=-0.17)
    assert right.blend[tongue.OUT] > 0.25
    assert right.xr[tongue.RIGHT] > 0.25 and right.xr[tongue.LEFT] == 0
    centre = frame(t, 1 + 2 / fps, depth=0.11)
    assert (
        centre.xr[tongue.DOWN] > 0.2
        and not centre.xr[[tongue.RIGHT, tongue.LEFT]].any()
    )
    stream = Stream(Settings(names="vpoyo_shared", eyes="blend"))
    mirrored = stream._weights(reflect(right))
    assert mirrored[SHARED_TONGUE[1]] > 0 and mirrored[SHARED_TONGUE[0]] == 0
    for k in range(3, fps // 2 + 1):
        recovery = frame(t, 1 + k / fps, x=0.2 if k % 2 else -0.2)
        if k / fps > tongue.MAX_AGE:
            assert recovery.blend[tongue.OUT] == 0
            assert not recovery.xr[4:8].any()


@pytest.mark.parametrize(
    "event",
    [
        {"gap": 0.02},
        {"dark": True, "depth": -0.08},
        {"invalid": "cropped"},
        {"invalid": "uncertain"},
        {"invalid": "invalid"},
        {"invalid": "edge", "depth": -0.08},
        {"scale": 0.1},
    ],
)
def test_retraction_or_unreliable_geometry_disarms_recovery(event):
    t = tongue.Tongue()
    frame(t, 0, extension=0.65)
    assert not frame(t, 0.02, **event).blend[tongue.OUT]
    assert not frame(t, 0.04, x=0.18).blend[tongue.OUT]


@pytest.mark.parametrize("stamp", [-0.25, 0.0, 0.15])
def test_seek_or_capture_gap_clears_recovery(stamp):
    t = tongue.Tongue()
    frame(t, 0, extension=0.65)
    assert not frame(t, stamp, x=-0.16).blend[tongue.OUT]


def test_face_loss_clears_tongue_even_when_identity_is_held():
    tracker = Tracker.__new__(Tracker)
    tracker.cache, tracker.lost, tracker.tongue = {}, 0, tongue.Tongue()
    frame(tracker.tongue, 0, extension=0.6)
    tracker.miss()
    assert not frame(tracker.tongue, 0.02, x=0.19).blend[tongue.OUT]


def test_mouth_coordinates_and_vertical_curl():
    for roll, scale in [(0.0, 1.0), (0.5, 0.6), (-0.3, 1.4)]:
        t = tongue.Tongue()
        frame(t, 0, extension=0.7)
        m = frame(t, 0.04, x=0.115, roll=roll, scale=scale)
        assert m.xr[tongue.LEFT] == pytest.approx(0.18)
        assert not m.xr[tongue.RIGHT]
        curl = frame(t, 0.08, x=-0.17, depth=0.10, vertical=0.55)
        assert curl.xr[tongue.UP] == 0.55
        assert not curl.xr[[tongue.LEFT, tongue.RIGHT, tongue.DOWN]].any()


def test_no_feedback_for_weak_or_unconfirmed_tongue():
    t = tongue.Tongue()
    for i in range(55):
        m = frame(t, i / 60, extension=0.08, x=0.2, vertical=0.3)
        assert m.blend[tongue.OUT] == 0.08
    for i in range(55, 90):
        m = frame(t, i / 60, extension=0.19)
        assert m.blend[tongue.OUT] == pytest.approx(0.19)
