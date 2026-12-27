"""Hybrid tongue lift and cheek volume, before resampling and output mapping."""

import numpy as np
import pytest

from src import cheeks, openxr, tongue, vts_direct
from src.calibration import Calibrator, Profile
from src.chewing import PuffFilter
from src.outputs import Motion


def raised(out=.5):
    m = Motion.rest()
    m.xr = np.zeros(len(openxr.CHANNELS))
    m.blend[tongue.OUT] = out
    m.tongue_sample = (.5, .5, 0.)
    return m


def test_lift_uses_mouth_relative_color_and_skips_invalid_crops():
    p = np.zeros((729, 2))
    p[tongue.LANDMARKS[:2]] = [[40, 80], [120, 80]]
    bgr = np.full((160, 160, 3), 140, dtype=np.uint8)
    assert tongue.lift_sample(bgr, p) == (0., 0., 0.)
    bgr[27:65, 42:119, 2] = 255
    upper, lip, lower = tongue.lift_sample(bgr, p)
    assert upper > .9 and lip > .9 and lower == 0
    assert tongue.lift_sample(bgr, p - 35) is None
    assert tongue.lift_sample(bgr, p * .1) is None


def test_lift_is_hybrid_only_and_never_feeds_back_into_the_measurement():
    m = raised()
    m.native_xr = np.zeros(68)
    p = Profile(expression_response=True)
    cal = Calibrator(p, hybrid=True)
    result = cal.step(m, 0.)[0]
    assert .5 < vts_direct.values(result, openxr=True)["GNMXRTongueUp"] < .65
    assert not np.any(m.xr) and not np.any(m.native_xr) and not np.any(cal.xr_state)
    assert m.blend[tongue.OUT] == .5 and result.tongue_sample is None
    assert Calibrator(p).step(m, 0.)[0].xr[tongue.UP] == 0
    p.expression_response = False
    assert cal.step(m, .02)[0].xr[tongue.UP] == 0
    assert cal.lift.extended is None


@pytest.mark.parametrize("hz", [24, 60, 120])
def test_visible_lift_bridges_a_short_drop_without_retriggering_itself(hz):
    p = Profile(expression_response=True, smooth=0)
    cal = Calibrator(p, hybrid=True)
    assert cal.step(raised(0.), 0.)[0].xr[tongue.UP] == 0
    cal.step(raised(), 1.)
    for i in range(1, hz):
        m = cal.step(raised(0.), 1. + i / hz)[0]
        if i / hz < .3:
            assert m.xr[tongue.UP] > .5 and m.blend[tongue.OUT] > .16
        if i / hz > .46:
            assert m.xr[tongue.UP] == m.blend[tongue.OUT] == 0
        assert cal.prev[tongue.OUT] == 0


@pytest.mark.parametrize("event", ["loss", "gap", "retract", "missing", "mute_up", "mute_out", "register"])
def test_lift_loses_support(event):
    p = Profile(expression_response=True, smooth=0)
    cal = Calibrator(p, hybrid=True)
    cal.step(raised(), 0.)
    m = raised(0.)
    if event == "loss":
        cal.step(None, .01)
    elif event == "gap":
        assert cal.step(m, .2)[0].xr[tongue.UP] == 0
        return
    elif event == "retract":
        m.tongue_sample = (.5, .5, .5)
    elif event == "missing":
        m.tongue_sample = None
    elif event == "mute_up":
        p.xr_gains[tongue.UP] = 0.
    elif event == "mute_out":
        p.gains[tongue.OUT] = 0.
    else:
        cal.start()
    assert cal.step(m, .02)[0].xr[tongue.UP] == 0
    assert cal.step(raised(0.), .04)[0].xr[tongue.UP] == 0


def neutral():
    ref = np.zeros(cheeks.SHAPE)
    ref[:, [cheeks.QUALITY, cheeks.EDGE_Q]] = 1
    p = Profile(expression_response=True, neutral=[0.] * 64, cheek_neutral=ref.tolist())
    return p, ref


@pytest.mark.parametrize("iphone_axes", [False, True])
def test_cheek_transfer_follows_the_output_side_and_leaves_the_jaw_alone(iphone_axes):
    p, sample = neutral()
    p.iphone_axes = iphone_axes
    sample[0, [cheeks.PATCH_X, cheeks.OUTER_X, cheeks.EDGE_X]] = [2., 1.4, 6.]
    m = Motion.rest()
    m.cheeks, m.cheek_sample = np.zeros(2), sample
    cal = Calibrator(p, independent=True, hybrid=True)
    baseline = Calibrator(p, independent=True)
    original = baseline.step(m, 0.)[0]
    result = cal.step(m, 0.)[0]
    side = int(iphone_axes)
    vals = vts_direct.values(result)
    assert vals[("MTCheekPuffLeft", "MTCheekPuffRight")[side]] > .8
    assert result.chewing[side] > original.chewing[side] + .4
    assert result.chewing[1 - side] == original.chewing[1 - side]
    assert result.chewing[2] == original.chewing[2]
    np.testing.assert_array_equal(cal.chewing.values, baseline.chewing.values)
    assert m.chewing is None and not np.any(m.cheeks)
    assert Calibrator(p, hybrid=True).step(m, 0.)[0].chewing is None


@pytest.mark.parametrize("hz", [24, 60, 120])
def test_both_cheeks_need_sustained_pressure_and_reset_on_lost_quality(hz):
    p, sample = neutral()
    sample[:, [cheeks.WIDTH, cheeks.LIFT, cheeks.EDGE_X]] = [-3., -2., .5]
    f = PuffFilter()
    m = Motion.rest()
    base = np.array([.1, .2, -.4])
    for i in range(hz):
        m.chewing = base
        f.apply(m, sample, p, i / hz)
        if i / hz < .1:
            np.testing.assert_array_equal(m.chewing, base)
    assert min(m.chewing[:2]) > .8 and m.chewing[2] == -.4
    assert list(base) == [.1, .2, -.4]
    sample[:, cheeks.QUALITY] = 0.
    m.chewing = base
    f.apply(m, sample, p, 1.)
    assert f.support == 0
    sample[:, cheeks.QUALITY] = 1.
    f.apply(m, sample, p, 1. + 1 / hz)
    np.testing.assert_array_equal(m.chewing, base)


@pytest.mark.parametrize("width,drop,edge,base", [
    (2.35, 3.5, .4, [.0, .0]),   # frown despite some outward motion
    (4.2, 3.6, -.6, [.1, .2]),   # outline receding while lips are still narrow
    (6.8, 2.9, .8, [.85, .74]),  # both sides already detected
])
def test_puff_guard_leaves_measured_volume_intact(width, drop, edge, base):
    p, sample = neutral()
    sample[:, [cheeks.WIDTH, cheeks.LIFT, cheeks.EDGE_X]] = [-width, -drop, edge]
    f = PuffFilter()
    for i in range(24):
        m = Motion.rest()
        m.chewing = np.array([*base, -.15])
        f.apply(m, sample, p, i / 24)
        np.testing.assert_array_equal(m.chewing, [*base, -.15])


@pytest.mark.parametrize("hz", [24, 60, 120])
def test_puff_support_releases_then_recovers_without_a_new_neutral(hz):
    p, sample = neutral()
    sample[:, [cheeks.WIDTH, cheeks.LIFT]] = [-3., -2.]
    f = PuffFilter()
    level = []
    for i in range(3 * hz):
        sample[:, cheeks.EDGE_X] = -.7 if hz <= i < 2 * hz else .5
        m = Motion.rest()
        m.chewing = np.zeros(3)
        f.apply(m, sample, p, i / hz)
        level.append(m.chewing[0])
    assert level[hz - 1] > .75
    assert level[hz + round(.12 * hz)] < .05
    assert level[2 * hz + round(.12 * hz)] > .72


@pytest.mark.parametrize("event", ["smile", "open", "turn", "mute", "custom", "no_neutral"])
def test_puff_rejects_unrelated_motion_and_respects_user_calibration(event):
    p, s = neutral()
    s[0, [cheeks.PATCH_X, cheeks.OUTER_X, cheeks.EDGE_X]] = [2., 1.4, 6.]
    s[:, [cheeks.WIDTH, cheeks.LIFT]] = [-3., -2.]
    if event == "smile":
        s[:, cheeks.WIDTH] = 2.
    elif event == "open":
        s[:, cheeks.GAP] = 3.5
    elif event == "turn":
        s[:, cheeks.YAW] = 10.
    elif event == "mute":
        p.gains[cheeks.PUFF] = 0.
    elif event == "custom":
        p.cheek_full = [4., 6.]
    else:
        p.cheek_neutral = None
    f = PuffFilter()
    for i in range(30):
        m = Motion.rest()
        m.chewing = np.zeros(3)
        f.apply(m, s, p, i / 30)
        assert not np.any(m.chewing)
