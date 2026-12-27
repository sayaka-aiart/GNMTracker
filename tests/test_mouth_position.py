"""Regression coverage for translation, capture loss and the two VTS send paths."""

import copy
import json

import numpy as np
import pytest

from src import mouth_position as mp
from src import vts, vts_direct
from src.calibration import Calibrator, Profile
from src.outputs import Motion
from src.resample import between
from tools.vts_profile import INDEPENDENT_NAME, XY_LABELS, xy_profile


def sample(x=0, y=0, jaw=0, gap=0, q=1, chin_quality=1):
    return np.array([x, y + gap / 2, y - gap / 2, jaw, q, chin_quality], dtype=float)


def neutral_profile():
    return Profile(neutral=[0.0] * 64, mouth_neutral=[0.0] * 4, smooth=0).validate()


def test_rigid_roll_translation_and_a_bad_lip_point():
    for roll in (0, 0.4, -0.6):
        axis = np.array([np.cos(roll), np.sin(roll)])
        up = np.array([axis[1], -axis[0]])
        pts = np.tile([13.0, 25.0], (729, 1))
        pts[mp.LIP_TOP] += 2 * axis + 5 * up
        pts[mp.LIP_BOTTOM] += 2 * axis + up
        pts[mp.LIP_TOP[1]] += 100
        pts[mp.CHIN] -= 3 * axis
        q = np.ones(729)
        result = mp.measure(pts, axis, up, q, [1, 1])
        np.testing.assert_allclose(result, [*sample(2, 3, -3, 4), 0], atol=1e-6)
        assert mp.measure(pts, axis, up, q, [0, 1]) is None


def test_gape_is_not_vertical_translation_and_chin_is_independent():
    def position(s):
        return mp.PositionFilter().update(s, neutral_profile(), np.ones(52), 0)

    np.testing.assert_array_equal(position(sample(gap=14)), np.zeros(3))
    np.testing.assert_array_equal(position(sample(jaw=-4))[:2], np.zeros(2))
    assert position(sample(jaw=-4))[-1] < -0.5
    assert position(sample(y=-3))[1] < -0.5
    assert position(sample(y=3))[1] > 0.5
    assert position(sample(x=3))[2] == 0
    assert position(sample(x=3, jaw=4, chin_quality=0))[2] == 0
    assert position(sample(x=3, jaw=4, q=0))[0] == 0
    assert (
        0
        < position(sample(y=4))[1]
        < position(sample(y=6))[1]
        < position(sample(y=8))[1]
        < 1
    )


def test_explicit_neutral_uses_only_good_closed_rims_and_persists():
    c = Calibrator(Profile(), independent=True)
    c.start()
    a = Motion.rest()
    for i in range(16):
        a.position_sample = sample(8, 3, -3, gap=12) if i % 3 == 1 else sample(2, -3, 1)
        c.step(a, i / 10)
    np.testing.assert_allclose(c.profile.mouth_neutral, [2, -3, -3, 1])
    c = Calibrator(
        Profile(**json.loads(json.dumps(vars(c.profile)))).validate(), independent=True
    )
    np.testing.assert_allclose(c.step(a, 2)[0].mouth_position, np.zeros(3))
    with pytest.raises(ValueError):
        Profile(mouth_neutral=[0] * 4).validate()
    with pytest.raises(ValueError):
        Profile(neutral=[0] * 64, mouth_neutral=[0, 0, np.nan, 0]).validate()


def test_signed_interpolation_occlusion_and_udp_isolation():
    c = Calibrator(neutral_profile(), independent=True)
    a = Motion.rest()
    a.position_sample = sample(3, -2, -4)
    m = c.step(a, 0)[0]
    before = Calibrator(neutral_profile()).step(a, 0)[0]
    assert before.mouth_position is None
    assert m.packet(expressive=True) == before.packet(expressive=True)
    v = vts.position_channels(m)
    assert v[0] > 0 > v[1] and v[2] < 0
    assert tuple(vts_direct.values(m)[k] for k in vts.POSITION_PARAMS) == v
    second = copy.deepcopy(m)
    second.mouth_position *= -1
    assert vts.position_channels(between(m, second, 0.5)) == (0, 0, 0)
    assert abs(c.step(None, 0.3)[0].mouth_position[0]) < 0.2
    assert vts.position_channels(c.step(None, 1)[0]) == (0, 0, 0)
    m.mouth_position = np.array([0, 0, np.inf])
    assert vts.position_channels(m) == (0, 0, 0)


def test_vts_signed_setup_send_and_reject_out_of_range(monkeypatch, tmp_path):
    calls = []
    api = vts.Vts(None)
    monkeypatch.setattr(api, "authorize", lambda *a, **k: vts.PLUGIN)
    monkeypatch.setattr(
        api, "call", lambda kind, data, **kw: calls.append((kind, data))
    )
    api.setup(tmp_path / "none", position=True)
    assert [v["min"] for k, v in calls] == [0] * 4 + [-1] * 3 + [0, 0, -1]
    api.inject(vts.NEUTRAL + (-0.9, 0.25, -0.3))
    assert [item["value"] for item in calls[-1][1]["parameterValues"][-3:]] == [
        -0.9,
        0.25,
        -0.3,
    ]
    for value in (vts.NEUTRAL + (-1.01, 0, 0), (-0.1, 0, 0, 0, 0, 0, 0), vts.REST[:-1]):
        with pytest.raises(ValueError):
            api.inject(value)


def test_xy_profile_replaces_duplicate_slide_and_retains_corner_channels():
    old = {
        "Name": INDEPENDENT_NAME,
        "FileReferences": {"Model": INDEPENDENT_NAME + ".model3.json"},
        "ParameterSettings": [
            {"Input": "MouthX", "OutputLive2D": "ParamARKitMouth" + s}
            for s in ["Right", "Left"]
        ]
        + [{"Input": "MTMouthSmileLeft", "OutputLive2D": "ParamARKitMouthSmileLeft"}],
    }
    source = copy.deepcopy(old)
    settings = xy_profile(old)["ParameterSettings"]
    assert old == source and settings[0] == old["ParameterSettings"][-1]
    assert [s["Input"] for s in settings[1:]] == list(vts.POSITION_PARAMS)
    assert [s["OutputLive2D"] for s in settings[1:]] == list(XY_LABELS)
    assert all(
        s["OutputRangeLower"] == -1 and s["OutputRangeUpper"] == 1 for s in settings[1:]
    )
