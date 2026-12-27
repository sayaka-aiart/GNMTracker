"""Regression checks for the six local VTS brow axes."""

from copy import deepcopy

import numpy as np
import pytest

from src import geometry as g
from src import vts, vts_direct
from src.calibration import Calibrator, Profile
from src.outputs import INDEX, Motion
from src.resample import between
from tools.vts_profile import PUFF_NAME, brow_profile

AXES = [g.INDEX[k] for k in g.BROW_KEYS]


def measured(side, height=0, angle=0, inward=0, closed=0):
    m = Motion.rest()
    x = np.zeros(g.COUNT)
    for key, value in zip(("Y", "Tilt", "In"), (height, angle, inward), strict=True):
        x[g.INDEX["Brow" + key + side]] = value
    m.blend[INDEX["eyeBlink" + ("Left" if side == "L" else "Right")]] = closed
    m.geometry_sample = g.Sample(x, np.ones_like(x))
    return m


def calibrated(**kw):
    return Calibrator(Profile(geometry_neutral=[0.0] * g.COUNT, **kw), independent=True)


@pytest.mark.parametrize("mirror", [True, False])
@pytest.mark.parametrize("s", ["L", "R"])
def test_brow_side_direction_and_both_outputs(mirror, s):
    cal = calibrated(iphone_axes=mirror, smooth=0, strength=100)
    m = cal.step(measured(s, -1.9, 0.8, -0.6), 1)[0]
    active = int((s == "R") != mirror)
    assert np.all(m.geometry[AXES[1 - active::2]] == 0)
    y, tilt, inward = m.geometry[AXES[active::2]]
    assert -0.55 < y < -0.45 and tilt > 0.4 and inward < -0.45
    interp = between(Motion.rest(), m, 0.45)
    link = vts.CornerLink(geometry_keys=g.BROW_KEYS)
    link.submit(interp)
    direct = vts_direct.values(interp, geometry_keys=g.BROW_KEYS)
    np.testing.assert_allclose(link.pending[1][-6:], m.geometry[AXES] * 0.45)
    assert link.pending[1][-6:] == tuple(direct["GNM" + k] for k in g.BROW_KEYS)
    assert not any(link.rest)
    reference = calibrated(iphone_axes=mirror, smooth=0, strength=100)
    assert m.packet() == reference.step(measured(s), 1)[0].packet()


@pytest.mark.parametrize("rate", [24, 30, 60, 120])
def test_wink_retains_expression_on_only_one_side_then_releases(rate):
    cal = calibrated(iphone_axes=False)
    before = cal.step(measured("L", 1, -0.9, 0.5), 0)[0]
    for j in range(1, int(rate * 0.14) + 1):
        wink = measured("L", -2.5, 0.6, -0.8, closed=0.95)
        wink.geometry_sample.raw[g.INDEX["BrowYR"]] = 2
        m = cal.step(wink, j / rate)[0]
        np.testing.assert_array_equal(m.geometry[AXES[::2]], before.geometry[AXES[::2]])
        assert m.geometry[g.INDEX["BrowYR"]] > 0
        assert m.blend[INDEX["eyeBlinkLeft"]] > 0.8
    for k in range(1, int(rate * 0.22) + 1):
        m = cal.step(measured("L", -2), (j + k) / rate)[0]
    assert m.geometry[g.INDEX["BrowYL"]] < -0.45
    assert cal.step(None, 2)[0].geometry is None


def test_sustained_closure_and_loss_do_not_lock_or_replay_the_brow():
    c = calibrated(iphone_axes=False, smooth=0)
    key = g.INDEX["BrowYL"]
    c.step(measured("L", 1), 0)
    for i in range(1, 22):
        m = c.step(measured("L", -1.8, closed=1), i / 60)[0]
    assert m.geometry[key] < -0.4
    c.step(None, 0.37)
    assert c.step(measured("L", 2, closed=1), 1)[0].geometry[key] > 0.4
    c.profile.geometry_gains[key] = 0
    assert c.step(measured("L", 2, closed=1), 1.03)[0].geometry[key] == 0


def test_brow_selection_and_registration_limits():
    assert g.with_brows(()) == g.BROW_KEYS
    normal = tuple(g.KEYS[i] for i in g.PRIMARY)
    assert len(g.with_brows(normal)) == len(normal) + 4
    for keys in (g.KEYS[-65:], tuple(g.KEYS[i] for i in g.STANDARD)):
        assert g.with_brows(keys) == keys


def test_profile_replaces_only_known_brow_drivers():
    entries = {"ParamARKitBrowInnerUp": "BrowInnerUp", "ParamEyeLOpen": "EyeOpenLeft"}
    for side, name in (("L", "Left"), ("R", "Right")):
        entries["ParamBrow" + side + "Y"] = "Brow" + name + "Y"
        entries["ParamBrow" + side + "Form"] = "Brows"
        for k in ("Down", "OuterUp"):
            entries["ParamARKitBrow" + k + name] = "S64Brow" + k + name
    source = {
        "Name": PUFF_NAME,
        "FileReferences": {"Model": PUFF_NAME + ".model3.json"},
        "ParameterSettings": [{"OutputLive2D": k, "Input": v} for k, v in entries.items()],
    }
    original = deepcopy(source)
    result = brow_profile(source)
    assert source == original
    rows = {r["Input"]: r for r in result["ParameterSettings"]}
    assert rows.pop("EyeOpenLeft") == source["ParameterSettings"][1]
    assert set(rows) == {"GNM" + k for k in g.BROW_KEYS}
    assert rows["GNMBrowInL"]["OutputRangeUpper"] == -1
    assert rows["GNMBrowInR"]["OutputRangeUpper"] == 1
    assert rows["GNMBrowTiltL"]["OutputLive2D"] == "ParamBrowLAngle"
    assert all(not r["UseBlinking"] for r in rows.values())
    for other in (result, source):
        other["ParameterSettings"].append(dict(source["ParameterSettings"][0]))
        with pytest.raises(ValueError):
            brow_profile(other)
