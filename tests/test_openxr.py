import json
from dataclasses import asdict

import numpy as np
import pytest

from src import openxr as xr, vts, vts_direct
from src.calibration import Calibrator, Profile
from src.outputs import MAPPING, NAMES, Motion, Retarget, Route
from src.paths import MODELS
from src.resample import between


def test_68_projection_and_independent_weights():
    metadata = json.loads((MODELS / "mapper/metadata.json").read_text(encoding="utf8"))
    names = metadata["output_expression_names"]
    unique = {parts[0] for parts in MAPPING.values() if len(parts) == 1}
    joined = {n for parts in MAPPING.values() if len(parts) > 1 for n in parts}
    omitted = set(names) - unique - joined
    assert (len(unique), len(joined), len(omitted)) == (46, 14, 8)
    assert set(xr.NAMES) == set(names) - unique
    assert len(set(xr.PARAMS)) == len(xr.CHANNELS) == 22
    assert all(p.isascii() and p.isalnum() and 4 <= len(p) <= 32 for p in xr.PARAMS)
    for order in (names, names[::-1]):
        ids = xr.indices(order)
        project = Retarget(order)
        for name, row in zip(order, np.eye(68), strict=True):
            predicted = project(row)
            expected = [int(name in MAPPING[n]) / len(MAPPING[n]) for n in NAMES]
            np.testing.assert_allclose(predicted, expected)
            np.testing.assert_array_equal(row[ids], [int(name == n) for n in xr.NAMES])
    with pytest.raises(ValueError):
        xr.indices(names[:-1] + names[:1])


def test_gain_neutral_and_loss_are_independent_of_arkit():
    profile = Profile(strength=100, smooth=0)
    c = Calibrator(profile)
    m = Motion.rest()
    m.xr = np.full(22, 0.2)
    c.start()
    for i in range(8):
        adjusted, _, _ = c.step(m, i * 0.2)
    assert profile.xr_neutral == [0.2] * 22
    np.testing.assert_allclose(adjusted.xr, 0)
    profile.xr_gains[:3] = [0, 1, 3]
    m.xr[:] = 0.6
    a = c.step(m, 1.5)[0]
    np.testing.assert_allclose(a.xr[:3], [0, 0.5, 1])
    assert not a.blend.any() and np.all(m.xr == 0.6)
    assert Profile(**asdict(profile)).validate().xr_gains == profile.xr_gains
    np.testing.assert_allclose(between(a, Motion.rest(), 0.75).xr, a.xr / 4)
    np.testing.assert_allclose(c.step(None, 1.55)[0].xr, a.xr)
    assert 0 < c.step(None, 1.78)[0].xr[1] < 0.5
    assert xr.output(c.step(None, 2.5)[0]) == xr.REST
    profile.smooth = 100
    m.xr[:] = 0.2
    np.testing.assert_allclose(c.step(m, 2.55)[0].xr, 0)
    m.xr[:] = 0.6
    assert 0 < c.step(m, 2.56)[0].xr[1] < 0.5


@pytest.mark.parametrize("bad", [[0] * 21, [np.nan] * 22, [-0.1] * 22, [3.1] * 22])
def test_invalid_vectors(bad):
    with pytest.raises(ValueError):
        Profile(xr_gains=bad).validate()
    with pytest.raises(ValueError):
        Profile(neutral=[0] * 64, xr_neutral=bad).validate()
    m = Motion.rest()
    m.xr = np.array(bad)
    with pytest.raises(ValueError):
        vts_direct.values(m, openxr=True)


def test_both_vts_paths_and_unchanged_udp(monkeypatch):
    m = Motion.rest()
    m.xr = np.linspace(0, 1, 22)
    for version in (True, False):
        for boost in (True, False):
            assert m.packet(version, expressive=boost) == Motion.rest().packet(version, expressive=boost)
    with pytest.raises(ValueError):
        Route(openxr=True)
    direct = vts_direct.values(m, openxr=True)
    assert direct.keys() - vts_direct.values(m).keys() == set(xr.PARAMS)
    api = vts.Vts(None)
    monkeypatch.setattr(api, "authorize", lambda *a, **kw: vts.PLUGIN)
    created = {}
    injected = []

    def call(name, data=None, **kw):
        if name == "InputParameterList":
            return {"customParameters": [
                {"name": xr.PARAMS[0], "addedBy": "GNM Tracker Direct"}
            ]}
        if name == "ParameterCreation":
            created[data["parameterName"]] = data
        else:
            assert name == "InjectParameterData"
            injected.append({p["id"]: p["value"] for p in data["parameterValues"]})
            link.stop()

    monkeypatch.setattr(api, "call", call)
    api.setup(position=True, openxr=True)
    assert set(created) == set(vts.PARAMS + vts.POSITION_PARAMS + vts.CHEW_PARAMS + xr.PARAMS[1:])
    assert all(created[n]["min"] == 0 and created[n]["max"] == 1 for n in xr.PARAMS[1:])
    link = vts.CornerLink(openxr=True)
    link.submit(m)
    link._stream(api)
    assert len(injected) == 2 and len(injected[0]) == 32
    assert all(v == 0 for v in injected[1].values())
    for n, v in zip(xr.PARAMS, m.xr, strict=True):
        assert direct[n] == injected[0][n] == v
