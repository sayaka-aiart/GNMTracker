from types import SimpleNamespace

import numpy as np
import pytest

from src import geometry as g
from src import openxr, vts, vts_direct
from src.calibration import Calibrator, Profile
from src.outputs import Motion, Route
from src.resample import between

STANDARD = tuple(g.KEYS[i] for i in g.STANDARD)


def test_catalog_and_single_plugin_limits():
    assert len(g.CHANNELS) == len(g.INDEX) == len(g.BY_PARAM) == 83
    assert len(g.PRIMARY) == 18 and set(g.PRIMARY) <= set(g.STANDARD)
    assert len(g.STANDARD) == 65
    assert len(vts_direct.CUSTOM) + len(openxr.PARAMS) + len(STANDARD) == 100
    assert all(k.isascii() and k.isalnum() and 4 <= len(k) <= 32 for k in g.BY_PARAM)
    assert not g.BY_PARAM.keys() & set(openxr.PARAMS)
    for keys in (g.KEYS[:66], ("NoSuchKey",), ("BrowInL",) * 2):
        with pytest.raises(ValueError):
            g.selection(keys)
    with pytest.raises(ValueError):
        Route(geometry_keys=STANDARD)
    for bad in ([1.0] * 82, [float("nan")] * 83, [3.1] * 83):
        with pytest.raises(ValueError):
            Profile(geometry_gains=bad).validate()


def fitted():
    detail = SimpleNamespace(
        refined=np.zeros((729, 3)),
        face=np.eye(3),
        quality=np.ones(729),
        mouth=0.0,
        lids=[7, 7],
    )
    return SimpleNamespace(detail=detail, neutral=np.zeros((729, 3)))


def test_brow_signs_locality_and_pose_invariance():
    fit = fitted()
    pose = np.zeros(12)
    for i, side in enumerate(("L", "R")):
        for k, ids in zip(
            ("BrowInnerY", "BrowMiddleY", "BrowTailY"),
            (
                [(44, 43, 9), (42, 41, 11), (202, 38, 13)],
                [(429, 428, 395), (427, 426, 397), (573, 423, 399)],
            )[i],
            strict=True,
        ):
            for sign in (-1, 1):
                local = np.zeros((729, 3))
                local[list(ids), 1] = 0.003 * sign
                rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
                fit.detail.face = rot
                fit.detail.refined = local @ rot.T + np.array([0.3, -0.2, 1])
                sample = g.measure(fit, pose, 0)
                raw = dict(zip(g.KEYS, sample.raw, strict=True))
                assert raw[k + side] == pytest.approx(sign * 3)
                assert raw[k + ("L" if i else "R")] == pytest.approx(0)
                assert raw["BrowY" + side] == pytest.approx(sign)
                assert raw["BrowTilt" + side] == pytest.approx(
                    raw["BrowTailY" + side] - raw["BrowInnerY" + side]
                )
                assert raw["BrowArch" + side] == pytest.approx(
                    raw["BrowMiddleY" + side]
                    - 0.5 * (raw["BrowTailY" + side] + raw["BrowInnerY" + side])
                )


def test_intraoral_gates_and_finite_checks():
    fit = fitted()
    pose = np.zeros(12)
    first = g.measure(fit, pose, 0.8)
    assert not first.confidence[g.TONGUE | g.TEETH].any()
    fit.detail.mouth = 12.0
    second = g.measure(fit, pose, 0)
    assert not second.confidence[g.TONGUE].any()
    assert second.confidence[g.TEETH].all()
    fit.detail.quality[:] = 0
    assert not g.measure(fit, pose, 0.9).confidence.any()
    fit.detail.refined[44, 1] = np.nan
    assert g.measure(fit, pose, 0.9) is None


def test_neutral_and_loss_and_unchanged_udp():
    c = Calibrator(Profile(smooth=0, strength=100))
    m = Motion.rest()
    base = np.where(g.LOW < 0, 1.0, 0.0)
    m.geometry_sample = g.Sample(base, np.ones(83))
    c.start()
    for frame in range(8):
        n = c.step(m, 0.2 * frame)[0]
    assert not n.geometry.any()
    assert c.profile.geometry_neutral == base.tolist()
    c.profile.geometry_gains[0] = 0.5
    m.geometry_sample = g.Sample(
        base + np.where(g.LOW < 0, -1.0, 1.0) * (g.SPAN + g.DEAD), np.ones(83)
    )
    n = c.step(m, 1.6)[0]
    assert n.geometry[0] == pytest.approx(-0.5)
    assert np.count_nonzero(n.geometry) == 83
    assert n.packet() == Motion.rest().packet()
    assert n.packet(True, expressive=True) == Motion.rest().packet(
        True, expressive=True
    )
    np.testing.assert_allclose(
        between(n, Motion.rest(), 0.25).geometry, n.geometry * 0.75
    )
    assert -0.5 < c.step(None, 1.9)[0].geometry[0] < 0
    assert not g.output(c.step(None, 3)[0]).any()


def test_combined_registration_97_and_both_payloads(monkeypatch):
    created = {}
    messages = []
    api = vts.Vts(None)
    monkeypatch.setattr(api, "authorize", lambda *args, **kw: vts.PLUGIN)

    def call(kind, data=None, **kw):
        if kind == "InputParameterList":
            return {"customParameters": []}
        if kind == "ParameterCreation":
            created[data["parameterName"]] = data
        else:
            assert kind == "InjectParameterData"
            messages.append({p["id"]: p["value"] for p in data["parameterValues"]})

    monkeypatch.setattr(api, "call", call)
    api.setup(position=True, openxr=True, geometry_keys=STANDARD)
    assert len(created) == 97
    m = Motion.rest()
    m.geometry = np.where(g.LOW < 0, -0.7, 0.7)
    link = vts.CornerLink(openxr=True, geometry_keys=STANDARD)
    link.submit(m)
    api.inject(link.pending[1])
    api.inject(link.rest)
    assert len(messages[0]) == 97 and not any(messages[1].values())
    direct = vts_direct.values(m, openxr=True, geometry_keys=STANDARD)
    for key in STANDARD:
        name = "GNM" + key
        assert messages[0][name] == direct[name] == m.geometry[g.INDEX[key]]
        assert created[name]["min"] == g.LOW[g.INDEX[key]]


def test_preflight_retains_registered_inputs_and_rejects_excess():
    owner = "GNM Tracker Direct"
    old = [dict(name=f"Other{i}", addedBy=owner) for i in range(100)]
    with pytest.raises(vts.Denied):
        vts.check_capacity(old, {"GNMBrowInnerYL"}, owner)
    vts.check_capacity(old, {"Other1"}, owner)
    with pytest.raises(vts.Denied):
        vts.check_capacity(
            [dict(name="GNMBrowInnerYL", addedBy="Other")], {"GNMBrowInnerYL"}, owner
        )
    with pytest.raises(vts.Denied):
        vts.check_capacity(
            [dict(name=f"X{i}", addedBy="Other") for i in range(300)],
            {"GNMBrowInnerYL"},
            owner,
        )
