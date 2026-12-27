"""Independent signed corner signals, transport isolation, and VTS bindings."""

import copy
import json

import numpy as np
import pytest

from src import vts
from src.calibration import Calibrator, Profile
from src.cheeks import LIFT, QUALITY, SHAPE, SMILE
from src.corners import FROWN, estimate
from src.outputs import INDEX, Motion, Route, Sender
from src.resample import between
from tools.vts_profile import CORNERS_NAME, INDEPENDENT, INDEPENDENT_NAME, make_profile


def geom(left, right):
    sample = np.zeros(SHAPE)
    sample[:, LIFT] = [left, right]
    sample[:, QUALITY] = 1
    return sample


def test_lifts_and_drops_do_not_depend_on_horizontal_slide_or_other_tip():
    gains = np.ones(52)
    b = Motion.rest().blend
    b[SMILE[0]] = 0.62
    a = estimate(geom(6.1, -3.8), geom(1.0, 1.2), b, gains, True)
    assert a[0] > 0.9 and a[1] < -0.85
    b[INDEX["mouthLeft"]] = 1
    b[INDEX["mouthRight"]] = 0.8
    b[SMILE[1]] = 0.7
    shifted = estimate(geom(6.1, 1.2), geom(1.0, 1.2), b, gains, True)
    assert shifted[0] == a[0] and 0 <= shifted[1] < 0.07
    b[SMILE] = 0
    np.testing.assert_array_equal(estimate(geom(1, 1), geom(1, 1), b, gains, True), [0, 0])
    gains[FROWN[1]] = 0
    assert estimate(geom(1, -5), geom(1, 1), b, gains, True)[1] == 0


def test_neutral_and_rounding_keep_false_drops_small():
    b = Motion.rest().blend
    for name in ("mouthPucker", "cheekPuff"):
        b.fill(0)
        b[INDEX[name]] = 0.8
        a = estimate(geom(-3, -2.2), geom(1, 1), b, np.ones(52), True)
        assert max(abs(a)) < 0.05
    b[FROWN[0]] = 0.70
    assert estimate(None, None, b, np.ones(52), False)[0] == -1
    bad = geom(0, 1)
    bad[0, LIFT] = np.nan
    assert estimate(bad, None, b, np.ones(52), False)[0] == -1


def test_missing_face_and_signed_interpolation():
    base = Profile(neutral=np.zeros(64).tolist(), cheek_neutral=geom(1, 1).tolist())
    f = Calibrator(base, independent=True)
    a = Motion.rest()
    a.cheek_sample = geom(6, -5)
    a.blend[SMILE[0]] = 0.65
    m = f.step(a, 0)[0]
    assert m.corners[0] > 0.9 and m.corners[1] < -0.9
    opposite = copy.deepcopy(m)
    opposite.corners *= -1
    assert vts.channels(between(m, opposite, 0.5)) == vts.NEUTRAL
    assert vts.channels(m)[1:3] == (0, 0)
    assert vts.channels(opposite)[0] == 0 and vts.channels(opposite)[3] == 0
    assert np.all(np.abs(f.step(None, 0.25)[0].corners) < 0.35)
    assert vts.channels(f.step(None, 2)[0]) == vts.NEUTRAL
    std = Calibrator(base).step(a, 0)[0]
    assert std.corners is None
    for expressive in (True, False):
        assert m.packet(expressive=expressive) == std.packet(expressive=expressive)


def test_independent_profile_preserves_rig_and_sibling_settings():
    original = {
        "Name": CORNERS_NAME,
        "ModelID": "before",
        "FileReferences": {"Model": CORNERS_NAME + ".model3.json"},
        "ParameterSettings": [
            {"OutputLive2D": key, "Input": spec[0]} for key, spec in INDEPENDENT.items()
        ]
        + [{"OutputLive2D": "ParamMouthOpenY", "Input": "MouthOpen"}],
    }
    before = copy.deepcopy(original)
    p = make_profile(original, independent=True)
    assert p["Name"] == INDEPENDENT_NAME and original == before
    assert p["ModelID"] != "before"
    assert p["ParameterSettings"][-1] == before["ParameterSettings"][-1]
    for param in p["ParameterSettings"][:5]:
        if param["OutputLive2D"] == "ParamMouthForm":
            assert param["OutputRangeLower"] == param["OutputRangeUpper"]
        else:
            assert param["Input"] in vts.PARAMS
            assert param["Input"] == param["OutputLive2D"].replace("ParamARKit", "MT")
    with pytest.raises(ValueError):
        make_profile(original, corners=True, independent=True)
    original["ParameterSettings"][1]["Input"] = "Custom"
    with pytest.raises(ValueError):
        make_profile(original, independent=True)


class FakeWS:
    def __init__(self):
        self.requests = []

    def send(self, s):
        self.requests.append(json.loads(s))

    def recv(self, timeout):
        r = self.requests[-1]
        return json.dumps(
            {
                "requestID": r["requestID"],
                "messageType": r["messageType"].replace("Request", "Response"),
                "data": {"authenticated": True},
            }
        )


def test_setup_and_inject_only_four_own_inputs(tmp_path, monkeypatch):
    path = tmp_path / "encrypted"
    path.write_bytes(b"test")
    monkeypatch.setattr(vts, "_protect", lambda data, decrypt: data)
    ws = FakeWS()
    api = vts.Vts(ws)
    api.setup(path, prompt=False)
    assert [r["data"]["parameterName"] for r in ws.requests[1:]] == list(vts.PARAMS)
    api.inject((0.5, 0, 0, 0.75))
    d = ws.requests[-1]["data"]
    assert set(d) == {"mode", "parameterValues"} and d["mode"] == "set"
    assert [p["id"] for p in d["parameterValues"]] == list(vts.PARAMS)
    with pytest.raises(ValueError):
        api.inject((1, 0, 0, np.nan))
    with pytest.raises(vts.Denied):
        api.setup(tmp_path / "missing", prompt=False)


def test_latest_only_queue_resets_on_stop():
    link = vts.CornerLink()
    motion = Motion.rest()
    for i in range(40):
        motion.corners = np.array([i / 40, -0.3])
        link.submit(motion)
    assert link.dropped == 39
    sent = []

    class Recorder:
        def inject(self, vals):
            sent.append(vals)
            link.stop()

    link._stream(Recorder())
    assert sent == [(0.975, 0, 0, 0.3, 0, 0, 0, 0, 0, 0), vts.REST]


def test_optional_output_never_changes_standard_route(monkeypatch):
    log = []

    class Link:
        def __init__(self, *, openxr, geometry_keys):
            self.geometry_keys = geometry_keys
            self.openxr = openxr
            assert not openxr

        def start(self):
            log.append("start")

        def submit(self, m):
            log.append(vts.channels(m))

        def stop(self):
            log.append("stop")

    class UDP:
        def sendto(self, p, dst):
            log.append(p)

        def close(self):
            pass

    monkeypatch.setattr(vts, "CornerLink", Link)
    sender = Sender()
    sender.sock.close()
    sender.sock = UDP()
    sender.set_routes([Route(expressive=True)])
    assert not log
    sender.set_routes([Route(expressive=True, independent=True)])
    m = Motion.rest()
    m.corners = np.array([-0.3, 0.45])
    sender.send(m)
    assert log[-2:] == [m.packet(expressive=True), (0, 0.45, 0.3, 0)]
    sender.set_routes([])
    assert log[-1] == "stop"
    sender.close()
    with pytest.raises(ValueError):
        Route(host="192.168.1.10", independent=True, expressive=True)
