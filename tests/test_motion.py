import json
import socket
from contextlib import ExitStack

import numpy as np
import pytest

from src.calibration import Calibrator, Profile
from src.outputs import INDEX, NAMES, WIRE, Motion, Retarget, Route, Sender
from src.paths import MODELS


def test_mapping():
    names = json.loads((MODELS / "mapper/metadata.json").read_text())["output_expression_names"]
    assert len(names) == 68
    assert len(NAMES) == len(set(WIRE)) == 52
    xr = np.zeros(68)
    for n in [
        "lip_corner_puller_l",
        "jaw_sideways_left",
        "lip_funneler_lb",
        "eyes_look_left_l",
        "eyes_look_left_r",
    ]:
        xr[names.index(n)] = 1
    out = dict(zip(WIRE, Retarget(names)(xr)))
    assert out["mouthSmile_L"] == out["eyeLookOut_L"] == out["eyeLookIn_R"] == out["jawLeft"] == 1
    assert out["mouthSmile_R"] == out["eyeLookIn_L"] == 0 and out["mouthFunnel"] == 0.25


def test_wire():
    m = Motion.rest()
    m.blend[INDEX["jawOpen"]] = 0.724
    m.blend[INDEX["eyeBlinkLeft"]] = 2
    m.blend[INDEX["mouthPucker"]] = -0.5
    m.pose[:] = np.arange(12) - 1
    a = m.packet().decode("ascii").split("|")
    assert len(a) == 56
    assert {"mouthPucker-0", "jawOpen-72", "eyeBlink_L-100", "mouthLeft-0", "jawRight-0"} <= set(a)
    assert a[-4] == "=head#-1.000000,0.000000,1.000000,2.000000,3.000000,4.000000"
    assert a[-3].startswith("rightEye#5.") and a[-2].startswith("leftEye#8.")
    assert b"jawOpen&72|" in m.packet(True)
    m.pose[0] = np.nan
    with pytest.raises(ValueError):
        m.packet()


def test_two_live_receivers_and_stop():
    with ExitStack() as stack:
        destinations = []
        receivers = []
        for i in range(2):
            sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            sock.bind(("127.0.0.1", 0))
            sock.settimeout(0.4)
            receivers.append(sock)
            destinations.append(Route(*sock.getsockname(), bool(i)))
        sender = Sender()
        with pytest.raises(ValueError):
            sender.set_routes([destinations[0]] * 2)
        sender.set_routes(destinations)
        frame = Motion.rest()
        frame.blend[:] = 1.0
        sender.send(frame)
        sender.close()
        for i, sock in enumerate(receivers):
            assert sock.recv(1500) == frame.packet(bool(i))
            assert sock.recv(1500) == Motion.rest().packet(bool(i))


@pytest.mark.parametrize(
    "host,port",
    [("0.0.0.0", 123), ("127.0.0.1", 0), ("127.0.0.1", 88888), ("224.0.1.1", 100), ("abc", 300)],
)
def test_bad_target(host, port):
    with pytest.raises(ValueError):
        Route(host, port)


def test_reference_and_loss():
    c = Calibrator(Profile(strength=100, smooth=0))
    m = Motion(np.full(52, 0.1), np.arange(12) * 0.1)
    c.start()
    for i in range(14):
        out, progress, ref = c.step(m, i * 0.095)
    assert progress == 1 and len(ref) == 64
    assert np.allclose(out.pose, 0) and np.allclose(out.blend, 0)
    m.blend[INDEX["jawOpen"]] = 0.55
    m.pose[1] += 14
    out, _, _ = c.step(m, 2)
    assert out.blend[INDEX["jawOpen"]] == pytest.approx(0.5)
    assert out.pose[1] == pytest.approx(14)
    assert np.allclose(c.step(None, 2.05)[0].blend, out.blend)
    assert np.allclose(c.step(None, 3)[0].blend, 0)


def test_interrupted_reference():
    c = Calibrator(Profile())
    c.start()
    for i in range(16):
        c.step(Motion.rest(), 0.05 * i)
    c.step(None, 0.8)
    for i in range(14):
        c.step(Motion.rest(), 0.85 + 0.05 * i)
    assert c.profile.neutral is None


def test_smoothing_and_gain():
    p = Profile()
    c = Calibrator(p)
    m = Motion.rest()
    c.step(m, 0)
    m.blend[:] = 0.4
    p.gains[0] = 0.0
    p.gains[1] = 1.5
    out, _, _ = c.step(m, 1 / 60)
    assert 0 == out.blend[0] < out.blend[2] < out.blend[1] < 0.66
    assert out.blend[INDEX["eyeBlinkRight"]] > out.blend[2]
    with pytest.raises(ValueError):
        Profile(gains=[-0.2] * 52).validate()


def test_bilateral_closure_and_rejection():
    from src.calibration import LIDS

    p = Profile(neutral=[0.0] * 64, strength=100, smooth=0)
    c = Calibrator(p)
    m = Motion.rest()
    c.start(eyes=True)
    for i in range(17):
        if i == 4:
            m.blend[LIDS] = [0.54, 0.72]
        out, _, ref = c.step(m, i / 10)
    assert ref == [0.54, 0.72]
    assert np.allclose(out.blend[LIDS], 1)
    m.blend[LIDS] = [0.54, 0]
    out, _, _ = c.step(m, 1.7)
    assert np.allclose(out.blend[LIDS], [1, 0])
    c.start(eyes=True)
    for i in range(17):
        _, _, ref = c.step(m, 2 + i * 0.101)
    assert ref == [] and p.closed == [0.54, 0.72]
