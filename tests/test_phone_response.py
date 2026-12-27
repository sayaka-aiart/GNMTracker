"""Face response and camera control regressions. No real camera, GPU or network."""

import queue
import threading
from dataclasses import replace

import numpy as np
import pytest

from src import geometry, openxr, runtime
from src.app import camera_profile
from src.calibration import GAZE, Calibrator, Profile, gaze_channels
from src.cheeks import EDGE_Q, EDGE_X, LIFT, OUTER_X, PATCH_X, QUALITY
from src.comparison import Capture
from src.exposure import Exposure, Setting
from src.iphone import parse_packet
from src.outputs import INDEX, Motion
from src.pipeline import Pipeline
from src.resample import between
from src.response import apply, native_profile, reflect
from src.vts_direct import values


def test_reflection_round_trip_and_eye_axes():
    m = Motion(
        np.linspace(0, 1, 52),
        np.arange(12.0),
        np.array([0.2, 0.9]),
        corners=np.array([0.5, -0.3]),
        mouth_position=np.array([-0.4, 0.7, 0.3]),
        chewing=np.array([0.9, 0.2, -0.4]),
        xr=np.arange(len(openxr.NAMES)),
        geometry=np.arange(geometry.COUNT),
        native_xr=np.arange(68.0),
        gaze_scale=np.array([[1, 2, 2, 1], [1, 1, 1, 2]]),
    )
    a = reflect(m)
    b = reflect(a)
    for field in (
        "pose",
        "blend",
        "cheeks",
        "corners",
        "mouth_position",
        "chewing",
        "xr",
        "geometry",
        "gaze_scale",
        "native_xr",
    ):
        np.testing.assert_array_equal(getattr(b, field), getattr(m, field))
    np.testing.assert_array_equal(a.pose, [0, -1, -2, -3, 4, 5, 9, -10, -11, 6, -7, -8])
    np.testing.assert_array_equal(a.mouth_position, [0.4, 0.7, -0.3])
    assert (
        a.geometry[geometry.INDEX["LipSkew"]] == -m.geometry[geometry.INDEX["LipSkew"]]
    )
    assert (
        a.geometry[geometry.INDEX["Vergence"]] == m.geometry[geometry.INDEX["Vergence"]]
    )
    assert (
        a.xr[openxr.NAMES.index("lip_suck_lt")]
        == m.xr[openxr.NAMES.index("lip_suck_rt")]
    )
    assert a.native_xr is m.native_xr
    for s in ("jaw", "eyeBlink", "eyeLookOut", "mouth", "mouthFrown", "mouthSmile"):
        assert a.blend[INDEX[s + "Left"]] == m.blend[INDEX[s + "Right"]]


def test_corrected_result_reaches_comparison_vts_and_both_udp_versions():
    p = camera_profile({"smooth": 0, "strength": 100})
    p.gains[INDEX["mouthLeft"]] = 0.5
    f = Calibrator(native_profile(p), independent=True)
    m = Motion.rest()
    m.pose[:] = (10, 12, 5, 0, 0, 0, 1, 17, 2, 5, 23, 4)
    m.blend[INDEX["mouthRight"]] = 0.8
    m.blend[INDEX["eyeBlinkLeft"]] = 0.24
    a = f.step(m, 0.01)[0]
    assert a.blend[INDEX["mouthLeft"]] == pytest.approx(0.4)
    vts = values(a)
    assert vts["MouthX"] == pytest.approx(0.4) and vts["FaceAngleX"] == -12
    assert vts["EyeOpenLeft"] == pytest.approx(values(Motion.rest())["EyeOpenLeft"])
    assert vts["EyeOpenRight"] < vts["EyeOpenLeft"]
    cap = Capture()
    cap.web(0.05, 0.01, 1, a, True)
    sample = cap.read(0, 1).web.x[0]
    for version in (True, False):
        decoded = parse_packet(a.packet(version))
        np.testing.assert_allclose(sample, decoded, atol=0.50001)
    np.testing.assert_allclose(
        a.blend[GAZE], gaze_channels(a.pose[6:].reshape(2, 3)[::-1])
    )
    np.testing.assert_allclose(between(a, a, 0.5).blend, a.blend)
    assert p.gains[INDEX["mouthRight"]] == 1


def test_camera_profile_preserves_prior_overrides():
    assert camera_profile().iphone_axes
    assert not camera_profile({"signs": [1, -1, 1]}).iphone_axes
    assert not camera_profile({"iphone_axes": False}).iphone_axes
    with pytest.raises(ValueError):
        Profile(camera_exposure=1).validate()


def test_frown_from_same_side_contour_only():
    baseline = np.zeros((2, 10))
    baseline[:, [QUALITY, EDGE_Q]] = 1
    p = Profile(
        strength=100,
        smooth=0,
        expression_response=True,
        neutral=[0] * 64,
        cheek_neutral=baseline.tolist(),
    )
    m = Motion.rest()
    m.cheeks = np.zeros(2)
    m.cheek_sample = baseline.copy()
    m.cheek_sample[0, LIFT] = -1.5
    f = Calibrator(p)
    out = f.step(m, 0)[0]
    assert 0.18 < out.blend[INDEX["mouthFrownLeft"]] < 0.4
    assert out.blend[INDEX["mouthFrownRight"]] == 0
    m.blend[INDEX["mouthPucker"]] = 0.85
    assert f.step(m, 0.05)[0].blend[INDEX["mouthFrownLeft"]] == 0
    m.blend.fill(0)
    m.cheek_sample[0, QUALITY] = 0
    assert f.step(m, 0.1)[0].blend[INDEX["mouthFrownLeft"]] == 0


def test_one_cheek_evidence_and_registered_range():
    m = Motion.rest()
    m.cheeks = np.array([0.95, 0.01])
    p = Profile(expression_response=True)
    assert 0.30 < apply(m, p).cheeks[0] < 0.45
    assert apply(m, p, np.array([1, 0])).cheeks[0] == 0.95
    assert apply(m, replace(p, cheek_full=[4, 4])).cheeks[0] == 0.95
    base = np.zeros((2, 10))
    base[:, [QUALITY, EDGE_Q]] = 1
    p = replace(p, neutral=[0] * 64, cheek_neutral=base.tolist(), strength=100)
    f = Calibrator(p)
    m.cheeks[:] = 0
    m.cheek_sample = base.copy()
    f.step(m, 0)
    m.cheek_sample[0, [PATCH_X, EDGE_X, OUTER_X]] = 5
    for i in range(1, 35):
        out = f.step(m, i / 60)[0]
    assert out.cheeks[0] > 0.93 and out.cheeks[1] == 0
    assert out.blend[INDEX["cheekPuff"]] == out.cheeks[0]


def test_response_curves_are_monotonic_and_bounded():
    p = Profile(expression_response=True)
    channels = [INDEX[k] for k in ["eyeBlinkLeft", "mouthPucker", "cheekPuff"]]
    output = []
    for v in np.linspace(0, 1, 101):
        m = Motion.rest()
        m.blend[channels[:2]] = v
        m.blend[INDEX["mouthFunnel"]] = 0.45
        blink, pucker = apply(m, p).blend[channels[:2]]
        m.blend[channels[1]] = 0
        m.cheeks = np.array([v, 0])
        puff = apply(m, p).cheeks[0]
        output.append([blink, pucker, puff])
    a = np.asarray(output)
    assert np.all((0 <= a) & (a <= 1)) and (np.diff(a, axis=0) >= -1e-8).all()
    assert not a[0].any() and a[-1, 0] == a[-1, 1] == 1
    assert a[30, 0] < 0.18 and a[30, 1] > 0.50


class FakeDriver:
    def __init__(self):
        self.now = Setting(-5, 1, 3)
        self.closed = False
        self.writes = []

    def property_io(self, name, setting=None):
        assert name == "exposure"
        if setting is None:
            return self.now
        self.now = replace(setting, capabilities=3)
        self.writes.append((setting.value, setting.flags))

    def close(self):
        self.closed = True


def test_camera_restores_driver_after_read_error(monkeypatch):
    dev = FakeDriver()
    stop = threading.Event()
    source = runtime.Source("camera", "fake", (1920, 1080, 60), True, exposure=-6)

    class Broken:
        released = False

        def read(self):
            assert dev.now == Setting(-6, 2, 3)
            raise RuntimeError("intentional")

        def release(self):
            self.released = True

    cap = Broken()
    monkeypatch.setattr(runtime, "open_capture", lambda src: cap)
    monkeypatch.setattr(runtime, "Exposure", lambda path: Exposure(path, lambda p: dev))
    r = runtime.Reader(source, stop)
    r.run()
    assert dev.writes == [(-6, 2), (-5, 1)]
    assert dev.closed and cap.released and r.error == "intentional" and stop.is_set()


def test_manual_camera_already_fixed_and_unsupported():
    d = FakeDriver()
    d.now = Setting(-7, 2, 3)
    e = Exposure("path", lambda p: d)
    e.apply("exposure", -7)
    assert not d.writes
    e.apply("exposure", -6)
    e.close()
    assert d.writes == [(-6, 2), (-7, 2)] and d.closed
    d = FakeDriver()
    d.now = Setting(-7, 1, 1)
    e = Exposure("path", lambda p: d)
    with pytest.raises(OSError):
        e.apply("exposure", -6)
    e.close()
    assert d.closed and not d.writes


@pytest.mark.parametrize(
    "camera,rate,value", [(False, 60, -6), (True, 30, -6), (True, 60, 0)]
)
def test_video_or_inactive_exposure_never_opens_control(
    monkeypatch, camera, rate, value
):
    src = runtime.Source("demo", "path", (1920, 1080, rate), camera, exposure=value)
    monkeypatch.setattr(
        runtime, "Exposure", lambda path: pytest.fail("unexpected control")
    )
    assert runtime.Reader(src, threading.Event()).configure_exposure() is None


def test_camera_overrun_keeps_recent_frames_and_archive_keeps_all(monkeypatch):
    monkeypatch.setattr("src.pipeline.time.perf_counter", lambda: 5.0)
    for live in [False, True]:
        pipeline = Pipeline(None, threading.Event(), live=live)
        q = queue.Queue()
        for t in (4.7, 4.88, 4.95, 4.98):
            q.put((None, t))
        assert pipeline.pull(q)[1] == (4.95 if live else 4.7)
        assert pipeline.pull(q)[1] == (4.98 if live else 4.88)
        q.put((None, 4.0))
        if live:
            assert pipeline.pull(q)[1] == 4.0
