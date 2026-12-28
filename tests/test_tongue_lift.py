"""The production CPU model, mouth alignment and output-only curl recovery."""

import numpy as np
import pytest

from src import bundled_mapper, openxr, tongue
from src.calibration import Calibrator, Profile
from src.outputs import Motion
from src.tongue_lift import CurlModel


def test_cpu_model_and_reflection():
    model = CurlModel()
    assert model.session.get_providers() == ["CPUExecutionProvider"]
    pts = np.zeros((729, 2))
    pts[tongue.LANDMARKS] = [[48, 92], [144, 92], [96, 83], [96, 112],
                             [96, 112], [91, 114], [111, 114], [103, 113]]
    image = np.random.default_rng(71).integers(40, 230, (192, 193, 3), dtype=np.uint8)
    sample = tongue.lift_sample(image, pts, model)
    pts[:, 0] = 192 - pts[:, 0]
    pts[[510, 135]] = pts[[135, 510]]
    mirrored = tongue.lift_sample(image[:, ::-1].copy(), pts, model)
    assert len(sample) == 10 and all(isinstance(v, float) for v in sample)
    assert 0 <= sample[3] <= .4
    assert sample[3] == pytest.approx(mirrored[3], abs=1e-5)
    assert sample[6] == pytest.approx(-mirrored[6])
    assert tongue.lift_sample(image, pts + 180, model) is None


def test_model_is_verified_before_opening(tmp_path, monkeypatch):
    invalid = tmp_path / "lift.onnx"
    invalid.write_bytes(b"invalid")
    monkeypatch.setattr(bundled_mapper, "LIFT_PATH", invalid)
    with pytest.raises(ValueError, match="Tongue lift model checksum"):
        CurlModel()


def test_apex_uses_the_existing_mouth_crop_and_rejects_detached_color():
    pts = np.zeros((729, 2))
    pts[tongue.LANDMARKS] = [[48, 92], [144, 92], [96, 83], [96, 112],
                             [96, 112], [91, 114], [111, 114], [103, 113]]
    image = np.full((192, 193, 3), 160, dtype=np.uint8)
    model = CurlModel()
    image[42:59, 101:130] = (110, 75, 212)
    assert tongue.lift_measurements(image, pts, model)[1] is None
    image[59:94, 101:130] = (110, 75, 212)
    sample, (x, confidence) = tongue.lift_measurements(image, pts, model)
    assert sample == tongue.lift_sample(image, pts, model)
    assert x == pytest.approx(.20, abs=.03)
    assert confidence == 1
    _, other = tongue.lift_measurements(image[:, ::-1].copy(), pts, model)
    assert other == pytest.approx((-x, confidence))
    assert tongue.lift_measurements(image, pts + 190, model) == (None, None)


def curl_frame(reach=.55):
    m = Motion.rest()
    m.xr = np.zeros(len(openxr.CHANNELS))
    m.native_xr = np.zeros(68)
    m.xr[tongue.DOWN] = .08
    m.blend[tongue.OUT] = reach
    m.tongue_sample = (0., 0., 0., .31, .99, .99, 0., .23, .27, -.02)
    return m


@pytest.mark.parametrize("phone", [True, False])
def test_apex_follows_axis_and_gain_without_rewriting_xr(phone):
    p = Profile(expression_response=True, iphone_axes=phone)
    raw = curl_frame()
    raw.tongue_apex = (.25, .75)
    p.xr_gains[tongue.LEFT] = .6
    cal = Calibrator(p, hybrid=True)
    m = cal.step(raw, 0.)[0]
    assert m.tongue_apex == pytest.approx((-.15 if phone else .15, .75))
    assert raw.tongue_apex == (.25, .75)
    assert m.xr[tongue.LEFT] == m.xr[tongue.RIGHT] == 0
    p.xr_gains[tongue.LEFT] = 0.
    assert cal.step(raw, .03)[0].tongue_apex[0] == 0
    assert Calibrator(p).step(raw, .06)[0].tongue_apex is None
    p.expression_response = False
    assert cal.step(raw, .09)[0].tongue_apex is None


@pytest.mark.parametrize("event", ["absent", "invalid", "lost", "registration", "gap"])
def test_apex_does_not_hold_a_stale_direction(event):
    p = Profile(expression_response=True)
    cal = Calibrator(p, hybrid=True)
    raw = curl_frame()
    raw.tongue_apex = (.24, 1.)
    assert cal.step(raw, 0.)[0].tongue_apex == (.24, 1.)
    if event == "registration":
        cal.start()
        assert cal.step(raw, .02)[0].tongue_apex is None
        return
    if event == "lost":
        assert cal.step(None, .02)[0].tongue_apex is None
    elif event != "gap":
        raw.tongue_apex = None if event == "absent" else (np.nan, 1.)
        assert cal.step(raw, .02)[0].tongue_apex is None
    raw.tongue_apex = (-.03, 1.)
    out = cal.step(raw, .11 if event == "gap" else .04)[0]
    assert out.tongue_apex == Calibrator(p, hybrid=True).step(raw, 0.)[0].tongue_apex


def test_apex_smooths_centre_noise_but_keeps_a_sweep_responsive():
    cal = Calibrator(Profile(expression_response=True), hybrid=True)
    raw = curl_frame()
    def side(x, t):
        raw.tongue_apex = (x, 1.)
        return cal.step(raw, t)[0].tongue_apex[0]

    assert abs(side(.05, 0.)) < .04
    assert abs(side(-.05, .04)) < .018
    assert side(.23, .08) > .18
    assert side(-.08, .12) < -.04


@pytest.mark.parametrize("hz", [24, 60, 120])
def test_curl_requires_recent_extension_and_expires(hz):
    p = Profile(expression_response=True)
    cal = Calibrator(p, hybrid=True)
    assert cal.step(curl_frame(0.), 0.)[0].xr[tongue.UP] == 0.
    m = curl_frame()
    data = m.xr.copy()
    result = cal.step(m, 1.)[0]
    assert result.xr[tongue.UP] > .28 and result.xr[tongue.DOWN] < .02
    np.testing.assert_array_equal(result.xr[[tongue.LEFT, tongue.RIGHT]], [0., 0.])
    np.testing.assert_array_equal(m.xr, data)
    assert not m.native_xr.any() and cal.xr_state[tongue.UP] == 0.
    assert result.tongue_sample is None
    assert cal.step(curl_frame(0.), 1. + 1 / hz)[0].xr[tongue.UP] > .18
    for i in range(2, hz):
        result = cal.step(curl_frame(0.), 1. + i / hz)[0]
    assert result.xr[tongue.UP] == 0.


@pytest.mark.parametrize("event", ["disabled", "up", "out", "gap", "lost", "registration", "bad"])
def test_curl_has_no_stale_response(event):
    p = Profile(expression_response=True)
    cal = Calibrator(p, hybrid=True)
    cal.step(curl_frame(), 0.)
    m = curl_frame()
    if event == "disabled":
        p.expression_response = False
    elif event == "up":
        p.xr_gains[tongue.UP] = 0.
    elif event == "out":
        p.gains[tongue.OUT] = 0.
    elif event == "gap":
        assert cal.step(curl_frame(0.), .2)[0].xr[tongue.UP] == 0.
        return
    elif event == "lost":
        cal.step(None, .01)
        m = curl_frame(0.)
    elif event == "registration":
        cal.start()
    else:
        m.tongue_sample = (*m.tongue_sample[:3], np.nan, *m.tongue_sample[4:])
    assert cal.step(m, .02)[0].xr[tongue.UP] == 0.
