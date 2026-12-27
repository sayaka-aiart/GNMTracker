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


def curl_frame(reach=.55):
    m = Motion.rest()
    m.xr = np.zeros(len(openxr.CHANNELS))
    m.native_xr = np.zeros(68)
    m.xr[tongue.DOWN] = .08
    m.blend[tongue.OUT] = reach
    m.tongue_sample = (0., 0., 0., .31, .99, .99, 0., .23, .27, -.02)
    return m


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
