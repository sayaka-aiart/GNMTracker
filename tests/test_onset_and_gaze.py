"""Causal tracking with no device input or future samples."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg.lapack import sposv

from src import response as r
from src.calibration import Profile
from src.fit import LandmarkFit
from src.outputs import Motion
from src.pipeline import Pipeline


def calibrated():
    ref = [0.0] * 64
    ref[r.LIDS[0]] = ref[r.LIDS[1]] = 0.15
    return Profile(neutral=ref, strength=100, smooth=38, expression_response=True)


def seal(side=None):
    m = Motion.rest()
    m.cheeks = np.zeros(2)
    m.chewing = np.zeros(3)
    m.blend[r.OPEN] = m.blend[r.CLOSE] = 0.05
    m.blend[r.PUCKER] = 0.43 if side is None else 0.25
    if side is not None:
        m.blend[r.PRESS[side]] = 0.29
        m.blend[r.MOUTH[side]] = 0.20
        m.blend[r.JAW[side]] = 0.045
    return m


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("hz", [30, 60])
def test_shift_after_rounding_needs_confirmation_and_expires(side, hz):
    p, state = calibrated(), r.PressureFilter()

    def feed(m, i):
        return r.balance(m, p, state, i / hz)

    m = seal(side)
    assert feed(seal(), 0).blend[r.PUFF] == 0
    assert feed(m, 1).blend[r.PUFF] == 0
    out = feed(m, 2)
    assert 0.30 < out.cheeks[side] == out.blend[r.PUFF] == out.chewing[side] < 0.5
    assert out.cheeks[1 - side] == 0
    assert out.blend[r.PUCKER] == m.blend[r.PUCKER]
    for i in range(3, hz):
        last = feed(m, i)
    assert last.blend[r.PUFF] == 0
    assert m.blend[r.PUFF] == 0
    m.cheeks[side] = m.blend[r.PUFF] = 0.66
    assert feed(m, hz).cheeks[side] == 0.66


@pytest.mark.parametrize(
    "veto",
    [
        "kiss",
        "no_prime",
        "open",
        "smile",
        "jaw",
        "reverse",
        "pause",
        "missing",
        "smooth_off",
        "individual",
        "disabled",
        "dimple",
        "pose",
        "stale",
    ],
)
def test_no_phantom_cheek_on_interruption_or_unrelated_lip_activity(veto):
    p, state = calibrated(), r.PressureFilter()
    if veto == "smooth_off":
        p.smooth = 0
    if veto == "individual":
        p.cheek_full = [0.6, 0.5]
    if veto == "disabled":
        p.gains[r.PUFF] = 0
    if veto != "no_prime":
        r.balance(seal(), p, state, 0)
    m = seal(0)
    r.balance(m, p, state, 0.017)
    now = 0.034
    if veto == "missing":
        r.balance(Motion.rest(), p, state, None)
    if veto == "reverse":
        m = seal(1)
    if veto == "pause":
        now = 0.19
    if veto == "stale":
        now = 0.01
    if veto == "pose":
        m.pose[1] = 26
    key = {
        "kiss": r.PUCKER,
        "smile": r.SMILE[1],
        "open": r.OPEN,
        "jaw": r.JAW[0],
        "dimple": r.DIMPLE[1],
    }.get(veto)
    if key is not None:
        m.blend[key] = 0.7
    assert r.balance(m, p, state, now).blend[r.PUFF] == 0
    assert r.balance(seal(0), p, state, now + 0.016).blend[r.PUFF] == 0


@pytest.mark.parametrize("side", [0, 1])
def test_looking_up_requires_local_lid_evidence_and_never_latches(side):
    p, s = calibrated(), r.PressureFilter()
    m = Motion.rest()
    m.pose[0] = 16
    m.blend[list(r.UP)] = 0.6
    m.blend[list(r.WIDE)] = 0.44
    assert not r.balance(m, p, s, 0.0).blend[list(r.EYE_SQUINT)].any()
    k = r.EYE_SQUINT[side]
    m.blend[k] = 0.18
    m.blend[r.WIDE[side]] = 0.07
    r.balance(m, p, s, 0.016)
    m.blend[k] = 0
    m.blend[r.WIDE[side]] = 0.47
    v = r.balance(m, p, s, 0.033)
    assert v.blend[k] > 0.50 and v.blend[r.EYE_SQUINT[1 - side]] == 0
    np.testing.assert_array_equal(v.blend[list(r.WIDE)], m.blend[list(r.WIDE)])
    np.testing.assert_array_equal(v.blend[list(r.UP)], m.blend[list(r.UP)])
    for i in range(3, 29):
        v = r.balance(m, p, s, i / 60)
    assert v.blend[k] == 0


@pytest.mark.parametrize(
    "veto",
    [
        "closed",
        "no_pitch",
        "gaze_away",
        "head_only",
        "wide_only",
        "lost",
        "gain",
        "smooth",
    ],
)
def test_upward_contraction_reset_and_vetoes(veto):
    p, s = calibrated(), r.PressureFilter()
    m = Motion.rest()
    m.pose[0] = 17
    m.blend[list(r.UP)] = 0.55
    k = r.EYE_SQUINT[0]
    m.blend[k] = 0.17
    if veto == "wide_only":
        m.blend[r.WIDE[0]] = 0.5
    r.balance(m, p, s, 0)
    m.blend[k] = 0
    if veto == "lost":
        r.balance(Motion.rest(), p, s, None)
    if veto == "closed":
        m.blend[r.LIDS[0]] = 0.95
    if veto == "no_pitch":
        m.pose[0] = 0
    if veto == "gaze_away":
        m.blend[r.UP[1]] = 0
    if veto == "head_only":
        m.blend[list(r.UP)] = 0
    if veto == "gain":
        p.gains[k] = 0
    if veto == "smooth":
        p.smooth = 0
    assert r.balance(m, p, s, 0.016).blend[k] == 0


@pytest.mark.parametrize("side", [0, 1])
def test_tilted_downward_gaze_preserves_true_closure_and_registered_span(side):
    p = calibrated()
    m = Motion.rest()
    m.pose[0] = -17
    m.blend[list(r.DOWN)] = [0.26, 0.37]
    m.blend[r.LIDS] = [0.76, 0.8]
    assert max(r.balance(m, p).blend[r.LIDS]) < 0.5
    p.closed = [0.81, 0.88]
    np.testing.assert_array_equal(r.balance(m, p).blend[r.LIDS], m.blend[r.LIDS])
    p.closed = None
    m.blend[r.LIDS[side]] = 1
    assert r.balance(m, p).blend[r.LIDS[side]] == 1
    m.blend[r.LIDS[1 - side]] = 0.01
    np.testing.assert_array_equal(r.balance(m, p).blend[r.LIDS], m.blend[r.LIDS])


def test_lip_pull_inhibits_only_supplementary_blink_and_releases():
    p, s = calibrated(), r.PressureFilter()
    m = seal(1)
    m.blend[r.PRESS[1]] = 0.8
    m.blend[r.DIMPLE[0]] = 0.38
    r.balance(m, p, s, 1)
    blink = Motion.rest()
    blink.blend[r.LIDS] = [0.84, 0.34]
    assert r.balance(blink, p, s, 1.04).blend[r.LIDS[1]] == 0.34
    for i in range(2, 6):
        v = r.balance(blink, p, s, 1 + i * 0.04)
    assert v.blend[r.LIDS[1]] > 0.7


def test_weighted_system_matches_two_coordinate_solve_and_reuses_only_scratch():
    rng = np.random.default_rng(720)
    n, k = 729, 106
    fit = LandmarkFit.__new__(LandmarkFit)
    fit._weighted = np.empty((2 * n, k), dtype="f")
    fit.diag = rng.uniform(1, 10, k).astype("f")
    fit._system = np.full((k, k), np.nan, dtype="f", order="F")
    for mask in (0, 1, 0):
        design = rng.normal(size=(2 * n, k)).astype("f")
        error = rng.normal(size=2 * n).astype("f")
        weights = rng.uniform(0.1, 2.0, n).astype("f")
        if mask:
            weights[::5] = 0
        prior = rng.normal(size=k).astype("f")
        aw = design * np.repeat(np.sqrt(weights), 2)[:, None]
        gram = aw.T @ aw
        gram.flat[:: k + 1] += fit.diag
        b = design.T @ (error * np.repeat(weights, 2))
        expected = sposv(gram.T, b + prior)[1]
        result = fit._solve(design, error, weights, prior)
        np.testing.assert_allclose(result, expected, rtol=2e-5, atol=1e-7)
        assert np.isfinite(result).all()


@pytest.mark.parametrize("fail", [False, True])
def test_prediction_pressure_is_cleared_after_success_or_error(fail):
    stop = threading.Event()

    def predict(obs):
        assert pipe.predicting.is_set()
        if fail:
            raise ValueError("test")
        return {"output": True}

    pipe = Pipeline(SimpleNamespace(predict=predict), stop, 60, live=True)
    frame = (None, 1.0, 1, 0, SimpleNamespace(prepared={}, prior=None))
    pipe.cropped.put(frame)
    pipe.forward = lambda *args: stop.set()
    if fail:
        with pytest.raises(ValueError, match="test"):
            pipe.prefetch()
    else:
        pipe.prefetch()
        assert frame[-1].prior == {"output": True}
    assert not pipe.predicting.is_set()


@pytest.mark.parametrize(
    "live,hz,elapsed_ms,busy,queued,may_check_pan",
    [
        (True, 60, 4, True, False, False),
        (True, 60, 10, False, False, False),
        (True, 60, 10, True, False, True),
        (True, 60, 4, False, True, True),
        (True, 60, 18, False, False, True),
        (True, 30, 45, True, True, False),
        (False, 60, 45, True, True, False),
    ],
)
def test_pan_requires_actual_live_pressure(
    live, hz, elapsed_ms, busy, queued, may_check_pan, monkeypatch
):
    from src import pipeline

    stop = threading.Event()
    tracker = SimpleNamespace(adaptive=False, prepare_crop=lambda _: None)
    pipe = Pipeline(tracker, stop, hz, live=live)
    monkeypatch.setattr(
        pipeline, "time", SimpleNamespace(perf_counter=lambda: 1 + elapsed_ms / 1000)
    )
    if busy:
        pipe.predicting.set()
    if queued:
        pipe.cropped.put(object())
    obs = SimpleNamespace(pan=False)
    pipe.measured.put((None, 1.0, 0, 0, obs))
    pipe.forward = lambda *args: stop.set()
    pipe.prepare()
    assert obs.pan is may_check_pan
