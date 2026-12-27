"""Regressions for the adopted Hybrid · Edge estimator and bundled response."""
import threading
from unittest.mock import patch

import numpy as np
import pytest

from src import bundled_mapper, geometry, lip_contact as lips
from src.calibration import Profile
from src.direct_mapper import MapperEyelids, MapperOverride
from src.hybrid import MotionEstimator
from src.outputs import Motion
from src.response import BLEND
from src.teacher_response import LID, PUCKER, SMILE, TIGHT, Recovery, closure
from src.regional import LID_SHAPE
from src.tracker import Tracker
from tools import package_windows


def measurement():
    m = Motion.rest()
    m.geometry_sample = geometry.Sample(np.zeros(geometry.COUNT), np.ones(geometry.COUNT))
    for _, top, _ in LID_SHAPE:
        m.geometry_sample.raw[top] = 8.
    return m


def test_cpu_prior_only_loads_pinned_inference_weights():
    path = bundled_mapper.HYBRID_PATH
    bundled_mapper.verify_hybrid(path.read_bytes())
    with pytest.raises(ValueError, match="checksum"):
        bundled_mapper.verify_hybrid(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="hybrid_v4"):
        package_windows.validate(set(package_windows.FILES) - {bundled_mapper.HYBRID_FILE})
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == {
            "ids", "mean", "down", "up", "bias", "head_mean", "head_scale",
            "head_offset", "head_spread", "head_w0", "head_b0", "head_w2",
            "head_b2", "head_w4", "head_b4",
        }
        assert all(np.isfinite(z[k]).all() for k in z.files)
        ids = z["ids"]
        assert ids.shape == (729,) and (z["head_scale"] > 0).all()
    with pytest.raises(ValueError, match="order"):
        MotionEstimator(ids[::-1])
    estimator = MotionEstimator(ids)
    assert estimator.up.shape == (64, 383)
    assert estimator.estimate(np.zeros((729, 2)), np.eye(3)) is None
    assert estimator.estimate(np.full((729, 2), np.nan), np.eye(3)) is None


def test_hybrid_uses_original_metadata_and_bundled_directml_backend():
    with (
        patch("src.tracker.landmarks.LandmarkModel.from_custom_dir") as glr,
        patch("src.tracker.load_detector"),
        patch("src.tracker.Mapper"),
        patch("src.tracker.LandmarkFit"),
        patch("src.tracker.MotionEstimator") as estimator,
    ):
        ids = np.arange(729)
        glr.return_value.decoder.metadata.landmark_indices = ids
        t = Tracker()
        t.prime(threading.Event())
        t.close()
        assert glr.call_args.args[0].parts[-4:] == ("v4_0", "landmarks", "head", "edge_xxs")
        assert glr.call_args.kwargs["backend_cls"].__name__ == "DirectMLBackend"
        assert t.estimator is estimator.return_value
        glr.assert_called_once()
        np.testing.assert_array_equal(estimator.call_args.args[0], ids)
        glr.return_value.backend.prime.assert_called_once()
        glr.return_value.backend.close.assert_called_once()


@pytest.mark.parametrize("guard", [
    "no_reference", "no_geometry", "low_confidence", "nonfinite",
    "open_mid", "open_left", "open_right", "tongue", "large", "raw_open", "sealed",
])
def test_guarded_or_uncertain_contact_preserves_every_channel(guard):
    m = measurement()
    sample = m.geometry_sample
    neutral = np.zeros(geometry.COUNT)
    y = m.blend.copy()
    y[lips.JAW], y[lips.CLOSE] = .08, .01
    if guard == "no_reference":
        neutral = None
    elif guard == "no_geometry":
        m.geometry_sample = None
    elif guard == "low_confidence":
        sample.confidence[lips.LEFT] = .25
    elif guard == "nonfinite":
        sample.raw[lips.CENTER] = np.nan
    elif guard.startswith("open_"):
        sample.raw[{"open_mid": lips.CENTER, "open_left": lips.LEFT, "open_right": lips.RIGHT}[guard]] = 4
    elif guard == "tongue":
        m.blend[lips.TONGUE] = .06
    elif guard == "large":
        y[lips.JAW] = .22
    elif guard == "raw_open":
        m.blend[lips.JAW] = .12
    elif guard == "sealed":
        y[lips.CLOSE] = .10
    expected = y.copy()
    lips.Contact().apply(y, m, neutral, 0.)
    np.testing.assert_array_equal(y, expected)


def test_contact_does_not_cut_off_a_fast_transition_or_carry_over_after_tracking_loss():
    m = measurement()
    state = lips.Contact()
    neutral = np.full(geometry.COUNT, 1.8)
    steps = [(0., 3.2, 0.), (.04, 1.7, 0.), (.08, 1.7, .08), (.12, 3.2, 0.), (.30, 1.7, .08)]
    for t, gap, expected in steps:
        y = m.blend.copy()
        y[lips.JAW] = .08
        m.geometry_sample.raw[lips.CENTER] = gap
        state.apply(y, m, neutral, t)
        assert y[lips.CLOSE] == expected and y[lips.JAW] == .08


@pytest.mark.parametrize("iphone", [False, True])
def test_only_bundled_hybrid_adjusts_mouthclose_and_respects_gains(iphone):
    model = bundled_mapper.load()
    raw = measurement()
    y = raw.blend.copy()
    y[lips.JAW], y[lips.CLOSE] = .08, .01
    p = Profile(iphone_axes=iphone, geometry_neutral=np.zeros(geometry.COUNT))
    original = y.copy()

    def run(hybrid=True, bundled=True, teacher=True, trial=False):
        mapper = MapperOverride(model, trial, bundled=bundled, teacher=teacher)
        with patch.object(type(model), "predict", return_value=y[BLEND]):
            result = mapper.apply(Motion.rest(), None, p, eyelids=MapperEyelids(),
                                  measurement=raw, now=1., hybrid=hybrid)
        return result.blend

    for option in (dict(hybrid=False), dict(bundled=False), dict(teacher=False), dict(trial=True)):
        np.testing.assert_allclose(run(**option), y)
    expected = y.copy()
    expected[lips.CLOSE] = y[lips.JAW]
    np.testing.assert_allclose(run(), expected)
    p.gains[lips.CLOSE] = 0
    assert run()[lips.CLOSE] == 0
    np.testing.assert_array_equal(original, y)
    assert not raw.blend.any()


def test_learned_response_uses_geometry_for_squint_and_protects_open_mouth():
    m = measurement()
    y = m.blend.copy()
    y[lips.JAW] = .25
    y[SMILE[0]] = m.blend[SMILE[0]] = .55
    state = Recovery()
    state.apply(y, m, 1.)
    assert not y[TIGHT[0]] and y[lips.JAW] == .25
    m.geometry_sample.raw[LID_SHAPE[0][1]] = 6
    state.apply(y, m, 1.02)
    assert 0 < y[TIGHT[0]] <= .19 and y[lips.JAW] == .25
    assert not y[LID[1]] and not y[PUCKER]


def test_measured_closure_completes_a_weak_blink_on_that_eye_only():
    m = measurement()
    m.blend[LID[0]] = 1.
    y = m.blend.copy()
    y[LID[0]], y[LID[1]] = .5, .12
    state = Recovery()
    state.apply(y, m, 1.)
    assert y[LID[0]] == pytest.approx(.9) and y[LID[1]] == .12
    # The next open sample keeps none of the added closure.
    m.blend[LID[0]] = .1
    y[LID[0]] = .12
    state.apply(y, m, 1.016)
    assert y[LID[0]] <= .12


def test_closure_leaves_open_eyes_alone_and_discounts_a_squint():
    assert not any(closure(lid, 0.) for lid in (0., .25, .5))
    steps = [closure(lid, .2) for lid in np.linspace(.5, 1., 26)]
    assert (np.diff(steps) >= 0).all() and max(np.diff(steps)) < .06 and steps[-1] < 1
    assert 0 < closure(.8, .6) < closure(.8, .2)

    m = measurement()
    m.blend[list(LID)] = 1.
    m.geometry_sample.confidence[:] = .3  # A covered eye is not evidence.
    y = m.blend * .5
    Recovery().apply(y, m, 1.)
    assert y[list(LID)] == pytest.approx([.5, .5])


def test_held_closure_damps_landmark_noise_but_never_delays_opening():
    def run(lids, smooth):
        state, m, out = Recovery(), measurement(), []
        for i, lid in enumerate(lids):
            m.blend[LID[0]] = lid
            y = np.zeros(52)
            y[LID[0]] = .4
            state.apply(y, m, 1 + i / 60, smooth=smooth)
            out.append(y[LID[0]])
        return np.array(out)

    noisy = [.95, .75] * 6
    assert np.ptp(run(noisy, 38)[2:]) < .5 * np.ptp(run(noisy, 0)[2:])
    blink = [0., .4, .9, 1., .8, .3, 0.]
    held, plain = run(blink, 38), run(blink, 0)
    np.testing.assert_allclose(held[:4], plain[:4])
    np.testing.assert_allclose(held[5:], plain[5:])
    assert held[5] == pytest.approx(.4) and held[6] < .4


def test_closure_belongs_to_the_bundled_hybrid_correction():
    model, raw = bundled_mapper.load(), measurement()
    raw.blend[list(LID)] = 1.
    y = raw.blend * .6

    def run(**options):
        hybrid = options.pop("hybrid", True)
        mapper = MapperOverride(model, **{"bundled": True, **options})
        with patch.object(type(model), "predict", return_value=y[BLEND]):
            return mapper.apply(Motion.rest(), None, Profile(), eyelids=MapperEyelids(),
                                measurement=raw, now=1., hybrid=hybrid).blend[list(LID)]

    assert run() == pytest.approx([.92, .92])
    for option in (dict(hybrid=False), dict(bundled=False), dict(teacher=False)):
        assert run(**option) == pytest.approx([.6, .6])


def test_no_smoothing_preserves_the_transition_guard_but_reset_clears_it():
    state = MapperEyelids()
    neutral = np.full(geometry.COUNT, 1.8)
    m = measurement()
    for i, gap in enumerate([3.2, 1.7]):
        y = m.blend.copy()
        y[lips.JAW] = .08
        m.geometry_sample.raw[lips.CENTER] = gap
        state.update(y, i * .04, 0)
        state.contact.apply(y, m, neutral, i * .04)
        assert y[lips.CLOSE] == 0
    state.reset()
    assert state.contact.previous is None
