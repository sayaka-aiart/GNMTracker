"""Golden synthetic frame, eligibility, routing and lost-tracking behavior."""

from types import SimpleNamespace

import numpy as np
import pytest

from src import bundled_mapper, face_delta, vmc, vts_direct
from src.calibration import Profile, release_factor
from src.direct_mapper import MapperEyelids, MapperHold, MapperOverride
from src.outputs import INDEX, WIRE, Motion
from src.response import BLEND

C = face_delta.CHANNELS


def sample():
    rng = np.random.default_rng(3582)
    points = rng.normal(320, 36, (729, 2)).astype(np.float32)
    points[175] = [430, 235]
    points[546] = [210, 242]
    motion = Motion(
        np.linspace(0.06, 0.37, 52),
        np.zeros(12),
        cheeks=np.array([0.24, 0.12]),
        corners=np.array([0.2, -0.1]),
        mouth_position=np.array([0.44, -0.1, 0.3]),
    )
    motion.blend[INDEX["cheekPuff"]] = 0.24
    obs = SimpleNamespace(
        points=points,
        landmark_ids=face_delta.load()["landmark_ids"].copy(),
        landmark_sigma=np.full(729, 0.009, np.float32),
        landmark_visible=np.ones(729, bool),
        hybrid=True,
        motion=SimpleNamespace(pose=np.array([4.0, -6.0, 2.0, 0.0, 0.0, 0.0])),
        xr=rng.uniform(0, 0.4, 68).astype(np.float32),
    )
    pred = rng.uniform(0.01, 0.44, 52).astype(np.float32)
    return motion, obs, pred


def override(pred, **options):
    from unittest.mock import Mock

    # The synthetic fixture controls both the live and correction inputs.
    model = bundled_mapper.load()
    result = MapperOverride(model, **options)
    result.model = Mock(predict=lambda _: pred.copy() if pred is not None else None)
    result.delta_model = result.model
    return result


def test_reference_fusion_and_native_inputs():
    s, obs, pred = sample()
    original = [
        x.copy()
        for x in (
            s.blend,
            s.cheeks,
            s.mouth_position,
            s.corners,
            obs.points,
            obs.xr,
            pred,
        )
    ]
    mapper = override(pred, bundled=True)
    # Produced by the standalone two-fit model, before any output scaling.
    expected = np.array(
        [
            0.47144741,
            0.24827453,
            0.31696361,
            0.32355899,
            0.40330800,
            0.23502883,
            0.29773366,
        ]
    )
    profile = Profile(iphone_axes=True)
    out = mapper.apply(s, None, profile, hybrid=True, detection=obs)
    np.testing.assert_allclose(out.blend[C], expected, atol=2e-6)
    ordinary = mapper.apply(s, None, profile, hybrid=True)
    np.testing.assert_array_equal(np.delete(out.blend, C), np.delete(ordinary.blend, C))
    np.testing.assert_allclose(out.cheeks, expected[0] * np.array([1, 0.5]), atol=2e-6)
    for x, y in zip(
        original,
        (s.blend, s.cheeks, s.mouth_position, s.corners, obs.points, obs.xr, pred),
        strict=True,
    ):
        np.testing.assert_array_equal(x, y)
    inputs = vts_direct.values(out, orientation=vts_direct.Orientation(mirror=False))
    assert inputs["MouthX"] == pytest.approx(out.blend[C[5]] - out.blend[C[6]])
    assert inputs["MTMouthX"] == inputs["MouthX"]
    for side, i in [("Left", 1), ("Right", 2)]:
        up, down = out.blend[C[i]], out.blend[C[i + 2]]
        assert inputs["MTMouthSmile" + side] == pytest.approx(max(0, up - down))
        assert inputs["MTMouthFrown" + side] == pytest.approx(max(0, down - up))
    np.testing.assert_array_equal(out.mouth_position[1:], s.mouth_position[1:])
    np.testing.assert_allclose(
        vmc.Stream(vmc.Settings(names="arkit"))._weights(out)[:52], out.blend
    )
    for i in C:
        assert f"{WIRE[i]}-{round(100 * out.blend[i])}|".encode() in out.packet()


def test_reflection_strength_and_gain_are_applied_once():
    s, obs, pred = sample()
    mapper = override(pred, bundled=True)
    baseline = mapper.apply(
        s, None, Profile(iphone_axes=True), hybrid=True, detection=obs
    )
    gains = np.linspace(0.8, 1.2, 52)
    for phone in (True, False):
        gain = (gains[BLEND] if phone else gains) * 0.5
        channels = C if phone else BLEND[C]
        standard = Motion(
            (s.blend if phone else s.blend[BLEND]) * gain, s.pose, s.cheeks * gain[C[0]]
        )
        profile = Profile(iphone_axes=phone, strength=55, gains=gains.tolist())
        out = mapper.apply(standard, None, profile, hybrid=True, detection=obs)
        np.testing.assert_allclose(
            out.blend[channels], baseline.blend[C] * gain[channels], atol=2e-6
        )
        profile.gains[INDEX["mouthRight"]] = 0
        out = mapper.apply(standard, None, profile, hybrid=True, detection=obs)
        # Gain sliders are stored in sensor order for both output conventions.
        muted = INDEX["mouthRight"]
        assert out.blend[BLEND[muted] if phone else muted] == 0


def test_only_hybrid_with_reliable_data():
    s, obs, pred = sample()
    profile = Profile(iphone_axes=True)
    mapper = override(pred, bundled=True)
    regular = mapper.apply(s, None, profile)

    def check(output):
        np.testing.assert_array_equal(output.blend, regular.blend)
        np.testing.assert_array_equal(output.corners, s.corners)
        np.testing.assert_array_equal(output.mouth_position, s.mouth_position)

    check(mapper.apply(s, None, profile, hybrid=False, detection=obs))
    for m in (override(pred, trial=True), override(pred, bundled=True, teacher=False)):
        check(m.apply(s, None, profile, hybrid=True, detection=obs))
    for field, value in [
        ("hybrid", False),
        ("landmark_ids", obs.landmark_ids[::-1]),
        ("landmark_visible", np.zeros(729, bool)),
        ("landmark_sigma", np.full(729, 0.08)),
        ("xr", np.full(68, np.nan)),
        ("points", np.zeros((478, 2))),
        ("motion", SimpleNamespace(pose=[0, 50, 0])),
    ]:
        invalid = SimpleNamespace(**{**vars(obs), field: value})
        check(mapper.apply(s, None, profile, hybrid=True, detection=invalid))


def test_hold_releases_all_corrected_channels_and_resets():
    s, obs, pred = sample()
    mapper = override(pred, bundled=True)
    profile = Profile(iphone_axes=True)
    hold = MapperHold()
    out = mapper.apply(s, None, profile, hybrid=True, detection=obs, now=0.0, hold=hold)
    neutral = Motion.rest()
    neutral.mouth_position = np.zeros(3)
    fading = hold.release(neutral, 0.22)
    factor = release_factor(0.22)
    np.testing.assert_allclose(fading.blend[C], out.blend[C] * factor)
    np.testing.assert_allclose(fading.corners, out.corners * factor)
    assert fading.mouth_position[0] == pytest.approx(out.mouth_position[0] * factor)
    assert hold.release(neutral, 1.0) is neutral
    mapper.apply(s, None, profile, hybrid=True, detection=obs, now=1.1, hold=hold)
    override(None, bundled=True).apply(
        s, None, profile, hybrid=True, detection=obs, now=1.2, hold=hold
    )
    assert not hold.delta and hold.motion is s


@pytest.fixture
def puff_frame(monkeypatch):
    """Control the two estimates and the lip geometry independently of the weights."""
    motion, obs, pred = sample()
    motion.blend[INDEX["jawOpen"]] = motion.blend[INDEX["mouthClose"]] = 0.03
    pred[C[0]] = 0.21
    pred[C[1:3]] = 0.13
    obs.xr[8] = 0.01
    obs.xr[40:42] = 0.41
    geometry, uncertainty = face_delta._geometry(obs.points, obs.landmark_sigma)
    geometry.fill(0)
    geometry[:, :3] = [0.41, 0.022, -0.01]
    geometry[:, 26] = 0.03
    estimates = np.zeros((8, 7), np.float32)
    estimates[:4, 0] = 0.34
    estimates[4:, 0] = 0.36
    monkeypatch.setattr(face_delta, "_geometry", lambda *_: (geometry, uncertainty))
    monkeypatch.setattr(face_delta, "_infer", lambda *_: estimates.copy())
    return motion, obs, pred, estimates


@pytest.mark.parametrize("fps", [24, 30, 60, 120])
def test_sustained_puff_and_release(puff_frame, fps):
    motion, obs, pred, _ = puff_frame
    mapper = override(pred, bundled=True)
    state = MapperEyelids()
    profile = Profile(iphone_axes=True, smooth=0)

    def frame(t, stream=state):
        return mapper.apply(
            motion, None, profile, now=t, hybrid=True, detection=obs, eyelids=stream
        )

    first = frame(0.0)
    for i in range(1, fps + 1):
        held = frame(i / fps)
    assert first.blend[C[0]] < 0.4
    assert held.blend[C[0]] > 0.75
    for i in range(fps + 1, 3 * fps + 1):
        end = frame(i / fps)
    assert end.blend[C[0]] >= held.blend[C[0]] - 0.001
    np.testing.assert_array_equal(
        np.delete(end.blend, C[0]), np.delete(first.blend, C[0])
    )
    np.testing.assert_array_equal(frame(3.01, MapperEyelids()).blend, first.blend)
    motion.blend[INDEX["jawOpen"]] = 0.29
    opened = frame(3.01)
    np.testing.assert_array_equal(opened.blend, frame(3.01, None).blend)
    motion.blend[INDEX["jawOpen"]] = 0.03
    np.testing.assert_array_equal(frame(3.02).blend, first.blend)


@pytest.mark.parametrize(
    "event", ["loss", "tilt", "registration", "gap", "rewind", "off"]
)
def test_no_pressure_carries_across_discontinuities(puff_frame, event):
    motion, obs, pred, _ = puff_frame
    mapper = override(pred, bundled=True)
    profile = Profile(iphone_axes=True)
    state = MapperEyelids()

    def frame(t, selected=mapper, detection=obs):
        return selected.apply(
            motion,
            None,
            profile,
            now=t,
            hybrid=True,
            detection=detection,
            eyelids=state,
        ).blend[C[0]]

    initial = frame(0)
    for i in range(1, 61):
        value = frame(i / 60)
    assert value > initial + 0.3
    if event == "loss":
        state.reset()  # the worker fades the last mapped motion separately
    elif event == "tilt":
        obs.motion.pose[0] = -38.0
        assert frame(1.01) == pytest.approx(pred[C[0]])
        obs.motion.pose[0] = 0
    elif event == "registration":
        frame(1.01, detection=None)
    elif event == "off":
        frame(1.01, selected=override(pred, bundled=True, teacher=False))
    stamp = {"gap": 1.15, "rewind": 0.8}.get(event, 1.02)
    assert frame(stamp) == pytest.approx(initial)


@pytest.mark.parametrize("phone", [True, False])
def test_weak_fits_use_contour_before_gain_and_routing(puff_frame, phone):
    motion, obs, pred, estimates = puff_frame
    estimates[:, 0] = pred[C[0]] = 0.06
    obs.xr[8] = 0.32
    motion.blend[C[0]] = 0.94
    motion.cheeks[:] = [0.94, 0.47]
    mapper = override(pred, bundled=True)

    def capture(gain):
        profile = Profile(iphone_axes=phone, strength=55)
        profile.gains[C[0]] = gain
        standard = Motion(
            (motion.blend if phone else motion.blend[BLEND]) * 0.5,
            motion.pose,
            cheeks=motion.cheeks * (0.5 * gain),
        )
        standard.blend[C[0]] *= gain
        state = MapperEyelids()
        for i in range(31):
            out = mapper.apply(
                standard,
                None,
                profile,
                now=i / 30,
                hybrid=True,
                detection=obs,
                eyelids=state,
            )
        return out

    full, half, muted = (capture(g) for g in (1, 0.5, 0))
    peak = full.blend[C[0]]
    assert 0.35 < peak < 0.45
    np.testing.assert_allclose(full.cheeks, [peak, peak / 2])
    np.testing.assert_allclose(half.cheeks, full.cheeks * 0.5)
    np.testing.assert_array_equal(muted.cheeks, [0, 0])
    assert muted.blend[C[0]] == 0
    direct = vts_direct.values(full, orientation=vts_direct.Orientation(mirror=False))
    assert direct["CheekPuff"] == pytest.approx(peak)
    assert direct["MTDirectCheekPuffRight"] == pytest.approx(peak / 2)
    weights = vmc.Stream(vmc.Settings(names="arkit"))._weights(full)
    assert weights[C[0]] == pytest.approx(peak)
    assert f"{WIRE[C[0]]}-{round(peak * 100)}|".encode() in full.packet()


@pytest.mark.parametrize("phone", [True, False])
def test_bundled_hybrid_only_uses_reference_input_for_the_seven_corrections(phone):
    from src.mapper_ui import bundled_override

    standard, detection, _ = sample()
    x = np.random.default_rng(77).normal(0, 0.4, 383).astype(np.float32)
    profile = Profile(iphone_axes=phone)
    selection = bundled_override()
    reference = selection.delta_model.predict(x)
    current = selection.model.predict(x)
    assert np.abs(reference[face_delta.ARKIT] - current[face_delta.ARKIT]).max() > 0.01
    expected = face_delta.predict(
        detection, standard, reference, profile, fallback=(current, selection.mask)
    )
    assert expected is not None
    channels = C if phone else BLEND[C]
    gain = np.asarray(profile.gains)[BLEND if phone else np.arange(52)] * (profile.strength / 110)
    out = selection.apply(standard, x, profile, hybrid=True, detection=detection).blend
    plain = selection.apply(standard, x, profile, hybrid=True).blend
    np.testing.assert_allclose(out[channels], np.clip(expected * gain[channels], 0, 1), atol=1e-6)
    np.testing.assert_array_equal(np.delete(out, channels), np.delete(plain, channels))

    # Loss of measurement trust should hand over gradually to the new mapper.
    values = []
    for pitch in np.arange(27.0, 39.0, 0.25):
        detection.motion.pose[0] = pitch
        values.append(selection.apply(standard, x, profile, hybrid=True, detection=detection).blend[channels])
    np.testing.assert_allclose(values[-1], plain[channels], atol=1e-6)
    assert abs(np.diff(values, axis=0)).max() < 0.03
