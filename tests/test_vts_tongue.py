from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from src.outputs import INDEX, Motion, Route
from src.resample import Output
from src.tongue import LANDMARKS, LIPS, TongueInput, output_evidence, mouth_observed
from src.tongue_lift import Evidence
from src.vts_direct import Direct, values


@pytest.fixture
def stream(monkeypatch, tmp_path):
    monkeypatch.setattr(Direct, "start", lambda self: None)
    with closing(Output()) as out:
        out.set_routes(Direct(tmp_path))
        yield out


def push(out, stamp, raw, *, tracked=True, value=0.3, mouth_visible=True, jaw=0.0, tip=None):
    motion = Motion.rest()
    motion.blend[INDEX["tongueOut"]] = value
    tongue = None if raw is None else TongueInput(raw, jaw, mouth_visible, tip)
    out.push(motion, stamp, tracked, tongue=tongue)
    _, sent, found, _ = out.direct.pending
    packet = out.direct._packet(sent, found, {"TongueOut": (0, 1)})
    assert packet["faceFound"] == tracked
    return packet["parameterValues"][0]["value"]


@pytest.mark.parametrize("fps,first", [(60, 2), (30, 1), (20, 1)])
def test_confirm_measured_onset_then_allow_recovery(stream, fps, first):
    for i in range(first):
        assert push(stream, i / fps, 0.4) == 0
    t = first / fps
    assert push(stream, t, 0.4) == 0.3
    # A lifted tip can lose forward projection. Pass the recovery value as
    # measured, including a drop to zero, without synthesizing a hold.
    assert push(stream, t + 0.05, 0.01, value=0.18) == 0.18
    assert push(stream, t + 0.12, 0, value=0) == 0
    assert push(stream, t + 0.18, 0.4) == 0


def test_weak_but_sustained_input_survives(stream):
    assert [push(stream, i / 60, 0.06) for i in range(6)] == [0] * 5 + [0.3]


def test_turning_tip_needs_a_second_clear_measurement(stream):
    assert push(stream, 0, 0.47) == 0
    assert push(stream, 0.016, 0.33) == 0
    assert push(stream, 0.065, 0.01, value=0.5) == 0
    assert push(stream, 0.113, 0.24) == 0.3


def test_unconfirmed_peak_expires(stream):
    assert push(stream, 0, 0.47) == 0
    assert push(stream, 0.09, 0.01) == 0
    assert push(stream, 0.18, 0.24) == 0


def test_recovery_tail_cannot_confirm_itself_or_change_the_recording(stream):
    motion = Motion.rest()
    motion.blend[:] = np.linspace(0.01, 0.26, 52)
    before = values(motion)
    for i, raw in enumerate([0.24, 0.01, 0.04] + [0.0] * 7):
        stream.push(motion, i / 60, tongue=TongueInput(raw))
        assert values(stream.direct.pending[1]) == {**before, "TongueOut": 0}
    assert values(motion) == before


def test_interpolation_does_not_turn_one_measurement_into_two(stream):
    stream.interpolate = True  # Step the real timeline without a background worker.
    for i, raw in enumerate((0.24, 0.0, 0.0)):
        motion = Motion.rest()
        motion.blend[INDEX["tongueOut"]] = 0.25
        motion.blend[INDEX["jawOpen"]] = 0.2 * i
        stream.push(motion, i / 30, tongue=TongueInput(raw))
    for i in (1, 3):
        m, blended = stream.timeline.sample(i / 60)
        assert blended and values(m)["TongueOut"] == 0
        assert values(m)["JawOpen"] == pytest.approx(0.1 * i)


@pytest.mark.parametrize("break_at", ["loss", "reset", "gap", "rewind", "nan", "routes"])
def test_new_measurements_must_reconfirm(stream, break_at, tmp_path):
    assert push(stream, 0, 0.4) == 0
    assert push(stream, 0.04, 0.4) == 0.3
    if break_at == "loss":
        assert push(stream, 0.06, 0, tracked=False) == 0
    elif break_at == "nan":
        assert push(stream, 0.06, np.nan) == 0
    elif break_at == "reset":
        stream.reset()
    elif break_at == "routes":
        stream.set_routes(Direct(tmp_path))
    stamp = {"gap": 0.16, "rewind": 0.02}.get(break_at, 0.08)
    assert push(stream, stamp, 0.4) == 0


def test_preview_without_routes_is_corrected_but_recording_and_native_channels_are_untouched(stream):
    assert push(stream, 0, None) == 0.3
    stream.set_routes(())
    m = Motion.rest()
    m.blend[INDEX["tongueOut"]] = 0.7
    m.native_xr = np.arange(68) / 68
    m.xr = np.arange(22) / 22
    for i in range(4):
        preview = stream.push(m, i / 60, tongue=TongueInput(0.6, jaw=0.95))
        assert preview.blend[INDEX["tongueOut"]] == 0
        assert preview.native_xr is m.native_xr and preview.xr is m.xr
    assert m.blend[INDEX["tongueOut"]] == 0.7
    assert stream.push(m, 0.1) is m  # A source without Hybrid evidence.


@pytest.mark.parametrize("combined", [False, True])
def test_vbridger_and_secondary_udp_share_one_measured_onset(combined):
    with patch("src.vts.CornerLink") as corner, closing(Output()) as out:
        out.sender.sock.close()
        out.sender.sock = Mock()
        out.set_routes([Route(expressive=True, independent=combined), Route(port=49984, v2=True)])
        m = Motion.rest()
        m.blend[INDEX["tongueOut"]] = 0.7
        m.blend[INDEX["jawOpen"]] = 0.55
        for i, expected in enumerate((0, 0, 70, 0)):
            out.sender.sock.reset_mock()
            preview = out.push(m, i / 60, tongue=TongueInput(0.6, visible=i != 3))
            one, two = [call.args[0] for call in out.sender.sock.sendto.call_args_list]
            assert f"tongueOut-{expected}|".encode() in one and b"jawOpen-55|" in one
            assert f"tongueOut&{expected}|".encode() in two and b"jawOpen&55|" in two
            assert preview.blend[INDEX["tongueOut"]] == expected / 100
            if combined:
                assert corner.return_value.submit.call_args.args[0] is preview
        assert m.blend[INDEX["tongueOut"]] == 0.7
        out.push(m, 0.1)  # The standard route without Hybrid evidence passes through.
        assert b"tongueOut&70|" in out.sender.sock.sendto.call_args.args[0]


def test_udp_interpolates_filtered_endpoints_and_restarts_confirmation_on_route_switch(stream):
    assert push(stream, 0, 0.6) == 0
    assert push(stream, 0.03, 0.6) == 0.3
    stream.sender.sock.close()
    stream.sender.sock = Mock()
    stream.set_routes([Route()])
    stream.interpolate = True
    m = Motion.rest()
    m.blend[INDEX["tongueOut"]] = 0.8
    for i in range(2):
        stream.push(m, 0.06 + i / 30, tongue=TongueInput(0.6))
    mid, blended = stream.timeline.sample(0.06 + 1 / 60)
    assert blended
    stream._send(mid, blended, True)
    assert b"tongueOut-40|" in stream.sender.sock.sendto.call_args.args[0]
    assert m.blend[INDEX["tongueOut"]] == 0.8


def test_mouth_occlusion_clears_recovery_but_keeps_face_tracking(stream):
    assert push(stream, 0, 0.45) == 0
    assert push(stream, 0.04, 0.45) == 0.3
    for t in (0.06, 0.09, 0.12):
        assert push(stream, t, 0.4, mouth_visible=False) == 0
    # Neither the pre-occlusion peak nor the covered frames can confirm onset.
    assert push(stream, 0.14, 0.34) == 0
    assert push(stream, 0.18, 0.34) == 0.3


def test_covered_endpoints_cannot_drive_interpolated_tongue(stream):
    stream.interpolate = True
    m = Motion.rest()
    m.blend[INDEX["tongueOut"]] = 0.6
    m.blend[INDEX["jawOpen"]] = 0.4
    for i in range(4):
        stream.push(m, i / 30, tongue=TongueInput(0.55, visible=False))
    mid, blended = stream.timeline.sample(3 / 60)
    assert blended and values(mid)["TongueOut"] == 0
    assert values(mid)["JawOpen"] == 0.4
    assert values(m)["TongueOut"] == 0.6


def test_lip_uncertainty_is_local_and_scale_relative():
    sigma = np.full(729, 0.005)
    visible = np.ones(729, bool)
    assert mouth_observed(sigma, visible, 0.005, None)
    assert mouth_observed(sigma * 2, visible, 0.010, (0., 0., 0.))
    sigma[LIPS] *= 1.8
    assert not mouth_observed(sigma, visible, 0.005, None)
    assert not mouth_observed(sigma, visible, 0.005, (0., 0., 0.))
    sigma[LIPS] = 0.005
    visible[LIPS[-1]] = False
    assert not mouth_observed(sigma, visible, 0.005, None)
    visible[:] = True
    sigma[LIPS[-1]] = np.nan
    assert not mouth_observed(sigma, visible, 0.005, None)


def test_drink_rim_can_cover_only_the_lower_lip():
    sigma = np.full(729, 0.005)
    sigma[LIPS] = [0.0028, 0.0030, 0.0029, 0.0053, 0.0051]
    visible = np.ones(729, bool)
    cue = Evidence(0.2, 1.0, 0.8, 0., 0.3, 0.45, 0.04)
    assert not mouth_observed(sigma, visible, 0.005, (0., 0., 0.02, *cue))
    assert mouth_observed(sigma, visible, 0.005, (0., 0., 0.22, *cue))
    covered = cue._replace(gap=0.25, fill=0.0)
    assert not mouth_observed(sigma, visible, 0.005, (0., 0., 0., *covered))


def test_visible_tongue_can_itself_obscure_the_lower_lip():
    sigma = np.full(729, 0.005)
    sigma[LIPS[-2:]] *= 2
    visible = np.ones(729, bool)
    across = Evidence(0.2, 0.91, 0.89, 0., 0.2, 0.22, 0.01)
    below = Evidence(0.1, 0.46, 0.25, 0., 0.5, 0.48, 0.26)
    assert mouth_observed(sigma, visible, 0.005, (0., 0., 0.02, *across))
    assert mouth_observed(sigma, visible, 0.005, (0., 0., 0.55, *below))
    assert not mouth_observed(sigma, visible, 0.005, (0., 0., 0.5, *across._replace(gap=0.03)))


@pytest.mark.parametrize("tip", [(0., 0.07), (-0.25, 0.), (0.25, 0.)])
def test_wide_jaw_without_a_protruding_tip_rejects_sustained_signal(stream, tip):
    for i in range(30):
        assert push(stream, i / 60, 0.78, jaw=0.98, value=0.86) == 0
    assert push(stream, 0.51, 0.7, jaw=0.98, tip=tip) == 0
    assert push(stream, 0.55, 0.7, jaw=0.98, tip=tip) == 0.3
    assert push(stream, 0.57, 0.7, jaw=0.98) == 0


def test_wide_jaw_stays_guarded_through_occlusion_and_partial_closure(stream):
    assert push(stream, 0, 0.6, jaw=0.95, mouth_visible=False) == 0
    for i, jaw in enumerate((0.87, 0.81, 0.76, 0.7, 0.60, 0.60), 1):
        assert push(stream, i / 30, 0.6, jaw=jaw, tip=(0.03, -0.05)) == 0
    assert push(stream, 0.24, 0.6, jaw=0.59) == 0
    assert push(stream, 0.28, 0.6, jaw=0.59) == 0.3


@pytest.mark.parametrize("restart", ["gap", "loss", "reset", "rewind"])
def test_wide_jaw_does_not_carry_over_to_new_track(stream, restart):
    assert push(stream, 1.0, 0.6, jaw=0.99) == 0
    if restart == "loss":
        assert push(stream, 1.02, 0.6, jaw=0.99, tracked=False) == 0
    if restart == "reset":
        stream.reset()
    stamp = {"gap": 1.2, "rewind": 0.97}.get(restart, 1.04)
    assert push(stream, stamp, 0.6, jaw=0.8) == 0
    assert push(stream, stamp + 0.03, 0.6, jaw=0.8) == 0.3


def test_centered_extension_can_retract_slightly_only_after_confirmation(stream):
    assert push(stream, 0, 0.6, jaw=1, tip=(0., 0.02)) == 0
    assert push(stream, 0.03, 0.6, jaw=1, tip=(0., 0.04)) == 0
    assert push(stream, 0.06, 0.6, jaw=1, tip=(0.02, 0.04)) == 0.3
    assert push(stream, 0.09, 0.6, jaw=1, tip=(0.03, -0.02)) == 0.3
    assert push(stream, 0.12, 0.6, jaw=1, tip=(0., -0.03)) == 0
    assert push(stream, 0.15, 0.6, jaw=1, tip=(0., -0.01)) == 0


@pytest.mark.parametrize("raw,x,visible", [(0.39, 0., True), (0.6, -0.09, True), (0.6, 0., False)])
def test_short_extension_needs_strong_central_visible_evidence(stream, raw, x, visible):
    for i in range(10):
        assert push(stream, i / 60, raw, jaw=1., tip=(x, 0.05), mouth_visible=visible) == 0


def test_fast_opening_cannot_seed_a_tongue_peak_before_the_jaw_is_wide(stream):
    assert push(stream, 0, 0., jaw=0.3) == 0
    for stamp in (0.03, 0.046, 0.064):
        assert push(stream, stamp, 0.6, jaw=0.5, tip=(0., -0.08)) == 0
    assert push(stream, 0.082, 0.6, jaw=0.5, tip=(0., -0.08)) == 0
    assert push(stream, 0.115, 0.6, jaw=0.5, tip=(0., -0.08)) == 0.3


@pytest.mark.parametrize("tip,expected", [(None, 0), ((0., -0.10), 0.3)])
def test_gradual_opening_distinguishes_missing_tip_from_measured_tip(stream, tip, expected):
    assert push(stream, 0, 0., jaw=0.40) == 0
    assert push(stream, 0.03, 0.5, jaw=0.49, tip=tip) == 0
    assert push(stream, 0.06, 0.5, jaw=0.54, tip=tip) == expected


def test_jaw_transition_does_not_arm_recovery_or_cut_a_confirmed_gesture(stream):
    assert push(stream, 0, 0, jaw=0.30) == 0
    assert push(stream, 0.03, 0.41, jaw=0.76) == 0
    assert push(stream, 0.06, 0.45, jaw=0.84) == 0
    assert push(stream, 0.09, 0.12, jaw=1.0) == 0
    assert push(stream, 0.12, 0.45, jaw=0.48) == 0
    stream.reset()
    assert push(stream, 0.15, 0.52, jaw=0.30) == 0
    assert push(stream, 0.18, 0.52, jaw=0.32) == 0.3
    assert push(stream, 0.21, 0.52, jaw=0.8) == 0.3


def test_high_absolute_lip_uncertainty_cannot_be_rescued_by_color():
    sigma = np.full(729, 0.012)
    visible = np.ones(729, bool)
    cue = Evidence(0.5, 0.9, 0.8, 0., 0.3, 0.45, 0.14)
    color = (0., 0., 0.6, *cue)
    assert not mouth_observed(sigma, visible, 0.012, color, jaw=0.7)
    assert mouth_observed(sigma, visible, 0.012, color, jaw=0.2)
    assert not mouth_observed(2 * sigma, visible, 0.012, color, jaw=0.2)


@pytest.mark.parametrize("tip,protruding", [((50, 52), False), ((50, 71), True), ((24, 55), True)])
def test_output_evidence_uses_native_indices_and_roll_invariant_tip(tip, protruding):
    mapper = SimpleNamespace(tongue_id=1, jaw_id=2)
    assert not output_evidence(None, mapper).visible
    points = np.zeros((729, 2))
    points[LANDMARKS] = [(0, 25), (100, 25), (50, 0), (50, 60), (50, 78), (37, 47), (63, 47), tip]
    found = SimpleNamespace(
        xr=np.array([0., 0.8, 0.98]), motion=Motion.rest(), points=points,
        landmark_sigma=np.full(729, 0.004), landmark_visible=np.ones(729, bool), sigma=0.005,
    )
    # The calibrated copy can have very different user gains.
    found.motion.blend[INDEX["jawOpen"]] = 0.1
    expected = ((tip[0] - 50) / 100, (tip[1] - 60) / 100)
    signal = output_evidence(found, mapper)
    assert signal[:3] == (0.8, 0.98, True)
    assert signal.tip == pytest.approx(expected)
    assert signal.protrudes(wide=True, active=False) is protruding
    found.points = (points @ np.array([[0, 1], [-1, 0]])) * 1.5 + 200
    assert output_evidence(found, mapper).tip == pytest.approx(expected)
    found.landmark_visible[393] = False
    assert output_evidence(found, mapper).tip is None
