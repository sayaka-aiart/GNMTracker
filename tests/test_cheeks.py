"""Bilateral calibration, confidence gating, expression separation and real UDP loopback."""

import socket
from contextlib import ExitStack
from dataclasses import asdict

import numpy as np
import pytest

from src.calibration import Calibrator, Profile
from src.cheeks import (
    EDGE_Q,
    EDGE_X,
    GAP,
    LIFT,
    OUTER_X,
    PUFF,
    QUALITY,
    SHAPE,
    SMILE,
    SQUINT,
    WIDTH,
    YAW,
)
from src.outputs import INDEX, Motion, Route, Sender


def frame(left=0.0, right=0.0):
    sample = np.zeros(SHAPE)
    sample[:, :3] = np.array([left, right])[:, None]
    sample[:, [EDGE_Q, QUALITY]] = 1.0
    return Motion(np.zeros(52), np.zeros(12), np.zeros(2), sample)


def calibrated():
    return Profile(
        smooth=0,
        strength=100,
        neutral=[0.0] * 64,
        cheek_neutral=frame().cheek_sample.tolist(),
    ).validate()


@pytest.mark.parametrize("left,right", [(5, 0), (0, 5), (5, 5), (0, 0)])
def test_autobase_holds_and_returns_to_zero(left, right):
    c = Calibrator(Profile(smooth=0, strength=100))
    for n in range(8):
        c.step(frame(), n / 30)
    for n in range(8, 60):
        out, _, _ = c.step(frame(left, right), n / 30)
        assert np.allclose(out.cheeks, [bool(left), bool(right)])
        assert out.blend[PUFF] == out.cheeks.max()
        assert out.cheek_sample is None
    assert not c.step(frame(), 2)[0].cheeks.any()


def test_smile_and_puff_opposite_sides_and_gain():
    p = calibrated()
    p.gains[PUFF] = 0.5
    m = frame(6, 6)
    m.blend[SMILE[0]] = 0.85
    m.blend[SQUINT[0]] = 0.55
    m.cheeks[0] = 0.7
    m.cheek_sample[0, [WIDTH, LIFT]] = 4.0
    m.blend[INDEX["eyeBlinkRight"]] = 0.72
    out = Calibrator(p).step(m, 0)[0]
    assert np.allclose(out.cheeks, [0, 0.5])
    assert np.allclose(np.delete(out.blend, PUFF), np.delete(m.blend, PUFF))
    assert b"cheekPuff-50|" in out.packet()
    assert b"cheekPuff-0|" in out.packet(puff="left")
    assert b"cheekPuff&50|" in out.packet(True, "right")
    assert out.packet().count(b"|") == 55


@pytest.mark.parametrize("field,value", [(GAP, 9.0), (YAW, 29.0), (QUALITY, 0.0)])
def test_motion_rejection(field, value):
    m = frame(5, 5)
    m.cheek_sample[:, field] = value
    assert not Calibrator(calibrated()).step(m, 0)[0].cheeks.any()


def test_stretched_raised_corners_and_background_edges():
    c = Calibrator(calibrated())
    m = frame(5, 5)
    m.cheek_sample[:, [WIDTH, LIFT]] = 4.0
    assert not c.step(m, 0)[0].cheeks.any()
    m = frame()
    m.cheek_sample[:, EDGE_X] = 6.0
    assert not c.step(m, 0.1)[0].cheeks.any()
    m = frame(5, 0)
    m.cheek_sample[:, EDGE_Q] = 0
    assert np.allclose(c.step(m, 0.2)[0].cheeks, [1, 0])


def hold(c, m, stamp, **kwargs):
    c.start(**kwargs)
    for i in range(30):
        _, progress, ref = c.step(m, stamp + i / 10)
        if ref is not None:
            assert progress == 1
            return ref
    pytest.fail("registration did not complete")


def test_registration_loss_and_reject_failed_holds():
    c = Calibrator(Profile(smooth=0, strength=100))
    assert hold(c, frame(3, 3), 0, puff=True) == []
    assert len(hold(c, frame(), 3)) == 64
    assert c.profile.cheek_neutral == frame().cheek_sample.tolist()
    assert hold(c, frame(3, 6), 6, puff=True) == [3, 6]
    assert hold(c, frame(5, 0), 9, puff=True) == []
    assert hold(c, frame(), 12, puff=True) == []
    assert c.profile.cheek_full == [3, 6]
    p = Profile(**asdict(c.profile)).validate()
    assert p.cheek_full == [3, 6]
    c = Calibrator(p)
    out = c.step(frame(3, 3), 16)[0]
    assert out.cheeks[0] == 1 and 0 < out.cheeks[1] < 0.5
    lost = c.step(None, 16.2)[0]
    assert 0 < lost.cheeks[0] == lost.blend[PUFF] < 1.0
    assert b"cheekPuff-0|" in c.step(None, 17)[0].packet(puff="left")
    hold(c, frame(), 18)
    assert c.profile.cheek_full is None


@pytest.mark.parametrize("bad", [[3, 0], [3, 30], [float("nan"), 5], [2, 3, 4]])
def test_bad_calibration(bad):
    p = calibrated()
    p.cheek_full = bad
    with pytest.raises(ValueError):
        p.validate()


@pytest.mark.parametrize("v2", [False, True])
def test_separate_receivers_same_format(v2):
    with ExitStack() as stack:
        recv = []
        for _ in range(2):
            s = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            s.bind(("127.0.0.1", 0))
            s.settimeout(0.5)
            recv.append(s)
        sender = Sender()
        stack.callback(sender.close)
        sender.set_routes(
            [Route(*s.getsockname(), v2, side) for s, side in zip(recv, ("left", "right"))]
        )
        m = Calibrator(calibrated()).step(frame(0, 5), 0)[0]
        sender.send(m)
        a, b = [s.recv(4096) for s in recv]
        assert a == m.packet(v2, "left") and b == m.packet(v2, "right") and a != b
        assert sum(x != y for x, y in zip(a.split(b"|"), b.split(b"|"))) == 1
        sender.set_routes([])
        assert all(s.recv(4096) == Motion.rest().packet(v2) for s in recv)
        with pytest.raises(ValueError):
            Route(puff="invalid")


def test_small_spike_and_signal_loss():
    p = calibrated()
    p.smooth = 38
    c = Calibrator(p)
    c.step(frame(), 0)
    once = c.step(frame(3, 0), 1 / 30)[0]
    held = c.step(frame(3, 0), 2 / 30)[0]
    assert 0 < once.cheeks[0] < 0.05 < held.cheeks[0]
    assert not held.cheeks[1]
    assert not c.step(frame(), 1.0)[0].cheeks.any()


def test_packet_rejects_invalid_left_right():
    m = frame()
    m.cheeks[0] = np.nan
    with pytest.raises(ValueError):
        m.packet(puff="left")
    with pytest.raises(ValueError):
        frame().packet(puff="both")
    m = frame()
    m.cheeks[:] = [0.12, 0.81]
    assert b"cheekPuff-81|" in m.packet()


def test_autobase_rejects_an_initial_grin():
    c = Calibrator(Profile())
    m = frame(3, 3)
    m.blend[SMILE] = 0.8
    for i in range(20):
        c.step(m, i / 30)
    assert c.cheeks.reference is None
    for i in range(20, 30):
        c.step(frame(), i / 30)
    assert c.cheeks.reference is not None
    assert c.step(frame(5, 0), 1.0)[0].cheeks[0] > 0.3


def slight(side):
    m = frame()
    m.cheek_sample[side, :3] = [0.47, 0.39, 1.75]
    return m


@pytest.mark.parametrize("fps", [20, 30, 60])
@pytest.mark.parametrize("side", [0, 1])
def test_sustained_subtle_growth_and_release(fps, side):
    p = calibrated()
    p.smooth = 38
    p.cheek_full = [3.6, 4.2]
    c = Calibrator(p)
    c.step(frame(), 0)
    m = slight(side)
    first = c.step(m, 1 / fps)[0]
    assert first.cheeks[side] < 0.04
    for i in range(2, fps // 2 + 1):
        out = c.step(m, i / fps)[0]
    assert 0.1 < out.cheeks[side] < 0.45
    assert out.cheeks[1 - side] == 0
    for i in range(1, fps // 4 + 1):
        out = c.step(frame(), 0.5 + i / fps)[0]
    assert max(out.cheeks) < 0.01


def test_grin_relative_to_neutral_does_not_hide_the_other_cheek():
    p = calibrated()
    p.neutral[SMILE[0]] = 0.10
    p.neutral[SMILE[1]] = 0.32
    c = Calibrator(p)
    m = slight(0)
    m.cheek_sample[1] = m.cheek_sample[0]
    m.blend[SMILE] = [0.39, 0.33]
    for i in range(18):
        out = c.step(m, i / 30)[0]
    assert out.cheeks[0] == 0 and out.cheeks[1] > 0.1
    assert out.blend[SMILE[0]] > 0.3


def test_closing_a_grin_and_returning_to_rest():
    p = calibrated()
    p.neutral[SMILE[0]] = 0.31
    c = Calibrator(p)
    grin = frame(2.6, 0)
    grin.cheek_sample[0, [GAP, WIDTH, LIFT]] = [9.0, 3.0, 2.0]
    grin.blend[SMILE[0]] = 0.37
    for i in range(15):
        assert not c.step(grin, i / 30)[0].cheeks.any()
    closed = frame(2.6, 0)
    closed.blend[SMILE[0]] = 0.31
    for i in range(15, 30):
        assert c.step(closed, i / 30)[0].cheeks[0] < 0.01
    # Additional growth is available before relaxing, and a neutral frame
    # allows even a small movement on the same cheek again.
    assert c.step(frame(5, 0), 1)[0].cheeks[0] > 0.9
    c.step(frame(), 1.1)
    for i in range(12):
        out = c.step(slight(0), 1.2 + i / 30)[0]
    assert out.cheeks[0] > 0.1


def test_interrupt_breaks_subtle_evidence():
    c = Calibrator(calibrated())
    for i in range(16):
        c.step(slight(0), i / 30)
    assert c.cheeks.held is not None
    c.step(None, 0.55)
    assert c.cheeks.held is None
    for i in range(5):
        out = c.step(frame(), 0.60 + i / 30)[0]
        assert not out.cheeks.any()


def test_missing_edge_and_head_turn_cannot_activate_fine_motion():
    c = Calibrator(calibrated())
    for i in range(15):
        m = slight(1)
        m.cheek_sample[:, EDGE_Q] = 0
        assert c.step(m, i / 30)[0].cheeks[1] < 0.01
    for i in range(15, 35):
        m = slight(1)
        m.cheek_sample[1, [YAW, LIFT, WIDTH]] = [-11.0, 2.2, 3.0]
        assert c.step(m, i / 30)[0].cheeks[1] < 0.01


def sealed_puff():
    m = frame()
    m.cheek_sample[:, :3] = [-1.5, 3, 2]
    m.cheek_sample[:, WIDTH] = -6
    m.cheek_sample[:, GAP] = 1.8
    m.blend[INDEX["mouthPucker"]] = 0.7
    m.blend[INDEX["mouthShrugLower"]] = 0.4
    return m


def test_starts_puffed_without_learning_it_as_neutral():
    c = Calibrator(Profile(smooth=0, strength=100))
    m = sealed_puff()
    for i in range(15):
        out = c.step(m, i / 24)[0]
        assert min(out.cheeks) > 0.55
        assert out.blend[PUFF] == max(out.cheeks)
    assert c.cheeks.reference is None
    for j in range(15, 25):
        out = c.step(frame(), j / 24)[0]
    assert c.cheeks.reference is not None and max(out.cheeks) == 0


@pytest.mark.parametrize(
    "reason",
    [
        "lip_only",
        "sunken",
        "turn",
        "smile",
        "mouth_open",
        "no_chin",
        "occluded",
        "no_edge",
    ],
)
def test_pursing_alone_is_insufficient(reason):
    m = sealed_puff()
    if reason == "lip_only":
        m.cheek_sample[:, :3] = 0
    if reason == "sunken":
        m.cheek_sample[:, 0] = -6
    if reason == "turn":
        m.cheek_sample[:, QUALITY] = 0
    if reason == "smile":
        m.blend[SMILE] = 0.7
    if reason == "mouth_open":
        m.blend[INDEX["jawOpen"]] = 0.28
    if reason == "no_chin":
        m.blend[INDEX["mouthShrugLower"]] = 0
    if reason == "occluded":
        m.cheek_sample[:, EDGE_Q] = 0
    if reason == "no_edge":
        m.cheek_sample[:, EDGE_X] = -2
    c = Calibrator(Profile(smooth=0, strength=100))
    assert not c.step(m, 0)[0].cheeks.any()


def test_local_roundness_support_and_registered_baseline():
    p = calibrated()
    m = sealed_puff()
    m.cheek_sample[1, :3] = [-5, 0, 0]
    left, right = Calibrator(p).step(m, 0)[0].cheeks
    assert left > 0.5 and right == 0
    p.cheek_neutral = m.cheek_sample.tolist()
    assert not Calibrator(p).step(m, 0)[0].cheeks.any()


def test_closed_lips_veto_open_jaw_only_when_the_image_agrees():
    m = sealed_puff()
    m.blend[INDEX["jawOpen"]] = 0.28
    m.blend[INDEX["mouthClose"]] = 0.26
    c = Calibrator(Profile(smooth=0, strength=100))
    assert min(c.step(m, 0)[0].cheeks) > 0.55
    m.cheek_sample[:, GAP] = 5.5
    assert not c.step(m, 1 / 30)[0].cheeks.any()


@pytest.mark.parametrize("side", [0, 1])
def test_round_contour_can_cover_missing_chin_on_one_side(side):
    m = sealed_puff()
    m.blend[INDEX["mouthShrugLower"]] = 0
    m.cheek_sample[side, [OUTER_X, EDGE_X]] = [5.1, 5.3]
    c = Calibrator(Profile(smooth=0, strength=100))
    out = c.step(m, 0)[0].cheeks
    assert out[side] > 0.8 and out[1 - side] == 0
    m.cheek_sample[side, EDGE_Q] = 0.1
    assert not c.step(m, 1 / 30)[0].cheeks.any()


def test_smoothing_preserves_one_frame_dip_but_releases_on_actual_deflation():
    m = sealed_puff()
    c = Calibrator(Profile(smooth=38, strength=100))
    peak = c.step(m, 0)[0].cheeks[0]
    m.blend[INDEX["mouthShrugLower"]] = 0
    dip = c.step(m, 1 / 24)[0].cheeks[0]
    assert 0.6 * peak < dip < peak
    assert c.step(frame(), 2 / 24)[0].cheeks[0] < 0.45 * dip
    assert c.step(frame(), 4 / 24)[0].cheeks[0] < 0.06
