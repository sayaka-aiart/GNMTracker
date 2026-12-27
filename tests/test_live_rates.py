import queue
import socket
import threading
import time
from contextlib import ExitStack

import numpy as np
import pytest

from src.outputs import INDEX, Motion, Route
from src.pipeline import Pipeline, Prefetch, offer_latest
from src.resample import ANGLES, PERIOD, Output, Rate, Timeline, between


def motion(x):
    return Motion(
        np.full(52, x, float),
        np.arange(12) * float(x),
        np.array([x, 0.4 * (1 - x)]),
        np.zeros((2, 10)),
    )


def test_between_uses_anatomical_sides_and_short_arcs():
    first, second = motion(0), motion(1)
    first.pose[ANGLES] = 179
    second.pose[ANGLES] = -179
    half = between(first, second, 0.5)
    assert np.all(np.abs(half.pose[ANGLES]) == 180)
    assert np.allclose(half.pose[3:6], [1.5, 2, 2.5])
    assert half.cheek_sample is None
    assert np.allclose(half.cheeks, [0.5, 0.2])
    assert np.allclose(half.blend, 0.5)
    assert b"cheekPuff-50|" in half.packet()
    assert b"cheekPuff&20|" in half.packet(True, "right")
    assert np.all(first.blend == 0) and np.all(second.pose[ANGLES] == -179)
    quarter = between(first, second, 0.25)
    assert quarter.blend[INDEX["cheekPuff"]] == pytest.approx(0.3)


def test_30_to_60_preserves_peak_and_midpoints_with_small_jitter():
    t = Timeline()
    t.add(0, motion(0))
    t.add(1 / 30 + 0.0002, motion(1))
    t.add(2 / 30, motion(0))
    samples = [t.sample(i / 60) for i in range(6)]
    assert [x[1] for x in samples] == [False, True, False, True, False, False]
    assert [m.blend[INDEX["eyeBlinkRight"]] for m, _ in samples] == pytest.approx(
        [0, 0.5, 1, 0.5, 0, 0], abs=0.005
    )


def test_no_prediction_or_interpolation_across_resets_and_loss():
    t = Timeline()
    t.add(1, motion(0))
    assert not t.sample(1.1)[1]
    t.add(1.2, motion(0.8))
    assert len(t.samples) == 1
    t.add(1.23, motion(0.6), False)
    t.add(1.26, motion(0.4), False)
    assert not t.sample(1.25)[1]
    t.add(1.28, motion(0.1))
    assert len(t.samples) == 1 and not t.sample(1.27)[1]
    t.add(1.28, motion(0.5))
    t.add(0, motion(0.3))
    assert len(t.samples) == 1
    for i in range(40):
        t.add(i / 60, motion(0.4))
    assert len(t.samples) <= 12


def test_independent_60hz_clock_and_two_udp_formats():
    with ExitStack() as stack:
        socks = []
        routes = []
        for idx, side in enumerate(["left", "right"]):
            s = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            s.bind(("127.0.0.1", 0))
            s.settimeout(0.8)
            socks.append(s)
            routes.append(Route(*s.getsockname(), bool(idx), side))
        stream = Output()
        stack.callback(stream.close)
        stream.set_routes(routes, True)
        start = time.perf_counter()
        stream.push(motion(0), start)
        stream.push(motion(1), start + 1 / 30)
        for i, s in enumerate(socks):
            packets = [s.recv(4096) for _ in range(3)]
            assert packets[0] == motion(0).packet(bool(i), routes[i].puff)
            assert (b"jawOpen&50|" if i else b"jawOpen-50|") in packets[1]
            assert (b"cheekPuff&20|" if i else b"cheekPuff-50|") in packets[1]
            assert packets[2] == motion(1).packet(bool(i), routes[i].puff)
        count, _, ticks, blended = stream.stats()
        assert count == ticks * 2 and blended == 1
        stream.set_routes([])
        for i, s in enumerate(socks):
            while s.recv(4096) != Motion.rest().packet(bool(i)):
                pass
            s.settimeout(0.055)
            with pytest.raises(socket.timeout):
                s.recv(4096)
        stream.set_routes(routes[:1], False)
        stream.push(motion(0.25), time.perf_counter())
        assert socks[0].recv(4096) == motion(0.25).packet(False, "left")
        assert stream.stats()[2:] == (1, 0)
    assert not stream.thread.is_alive()


def test_stall_releases_expression_and_restart_has_no_backlog():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        s.settimeout(0.8)
        stream = Output()
        try:
            stream.set_routes([Route(*s.getsockname())], True)
            stream.push(motion(1), time.perf_counter())
            assert s.recv(4096) == motion(1).packet()
            while s.recv(4096) != Motion.rest().packet():
                pass
            stream.push(motion(0.2), time.perf_counter())
            assert s.recv(4096) == motion(0.2).packet()
            stream.reset()
            assert not stream.timeline.samples and stream.deadline is None
        finally:
            stream.close()


def test_event_rate_and_overload():
    rate = Rate()
    for i in range(180):
        assert rate.tick(i * PERIOD) >= 0
    assert rate.value(179 * PERIOD) == pytest.approx(60)
    assert rate.value(5) == 0
    q = queue.Queue(2)
    for i in range(7):
        offer_latest(q, i)
    assert [q.get_nowait(), q.get_nowait()] == [5, 6]


def test_worker_errors_propagate_and_stop_all_threads():
    class Broken:
        def extract(self, im):
            raise ValueError("test")

    pipe = Pipeline(Broken(), threading.Event())
    pipe.start()
    pipe.frames.put((None, 1, 1, 0))
    assert pipe.stop.wait(1)
    pipe.close()
    assert isinstance(pipe.error, ValueError)
    assert not any(t.is_alive() for t in pipe.workers)


def test_prefetch_invalidates_on_input_loss_or_file_loop():
    class Model:
        adaptive = True

        def prepare_crop(self, obs):
            obs.prepared = {}

    class Obs:
        points = np.zeros((729, 2))
        prepared = None

        def cacheable(self):
            return True

        def reusable(self, plan, stamp):
            return plan.prior is not None and plan.age < 2

    pre = Prefetch(Model())
    for i, refresh in enumerate([True, False, False, True, False]):
        o = Obs()
        pre.prepare(o, i / 60, 0)
        assert (o.prepared is not None) == refresh
    for lap in (1, 2):
        o = Obs()
        pre.prepare(o, 0, lap)
        assert o.prepared is not None
    pre.prepare(None, 1, 2)
    assert pre.plan.prior is None


def test_interpolated_gaze_crosses_center_even_with_asymmetric_gains():
    from src.calibration import GAZE, Calibrator, Profile

    opt = Profile(smooth=0, strength=100)
    opt.gains[INDEX["eyeLookInLeft"]] = 0.5
    c = Calibrator(opt)
    m = Motion.rest()
    m.pose[10] = -30
    first = c.step(m, 0)[0]
    m.pose[10] = 30
    last = c.step(m, 1 / 30)[0]
    assert first.blend[INDEX["eyeLookInLeft"]] == pytest.approx(0.5)
    half = between(first, last, 0.5)
    assert np.allclose(half.blend[GAZE], 0)
    assert between(first, last, 0.25).blend[INDEX["eyeLookInLeft"]] == pytest.approx(0.25)
    assert half.pose[10] == 0


@pytest.mark.parametrize(
    ("hz", "cost", "goal"),
    [
        (30, 0.030, 0.030 + PERIOD + 0.003),
        (24, 0.028, 0.028 + 2 * PERIOD + 0.003),
        (30, 0.004, 2 * PERIOD),
        (30, 0.120, 5 * PERIOD),
    ],
)
def test_budget_waits_for_the_needed_endpoint_and_keeps_phase(hz, cost, goal):
    from src.resample import PlayoutDelay

    clock = PlayoutDelay()
    deadline = 12 + clock.delay
    for i in range(180):
        t = 12 + i / hz
        clock.observe(t, t + cost, True)
        for _ in range(2):
            target = deadline - clock.delay
            step = clock.advance()
            assert abs(step - PERIOD) <= 0.00051
            deadline += step
            assert deadline - clock.delay == pytest.approx(target + PERIOD)
    assert clock.goal == pytest.approx(goal)
    assert clock.delay == pytest.approx(goal)


def test_playout_ignores_an_isolated_stall_and_never_bridges_tracking_loss():
    from src.resample import PlayoutDelay

    c = PlayoutDelay()
    for i in range(42):
        stamp = i / 30
        c.observe(stamp, stamp + (0.051 if i == 38 else 0.025), True)
    assert c.goal == pytest.approx(0.028 + PERIOD)
    old = list(c.needs)
    c.observe(42 / 30, 1.49, False)
    c.observe(43 / 30, 1.51, True)
    c.observe(2, 2.07, True)
    assert list(c.needs) == old


@pytest.mark.parametrize("shift,hz", [(0.006, 30), (-0.006, 30), (0, 30000 / 1001)])
def test_interpolation_realigns_to_measurements_without_skipping_peaks(shift, hz):
    from src.resample import SNAP, PlayoutDelay

    clock = PlayoutDelay()
    deadline = 1 + clock.delay
    for i in range(480):
        stamp = 1 + i / hz + (shift if i else 0)
        clock.observe(stamp, stamp + 0.032, True)
        if i >= 90:
            # Both signs of drift must preserve a one-frame peak, plus
            # the intermediate sample between adjacent observations.
            target = deadline - clock.delay
            assert abs(target - stamp) < SNAP
            pair = Timeline()
            pair.add(stamp, motion(1))
            pair.add(stamp + 1 / hz, motion(0))
            assert pair.sample(target)[0].blend[0] == 1
            assert pair.sample(target + PERIOD)[1]
        for _ in range(2):
            step = clock.advance()
            assert PERIOD - 0.000251 <= step <= PERIOD + 0.000501
            deadline += step


@pytest.mark.parametrize("hz", [24, 25, 60])
def test_alignment_ignores_other_cadences_and_tracking_loss(hz):
    from src.resample import PlayoutDelay

    clock = PlayoutDelay()
    for i in range(90):
        stamp = 1 + i / hz
        clock.observe(stamp, stamp + 0.028, True)
        clock.advance()
        assert clock.origin == 1 and not clock.paired
    clock.observe(stamp + 0.04, stamp + 0.06, False)
    assert not clock.stamps and not clock.phase_error and not clock.paired


def test_late_endpoint_can_spend_margin_removed_from_regular_ticks():
    from src.resample import LATE_GRACE, MAX_DELAY, PAIR_GRACE, PlayoutDelay

    clock = PlayoutDelay()
    for i in range(180):
        stamp = 1 + i / 30
        cost = 0.040 if i % 15 == 1 else 0.034
        clock.observe(stamp, stamp + cost, True)
        clock.advance()
        clock.advance()
    assert clock.delay == pytest.approx(0.040 + PERIOD - 0.0005)
    assert clock.grace == pytest.approx(PAIR_GRACE)
    pair = Timeline()
    pair.add(1, motion(0))
    assert pair.wait_for_pair(1 + PERIOD, 0.010, clock.grace)
    assert not pair.wait_for_pair(1 + PERIOD, clock.grace, clock.grace)
    pair.add(1 + 2 * PERIOD, motion(1))
    assert not pair.wait_for_pair(1 + PERIOD, 0.006, clock.grace)
    assert pair.sample(1 + PERIOD)[0].blend[0] == pytest.approx(0.5)
    clock.delay = MAX_DELAY - 0.002
    assert clock.delay + clock.grace == pytest.approx(MAX_DELAY + LATE_GRACE)
    clock.observe(8, 8.02, False)
    assert clock.grace == LATE_GRACE


def test_only_a_late_midpoint_gets_the_extra_window():
    from src.resample import (
        LATE_GRACE,
        MAX_DELAY,
        MIDPOINT_GRACE,
        MIN_SPACING,
        PAIR_GRACE,
    )

    out = Output()
    packets = []
    out._send = lambda m, blend, valid: packets.append((m.blend[0], blend, valid))
    try:
        for i in range(8):
            t = 1 + 2 * i * PERIOD
            out.playout.observe(t, t + 0.027, True)
        assert out.playout.wait_budget(PERIOD) == MIDPOINT_GRACE
        assert out.playout.wait_budget(2 * PERIOD) == PAIR_GRACE
        out.timeline.add(t, motion(0))
        out.deadline = t + PERIOD + out.playout.delay
        now = out.deadline + 0.014
        assert out._tick(now) > 0 and not packets
        out.timeline.add(t + 2 * PERIOD, motion(1))
        assert out._tick(now + 0.0001) == 0
        assert packets == [(pytest.approx(0.5), True, True)]
        assert out._tick(now + 0.0001) >= MIN_SPACING - 1e-10
        out.playout.delay = MAX_DELAY
        assert out.playout.wait_budget(PERIOD) == pytest.approx(LATE_GRACE)
        out.playout.observe(t + 4 * PERIOD, now, False)
        assert out.playout.wait_budget(PERIOD) == LATE_GRACE
    finally:
        out.close()


def test_playout_stops_carrying_a_finished_stall_after_stable_pairs():
    from src.resample import MAX_DELAY, PlayoutDelay

    clock = PlayoutDelay()
    for i in range(57):
        stamp = i / 30
        cost = 0.075 if i in (39, 40) else 0.030
        clock.observe(stamp, stamp + cost, True)
        if i in (40, 55):
            assert clock.goal == MAX_DELAY
    assert 0.030 + PERIOD <= clock.goal <= 0.030 + PERIOD + 0.0061


def test_grace_applies_only_until_a_late_endpoint_is_ready():
    from src.resample import LATE_GRACE

    t = Timeline()
    t.add(1, motion(0))
    assert not t.wait_for_pair(1, 0)
    assert t.wait_for_pair(1 + PERIOD, 0)
    assert not t.wait_for_pair(1 + PERIOD, LATE_GRACE)
    assert not t.wait_for_pair(1.11, 0)
    t.add(1 + 2 * PERIOD, motion(1))
    assert not t.wait_for_pair(1 + PERIOD, 0)
    assert t.sample(1 + PERIOD)[1]
    t.add(1 + 4 * PERIOD, motion(0), False)
    assert not t.wait_for_pair(1 + 5 * PERIOD, 0)


def test_crop_can_run_ahead_while_previous_inference_is_busy():
    from types import SimpleNamespace

    cropped, release = threading.Event(), threading.Event()

    class Model:
        adaptive = False

        def extract(self, image):
            return SimpleNamespace(image=image, prepared=None, prior=None)

        def prepare_crop(self, obs):
            obs.prepared = obs.image
            if obs.image == 2:
                cropped.set()

        def predict(self, obs):
            if obs.image == 1:
                assert release.wait(2)
            return obs.prepared * 10

    pipe = Pipeline(Model(), threading.Event())
    pipe.start()
    try:
        for i in (1, 2):
            pipe.frames.put((i, i * PERIOD, i, 0))
        assert cropped.wait(1)
        assert pipe.ready.empty()
        release.set()
        for i in (1, 2):
            item = pipe.ready.get(timeout=1)
            assert item[2] == i and item[-1].prior == i * 10
    finally:
        release.set()
        pipe.close()
    assert pipe.error is None
    assert all(not worker.is_alive() for worker in pipe.workers)
