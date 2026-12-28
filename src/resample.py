"""CPU-only playout for calibrated motions. No image synthesis or GPU buffers."""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from .calibration import GAZE, gaze_channels
from .outputs import INDEX, Motion, Sender
from .pipeline import frame_worker
from .tongue import TongueOnset
from .vts_direct import Direct

PERIOD = 1 / 60
SNAP = PERIOD / 4
INITIAL_DELAY = 0.055
MIN_DELAY = 2 * PERIOD
MAX_DELAY = 5 * PERIOD
LATE_GRACE = 0.005
# A 30 Hz pair can alternate between a cheap fit and a fresh prediction.
# Keep the jitter margin on the common path only as far as needed.
JITTER_MARGIN = 0.003
# A single late wake-up can still deliver a supported midpoint. Recover
# the normal phase over several intervals rather than emitting a burst.
MIN_SPACING = 0.75 * PERIOD
# Three short intervals can recover one late midpoint without a burst.
PAIR_GRACE = 3 * (PERIOD - MIN_SPACING)
# Only a missing midpoint gets extra time. Leave room for timer jitter
# before a second tick comes due and retain the existing total delay cap.
MIDPOINT_GRACE = min(PAIR_GRACE + JITTER_MARGIN, PERIOD - 0.001)
RECOVER_LATE = 1.5 * PERIOD
MAX_GAP = 0.100
STALE = 0.250
ANGLES = np.array([0, 1, 2, 6, 7, 8, 9, 10, 11])


class Rate:
    """Count events in a recent window, including any pauses during that window."""

    def __init__(self):
        self.times = deque(maxlen=512)

    def tick(self, now):
        self.times.append(now)
        return self.value(now)

    def value(self, now):
        while self.times and now - self.times[0] > 1.5:
            self.times.popleft()
        if len(self.times) < 2 or now - self.times[0] < 0.25:
            return 0.0
        return (len(self.times) - 1) / (now - self.times[0])


def between(a, b, t):
    """Interpolate in performer coordinates, taking the short arc across ±180°."""
    delta = b.pose - a.pose
    delta[ANGLES] = (delta[ANGLES] + 180) % 360 - 180
    pose = a.pose + delta * t
    pose[ANGLES] = (pose[ANGLES] + 180) % 360 - 180
    blend = a.blend + (b.blend - a.blend) * t
    if a.gaze_scale is not None and b.gaze_scale is not None:
        # Cross the centre without driving left and right at the same time.
        scale = a.gaze_scale + (b.gaze_scale - a.gaze_scale) * t
        blend[GAZE] = np.minimum(1.0, gaze_channels(pose[6:].reshape(2, 3)[::-1]) * scale)
    cheeks = None
    if a.cheeks is not None and b.cheeks is not None:
        cheeks = a.cheeks + (b.cheeks - a.cheeks) * t
        blend[INDEX["cheekPuff"]] = max(cheeks)
    corners = None
    if a.corners is not None and b.corners is not None:
        corners = a.corners + (b.corners - a.corners) * t
    position = None
    if a.mouth_position is not None and b.mouth_position is not None:
        position = a.mouth_position + (b.mouth_position - a.mouth_position) * t
    chewing = None
    if a.chewing is not None and b.chewing is not None:
        chewing = a.chewing + (b.chewing - a.chewing) * t
    xr = None
    if a.xr is not None or b.xr is not None:
        xr = (a.xr if a.xr is not None else 0) * (1 - t) + (b.xr if b.xr is not None else 0) * t
    apex = None
    if a.tongue_apex is not None or b.tongue_apex is not None:
        # Fade confidence when a tip disappears, without pulling its position
        # toward a fictitious observation at zero.
        ax, ac = a.tongue_apex or (0., 0.)
        bx, bc = b.tongue_apex or (0., 0.)
        wa, wb = ac * (1 - t), bc * t
        if wa + wb > 0:
            apex = ((ax * wa + bx * wb) / (wa + wb), wa + wb)
    geo = None
    if a.geometry is not None or b.geometry is not None:
        left = a.geometry if a.geometry is not None else 0
        right = b.geometry if b.geometry is not None else 0
        geo = left * (1 - t) + right * t
    return Motion(
        blend, pose, cheeks, corners=corners, mouth_position=position, chewing=chewing, xr=xr,
        geometry=geo, tongue_apex=apex,
    )


class PlayoutDelay:
    """Budget only the time required for an actual pair of samples to be available."""

    def __init__(self):
        self.delay = self.goal = INITIAL_DELAY
        self.paired = False
        self.needs = deque(maxlen=48)
        self.stamps = deque(maxlen=7)
        self.phase_error = 0.0
        self.previous = None
        self.origin = None

    def _align_pair(self, stamp, tracked):
        # A slow first capture or a 29.97 Hz source can put every measured
        # peak between output ticks. Estimate phase from input stamps only.
        self.phase_error = 0.0
        self.paired = False
        if not tracked or self.previous is None or not 0 < stamp - self.previous <= MAX_GAP:
            self.stamps.clear()
        if not tracked:
            return
        self.stamps.append(stamp)
        if len(self.stamps) < self.stamps.maxlen:
            return
        # Only lock to a steady two-tick cadence. Ignore a single jittery
        # endpoint, and leave 24/25/60 Hz streams on the regular clock.
        offsets = sorted(t - i * 2 * PERIOD for i, t in enumerate(self.stamps))
        if offsets[-2] - offsets[1] > SNAP:
            return
        self.paired = True
        offset = offsets[len(offsets) // 2] - self.origin
        error = offset - round(offset / PERIOD) * PERIOD
        if abs(error) > 0.001:
            self.phase_error = error

    def observe(self, stamp, now, tracked):
        if self.origin is None:
            self.origin = stamp
        self._align_pair(stamp, tracked)
        if tracked and self.previous is not None and 0 < stamp - self.previous <= MAX_GAP:
            # First tick after the old endpoint's snap window. A regular 30 Hz
            # pair needs the second observation by the midpoint, not the start.
            tick = int((self.previous - self.origin + SNAP) // PERIOD) + 1
            first = self.origin + tick * PERIOD
            self.needs.append(now - first)
            if len(self.needs) >= 8:
                # Keep a full margin over the usual (90th percentile) need.
                # A lone stall should not pad every subsequent packet.
                ordered = sorted(self.needs)
                peak = ordered[-2 if len(ordered) >= 30 else -1]
                typical = ordered[int(0.9 * (len(ordered) - 1))]
                # After half a second of faster pairs, stop charging every
                # tick for an old burst. Retain the long-window 90th percentile
                # as a floor, and leave one margin above the recent maximum.
                if len(ordered) >= 30:
                    recent = max(list(self.needs)[-16:])
                    peak = min(peak, max(typical, recent + JITTER_MARGIN))
                goal = max(peak, typical + JITTER_MARGIN)
                if self.paired and len(ordered) >= 16 and goal < MAX_DELAY:
                    # With stable input cadence a late midpoint can use the
                    # extra grace instead of delaying every output packet.
                    goal -= min(0.0005, max(0.0, peak - typical))
                    # Spend part of the midpoint grace on outliers rather
                    # than charging every subsequent tick for a short burst.
                    # Keep the hard saturation response for severe stalls.
                    goal = min(goal, typical + PERIOD * 0.5)
                    # Cheap fits and fresh 3D passes often alternate. If the
                    # slower group is well separated and its tail fits in
                    # the pair grace, share a small part of the margin with
                    # the midpoint wait. A constant or stalled stream keeps
                    # its full allowance.
                    spread = typical - ordered[len(ordered) // 2]
                    tail = ordered[-1] - typical
                    if spread >= SNAP and tail <= PAIR_GRACE:
                        goal -= min(0.0018, 0.75 * tail, 0.25 * (PAIR_GRACE - tail))
                self.goal = min(MAX_DELAY, max(MIN_DELAY, goal))
        self.previous = stamp if tracked else None

    @property
    def grace(self):
        # Wait only for an absent endpoint of an established 30 Hz pair.
        # Preserve the original limit on scheduled delay plus waiting.
        if not self.paired:
            return LATE_GRACE
        return min(PAIR_GRACE, MAX_DELAY + LATE_GRACE - self.delay)

    def wait_budget(self, ahead):
        if self.paired and abs(ahead - PERIOD) <= SNAP:
            return min(MIDPOINT_GRACE, MAX_DELAY + LATE_GRACE - self.delay)
        return self.grace

    def advance(self):
        # Budget changes alone keep the represented clock unchanged. Slew a
        # persistent phase offset by at most 0.25 ms within the same rate cap.
        change = min(0.0005, max(-0.00025, self.goal - self.delay))
        self.delay += change
        phase = min(0.00025, max(-0.00025, self.phase_error))
        phase = min(0.0005 - change, max(-0.00025 - change, phase))
        if phase:
            self.origin += phase
            self.phase_error -= phase
        return PERIOD + change + phase


class Timeline:
    def __init__(self):
        self.samples = deque(maxlen=12)

    def add(self, stamp, motion, tracked=True):
        if self.samples:
            last, _, valid = self.samples[-1]
            if not 0 < stamp - last <= MAX_GAP or valid != tracked:
                self.samples.clear()
        self.samples.append((stamp, motion, tracked))

    def wait_for_pair(self, target, lateness, grace=LATE_GRACE):
        """Wait for an endpoint only on a missing tick."""
        latest, _, tracked = self.samples[-1]
        return tracked and SNAP < target - latest <= MAX_GAP and lateness < grace

    def has_turn(self, target, now):
        """Did the most recently missed tick contain a short measured expression?"""
        if len(self.samples) < 3 or not self.samples[-1][2]:
            return False
        for i in range(len(self.samples) - 2, 0, -1):
            stamp, m, _ = self.samples[i]
            if stamp < target - SNAP:
                break
            if stamp > target + SNAP:
                continue
            left, a, _ = self.samples[i - 1]
            right, b, _ = self.samples[i + 1]
            if (
                now - stamp > MAX_DELAY + LATE_GRACE
                or not 2 * SNAP < stamp - left <= 3 * PERIOD
                or not 2 * SNAP < right - stamp <= 3 * PERIOD
            ):
                return False
            # Only a local peak or trough that would disappear on the way
            # to the next frame. Ignore noise, stillness and ordinary ramps.
            high = np.maximum(a.blend, b.blend)
            low = np.minimum(a.blend, b.blend)
            return max((m.blend - high).max(), (low - m.blend).max()) >= 0.08
        return False

    def sample(self, target):
        """A missing future endpoint means hold, never extrapolate."""
        while len(self.samples) > 1 and self.samples[1][0] <= target:
            self.samples.popleft()
        start, a, valid = self.samples[0]
        # Align small timestamp jitter to the actual observation. In particular,
        # keep the measured peaks of blinks and lip closures in a 30→60 stream.
        if len(self.samples) == 1 or not valid or target - start <= SNAP:
            return a, False
        end, b, _ = self.samples[1]
        if end - target <= SNAP:
            return b, False
        fraction = (target - start) / (end - start)
        return between(a, b, fraction), True


class Output:
    """Use the original synchronous sender or a single independent 60 Hz clock."""

    def __init__(self):
        self.sender = Sender()
        self.direct = None
        self.tongue = TongueOnset()
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.closed = False
        self.thread = None
        self.error = None
        self.interpolate = False
        self.timeline = Timeline()
        self.fitting = None
        self.deferred = None
        self.deadline = None
        self.not_before = 0.0
        self.playout = PlayoutDelay()
        self.rate = Rate()
        self.ticks = 0
        self.blended = 0

    def set_routes(self, routes, interpolate=False):
        with self.lock:
            if self.direct:
                self.direct.close()
            self.direct = routes if isinstance(routes, Direct) else None
            self.sender.set_routes(() if self.direct else routes)
            if self.direct:
                self.direct.start()
            self.interpolate = interpolate
            self.rate = Rate()
            self.ticks = self.blended = 0
            self._reset()
            if (self.direct or self.sender.targets) and interpolate and self.thread is None:
                self.thread = threading.Thread(target=self._run, daemon=True)
                self.thread.start()

    @property
    def independent(self):
        return self.direct is not None or self.sender.independent

    def _reset(self):
        self.tongue.reset()
        self.timeline.samples.clear()
        self.fitting = None
        self.deferred = None
        self.deadline = None
        self.not_before = 0.0
        self.playout = PlayoutDelay()
        self.wake.set()

    def reset(self):
        with self.lock:
            self._reset()

    def idle(self):
        with self.lock:
            self._reset()
            self._rest()

    def _rest(self):
        if self.direct:
            self.direct.push(Motion.rest(), False, False)
        else:
            self.sender.send(Motion.rest(), False)

    def _send(self, motion, blended, tracked):
        if self.direct:
            self.direct.push(motion, tracked, blended)
            return
        self.sender.send(motion, tracked)
        self.ticks += 1
        self.blended += int(blended)
        self.rate.tick(time.perf_counter())

    def expect_fit(self, stamp, started):
        """Only the ordered fitting thread can announce the next endpoint."""
        with self.lock:
            if self.interpolate and self.deadline is not None:
                self.fitting = stamp, started

    def push(self, motion, stamp, tracked=True, *, tongue=None) -> Motion:
        """Publish one measurement and return its pre-interpolation preview."""
        with self.lock:
            self.fitting = None
            if self.error is not None:
                raise self.error
            # Confirm once per measured frame, including preview-only tracking.
            # Routes, secondary destinations and interpolated ticks share it.
            motion = self.tongue.apply(motion, stamp, tracked, tongue)
            if not self.direct and not self.sender.targets:
                return motion
            if not self.interpolate:
                self._send(motion, False, tracked)
                return motion
            now = time.perf_counter()
            self.timeline.add(stamp, motion, tracked)
            self.playout.observe(stamp, now, tracked)
            if self.deadline is None:
                self.deadline = stamp + self.playout.delay
                self.wake.set()
            return motion

    def stats(self):
        with self.lock:
            if self.direct:
                return self.direct.stats()
            return self.sender.count, self.rate.value(time.perf_counter()), self.ticks, self.blended

    def _tick(self, now):
        """Service one logical sample under the lock. Return the next wait."""
        if self.deadline is None:
            return None
        delay = max(self.deadline, self.not_before) - now
        if delay > 0:
            return delay
        samples = self.timeline.samples
        if now - samples[-1][0] > STALE:
            self._rest()
            self._reset()
            return 0.0
        late = now - self.deadline
        target = self.deadline - self.playout.delay
        # A measured frame may already be in the last CPU stage when the
        # midpoint grace runs out. Give it at most half a tick more, only
        # while the stream is paired and the normal recovery budget permits.
        # Do this before skipping a deadline. Never wait on an absent input.
        if self.fitting is not None and self.playout.paired and late >= MIDPOINT_GRACE:
            stamp, started = self.fitting
            latest, _, tracked = samples[-1]
            if (
                tracked
                and abs(target - latest - PERIOD) <= SNAP
                and target < stamp <= latest + MAX_GAP
                and 0 <= now - started < MIN_SPACING
            ):
                limit = min(
                    MIDPOINT_GRACE + 0.5 * PERIOD,
                    MAX_DELAY + LATE_GRACE - self.playout.delay,
                )
                if late < limit:
                    self.deferred = self.deadline
                    return min(0.0005, limit - late)
        if late >= PERIOD:
            # On a short playout budget, keep one late tick if its measured
            # neighbours are present. Don't use that extra time on a stream
            # already running near the maximum delay, or on a second missed tick.
            allowance = max(RECOVER_LATE, MAX_DELAY + LATE_GRACE - self.playout.delay)
            supported = (
                late < 2 * PERIOD and late <= allowance
                and len(samples) > 1 and samples[-1][2]
                and samples[0][0] - SNAP <= target <= samples[-1][0] + SNAP
            )
            # An announced fit can still stall. Finish that one deferred
            # midpoint with a hold on timeout, without waiting again on
            # the next tick or treating it as a scheduler overrun.
            expired = (
                self.deferred == self.deadline and late <= RECOVER_LATE
                and self.playout.delay + late <= MAX_DELAY + LATE_GRACE
            )
            if not supported and not expired:
                # Rescue at most the last missed measurement after a short
                # multi-tick stall. Use only flanks already in the timeline.
                # Neither wait for a future sample nor raise the delay budget.
                skipped = int(late / PERIOD)
                if (
                    2 <= skipped <= 3
                    and self.playout.delay + late - (skipped - 1) * PERIOD <= MAX_DELAY + LATE_GRACE
                    and self.timeline.has_turn(target + (skipped - 1) * PERIOD, now)
                ):
                    skipped -= 1
                self.deadline += skipped * PERIOD
                target = self.deadline - self.playout.delay
        late = now - self.deadline
        grace = self.playout.wait_budget(target - samples[-1][0])
        if self.timeline.wait_for_pair(target, late, grace):
            return min(0.0005, grace - late)
        self._send(*self.timeline.sample(target), samples[-1][2])
        self.deferred = None
        self.not_before = now + MIN_SPACING
        self.deadline += self.playout.advance()
        return 0.0

    @frame_worker()
    def _run(self):
        try:
            while True:
                with self.lock:
                    if self.closed:
                        return
                    self.wake.clear()
                    delay = self._tick(time.perf_counter())
                if delay is None:
                    self.wake.wait()
                elif delay > 0:
                    # On Windows sleep uses a high-resolution timer. One tick bounds shutdown.
                    time.sleep(min(PERIOD, delay))
        except Exception as exc:  # noqa: BLE001 - push() re-raises worker errors on the session thread.
            with self.lock:
                self.error = exc

    def close(self):
        with self.lock:
            self.closed = True
            self._reset()
            if self.direct:
                self.direct.close()
            self.sender.close()
        if self.thread:
            self.thread.join()
