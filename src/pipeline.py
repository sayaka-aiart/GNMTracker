"""Bounded, in-order GLR → GMR → fitting for live high-rate input."""

from __future__ import annotations

import ctypes as ct
import queue
import sys
import threading
import time
import traceback
from contextlib import contextmanager

from .detail import PriorCache


def _raise_worker_priority():
    """Promote only a normal Windows worker by one step, never the process."""
    if sys.platform != "win32" or threading.current_thread() is threading.main_thread():
        return None
    try:
        kernel = ct.WinDLL("kernel32")
        kernel.GetCurrentThread.restype = ct.c_void_p
        kernel.GetThreadPriority.argtypes = (ct.c_void_p,)
        kernel.SetThreadPriority.argtypes = (ct.c_void_p, ct.c_int)
        handle = kernel.GetCurrentThread()
        if kernel.GetThreadPriority(handle) == 0 and kernel.SetThreadPriority(handle, 1):
            return kernel, handle
    except (AttributeError, OSError):
        pass
    return None


@contextmanager
def frame_worker():
    """Keep short capture, inference and playout deadlines under CPU contention."""
    priority = _raise_worker_priority()
    try:
        yield
    finally:
        if priority is not None:
            kernel, handle = priority
            kernel.SetThreadPriority(handle, 0)


def offer_latest(channel, item):
    """Each input queue has one producer. Drop the oldest unprocessed frame on overload."""
    try:
        channel.put_nowait(item)
    except queue.Full:
        try:
            channel.get_nowait()
        except queue.Empty:
            pass
        channel.put_nowait(item)


class Prefetch:
    """Predict which observations will require GMR. The fit stage still makes the final decision."""

    def __init__(self, tracker):
        self.tracker = tracker
        self.plan = PriorCache()
        self.lap = None

    def prepare(self, obs, stamp, lap):
        if self.lap != lap or obs is None:
            self.plan.clear()
            self.lap = lap
        if obs is None:
            return
        if self.tracker.adaptive and obs.reusable(self.plan, stamp):
            self.plan.age += 1
            return
        self.tracker.prepare_crop(obs)
        if self.tracker.adaptive and obs.cacheable():
            self.plan.remember(True, obs.points, stamp)
        else:
            self.plan.clear()


class Pipeline:
    """Reader feeds 'frames'. Only the session thread owns the temporal 3D fit."""

    def __init__(self, tracker, stop, limit=60, *, live=False):
        self.stop = stop
        self.tracker = tracker
        self.period = 1 / limit
        self.max_age = max(0.080, 3 * self.period) if live else None
        self.burst_allowance = (3.5 if live and limit == 60 else 1.5) * self.period
        # Absorb short scheduling stalls (about 80 ms at 60 Hz) without
        # increasing the amount of work already committed to 3D inference.
        burst = 5 if limit >= 60 else 3
        self.frames = queue.Queue(burst)
        self.measured = queue.Queue(burst)
        self.cropped = queue.Queue(2)
        self.ready = queue.Queue(2)
        self.predicting = threading.Event()
        self.reacquire = threading.Event()
        self.error = None
        self.workers = []

    def start(self):
        for step in (self.extract, self.prepare, self.prefetch):
            worker = threading.Thread(target=self.guard, args=(step,), daemon=True)
            worker.start()
            self.workers.append(worker)

    @frame_worker()
    def guard(self, step):
        try:
            step()
        except Exception as exc:
            traceback.print_exc()
            self.error = exc
            self.stop.set()

    def pull(self, channel):
        """Keep short bursts in order. Shed overdue camera work only if a successor exists."""
        item = channel.get(timeout=0.05)
        if self.max_age is not None:
            cutoff = time.perf_counter() - self.max_age
            dropped = None
            while item[1] < cutoff:
                # After a short scheduling stall, a completed GMR result
                # needs only the ordered fit. Salvage at most one extra
                # 60 Hz frame when upstream has already caught up. Never
                # extend the input/crop queues or start late GPU work here.
                if (
                    channel is self.ready
                    and self.period <= 1 / 60
                    and cutoff - item[1] <= 0.75 * self.period
                    and getattr(item[-1], "prior", None) is not None
                    and self.cropped.empty()
                    and self.measured.empty()
                    and self.frames.empty()
                ):
                    break
                try:
                    successor = channel.get_nowait()
                except queue.Empty:
                    break
                dropped, item = item, successor
            # Only the ordered fit thread consumes ready. Its next frame
            # may have been scheduled assuming the discarded prior exists.
            # Never carry a pose, image or expression across this boundary.
            if (
                channel is self.ready
                and dropped is not None
                and getattr(dropped[-1], "prior", None) is not None
                and item[-1] is not None
                and item[-1].prior is None
                and dropped[3] == item[3]
                and dropped[2] + 1 == item[2]
                and 0 < item[1] - dropped[1] <= 1.5 * self.period
            ):
                self.tracker.recover_prior(dropped[-1], dropped[1], item[-1], item[1])
        return item

    def extract(self):
        previous = None
        deadline = 0
        while not self.stop.is_set():
            try:
                frame = self.pull(self.frames)
            except queue.Empty:
                continue
            img, stamp, _, lap = frame
            if previous != lap or self.reacquire.is_set():
                self.reacquire.clear()
                self.tracker.roi_pts = None
                previous = lap
                deadline = stamp
            # Allow short bursts from a 60 Hz driver, but cap sustained faster inputs.
            if stamp < deadline - self.burst_allowance:
                continue
            deadline = max(deadline, stamp - 0.5 * self.period) + self.period
            obs = self.tracker.extract(img)
            offer_latest(self.measured, (*frame, obs))

    def forward(self, channel, frame):
        # Once scheduled, keep the frame through prediction and fitting in FIFO order.
        while not self.stop.is_set():
            try:
                channel.put(frame, timeout=0.05)
                break
            except queue.Full:
                pass

    def prepare(self):
        planner = Prefetch(self.tracker)
        while not self.stop.is_set():
            try:
                frame = self.pull(self.measured)
            except queue.Empty:
                continue
            _, stamp, _, lap, obs = frame
            if self.max_age is not None and self.period <= 1 / 60 and obs is not None:
                # Pass the decision with this observation, so the prefetch
                # and fit threads check exactly the same motion limits.
                # A prediction already executing is no longer in 'cropped'.
                # During normal overlap, short bursts of reused frames can
                # leave a long gap before the next prediction. Act early
                # only if the new frame has spent half its budget already.
                elapsed = time.perf_counter() - stamp
                obs.pan = (
                    not self.cropped.empty()
                    or elapsed >= self.period
                    or (elapsed >= 0.5 * self.period and self.predicting.is_set())
                )
            planner.prepare(obs, stamp, lap)
            self.forward(self.cropped, frame)

    def prefetch(self):
        while not self.stop.is_set():
            try:
                frame = self.pull(self.cropped)
            except queue.Empty:
                continue
            obs = frame[-1]
            if obs is not None and obs.prepared is not None:
                self.predicting.set()
                try:
                    obs.prior = self.tracker.predict(obs)
                finally:
                    self.predicting.clear()
            self.forward(self.ready, frame)

    def close(self):
        self.stop.set()
        for worker in self.workers:
            worker.join()
