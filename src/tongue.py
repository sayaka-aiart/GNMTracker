"""Tongue landmark recovery and Hybrid upper-lip evidence."""

import math

import cv2
import numpy as np

from . import openxr
from .chewing import gate
from .outputs import INDEX
from .tongue_lift import CurlFilter, Evidence

OUT = INDEX["tongueOut"]
LEFT, RIGHT, UP, DOWN = (
    openxr.NAMES.index("tongue_" + d) for d in ("left", "right", "up", "down")
)
# Mouth corners, lip midpoints, tongue edges and tip in the 729-point GLR.
LANDMARKS = [510, 135, 226, 233, 137, 721, 381, 393]
MAX_AGE = 0.23

# Sample in mouth widths with the corners on the horizontal axis.
_GRID = np.stack(np.meshgrid(np.linspace(-.73, .73, 35), np.linspace(-.68, .72, 35)), -1).astype("f")


def lift_sample(bgr, points, model=None):
    a, b = points[LANDMARKS[0]], points[LANDMARKS[1]]
    dx, dy = b - a
    if not dx * dx + dy * dy >= 16**2:
        return None
    basis = np.array([[dx, dy], [-dy, dx]], dtype="f")
    center = (a + b) * .5
    grid = _GRID @ basis + center
    height, width = bgr.shape[:2]
    if not (grid.min() >= 0 and grid[..., 0].max() < width - 1 and grid[..., 1].max() < height - 1):
        return None
    patch = cv2.remap(bgr, grid.astype("f", copy=False), None, cv2.INTER_LINEAR).astype("f")
    blue, green, red = patch.transpose(2, 0, 1)
    contrast = (.76 * (red - green) + .58 * (blue - green)) / np.maximum(red, 65.)
    skin = .5 * (contrast[5:16, :4].mean() + contrast[5:16, -4:].mean())
    mask = np.clip((contrast[:, 6:-6] - skin - .05) * 6.5, 0, 1)
    bands = float(mask[2:8].mean()), float(mask[8:12].mean()), float(mask[25:31].mean())
    if model is None:
        return bands
    cue = model.measure(bgr, basis, center, points[[LANDMARKS[2], LANDMARKS[3], LANDMARKS[-1]]], mask)
    return bands if cue is None else (*bands, *cue)


class LiftFilter:
    """Recover a visible upper curl on the calibrated copy, before output resampling."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last = self.extended = self.curl = None
        self.delta = 0.

    def apply(self, motion, sample, profile, now):
        xr = motion.xr
        gain = profile.xr_gains[UP] * profile.strength / 110
        reach_gain = profile.gains[OUT] * profile.strength / 110
        if (sample is None or xr is None or not gain or not reach_gain
                or not all(math.isfinite(v) for v in sample)):
            self.reset()
            return
        dt = now - self.last if self.last is not None else 0.
        if not 0 < dt < .15:
            self.reset()
            dt = 0.
        self.last = now
        reach = motion.blend[OUT] / reach_gain
        self._upper(motion, sample[:3], profile, now, dt, gain, reach_gain, reach)
        if len(sample) == 3:
            self.curl = None
            return
        if self.curl is None:
            self.curl = CurlFilter()
            dt = 0.

        def normalized(channel):
            scale = profile.xr_gains[channel] * profile.strength / 110
            return xr[channel] / scale if scale else 0.

        amount = self.curl.step(
            Evidence(*sample[3:]), now, dt, reach, abs(normalized(LEFT) - normalized(RIGHT)),
            normalized(UP), normalized(DOWN), profile.smooth / 38,
        )
        # Preserve the existing full-height curl and the raw measurement.
        # Only reduce opposing downward drive for a clear additional lift.
        delta = max(0., amount - motion.xr[UP] / gain) * gate(amount, .03, .115)
        if delta:
            if motion.xr is xr:
                motion.xr = xr.copy()
            motion.xr[UP] = min(1., motion.xr[UP] + delta * gain)
            motion.xr[DOWN] *= 1 - .88 * gate(delta, .13, .25)

    def _upper(self, motion, sample, profile, now, dt, gain, reach_gain, out):
        xr = motion.xr
        upper, lip, lower = sample
        color = gate(lip, .055, .275) * (1 - gate(lower, .15, .34))
        if out >= .17:
            self.extended = now
        if color < .10 and out < .06:
            self.extended = None
            self.delta = 0.
            return
        recent = 0. if self.extended is None else 1 - gate(now - self.extended, .30, .46)
        support = color * max(gate(out, .035, .15), recent)
        if not recent and out < .035:
            self.delta = 0.
            return
        # Three coefficients fitted to the GMR residual on the paired clips.
        side = min(.45, abs(xr[LEFT] - xr[RIGHT]))
        level = .29124265 + .55770447 * min(.55, (upper + lip) * .5) + .03972943 * side
        target = min(.62, max(0., support * (level - xr[UP] / gain)))
        tau = .021 * profile.smooth / 38
        alpha = -math.expm1(-dt / tau) if dt and tau else 1.
        self.delta += alpha * (target - self.delta)
        if self.delta > 1e-6:
            motion.xr = xr.copy()
            motion.xr[UP] = min(1., xr[UP] + self.delta * gain)
            # The tip may briefly disappear behind the upper lip. VPOYO
            # multiplies all four directions by the visible extension.
            if support > 0 and recent > 0:
                floor = .18 * gate(motion.xr[UP], .18, .40) * reach_gain
                if floor > motion.blend[OUT]:
                    motion.blend = motion.blend.copy()
                    motion.blend[OUT] = floor


def _ramp(x, lo, hi):
    return min(1.0, max(0.0, (x - lo) / (hi - lo)))


def _measure(points, sigma, visible):
    """Lengths in mouth widths, with roll and translation removed."""
    if not visible[LANDMARKS].all() or not sigma[LANDMARKS].max() < 0.04:
        return None
    (ax, ay), (bx, by), (ux, uy), (lx, ly), _, (rx, ry), (sx, sy), (tx, ty) = points[
        LANDMARKS
    ].tolist()
    dx, dy = bx - ax, by - ay
    span = dx * dx + dy * dy
    if not span >= 16**2:
        return None
    dx, dy = dx / span, dy / span
    gap = (ly - uy) * dx - (lx - ux) * dy
    width = (sx - rx) * dx + (sy - ry) * dy
    depth = (ty - ly) * dx - (tx - lx) * dy
    # A sideways sweep also pulls the lower lip a little toward the tip.
    x = (tx - (ax + bx + ux + lx) * 0.25) * dx + (ty - (ay + by + uy + ly) * 0.25) * dy
    if not (
        0.044 < gap < 1.1
        and 0.17 < width < 0.65
        and -0.17 < depth < 0.65
        and abs(x) < 0.82
    ):
        return None
    return x, depth, gap, width


def _coverage(bgr, points):
    """A dark gap opening behind the lower lip is evidence of retraction.

    Compare the red channel just inside the opening with the adjacent lip
    in the same frame. No absolute skin colour, full-frame conversion or ROI
    history. This can only attenuate recovery, never start it.
    """
    (ax, ay), (bx, by), (ux, uy), (lx, ly), (ox, oy) = points[LANDMARKS[:5]].tolist()
    h, w = bgr.shape[:2]
    mx, my = abs(bx - ax) * 0.18, abs(by - ay) * 0.18
    if not (
        mx <= min(ux, lx, ox)
        and max(ux, lx, ox) < w - mx
        and my <= min(uy, ly, oy)
        and max(uy, ly, oy) < h - my
    ):
        return 0.0
    inner = lip = 0
    for k in (-0.18, -0.09, 0.0, 0.09, 0.18):
        dx, dy = (bx - ax) * k, (by - ay) * k
        for t in (0.5, 0.8):
            inner += int(
                bgr[int(uy + (ly - uy) * t + dy), int(ux + (lx - ux) * t + dx), 2]
            )
        lip += int(
            bgr[int(ly + (oy - ly) * 0.4 + dy), int(lx + (ox - lx) * 0.4 + dx), 2]
        )
    return _ramp(inner / max(1, lip * 2), 0.67, 0.91)


class Tongue:
    """Only native extension can arm or extend the short recovery interval."""

    def __init__(self):
        self.confirmed = None
        self.previous = None

    def apply(self, blend, xr, points, sigma, visible, stamp, bgr):
        raw = float(blend[OUT])
        if self.previous is not None and not 0 < stamp - self.previous[0] < 0.105:
            self.confirmed = self.previous = None
        if self.confirmed is not None and stamp - self.confirmed[0] >= MAX_AGE:
            self.confirmed = self.previous = None
        if self.confirmed is None and raw < 0.18:
            return
        tip = _measure(points, sigma, visible)
        if tip is None:
            self.confirmed = self.previous = None
            return
        x, depth, gap, width = tip
        speed = 0.0
        if self.previous is not None:
            speed = abs(x - self.previous[1]) / (stamp - self.previous[0])
        self.previous = stamp, x
        horizontal = float(xr[LEFT] - xr[RIGHT])
        vertical = float(xr[UP] - xr[DOWN])
        if raw >= 0.135 or (
            raw >= 0.075 and max(abs(horizontal), abs(vertical)) > 0.17
        ):
            # The forward projection shortens as the tongue turns sideways.
            # Count the observed lateral reach in the short peak envelope.
            peak = 0.0
            if self.confirmed is not None:
                peak = self.confirmed[1] - 0.55 * (stamp - self.confirmed[0])
            reach = math.hypot(raw, 0.30 * _ramp(abs(x), 0.045, 0.145))
            self.confirmed = stamp, min(0.5, max(peak, reach))
        when, level = self.confirmed
        # A wide tip at the rim and a moving tip crossing the aperture are
        # complementary evidence. A stationary tip behind the lip fades quickly.
        rim = _ramp(depth, -0.115, 0.035)
        spread = _ramp(width, 0.19, 0.27)
        sweep = _ramp(speed, 0.18, 1.35)
        contact = max(sweep, rim * 0.68 + spread * 0.32)
        age = stamp - when
        fade = 1 - _ramp(age, 0.155, MAX_AGE)
        # Midline shadows are normal beside a lateral tongue. Use the dark
        # cavity test only where the tip should be covering the central strip.
        central = 1 - _ramp(abs(x), 0.018, 0.062)
        if depth < -0.06:
            fade *= 1 - _ramp(age, 0.065, 0.155) * (1 - sweep) * central
        support = _ramp(gap, 0.044, 0.08) * fade
        if raw < 0.18 and depth < -0.02 and central:
            shadow = (1 - _coverage(bgr, points)) * central
            if shadow > 0.95:
                self.confirmed = self.previous = None
                return
            support *= 1 - shadow
        floor = level * support * (0.5 + 0.5 * contact)
        blend[OUT] = max(raw, floor)

        # Use this frame's signed tip offset, never the last direction. Do not
        # fight a reliable prediction or turn an upward curl into a downward one.
        side = _ramp(abs(x), 0.045, 0.185) * 0.36 * support
        if abs(horizontal) < side and horizontal * x >= -0.003 and abs(vertical) < 0.20:
            xr[LEFT], xr[RIGHT] = (side, 0.0) if x > 0 else (0.0, side)
        down = 0.24 * _ramp(depth, -0.01, 0.11) * _ramp(gap + depth, 0.115, 0.31)
        down *= support * (1 - _ramp(abs(x), 0.06, 0.20))
        if -down < vertical <= 0 and down > 0:
            xr[UP], xr[DOWN] = 0.0, down
