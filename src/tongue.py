"""Tongue landmark recovery and Hybrid upper-lip evidence."""

import math
from dataclasses import replace
from typing import NamedTuple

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
LIPS = LANDMARKS[:5]
MAX_AGE = 0.23

# Sample in mouth widths with the corners on the horizontal axis.
_GRID = np.stack(np.meshgrid(np.linspace(-.73, .73, 35), np.linspace(-.68, .72, 35)), -1).astype("f")
_OPEN = np.ones((3, 3), dtype=np.uint8)


def _apex(contrast, skin, red):
    """The landmark can stay at the bottom lip while the visible tip sweeps above it."""
    # Use the same skin reference and aligned patch as lift. An isolated
    # nostril or highlight should not qualify as a tongue reaching the lip.
    mask = ((contrast[:14, 2:33] > skin + .118) & (red[:14, 2:33] > 76)).astype(np.uint8)
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _OPEN)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    if count < 2:
        return None
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    _, top, width, height, area = stats[label].tolist()
    if top + height < 12 or top >= 9 or width < 4 or area < 22:
        return None
    columns = np.nonzero(labels[top:top + 3] == label)[1]
    if len(columns) < 10 or np.ptp(columns) > 16:
        return None
    x = float(columns.mean() - 15) * 1.46 / 34
    return x, _ramp(10 - top, 1, 5) * _ramp(area, 20, 40)


def lift_sample(bgr, points, model=None):
    """Keep the original three-band or ten-value sample for lift-only callers."""
    return lift_measurements(bgr, points, model)[0]


def lift_measurements(bgr, points, model):
    """Return separate lift and lateral observations from a single mouth crop."""
    a, b = points[LANDMARKS[0]], points[LANDMARKS[1]]
    dx, dy = b - a
    if not dx * dx + dy * dy >= 16**2:
        return None, None
    basis = np.array([[dx, dy], [-dy, dx]], dtype="f")
    center = (a + b) * .5
    grid = _GRID @ basis + center
    height, width = bgr.shape[:2]
    if not (grid.min() >= 0 and grid[..., 0].max() < width - 1 and grid[..., 1].max() < height - 1):
        return None, None
    patch = cv2.remap(bgr, grid.astype("f", copy=False), None, cv2.INTER_LINEAR).astype("f")
    blue, green, red = patch.transpose(2, 0, 1)
    contrast = (.76 * (red - green) + .58 * (blue - green)) / np.maximum(red, 65.)
    skin = .5 * (contrast[5:16, :4].mean() + contrast[5:16, -4:].mean())
    mask = np.clip((contrast[:, 6:-6] - skin - .05) * 6.5, 0, 1)
    bands = float(mask[2:8].mean()), float(mask[8:12].mean()), float(mask[25:31].mean())
    if model is None:
        return bands, None
    cue = model.measure(bgr, basis, center, points[[LANDMARKS[2], LANDMARKS[3], LANDMARKS[-1]]], mask)
    return (bands if cue is None else (*bands, *cue)), _apex(contrast, skin, red)


def mouth_observed(sigma, visible, median, sample, *, jaw=0.0):
    """Can the current lip observations support tongue extension? No extra image pass."""
    # GLR's visibility mask only checks the image bounds. A cup or microphone
    # can hide the mouth while leaving every estimated point in frame.
    if sigma is None or visible is None or not visible[LIPS].all():
        return False
    left, right, upper, inner, outer = sigma[LIPS].tolist()
    top = (left + right + upper) / 3
    bottom = (inner + outer) / 2
    if not (0 < median < math.inf and 0 < top < math.inf and 0 < bottom < math.inf):
        return False

    # Compare local uncertainty with the whole face, so the threshold follows
    # camera resolution and focus. A real tongue can also obscure the lower lip.
    mean = (left + right + upper + inner + outer) / 5
    # A large obstruction can raise the face median too. In that case a
    # relative threshold alone can mistake a microphone rim for a visible lip.
    if mean > 0.020 or (jaw >= 0.40 and mean > 0.010):
        return False
    uncertain = mean > 1.15 * median or bottom > 1.55 * median
    if sample is None or len(sample) == 3:
        return not uncertain
    lower_band = sample[2]
    cue = Evidence(*sample[3:])
    # A rim can reach the lower lip first. Reject a drifting lower lip
    # without color underneath if the mouth still looks wide open, or if
    # the rim has already obscured the center of the mouth as well.
    filled = cue.fill > 0.35
    if bottom > 1.5 * top and lower_band < 0.05 and (cue.gap > 0.30 or not filled):
        return False
    if not uncertain:
        return True
    # The tip can cover the opening or extend past the lower lip. In either
    # case require both matching geometry and skin-relative color evidence.
    across = cue.crown > 0.60 and filled
    below = cue.depth > 0.12 and lower_band > 0.28
    return cue.gap > 0.14 and (across or below)


class LiftFilter:
    """Recover a visible upper curl on the calibrated copy, before output resampling."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last = self.extended = self.curl = None
        self.apex_x = self.sweep = None
        self.delta = 0.

    def _lateral(self, apex, profile, now, dt):
        if apex is None or not all(map(math.isfinite, (*apex, now))) or not 0 < apex[1] <= 1:
            self.apex_x = self.sweep = None
            return None
        x, confidence = apex
        if not 0 < dt < .105:
            self.apex_x = self.sweep = None
        # Keep the low-latency response through the centre of a sweep.
        # At rest the small patch beside the nose needs more smoothing.
        if abs(x) > .13:
            self.sweep = now
        fast = 0. if self.sweep is None else 1 - _ramp(now - self.sweep, .18, .23)
        if self.apex_x is not None and profile.smooth:
            moving = max(fast, _ramp(max(abs(x), abs(self.apex_x)), .106, .18))
            tau = (.091 + (.015 - .091) * moving) * profile.smooth / 38
            x = self.apex_x + (x - self.apex_x) * -math.expm1(-dt / tau)
        self.apex_x = x
        x *= .55 + .45 * max(fast, _ramp(abs(x), .016, .133))
        # Gains are in sensor coordinates. The calibrated motion has already
        # passed through response.apply, including the optional axis swap.
        x *= profile.xr_gains[LEFT if x > 0 else RIGHT] * profile.strength / 110
        return (-x if profile.iphone_axes else x), confidence

    def apply(self, motion, sample, profile, now, *, apex=None):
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
        motion.tongue_apex = self._lateral(apex, profile, now, dt)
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


class TongueInput(NamedTuple):
    """Uncalibrated evidence for one measured output frame."""

    raw: float
    jaw: float = 0.0
    visible: bool = True
    # Horizontal offset and depth past the lower lip, in mouth widths.
    tip: tuple[float, float] | None = None

    def protrudes(self, *, wide, active):
        if self.tip is None:
            return False
        x, depth = self.tip
        if depth > 0.06 or abs(x) > 0.22:
            return True
        # A centered tongue can barely cross the lip at full jaw opening.
        # Allow a small retreat only after the gesture has been confirmed.
        return wide and self.raw >= 0.40 and abs(x) < 0.08 and depth > (-0.025 if active else 0.03)


def output_evidence(found, mapper):
    if found is None:
        return TongueInput(0.0, visible=False)
    raw = float(found.xr[mapper.tongue_id])
    jaw = float(found.xr[mapper.jaw_id])
    sigma, valid = found.landmark_sigma, found.landmark_visible
    visible = mouth_observed(sigma, valid, found.sigma, found.motion.tongue_sample, jaw=jaw)
    tip = _measure(found.points, sigma, valid) if visible else None
    return TongueInput(raw, jaw, visible, tip[:2] if tip is not None else None)


class TongueOnset:
    """Confirm a tongue extension using measured frames, before interpolation and routing."""

    ONSET = 0.025
    GRACE = 0.165
    WEAK = 0.05

    def __init__(self):
        self.reset()

    def reset(self):
        self.last = self.jaw = None
        self.wide = False
        self.last_opening = None
        self._release()

    def _release(self):
        self.start = self.weak_start = self.peak = self.confirmed = None

    def _jaw_allows(self, signal: TongueInput, stamp, dt):
        # Follow the native jaw even during a mouth occlusion. Keep checking
        # the tip while a wide-open jaw fluctuates below its entry threshold.
        jaw = signal.jaw
        self.wide = jaw >= 0.90 or (self.wide and jaw >= 0.60)
        change = jaw - self.jaw
        moving = max(self.jaw, jaw) >= 0.70 and abs(change) >= 0.18
        if jaw > 0.35 and change > 0.16:
            self.last_opening = stamp
        if dt:
            self.jaw += change * -math.expm1(-dt / 0.070)

        # Rapid opening can briefly drive tongueOut before the jaw peaks.
        # A missing tip during a slower rise is also weak onset evidence.
        opening = self.last_opening is not None and stamp - self.last_opening < 0.040
        uncertain = signal.tip is None and change > 0.065
        active = self.confirmed is not None
        needs_tip = self.wide or (not active and (moving or opening or uncertain))
        return signal.visible and (not needs_tip or signal.protrudes(wide=self.wide, active=active))

    def _active(self, signal: TongueInput, stamp):
        dt = stamp - self.last if self.last is not None else 0.0
        if not 0 < dt < 0.105:
            self.reset()
            self.jaw = signal.jaw
            dt = 0.0
        elif self.confirmed is not None and stamp - self.confirmed > self.GRACE:
            self._release()
        self.last = stamp
        if not self._jaw_allows(signal, stamp, dt):
            self._release()
            return False

        raw = signal.raw
        if self.confirmed is not None:
            if raw >= self.WEAK:
                self.confirmed = stamp
            return True

        # Require 2 measurements at 30 Hz or 3 at 60 Hz. Give weaker but
        # steady gestures a slower path for high-gain profiles.
        if raw < 0.09:
            self.start = None
        elif self.start is None:
            self.start = stamp
        elif stamp - self.start >= self.ONSET:
            self.confirmed = stamp

        if raw < self.WEAK:
            self.weak_start = None
        elif self.weak_start is None:
            self.weak_start = stamp
        elif stamp - self.weak_start >= 0.075:
            self.confirmed = stamp

        # A turning tip can briefly disappear. A second clear measurement
        # may corroborate a strong peak, never a frame of the recovery tail.
        if self.peak is None or stamp - self.peak > self.GRACE:
            self.peak = stamp if raw >= 0.30 else None
        elif raw >= 0.18 and stamp - self.peak >= self.ONSET:
            self.confirmed = stamp
        return self.confirmed is not None

    def apply(self, motion, stamp, tracked, signal: TongueInput | None):
        # The calibrated channel may include a recovery tail from just one
        # noisy frame. That tail cannot confirm its own onset.
        if signal is None:
            self.reset()
            return motion  # Sources without a Hybrid observation.
        if not tracked or not all(map(math.isfinite, (stamp, signal.raw, signal.jaw))):
            self.reset()
        elif self._active(signal, stamp):
            return motion  # Allow recovery without holding the value open.
        if motion.blend[OUT] == 0:
            return motion
        blend = motion.blend.copy()
        blend[OUT] = 0.0
        return replace(motion, blend=blend)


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
