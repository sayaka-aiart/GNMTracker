"""Recover brief tongue motion from the current GLR landmarks before calibration."""

import math

from . import openxr
from .outputs import INDEX

OUT = INDEX["tongueOut"]
LEFT, RIGHT, UP, DOWN = (
    openxr.NAMES.index("tongue_" + d) for d in ("left", "right", "up", "down")
)
# Mouth corners, lip midpoints, tongue edges and tip in the 729-point GLR.
LANDMARKS = [510, 135, 226, 233, 137, 721, 381, 393]
MAX_AGE = 0.23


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
