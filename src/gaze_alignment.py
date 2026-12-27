"""Estimate a fixed horizontal gaze offset from the start of one paired take."""

from dataclasses import dataclass

import numpy as np

from .iphone import FIELDS

WINDOW = 3.0
# In iPhone axes, left-out and right-in are positive eye Y. Use one offset
# for both eyes, preserving differences between their signed directions.
POSITIVE = [FIELDS.index(k) for k in ("eyeLookOutLeft", "eyeLookInRight")]
NEGATIVE = [FIELDS.index(k) for k in ("eyeLookInLeft", "eyeLookOutRight")]
EYE_Y = [FIELDS.index(k) for k in ("leftEyeY", "rightEyeY")]
_BLINK = [FIELDS.index(k) for k in ("eyeBlinkLeft", "eyeBlinkRight")]
_HEAD = [FIELDS.index(k) for k in ("headX", "headY")]


@dataclass(frozen=True)
class GazeAlignment:
    status: str = "off"
    pairs: int = 0
    points: float = 0.0
    degrees: float = 0.0
    until: float = 0.0

    @property
    def applied(self):
        return self.status == "applied"

    def correct_expressions(self, phone):
        """Modify only a private copy. A missing direction invalidates its pair."""
        signed = phone[:, POSITIVE] - phone[:, NEGATIVE] + self.points
        phone[:, POSITIVE] = np.clip(signed, 0, 100)
        phone[:, NEGATIVE] = np.clip(-signed, 0, 100)


def estimate_gaze(record, lag):
    """Use only synchronized, eyes-open samples inside the initial window."""
    until = record.start + WINDOW
    if record.end < until:
        return GazeAlignment("short")
    w, p = record.web, record.phone
    # Even the right interpolation endpoint must belong to the opening.
    end = np.searchsorted(p.t, until)
    if not end:
        return GazeAlignment("insufficient")
    n = np.searchsorted(w.t, until)
    times = w.t[:n] - lag * 0.001
    inside = (times >= p.t[0]) & (times <= p.t[end - 1])
    web, phone = w.x[:n][inside], p.sample(times[inside])
    points = (
        (web[:, POSITIVE] - web[:, NEGATIVE]) - (phone[:, POSITIVE] - phone[:, NEGATIVE])
    ).mean(axis=1)
    degrees = ((web[:, EYE_Y] - phone[:, EYE_Y] + 180) % 360 - 180).mean(axis=1)
    valid = (
        np.isfinite(points)
        & np.isfinite(degrees)
        & (np.maximum(web[:, _BLINK], phone[:, _BLINK]) < 20).all(axis=1)
        & (np.abs(web[:, _HEAD]) < 12).all(axis=1)
        & (np.abs(web[:, EYE_Y].mean(axis=1)) < 8)
    )
    stamps = times[inside][valid]
    count = len(stamps)
    if count < 12 or stamps[-1] - stamps[0] < 1.0:
        return GazeAlignment("insufficient", count)
    values = np.column_stack((points[valid], degrees[valid]))
    shift = np.median(values, axis=0)
    pt, deg = map(float, shift)
    mad = np.median(abs(values - shift), axis=0)
    if mad[0] > 6 or mad[1] > 2 or abs(pt) > 60 or abs(deg) > 20:
        return GazeAlignment("unstable", count)
    # Small deviations are common during normal fixation. Require a clear
    # offset in both the eye rotations and the directional blendshapes.
    if abs(deg) < 3 or abs(pt) < 8:
        return GazeAlignment("small", count)
    if pt * deg < 0:
        return GazeAlignment("unstable", count)
    return GazeAlignment("applied", count, pt, deg, until)
