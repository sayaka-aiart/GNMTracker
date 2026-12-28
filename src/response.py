"""Apply one response to measured frames, before comparison, preview and resampling."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from . import geometry, openxr, regional
from .outputs import INDEX, NAMES


def _exchange(names, suffixes):
    indices = []
    for name in names:
        other = name
        for left, right in suffixes:
            if name.endswith(left):
                other = name.removesuffix(left) + right
                break
            if name.endswith(right):
                other = name.removesuffix(right) + left
                break
        indices.append(names.index(other))
    return np.asarray(indices)


BLEND = _exchange(NAMES, [("Left", "Right")])
XR = _exchange(
    openxr.PARAMS,
    [("Left", "Right"), ("LeftTop", "RightTop"), ("LeftBottom", "RightBottom")],
)
GEO = np.asarray(
    [
        geometry.INDEX[c.key[:-1] + ("R" if c.side == "L" else "L")] if c.side else i
        for i, c in enumerate(geometry.CHANNELS)
    ]
)
# Vergence is invariant when both the eyes and the horizontal sign swap.
REVERSE = [
    geometry.INDEX[name]
    for name in (
        "EyeMismatch",
        "LipShear",
        "LipSkew",
        "LipSlope",
        "JawSlip",
        "TongueRoll",
    )
]
POSE = [0, 1, 2, 3, 4, 5, 9, 10, 11, 6, 7, 8]
SIGN = np.array([1, -1, -1, -1, 1, 1, 1, -1, -1, 1, -1, -1])
PUFF = INDEX["cheekPuff"]
PUCKER = INDEX["mouthPucker"]
LIDS = [INDEX["eyeBlink" + s] for s in ("Left", "Right")]
SMILE = [INDEX["mouthSmile" + s] for s in ("Left", "Right")]
FROWN = [INDEX["mouthFrown" + s] for s in ("Left", "Right")]
MOUTH = (INDEX["mouthLeft"], INDEX["mouthRight"])
JAW = (INDEX["jawLeft"], INDEX["jawRight"])
DOWN = (INDEX["eyeLookDownLeft"], INDEX["eyeLookDownRight"])
UP = (INDEX["eyeLookUpLeft"], INDEX["eyeLookUpRight"])
SQUINT = (INDEX["cheekSquintLeft"], INDEX["cheekSquintRight"])
BROW_DOWN = (INDEX["browDownLeft"], INDEX["browDownRight"])
WIDE = (INDEX["eyeWideLeft"], INDEX["eyeWideRight"])
EYE_SQUINT = (INDEX["eyeSquintLeft"], INDEX["eyeSquintRight"])
LID_SHAPE = regional.LID_SHAPE
LOWER = (INDEX["mouthLowerDownLeft"], INDEX["mouthLowerDownRight"])
PRESS = (INDEX["mouthPressLeft"], INDEX["mouthPressRight"])
DIMPLE = (INDEX["mouthDimpleLeft"], INDEX["mouthDimpleRight"])
FORWARD = INDEX["jawForward"]
OPEN = INDEX["jawOpen"]
CLOSE = INDEX["mouthClose"]
FUNNEL = INDEX["mouthFunnel"]


def native_profile(profile):
    """Reference samples stay in sensor space. User gains refer to the output side."""
    if not profile.iphone_axes:
        return profile
    return replace(
        profile,
        gains=np.asarray(profile.gains)[BLEND].tolist(),
        xr_gains=np.asarray(profile.xr_gains)[XR].tolist(),
        geometry_gains=np.asarray(profile.geometry_gains)[GEO].tolist(),
    )


def reflect(m):
    """Reflect the entire calibrated result once. Raw inspection data is unchanged."""
    geo = None
    if m.geometry is not None:
        geo = m.geometry[GEO]
        geo[REVERSE] *= -1
    return replace(
        m,
        blend=m.blend[BLEND],
        pose=m.pose[POSE] * SIGN,
        cheeks=None if m.cheeks is None else m.cheeks[::-1].copy(),
        gaze_scale=None if m.gaze_scale is None else m.gaze_scale[::-1].copy(),
        corners=None if m.corners is None else m.corners[::-1].copy(),
        mouth_position=None
        if m.mouth_position is None
        else m.mouth_position * [-1, 1, -1],
        chewing=None if m.chewing is None else m.chewing[[1, 0, 2]],
        xr=None if m.xr is None else m.xr[XR],
        geometry=geo,
        tongue_apex=None if m.tongue_apex is None else (-m.tongue_apex[0], m.tongue_apex[1]),
    )


def _gate(x, start, end):
    v = min(1.0, max(0.0, (x - start) / (end - start)))
    return v * v * (3 - 2 * v)


def shape(m, profile, contour=None):
    """No lookahead. Do not feed shaped values into the next measurement's filters."""
    b = m.blend.copy()
    corners = None if m.corners is None else m.corners.copy()
    opening = max(0.0, b[INDEX["jawOpen"]] - b[INDEX["mouthClose"]])
    sealed = 1.0 - _gate(opening, 0.06, 0.32)
    pucker = b[PUCKER]
    # Expand the compressed midrange without adding a constant at rest.
    # Funnel is corroboration, never a trigger: an open vowel or a smile
    # must not turn into a kiss. Preserve zero and full-scale endpoints.
    tension = (1 - _gate(max(b[SMILE]), 0.10, 0.42)) * _gate(pucker, 0.002, 0.025)
    rounded = b[INDEX["mouthFunnel"]] * tension * 0.84
    core = (1 - (1 - pucker) ** 3 + math.sqrt(pucker)) * 0.5
    b[PUCKER] = core + (1 - core) * rounded
    for side, (lid, down, up) in enumerate(zip(LIDS, FROWN, SMILE)):
        # A fully closed calibrated eye still reaches 1.0, including a wink.
        v = b[lid]
        b[lid] = v * (0.26 + 0.74 * v)
        # Use the same-side measured drop when available. Avoid lips rounding
        # or the centre of an open mouth pulling both corners down.
        confidence = sealed * (1 - _gate(b[up], 0.06, 0.28))
        confidence *= 1 - _gate(b[PUCKER], 0.16, 0.55)
        native = b[down]
        drop = native + confidence * (1 - native) * (1 - math.exp(-3.0 * native))
        if corners is not None and profile.gains[down] > 0:
            drop = max(drop, -corners[side] * confidence)
            corners[side] = (
                min(corners[side], -drop) if corners[side] < 0 else corners[side]
            )
        b[down] = drop
    sides, chewing = m.cheeks, m.chewing
    if sides is not None and profile.cheek_full is None:
        # Uncalibrated contour-only peaks often occupy the entire scale on
        # just one side. Retain subtle motion and independently supported puffs.
        sides = sides.copy()
        if chewing is not None:
            chewing = chewing.copy()
        for i, v in enumerate(sides):
            both = _gate(m.cheeks[1 - i], 0.06, 0.38)
            evidence = max(both, _gate(pucker, 0.035, 0.28) * sealed)
            if contour is not None:
                evidence = max(evidence, contour[i])
            if v > 0.10:
                compressed = 0.10 - math.expm1(-3.6 * (v - 0.10)) / 3.6
                sides[i] = compressed + evidence * (v - compressed)
                if chewing is not None:
                    chewing[i] *= sides[i] / v
        b[PUFF] = max(sides)
    return replace(m, blend=b, cheeks=sides, chewing=chewing, corners=corners)


def _bilateral_pressure(m, profile, slide, gap):
    """Recover small, consistent cheek signals above a registered resting face.

    Both side measurements already include the cheek filter's quality mask and
    short integration. A rounded mouth or a single moving contour cannot by
    itself supply either of these measurements.
    """
    b = m.blend
    if (
        m.cheeks is None
        or profile.neutral is None
        or profile.cheek_full is not None
        or b[PUCKER] <= 0.22
        or gap >= 0.12
        or b[FUNNEL] >= 0.17
    ):
        return 0.0
    scale = profile.gains[PUFF] * profile.strength * 0.01
    weaker, stronger = sorted(m.cheeks)
    if scale <= 0 or weaker <= 0.0:
        return 0.0
    # Native cheek_puff weights can be only a few 1e-5 above neutral.
    # Use their geometric mean as a common component, relative to the resting
    # score. Ignore the response tail of an isolated unilateral deflection.
    floor = max(1e-5, profile.neutral[PUFF] * 0.85)
    excess = max(0.0, math.sqrt(weaker * stronger) / scale / floor - 0.08)
    support = (excess / (excess + 1.0)) * _gate(weaker / stronger, 0.06, 0.32)
    if support == 0:
        return 0.0
    seal = (1 - _gate(gap, 0.045, 0.12)) * (1 - _gate(b[OPEN], 0.09, 0.20))
    lip = _gate(b[PUCKER], 0.22, 0.48) * (1 - _gate(b[FUNNEL], 0.05, 0.17))
    relaxed = (1 - _gate(max(b[SMILE]), 0.12, 0.32)) * (
        1 - _gate(0.5 * (b[SQUINT[0]] + b[SQUINT[1]]), 0.09, 0.19)
    )
    stable = (1 - _gate(abs(slide), 0.075, 0.20)) * (
        1 - _gate(max(abs(m.pose[0]), abs(m.pose[1])), 14, 27)
    )
    # Both native measurements can be small even at the peak of a gentle
    # puff. Keep the neutral dead band and require contact and two sides.
    soft = _gate(weaker / scale / floor, 0.04, 0.24)
    soft *= _gate(weaker / stronger, 0.09, 0.24) * _gate(b[PUCKER], 0.38, 0.53)
    # At rest a nearly closed jaw is reliable even when the lip-rounding
    # estimate has already started to relax. Require two balanced cheeks.
    compact = (1 - _gate(gap, 0.015, 0.04)) * (1 - _gate(b[OPEN], 0.025, 0.055))
    compact *= _gate(weaker / scale / floor, 0.14, 0.42) * _gate(weaker / stronger, 0.30, 0.63)
    compact *= 1 - _gate(max(abs(m.pose[0]), abs(m.pose[1])), 10, 17)
    compact *= 1 - _gate(weaker / scale / floor, 0.95, 1.90)
    lip = max(lip, compact * _gate(b[PUCKER], 0.22, 0.34))
    soft = max(soft, compact)
    support = max(support, 0.48 * soft)
    return min(1.0, 0.88 * scale * support * seal * lip * relaxed * stable)


class PressureFilter:
    """Causal expression evidence. A measured contour never waits for confirmation."""

    def __init__(self):
        self.value = 0.0
        self.last = None
        self.level = 0.0
        self.previous = None
        self.onset = None
        self.peak = 0.0
        self.confirmed = None
        self.side_contact = None
        self.reset_cues()

    def reset_cues(self):
        self.cue_time = None
        self.rounded = self.transfer = self.pull = None
        self.tightening = [None, None]
        self.lid_lift = [None, None]
        self.regional = None
        self.gaze = None

    def _continuation(self, m, profile, now, dt, level, target):
        """Follow a confirmed puff through a lip relaxation, not an actual release."""
        b = m.blend
        if (
            not 0 < dt < 0.10
            or profile.neutral is None
            or profile.cheek_full is not None
            or profile.gains[PUFF] <= 0
            or level <= 0
            or b[PUCKER] <= 0.14
            or b[OPEN] >= 0.14
            or b[OPEN] - b[CLOSE] >= 0.075
            or b[FUNNEL] >= 0.085
            or max(b[SMILE]) >= 0.15
            or max(abs(m.pose[0]), abs(m.pose[1])) >= 16
        ):
            self.confirmed = None
            return 0.0
        scale = profile.gains[PUFF] * profile.strength * 0.01
        # A continuation can never renew its own time limit.
        floor = max(1e-5, profile.neutral[PUFF]) * scale
        balanced = level > 0.18 * floor and level > 0.30 * max(m.cheeks)
        if self.value >= 0.20 * scale and target >= (0.24 if balanced else 0.38) * scale:
            self.confirmed = now
        if self.confirmed is None or now - self.confirmed >= 0.19:
            return 0.0
        if level > 2.0 * floor:
            return 0.0
        trust = _gate(level / floor, 0.035, 0.11) * _gate(level / max(m.cheeks), 0.13, 0.32)
        trust *= _gate(b[PUCKER], 0.14, 0.32) * (1 - _gate(b[FUNNEL], 0.035, 0.085))
        trust *= 1 - _gate(b[OPEN] - b[CLOSE], 0.035, 0.075)
        trust *= 1 - _gate(abs(b[MOUTH[0]] - b[MOUTH[1]]), 0.04, 0.12)
        return min(0.48, 0.42 * scale) * trust * (1 - _gate(now - self.confirmed, 0.11, 0.19))

    def _brief(self, m, profile, now, dt, level):
        """Require a bilateral rise and continuing contact for a brief puff.

        The native weights sometimes fade before the contour filter responds.
        Check their change relative to neutral, never just the absolute size
        of a tiny residual. A static offset or a single spike is insufficient.
        """
        previous = self.previous
        self.previous = None if m.cheeks is None else (m.cheeks[0], m.cheeks[1])
        if (
            not 0 < dt < 0.10
            or previous is None
            or level <= 0
            or profile.neutral is None
            or profile.cheek_full is not None
            or profile.gains[PUFF] <= 0
        ):
            self.onset = None
            return 0.0
        b = m.blend
        gap = b[OPEN] - b[CLOSE]
        if (
            gap > 0.10
            or b[OPEN] > 0.27
            or b[FUNNEL] > 0.10
            or b[PUCKER] < 0.20
            or max(b[SMILE]) > 0.17
            or abs(b[MOUTH[0]] - b[MOUTH[1]]) > 0.12
            or max(abs(m.pose[0]), abs(m.pose[1])) > 18
        ):
            self.onset = None
            return 0.0
        scale = profile.gains[PUFF] * profile.strength * 0.01
        floor = max(1e-5, profile.neutral[PUFF]) * scale
        level_ratio = level / floor
        # Contact can be measured either as a nearly resting jaw, or as
        # lips held together against a moving jaw. The latter needs a
        # separate closure signal as well as a positive rise on both sides.
        closed = _gate(b[CLOSE], 0.024, 0.060) * _gate(b[PUCKER], 0.44, 0.62)
        if self.onset is not None and now - self.onset >= 0.27:
            self.onset = None
        # After a confirmed rise, a relaxing lip can briefly lower both
        # native scores. Retain the weaker pair only with continued seal.
        compact = _gate(level_ratio, 0.12, 0.65)
        if self.onset is not None and now - self.onset >= 0.012:
            compact = max(
                compact,
                (1 - _gate(gap, 0.02, 0.05)) * _gate(level_ratio, 0.04, 0.20),
            )
        compact *= 1 - _gate(b[OPEN], 0.045, 0.10)
        contact = max(closed, compact) * (1 - _gate(gap, 0.055, 0.10))
        contact *= 1 - _gate(b[FUNNEL], 0.04, 0.10)
        contact *= 1 - _gate(max(b[SQUINT[0]], b[SQUINT[1]]), 0.14, 0.24)
        shared = level / max(m.cheeks)
        if self.onset is None:
            growth = min(m.cheeks[0] - previous[0], m.cheeks[1] - previous[1])
            if (
                growth < max(0.004 * floor, 0.22 * level)
                or shared < 0.45
                or contact < 0.55
                or b[PUCKER] < 0.44
                or level_ratio > 4
            ):
                return 0.0
            self.onset = now
            self.peak = 0.0
        self.peak = max(self.peak, contact * _gate(level_ratio, 0.002, 0.006))
        elapsed = now - self.onset
        if contact <= 0 or shared < 0.20 or level_ratio < 0.0006:
            self.onset = None
            return 0.0
        confirmed = _gate(elapsed, 0.002, 0.012) * (1 - _gate(elapsed, 0.175, 0.27))
        sustained = 1 - _gate(elapsed, 0.06, 0.16) * (1 - _gate(contact, 0.02, 0.30))
        return (
            min(0.60, 0.54 * scale * self.peak)
            * confirmed
            * sustained
            * _gate(shared, 0.2, 0.50)
        )

    def update(self, target, m, profile, now):
        if now is None:
            # No new observation. Never turn a fading lip shape into a puff.
            self.last = None
            self.onset = self.previous = self.confirmed = None
            self.value = min(self.value, target)
            return self.value
        dt = now - self.last if self.last is not None else 0
        self.last = now
        level = min(m.cheeks) if m.cheeks is not None else 0.0
        previous, self.level = self.level, level
        b = m.blend
        brief = self._brief(m, profile, now, dt, level)
        floor = 0.0
        if profile.smooth:
            floor = self._continuation(m, profile, now, dt, level, target)
        else:
            self.confirmed = None
        target = max(target, brief)
        if not profile.smooth or not 0 < dt < 0.20 or (target == 0 and floor == 0):
            self.value = target
            return target
        # Reject a one-frame change in the lip fit while both cheeks still
        # have support. Release quickly when *both* lips and cheeks relax.
        relaxing = b[PUCKER] < 0.60 and level < 0.85 * previous and brief == 0
        if relaxing:
            target *= 1 - 0.75 * _gate(
                previous - level, 0.10 * previous, 0.32 * previous
            )
        target = max(target, floor)
        if target > self.value:
            tau = 0.006 if brief else 0.015
        elif relaxing or (b[PUCKER] < 0.40 and not brief):
            tau = 0.010
        else:
            tau = 0.063
        self.value += -math.expm1(-dt / (tau * profile.smooth / 38)) * (
            target - self.value
        )
        return self.value


def _side_pucker(b, profile, slide, gap):
    """A pressed lip can move sideways while the central pucker score fades."""
    if abs(slide) < 0.12 or gap >= 0.14 or profile.gains[PUCKER] == 0:
        return 0.0
    side = int(slide < 0)
    press = b[PRESS[side]] - b[PRESS[1 - side]]
    narrow = 1 - _gate(max(b[DIMPLE[0]], b[DIMPLE[1]]), 0.09, 0.28)
    narrow *= 1 - _gate(max(b[SMILE]), 0.32, 0.47)
    rounding = _gate(max(b[PUCKER], b[FUNNEL]), 0.0001, 0.006)
    evidence = _gate(abs(slide), 0.12, 0.28) * _gate(press, 0.14, 0.56)
    evidence *= narrow * rounding * (1 - _gate(gap, 0.06, 0.14))
    return min(1.0, 0.41 * profile.gains[PUCKER] * profile.strength * 0.01 * evidence)


def _travel(b, slots, target):
    """Retain the common component unless the moving side would exceed 1."""
    left, right = slots
    lead, other = (left, right) if b[left] > b[right] else (right, left)
    b[other] = min(b[other], 1 - target)
    b[lead] = b[other] + target


def _lateral(b, position, slide, jaw, profile):
    # Preserve the central dead zone. Off-centre the mouth's range is
    # compressed, while the jaw is much more susceptible to fit drift.
    x, j = abs(slide), abs(jaw)
    if x:
        gain = profile.gains[MOUTH[int(slide < 0)]]
        if gain > 0:
            v = min(1.0, x / gain)
            core = v * (0.48 + 0.52 * _gate(v, 0.05, 0.17))
            core += (1 - core) * 0.92 * _gate(v, 0.12, 0.54)
            trust = 1 if profile.neutral is not None else _gate(j, 0.02, 0.10)
            _travel(b, MOUTH, x + trust * (min(1.0, core * gain) - x))
    if j:
        gain = profile.gains[JAW[int(jaw < 0)]]
        if gain > 0:
            v = min(1.0, j / gain)
            span = 0.014 + 0.064 * _gate(x, 0.10, 0.26)
            core = 0.12 * v + span * (-math.expm1(-v / 0.035)) + (0.88 - span) * v**6
            _travel(b, JAW, min(1.0, gain * core))
    if position is not None:
        # These VTS channels use independent landmark distances. Blend only
        # when the landmarks corroborate the direction, retaining a jaw lead
        # or an opposing lip movement through a chewing-side handoff.
        position = position.copy()
        for i, (left, right) in ((0, MOUTH), (2, JAW)):
            target = b[left] - b[right]
            mix = 0.4 * _gate(position[i] * target, 0, 0.025)
            if (abs(target) - abs(position[i])) * (1 if i == 0 else -1) > 0:
                position[i] += mix * (target - position[i])
    return position


def _lift(b, gains, key, amount, slope, threshold):
    """Restore a compressed midrange above neutral, before the channel gain."""
    gain = gains[key]
    if gain <= 0 or not 0 < b[key] < min(1.0, gain):
        return
    v = float(b[key]) / gain
    weight = _gate(v, threshold * 0.25, threshold) * (1 - v) ** 2
    b[key] = min(1.0, b[key] + gain * amount * weight * (-math.expm1(-slope * v)))


def _lower_lid_support(sample, profile, side):
    """Use millimetres relative to the canthi, independent of VTS slider gains."""
    ref = profile.geometry_neutral
    if sample is None or ref is None:
        return 0.0
    bottom, top, cheek = LID_SHAPE[side]
    q = sample.confidence
    trust = min(q[bottom], q[top], q[cheek])
    if trust < 0.30:
        return 0.0
    raw = sample.raw
    # Iris motion can take both lids upwards. Only count a closing aperture
    # with an independent rise below the eye, never a falling upper lid alone.
    lift = raw[bottom] - ref[bottom]
    rise = lift - max(0.0, raw[top] - ref[top])
    return (
        _gate(trust, 0.30, 0.80)
        * _gate(rise, 0.19, 1.35)
        * _gate(raw[cheek] - ref[cheek], 0.27, 1.30)
    )


def _squeeze_support(b, side, raw, brows, difference, shared, pitch):
    """Look for confirmation of an already active tightener on this side."""
    brow, cheek, blink = brows[side], b[SQUINT[side]], b[LIDS[side]]
    smile = b[SMILE[side]]
    # Without a registered lower lid, a smile can also lift the cheek.
    # A pronounced contraction of both the brow and cheek is stronger
    # evidence than either alone, even during a smile.
    strong = _gate(brow, 0.13, 0.32) * _gate(cheek, 0.10, 0.28)
    local = _gate(brow, 0.025, 0.13) * _gate(cheek, 0.035, 0.16)
    local *= (1 - _gate(pitch, 3, 12)) * (1 - _gate(smile, 0.10, 0.34))
    support = max(strong, 0.72 * local) * (1 - _gate(blink, 0.64, 0.96))
    # A hard wink can tighten both eyes. On the more open side require
    # actual contraction on BOTH sides; never copy the closed eye's value.
    if difference > 0.38:
        wink = _gate(difference, 0.38, 0.80) * _gate(brow, 0.07, 0.18)
        support = max(support, wink * _gate(raw, 0.08, 0.25) * (1 - _gate(smile, 0.05, 0.27)))
    elif difference < -0.25:
        linked = _gate(-difference, 0.25, 0.75) * _gate(shared, 0.055, 0.235)
        linked *= _gate(brows[1 - side], 0.07, 0.20)
        support = max(support, linked * (1 - _gate(smile, 0.08, 0.25)))
    return support


def _expression_range(b, profile, gap, pitch, yaw, sample=None):
    # Work on final outputs only. The puff, corner and closure detectors
    # depend on the original relative amplitudes of these measurements.
    gains = profile.gains
    aperture = _gate(gap, 0.05, 0.24)
    front = (1 - _gate(yaw, 12, 28)) * (1 - _gate(pitch, 14, 28))
    difference = b[LIDS[0]] - b[LIDS[1]]
    paired = 1 - _gate(abs(difference), 0.12, 0.45)
    shared = min(b[EYE_SQUINT[0]], b[EYE_SQUINT[1]])
    brows = b[BROW_DOWN[0]], b[BROW_DOWN[1]]
    looking_down = _gate(min(b[DOWN[0]], b[DOWN[1]]), 0.26, 0.53)
    for i, lid in enumerate(LIDS):
        # A downward gaze can resemble tension around the lower eyelid.
        # Require local movement before restoring the cheek's range.
        tension = front * (1 - _gate(b[DOWN[i]], 0.12, 0.42))
        cheek = _gate(b[EYE_SQUINT[i]], 0.10, 0.34)
        brow = _gate(brows[i], 0.025, 0.13)
        if profile.closed is None:
            # Ease only partial, relaxed closures. Preserve a registered
            # span, a wink, a hard squeeze and the peak of a fast blink.
            relaxed = paired * tension * (1 - cheek) * (1 - brow)
            b[lid] *= 1 - 0.25 * relaxed * (1 - _gate(b[lid], 0.64, 0.95))
        _lift(b, gains, BROW_DOWN[i], 0.44 * front, 8, 0.065)
        sq = EYE_SQUINT[i]
        if b[sq] > 0 and gains[sq] > 0:
            raw = b[sq] / gains[sq]
            lower_lid = _lower_lid_support(sample, profile, i)
            opening = 1 - _gate(b[WIDE[i]], 0.015, 0.10)
            closing = _gate(b[lid], 0.16, 0.70) * (1 - max(brow, cheek, lower_lid))
            b[sq] *= 1 - 0.48 * paired * looking_down * closing
            # Bilateral closure also raises the network's tightener score.
            # Preserve a wink or a squeeze backed by the brow or lower lid.
            relaxed = paired * (1 - max(brow, lower_lid))
            b[sq] *= 1 - 0.28 * relaxed * _gate(b[lid], 0.48, 0.91)
            # A small tightener signal can be meaningful while the iris
            # remains visible. A blink, a head turn or gaze alone cannot
            # supply it. Keep the original range at the top of the scale.
            trust = tension * opening * (1 - closing)
            trust *= 1 - 0.80 * (1 - lower_lid) * _gate(b[lid], 0.10, 0.68)
            headroom = max(0.0, 1 - b[sq] / gains[sq])
            boost = trust * (lower_lid + (1 - lower_lid) * headroom**4)
            amount = (0.20 + 0.20 * brow) * tension
            amount += (0.20 + 0.18 * lower_lid) * boost
            _lift(b, gains, sq, amount, 4 + 4 * boost, 0.18 - 0.14 * trust)
            if raw > 0.065 and opening * tension > 0:
                support = _squeeze_support(
                    b, i, raw, brows, difference if i == 0 else -difference, shared, pitch
                )
                available = max(0.0, min(1.0, gains[sq]) - b[sq])
                weight = max(support, lower_lid) * opening * tension * _gate(raw, 0.065, 0.235)
                b[sq] += 0.45 * weight * available
        _lift(b, gains, SQUINT[i], 0.17 * tension * cheek, 5, 0.085)
        # Keep the sides independent through a wink. Never invent opening
        # from the absence of a blink, or amplify it on a closing lid.
        open_eye = 1 - _gate(b[lid], 0.04, 0.30)
        _lift(b, gains, WIDE[i], 0.17 * front * open_eye, 16, 0.045)
        _lift(b, gains, LOWER[i], 0.32 * aperture, 6, 0.13)

    # Separate common jaw travel from the visible gap. Keep measured
    # contact on rounded lips without opening a sealed mouth.
    jaw = float(b[OPEN])
    if 0 < jaw < 1:
        reduction = 0.36 * (1 - jaw**3) * _gate(jaw, 0.035, 0.145)
        rounded = _gate(b[PUCKER], 0.17, 0.36)
        # A forward lip projection can mimic opening. Count only the
        # portion supported by real contact and a stationary lower lip.
        seal = rounded * _gate(b[CLOSE], 0.03, 0.15)
        seal *= 1 - _gate(max(b[LOWER[0]], b[LOWER[1]]), 0.02, 0.15)
        # A wider jaw disambiguates real opening. Fade the extra contact
        # before saturation and keep contact monotonic as the lips meet.
        seal *= 1 - _gate(jaw, 0.48, 0.82)
        shared = rounded * _gate(jaw, 0.10, 0.28)
        contact = min(jaw, b[CLOSE]) * reduction * (1 - shared)
        b[OPEN] -= contact + gap * reduction
        b[CLOSE] -= contact
        b[CLOSE] += 0.55 * seal * gap * (1 - reduction) * min(1.0, gains[CLOSE])


def refine(m, profile, pressure_filter=None, now=None, *, contour=None, sample=None):
    """Refine one calibrated frame in sensor space, without looking ahead."""
    b = m.blend.copy()
    gap = max(0.0, b[OPEN] - b[CLOSE])
    slide = b[MOUTH[0]] - b[MOUTH[1]]
    jaw = b[JAW[0]] - b[JAW[1]]
    pressure = _bilateral_pressure(m, profile, slide, gap)
    measured = pressure
    if pressure_filter is not None:
        pressure = pressure_filter.update(pressure, m, profile, now)
    # Strengthen only sustained pressure supported by both current cheeks.
    # A held transient or an individually registered span takes precedence.
    if pressure > 0.40 and measured > 0.40:
        pressure += 0.085 * _gate(min(pressure, measured), 0.40, 0.64) * (
            1 - _gate(pressure, 0.67, 0.89)
        )
    sides, chewing = m.cheeks, m.chewing
    if (
        sides is not None
        and profile.neutral is not None
        and profile.cheek_full is None
        and max(sides) > 0.10
        and pressure == 0
    ):
        # An unsupported silhouette can grow on the near side during a
        # turn. Preserve a locally measured one-sided puff and chewing.
        lead = int(sides[1] > sides[0])
        turn = max(_gate(abs(m.pose[1]), 5, 16), 0.8 * _gate(abs(m.pose[0]), 6, 19))
        isolated = 1 - _gate(sides[1 - lead] / sides[lead], 0.04, 0.32)
        evidence = 0.0 if contour is None else _gate(contour[lead], 0.04, 0.40)
        evidence = max(evidence, _gate(b[PUCKER], 0.12, 0.35), _gate(abs(slide), 0.05, 0.18))
        discount = 0.82 * isolated * turn * (1 - evidence)
        if discount > 0:
            sides = sides.copy()
            sides[lead] -= discount * (sides[lead] - 0.10)
            b[PUFF] = max(sides)
            if chewing is not None:
                chewing = chewing.copy()
                chewing[lead] *= sides[lead] / m.cheeks[lead]
    if pressure > 0:
        # Keep the stronger side and a small part of the measured difference.
        # The common response must not replace local chewing displacement.
        boost = pressure * (0.74 + 0.26 * sides / max(sides))
        sides = np.maximum(sides, boost)
        b[PUFF] = max(sides)
        if chewing is not None:
            chewing = chewing.copy()
            chewing[:2] = np.maximum(chewing[:2], boost)

    # Keep a genuine pucker during a puff, but remove the extra rounding
    # caused by cheek tension. Open, funnelled lips keep their own range.
    kiss = b[PUCKER]
    overlap = (
        b[PUFF] * (1 - _gate(b[FUNNEL], 0.04, 0.16)) * (1 - _gate(gap, 0.05, 0.16))
    )
    # A brief pulse alone does not justify cancelling a simultaneous kiss.
    if pressure_filter is not None and pressure_filter.onset is not None:
        overlap *= 0.3 + 0.7 * _gate(max(measured, m.blend[PUFF]), 0.30, 0.62)
    # A protruding chin can also move the lips towards the camera.
    correction = 0.19 + 0.25 * _gate(b[FORWARD], 0.02, 0.065) * _gate(
        pressure, 0.52, 0.86
    )
    middle = 0.075 * _gate(kiss, 0, 0.08) * (1 - _gate(kiss, 0.15, 0.38))
    middle *= (1 - _gate(gap, 0.05, 0.18)) * (1 - _gate(max(b[SMILE]), 0.08, 0.27))
    if profile.neutral is not None:
        middle *= 1 + 0.62 * (1 - _gate(kiss, 0.07, 0.20)) * (1 - overlap)
    lip = (kiss + middle) * (1 - correction * overlap * (1 - _gate(kiss, 0.91, 1.0)))
    b[PUCKER] = max(lip, _side_pucker(b, profile, slide, gap))
    position = _lateral(b, m.mouth_position, slide, jaw, profile)

    pitch, yaw = abs(m.pose[0]), abs(m.pose[1])
    # Looking down lowers both upper lids. Protect full closures, winks
    # and individually registered closed-eye spans.
    gaze = _gate(min(b[DOWN[0]], b[DOWN[1]]), 0.14, 0.48)
    gaze *= 1 - _gate(abs(b[LIDS[0]] - b[LIDS[1]]), 0.42, 0.82)
    view = 1 - _gate(pitch, 9, 22)
    correction = (0.09 + 0.39 * gaze) * view * (1 if profile.closed is None else 0.4)
    # At steep positive pitch a partial closure can be foreshortened.
    # Require bilateral lid travel and downward gaze, never head angle alone.
    signed_pitch = m.pose[0] * profile.signs[0]
    downward = min(b[DOWN[0]], b[DOWN[1]])
    common = min(b[LIDS[0]], b[LIDS[1]])
    paired = 1 - _gate(abs(b[LIDS[0]] - b[LIDS[1]]), 0.30, 0.60)
    steep = _gate(signed_pitch, 24, 36) * _gate(downward, 0.29, 0.48)
    foreshortened = _gate(signed_pitch, 16, 31) * _gate(downward, 0.12, 0.35)
    foreshortened *= _gate(common, 0.065 - 0.045 * steep, 0.14 - 0.065 * steep)
    # In the opposite direction, require a substantially larger motion.
    reverse = _gate(-signed_pitch, 29, 41) * _gate(downward, 0.40, 0.67)
    reverse *= _gate(common, 0.10, 0.22)
    foreshortened = max(foreshortened, 0.80 * reverse) * paired
    corners = None if m.corners is None else m.corners.copy()
    # Foreshortening on a nod or turn creates a common apparent lip drop.
    # Near frontal, bring out small measured drops on each side separately.
    trust = 1 - max(0.76 * _gate(pitch, 9, 26), 0.68 * _gate(yaw, 12, 28))
    quiet = (1 - _gate(kiss, 0.09, 0.38)) * (1 - _gate(gap, 0.05, 0.25))
    # A sealed mouth with a small jaw excursion can hide part of the
    # downward tip travel. Suppress this cue in speech, puffs and turns.
    contact = _gate(b[CLOSE], 0.015, 0.105) * (1 - _gate(gap, 0.055, 0.12))
    contact *= (1 - _gate(pitch, 18, 29)) * (1 - _gate(yaw, 10, 22))
    contact *= (1 - _gate(b[PUFF], 0.03, 0.20)) * (1 - _gate(abs(slide), 0.09, 0.20))
    held = (1 - _gate(gap, 0.05, 0.12)) * (1 - _gate(kiss, 0.04, 0.18))
    tension = _gate(max(b[PRESS[0]], b[PRESS[1]]), 0.045, 0.20)
    stretch = max(
        _gate(max(b[DIMPLE[0]], b[DIMPLE[1]]), 0.09, 0.33),
        _gate(max(b[SQUINT[0]], b[SQUINT[1]]), 0.055, 0.13),
    )
    held *= 1 - max(0.65 * tension, stretch)
    # The pose confidence already attenuates a turn. Dimple and pressure
    # estimates become asymmetric there, so don't discount them twice.
    frontal = 1 - _gate(yaw, 9, 22)
    for i, (lid, down, up) in enumerate(zip(LIDS, FROWN, SMILE)):
        b[lid] *= 1 - correction * (1 - _gate(b[lid], 0.80, 1))
        if profile.closed is None:
            v = b[lid]
            v *= 1 - 0.54 * (1 - _gate(v, 0.004, 0.075)) * (1 - foreshortened)
            b[lid] = v + 0.71 * foreshortened * (1 - v) * (
                -math.expm1(-(7 + 5 * steep) * v)
            )
        d = b[down]
        subtle = quiet * (1 - _gate(b[up], 0.015, 0.15))
        # A lip press alone is common in a frown. Require cheek lift
        # or an outward dimple on this same side to discount compression.
        pressed = max(0.70 * tension, _gate(b[PRESS[i]], 0.05, 0.20))
        stretched = max(
            _gate(b[DIMPLE[i]], 0.06, 0.27), _gate(b[SQUINT[i]], 0.03, 0.12)
        )
        subtle *= 1 - 0.90 * frontal * pressed * max(0.75 * stretch, stretched)
        extra = 0.17 * (1 - d) * (-math.expm1(-22 * d)) * (1 - _gate(d, 0.09, 0.38))
        b[down] = trust * (d + subtle * extra)
        if profile.gains[down] > 0:
            drop = b[down]
            strength = (0.026 + 0.035 * held + 0.13 * contact) * subtle
            strength *= min(1, profile.gains[down])
            strength *= (1 - _gate(pitch, 20, 32)) * (1 - _gate(yaw, 14, 30))
            b[down] += (
                strength * (-math.expm1(-30 * drop)) * (1 - _gate(drop, 0.055, 0.37))
            )
        if corners is not None and corners[i] < 0:
            corners[i] = -max(-corners[i] * trust, b[down])
    if profile.neutral is not None:
        _expression_range(b, profile, gap, pitch, yaw, sample)
    return replace(
        m,
        blend=b,
        cheeks=sides,
        chewing=chewing,
        mouth_position=position,
        corners=corners,
    )


def _upward_tension(b, profile, state, now, pitch, yaw):
    """Follow an existing lower-lid contraction through an upward eye movement."""
    gains = profile.gains
    if min(gains[UP[0]], gains[UP[1]]) <= 0 or (
        b[UP[0]] < 0.06 * gains[UP[0]] and b[UP[1]] < 0.06 * gains[UP[1]]
    ):
        if state is not None and any(state.tightening):
            state.tightening = [None, None]
        return
    left, right = b[UP[0]] / gains[UP[0]], b[UP[1]] / gains[UP[1]]
    support = _gate(min(left, right), 0.11, 0.30) * _gate(max(left, right), 0.25, 0.47)
    support *= _gate(pitch, 3, 12) * (1 - _gate(abs(yaw), 21, 34))
    for i, sq in enumerate(EYE_SQUINT):
        if gains[sq] <= 0 or b[LIDS[i]] > 0.35 or b[DOWN[i]] > 0.10:
            if state is not None:
                state.tightening[i] = None
            continue
        # The tightener often fades when the upper lid follows the iris.
        # Remember only measurements made BEFORE the compensation. A wide
        # eye, head tilt, or gaze vector alone must not generate a squint.
        raw = b[sq] / gains[sq]
        local = _gate(raw, 0.022, 0.125)
        if state is not None:
            previous = state.tightening[i]
            if previous is not None:
                age = now - previous[0]
                if age >= 0.39:
                    state.tightening[i] = None
                else:
                    local = max(local, previous[1] * (1 - _gate(age, 0.23, 0.39)))
            if raw >= 0.045 and b[WIDE[i]] < 0.16:
                evidence = _gate(raw, 0.022, 0.125)
                if evidence >= local:
                    state.tightening[i] = now, evidence
        if support and local:
            active = (1 - _gate(b[LIDS[i]], 0.04, 0.35)) * support * local
            target = (0.55 + 0.17 * _gate(min(left, right), 0.30, 0.65)) * min(1, gains[sq])
            b[sq] += active * max(0.0, target - b[sq])


def _balance_lids(b, profile, state, now, pose):
    """A shared closure needs actual lid travel on each side, including the weak one."""
    gains = profile.gains
    left, right = LIDS
    if min(gains[left], gains[right]) <= 0:
        return
    a, c = b[left] / gains[left], b[right] / gains[right]
    weak, strong = min(a, c), max(a, c)
    pitch = pose[0] * profile.signs[0]
    _upward_tension(b, profile, state, now, pitch, pose[1])
    # A resting lid registered partway down loses much of its useful
    # excursion after neutral subtraction and the quadratic blink curve.
    loss = _gate(min(profile.neutral[left], profile.neutral[right]), 0.035, 0.14)
    if strong < 0.52 and weak < 0.10:
        # One side may visibly tighten at the cheek while the other
        # shows a weaker contraction. Require local evidence on both.
        i = int(b[EYE_SQUINT[1]] > b[EYE_SQUINT[0]])
        sq = EYE_SQUINT[1 - i]
        if b[EYE_SQUINT[i]] > 0.46 and 0.08 < b[sq] < 0.46:
            trust = _gate(b[EYE_SQUINT[i]], 0.46, 0.66) * _gate(b[SQUINT[i]], 0.09, 0.23)
            trust *= 1 - _gate(b[sq], 0.34, 0.46)
            trust *= _gate(b[BROW_DOWN[i]], 0.18, 0.41) * (1 - _gate(strong, 0.32, 0.52))
            trust *= 1 - _gate(max(b[DOWN[0]], b[DOWN[1]]), 0.16, 0.37)
            trust *= 1 - _gate(max(b[WIDE[0]], b[WIDE[1]]), 0.02, 0.11)
            room = max(0.0, min(gains[sq], 1.0) - b[sq])
            b[sq] += 0.46 * room * trust * _gate(b[sq], 0.08, 0.18)
    if weak <= 0.065 or loss == 0:
        return
    # Under downward gaze a tilted face or wide vowel can produce a
    # bilateral blink fit with little tightening. Protect winks, full
    # closures and individually registered lid ranges.
    downward = min(b[DOWN[0]], b[DOWN[1]])
    tilted = _gate(-pitch, 8, 16) * _gate(downward, 0.11, 0.21)
    speech = _gate(b[OPEN] - b[CLOSE], 0.22, 0.45) * _gate(downward, 0.18, 0.30)
    relaxed = 1 - _gate(max(b[EYE_SQUINT[0]], b[EYE_SQUINT[1]]), 0.13, 0.36)
    pose_bias = max(tilted, speech) * relaxed * loss * _gate(weak, 0.18, 0.40)
    pose_bias *= 1 - _gate(weak, 0.84, 0.97)
    if profile.closed is None and pose_bias > 0:
        for lid in LIDS:
            b[lid] *= 1 - 0.55 * pose_bias * (1 - _gate(b[lid] / gains[lid], 0.92, 1.0))
    paired = loss * _gate(weak, 0.065, 0.195) * _gate(strong, 0.40, 0.65)
    paired *= 1 - _gate(max(b[WIDE[0]], b[WIDE[1]]), 0.015, 0.095)
    if paired <= 0:
        return
    # Glancing down can partly close both lids. Require a deeper fold
    # there. Do not promote a wink on the strength of the other eye.
    down = _gate(downward, 0.25, 0.48)
    paired *= 1 - down * (1 - _gate(strong, 0.53, 0.78))
    # An asymmetric lip stretch also raises the cheek below the eye.
    # Do not copy that apparent closure to the other side during release.
    # Strong local tension or looking down during a nod can accompany
    # a real closure. Keep the paired response in both situations.
    ambiguous = _gate(downward, 0.225, 0.31) * (1 - _gate(pitch, 3, 11))
    ambiguous *= 1 - _gate(max(b[SQUINT[0]], b[SQUINT[1]]), 0.04, 0.15)
    ambiguous *= 1 - _gate(max(b[EYE_SQUINT[0]], b[EYE_SQUINT[1]]), 0.16, 0.35)
    assist = (1 - pose_bias) * (1 - ambiguous)
    if state is not None and state.pull is not None:
        age = now - state.pull
        assist *= _gate(age, 0.12, 0.19)
    uneven = _gate(strong - weak, 0.045, 0.27)
    for side, lid in enumerate(LIDS):
        if profile.closed is None:
            v = b[lid] / gains[lid]
            room = max(0.0, min(1.0, gains[lid]) - b[lid])
            catch_up = max(0, strong - v) * gains[lid] * 0.72
            b[lid] += paired * assist * min(room, 0.27 * room + catch_up * uneven)
        # A fast bilateral closure also spikes the measured tightener.
        # Retain some tension on a closed eye, and the full signal on
        # either side of a wink or an open-eyed squeeze.
        sq = EYE_SQUINT[side]
        b[sq] *= 1 - 0.65 * paired * _gate(strong, 0.42, 0.80)


def _pressure_onset(m, state, now, slide, jaw):
    """Provisional unilateral pressure from a centred seal followed by a lip shift."""
    b = m.blend
    x = abs(slide)
    kiss = b[PUCKER]
    if (
        b[OPEN] - b[CLOSE] > 0.033 or b[OPEN] >= 0.16 or b[FUNNEL] > 0.055
        or max(b[SMILE]) >= 0.15 or max(b[DIMPLE[0]], b[DIMPLE[1]]) >= 0.085
        or max(abs(m.pose[0]), abs(m.pose[1])) >= 19 or abs(jaw) >= 0.105
        or kiss < 0.12 or kiss > 0.70
    ):
        state.rounded = state.transfer = None
        return 0.0
    i = int(slide < 0)
    pressure = b[PRESS[i]] - b[PRESS[1-i]]
    if x < 0.06 and 0.30 <= kiss <= 0.65 and abs(pressure) < 0.085:
        state.rounded = now, kiss
        state.transfer = None
        return 0.0
    if state.transfer is None:
        if state.rounded is None or now - state.rounded[0] > 0.125:
            return 0.0
        if x < 0.115 or pressure < 0.16 or kiss > 0.34 or state.rounded[1] - kiss < 0.065:
            return 0.0
        # A single pressure spike cannot initiate the cue. Never delay
        # the ordinary contour response while waiting for the next sample.
        state.transfer = i, now
        state.rounded = None
        return 0.0
    side, start = state.transfer
    age = now - start
    if i != side or age >= 0.24 or pressure < 0.12 or x < 0.075 or kiss > 0.41:
        state.transfer = None
        return 0.0
    confidence = _gate(pressure, 0.12, 0.20) * _gate(x, 0.075, 0.125)
    confidence *= _gate(kiss, 0.12, 0.20) * (1 - _gate(kiss, 0.31, 0.41))
    confidence *= (1 - _gate(age, 0.175, 0.24)) * (1 - _gate(abs(jaw), 0.08, 0.105))
    return confidence * (0.33 + 0.115 * _gate(pressure, 0.20, 0.47))


def _side_contact(m, profile, state, now, slide, jaw):
    """Use local pressure to recover a weak unilateral cheek measurement."""
    previous = None
    if state is not None:
        previous, state.side_contact = state.side_contact, None
    sides, chewing = m.cheeks, m.chewing
    if sides is None or profile.cheek_full is not None or profile.gains[PUFF] <= 0:
        if state is not None:
            state.rounded = state.transfer = None
        return sides, chewing
    b = m.blend
    provisional = _pressure_onset(m, state, now, slide, jaw) if state is not None else 0.0
    i = int(slide < 0)
    x, j = abs(slide), abs(jaw)
    if x <= 0.045:
        return sides, chewing
    level = sides[i]
    stretch = max(b[DIMPLE[0]], b[DIMPLE[1]])
    value = level
    if level > 0.06 and slide * jaw > 0:
        # The outline moves with the chin during a lateral stretch.
        # Discount only the isolated portion, never a two-sided puff.
        shifted = _gate(j, 0.11, 0.26) * _gate(stretch, 0.07, 0.26)
        shifted *= 1 - _gate(b[PUCKER], 0.04, 0.18)
        value -= 0.93 * shifted * max(0.0, level - max(0.06, 2 * sides[1 - i]))
    pressure = b[PRESS[i]] - b[PRESS[1 - i]]
    if pressure > 0.10 and 0.10 < b[PUCKER] < 0.65 and j < 0.17:
        # Closed, rounded lips pushed to one side with little chin travel.
        # Neither a kiss nor a sideways lip press alone implies inflation.
        seal = (1 - _gate(b[OPEN] - b[CLOSE], 0.018, 0.075)) * (1 - _gate(b[OPEN], 0.07, 0.15))
        seal *= (1 - _gate(b[FUNNEL], 0.025, 0.10)) * (1 - _gate(stretch, 0.045, 0.17))
        seal *= (1 - _gate(max(b[SMILE]), 0.18, 0.32)) * (1 - _gate(j, 0.09, 0.17))
        seal *= 1 - _gate(max(abs(m.pose[0]), abs(m.pose[1])), 14, 27)
        seal *= 1 - _gate(b[PUCKER], 0.47, 0.65)
        if seal > 0:
            scale = profile.gains[PUFF] * profile.strength * 0.01
            floor = max(0.00010, profile.neutral[PUFF]) * scale
            local = _gate(level - sides[1 - i], 0.25 * floor, 2 * floor)
            lip = _gate(b[PUCKER], 0.10, 0.20) * _gate(x, 0.045, 0.105)
            lip *= _gate(pressure, 0.10, 0.32)
            force = _gate(pressure, 0.29, 0.59)
            held = 0.0
            if state is not None and now is not None and profile.smooth:
                measured = local
                # A fading trace can bridge a brief dip only on this side
                # while the lip seal remains. A held value can't renew itself.
                if previous is not None and previous[0] == i and 0 < now - previous[1] < 0.18:
                    age = now - previous[1]
                    state.side_contact = previous
                    local = max(local, 1 - _gate(age, 0.09, 0.18))
                    # Allow a one- or two-frame dip in the horizontal lip
                    # fit. Opening, switching side or losing pressure vetoes it.
                    held = previous[2] * (1 - _gate(age, 0.034, 0.065))
                    held *= _gate(pressure, 0.10, 0.18)
                if measured >= 0.8 and seal * lip > 0.5:
                    state.side_contact = i, now, seal * lip * (0.15 + 0.34 * force)
            supported = _gate(local, 0, 0.18)
            target = lip * supported * (0.15 + 0.10 * force + 0.24 * force * local)
            target = scale * seal * max(target, held)
            value = max(value, min(0.60, target), min(0.48, scale * seal * provisional))
    if value != level:
        sides = sides.copy()
        sides[i] = value
        b[PUFF] = max(sides)
        if chewing is not None:
            chewing = chewing.copy()
            chewing[i] = max(value, chewing[i]) if value > level else chewing[i] * value / level
    return sides, chewing


def _balance_travel(m, profile, slide, jaw):
    """Separate lip excursion from the chin. Keep both signed zero crossings."""
    b, position = m.blend, m.mouth_position
    x, j = abs(slide), abs(jaw)
    if x <= 0.045 and j <= 0.09 * profile.gains[JAW[int(jaw < 0)]]:
        return position
    stretch = max(b[DIMPLE[0]], b[DIMPLE[1]])
    gain = profile.gains[MOUTH[int(slide < 0)]]
    if gain > 0 and x > 0.045:
        v = x / gain
        # With little dimpling the corners are translating together.
        # A pronounced press, smile or co-moving chin needs less expansion.
        travel = _gate(v, 0.045, 0.32) * (1 - _gate(j, 0.13, 0.34))
        travel *= 1 - _gate(abs(m.pose[1]), 12, 24)
        travel *= 1 - _gate(b[OPEN] - b[CLOSE], 0.10, 0.23)
        # An off-centre resting fit compresses motion away from the
        # resting side. Leave a well-centred registration alone.
        origin = profile.neutral[MOUTH[0]] - profile.neutral[MOUTH[1]]
        travel *= _gate(abs(origin), 0.045, 0.105) * (1.0 if origin * slide < 0 else 0.72)
        pull = max(_gate(stretch, 0.04, 0.25), _gate(max(b[SMILE]), 0.05, 0.24))
        press = _gate(max(b[PRESS[0]], b[PRESS[1]]), 0.35, 0.78)
        travel *= 0.78 - 0.55 * max(pull, press)
        target = x + max(0.0, min(gain, 1.0) - x) * travel
        target *= 1 - 0.17 * _gate(j, 0.15, 0.32) * _gate(v, 0.24, 0.60)
        _travel(b, MOUTH, target)
    gain = profile.gains[JAW[int(jaw < 0)]]
    if gain > 0 and j > 0.09 * gain:
        # Smoothly limit overtravel when the jaw fit approaches saturation.
        v = j / gain
        soft = 0.09 - 0.14 * math.expm1(-(v - 0.09) / 0.14)
        soft *= 1 - 0.30 * _gate(b[OPEN] - b[CLOSE], 0.10, 0.32) * _gate(v, 0.15, 0.40)
        _travel(b, JAW, min(j, gain * soft))
    if position is not None:
        position = position.copy()
        for k, (left, right), old in ((0, MOUTH, slide), (2, JAW, jaw)):
            target = b[left] - b[right]
            if position[k] * target > 0 and (target - old) * (target - position[k]) > 0:
                position[k] += 0.45 * (target - position[k])
    return position


def balance(m, profile, state=None, now=None):
    """Disambiguate calibrated output cues without changing temporal fit state."""
    if profile.neutral is None or (state is not None and now is None):
        if state is not None:
            state.side_contact = None
            state.reset_cues()
        return m
    m = replace(m, blend=m.blend.copy())
    b = m.blend
    slide, jaw = b[MOUTH[0]] - b[MOUTH[1]], b[JAW[0]] - b[JAW[1]]
    if state is not None:
        if state.cue_time is None or not 0 < now - state.cue_time < 0.10 or not profile.smooth:
            state.reset_cues()
            state.side_contact = None
        state.cue_time = now
        if not profile.smooth:
            state = None
        elif (
            abs(slide) > 0.11 and abs(b[PRESS[0]] - b[PRESS[1]]) > 0.32
            and max(b[DIMPLE[0]], b[DIMPLE[1]]) > 0.16
        ):
            state.pull = now
    _balance_lids(b, profile, state, now, m.pose)
    sides, chewing = _side_contact(m, profile, state, now, slide, jaw)
    position = _balance_travel(m, profile, slide, jaw)
    return replace(m, cheeks=sides, chewing=chewing, mouth_position=position)


def apply(m, profile, contour=None, pressure_filter=None, now=None, *, sample=None):
    if profile.expression_response:
        m = refine(
            shape(m, profile, contour), profile, pressure_filter, now,
            contour=contour, sample=sample,
        )
        m = balance(m, profile, pressure_filter, now)
        regional.adjust(m, profile, pressure_filter, now, sample=sample)
    return reflect(m) if profile.iphone_axes else m
