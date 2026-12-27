"""Head-local GNM measurements and neutral-relative Live2D controls."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .detail import landmark_median
from .mouth_position import BRIDGE


@dataclass(frozen=True)
class Channel:
    key: str
    region: str
    label: str
    tag: str
    low: int
    span: float
    dead: float
    positive: str
    note: str
    side: str

    @property
    def param(self):
        return "GNM" + self.key


def _channels():
    for line in (
        Path(__file__)
        .with_name("geometry_channels.txt")
        .read_text(encoding="utf8")
        .splitlines()
    ):
        if not line or line.startswith("#"):
            continue
        key, count, region, label, tag, low, span, dead, positive, note = line.split(
            "|"
        )
        for suffix, side in (
            [("L", "・左"), ("R", "・右")] if count == "2" else [("", "")]
        ):
            yield Channel(
                key + suffix,
                region,
                label + side,
                tag,
                int(low),
                float(span),
                float(dead),
                positive,
                note,
                suffix,
            )


CHANNELS = tuple(_channels())
KEYS = tuple(c.key for c in CHANNELS)
COUNT = len(KEYS)
INDEX = {k: i for i, k in enumerate(KEYS)}
PRIMARY = tuple(i for i, c in enumerate(CHANNELS) if c.tag == "優先")
LOW = np.array([c.low for c in CHANNELS])
DEAD = np.array([c.dead for c in CHANNELS])
SPAN = np.array([c.span for c in CHANNELS])
TONGUE = np.array([c.region == "舌" for c in CHANNELS])
TEETH = np.array([c.region == "歯・顎" for c in CHANNELS])
# Reserve the other 35 VTS registration slots for the legacy controls and OpenXR.
STANDARD = tuple(
    i
    for i, c in enumerate(CHANNELS)
    if c.tag != "実験" and c.key not in ("HalfWidthL", "HalfWidthR", "LipSlope")
)
BY_PARAM = {c.param: c for c in CHANNELS}
BROW_KEYS = tuple("Brow" + axis + s for axis in ("Y", "Tilt", "In") for s in "LR")
_BROW_SIDES = tuple(np.array([INDEX[k] for k in BROW_KEYS if k.endswith(s)]) for s in "LR")


def with_brows(keys):
    """Share existing signed inputs with both VTS routes. Never evict a user selection."""
    keys = tuple(keys)
    merged = keys + tuple(k for k in BROW_KEYS if k not in keys)
    return merged if len(merged) <= 65 else keys


def selection(keys):
    keys = tuple(keys)
    if (
        len(keys) > 65
        or len(set(keys)) != len(keys)
        or any(k not in INDEX for k in keys)
    ):
        raise ValueError("Invalid GNM selection")
    return tuple(CHANNELS[INDEX[k]] for k in keys)


def selected_values(motion, keys):
    a = output(motion)
    return tuple(float(a[INDEX[k]]) for k in keys)


ZERO = np.zeros(COUNT)


def vector(values, low=-5000, high=5000):
    a = np.asarray(values, dtype=float)
    if a.shape != (COUNT,) or not ((a >= low) & (a <= high)).all():
        raise ValueError("Invalid GNM geometry vector")
    return a


def output(motion):
    return ZERO if motion.geometry is None else vector(motion.geometry, LOW, 1)


@dataclass(frozen=True)
class Sample:
    raw: np.ndarray
    confidence: np.ndarray


def _mean(a, *ids):
    return sum(a[i] for i in ids) / len(ids)


def measure(fit, pose, tongue_out):
    # Undo the fitted head rotation. The bridge cancels the remaining translation.
    detail = fit.detail
    loc = (detail.refined @ detail.face) * 1000
    offset = loc - fit.neutral * 1000
    offset -= landmark_median(offset[BRIDGE].T)
    # Only a fraction of the 729 landmarks enter these channels. A strided
    # view returns the same Python floats on demand without materialising
    # seven lists and thousands of short-lived objects for every frame.
    x, y, z = map(memoryview, loc.T)
    u, v, w = map(memoryview, offset.T)
    q = memoryview(detail.quality)

    def gap(i, j):
        return max(0.0, y[i] - y[j])

    vals = {}
    trust = {}
    area = 0.0
    for side, k, b, eye, iris, lip, teeth, cheek in (
        (
            "L",
            1,
            (44, 43, 42, 41, 202, 38),
            0,
            291,
            (
                135,
                [226, 227, 228, 229, 230, 231, 232],
                [233, 234, 235, 236, 237, 238, 239],
                [128, 129, 130, 131],
                [137, 138, 139, 140],
            ),
            (300, 305),
            (39, 40, 21, 22, 71, 151, 150, 73, 56, 144),
        ),
        (
            "R",
            -1,
            (429, 428, 427, 426, 573, 423),
            371,
            647,
            (
                510,
                [226, 597, 598, 599, 600, 601, 602],
                [233, 603, 604, 605, 606, 607, 608],
                [128, 504, 505, 506],
                [137, 512, 513, 514],
            ),
            (655, 659),
            (424, 425, 407, 408, 455, 522, 521, 457, 441, 518),
        ),
    ):
        corner, top, bot, skinT, skinB = lip
        gaps = [gap(i, j) for i, j in zip(top, bot, strict=True)]
        area += sum(
            abs(x[top[i]] - x[top[i + 1]]) * (gaps[i] + gaps[i + 1]) * 0.5
            for i in range(6)
        )
        vals["SideGap" + side] = _mean(gaps, 2, 3, 4)
        vals["SideSeal" + side] = (
            sum(min(1.0, max(0.0, (2.0 - g) / 1.5)) for g in gaps[1:6]) / 5.0
        )
        vals["HalfWidth" + side] = k * (x[corner] - _mean(x, 226, 233))
        vals["UpperArc" + side] = y[top[2]] - _mean(y, 226, top[4])
        vals["LowerArc" + side] = y[bot[2]] - _mean(y, 233, bot[4])
        vals["CornerDepth" + side] = w[corner] - _mean(w, 226, 233)
        vals["UpperLipThickness" + side] = _mean(y, *skinT[1:]) - _mean(y, *top[1:4])
        vals["LowerLipThickness" + side] = _mean(y, *bot[1:4]) - _mean(y, *skinB[1:])
        vals["UpperToothShow" + side] = min(gaps[1], max(0.0, y[top[1]] - y[teeth[0]]))
        vals["LowerToothShow" + side] = min(gaps[1], max(0.0, y[teeth[1]] - y[bot[1]]))
        strip = (9, 11, 13) if side == "L" else (395, 397, 399)
        head = _mean(v, b[0], b[1], strip[0])
        mid = _mean(v, b[2], b[3], strip[1])
        tail = _mean(v, b[4], b[5], strip[2])
        vals["BrowInnerY" + side] = head
        vals["BrowMiddleY" + side] = mid
        vals["BrowTailY" + side] = tail
        vals["BrowY" + side] = (head + mid + tail) / 3
        vals["BrowArch" + side] = mid - (head + tail) / 2
        vals["BrowSpan" + side] = k * (x[b[4]] - x[b[0]])
        vals["BrowIn" + side] = -k * u[b[0]]
        vals["BrowTilt" + side] = tail - head
        ac = _mean(y, 186 + eye, 175 + eye)
        upper = _mean(y, 170 + eye, 171 + eye, 183 + eye) - ac
        lower = _mean(y, 179 + eye, 178 + eye, 180 + eye) - ac
        vals["LidTop" + side] = upper
        vals["LidBottom" + side] = lower
        vals["LidBias" + side] = (upper + lower) / 2
        vals["EyeSlant" + side] = y[175 + eye] - y[186 + eye]
        vals["EyeWidth" + side] = k * (x[175 + eye] - x[186 + eye])
        vals["EyeFan" + side] = gap(172 + eye, 177 + eye) - gap(184 + eye, 181 + eye)
        vals["LidCurve" + side] = y[170 + eye] - _mean(y, 172 + eye, 184 + eye)
        vals["IrisCover" + side] = y[iris + 6] - y[170 + eye]
        vals["UnderEye" + side] = _mean(v, *cheek[:3])
        vals["CheekZ" + side] = _mean(w, *cheek[7:])
        vals["NoseWing" + side] = k * _mean(u, *cheek[4:7])
        vals["NoseLift" + side] = _mean(v, *cheek[4:7])
        trust["眉", side] = _mean(q, *b, *strip)
        trust["目", side] = _mean(
            q, 170 + eye, 179 + eye, 172 + eye, 184 + eye, 175 + eye, 186 + eye
        )
        trust["口", side] = _mean(q, *top, *bot, corner)
        trust["頬・鼻", side] = _mean(q, *cheek[4:])
    vals["LipGap"] = max(float(detail.mouth), 0.0)
    vals["MouthWidth"] = x[135] - x[510]
    vals["LipSkew"] = vals["SideGapL"] - vals["SideGapR"]
    vals["LipShear"] = _mean(x, 226, 227, 597) - _mean(x, 233, 234, 603)
    vals["LipStep"] = _mean(z, 226, 227, 597) - _mean(z, 233, 234, 603)
    vals["LipPeak"] = gap(226, 233) - 0.5 * (vals["SideGapL"] + vals["SideGapR"])
    vals["LipSlope"] = y[135] - y[510]
    vals["Philtrum"] = y[148] - y[128]
    vals["LipChin"] = y[137] - _mean(y, 91, 474)
    vals["TeethGap"] = _mean(y, 299, 300, 655) - _mean(y, 304, 305, 659)
    vals["JawSlip"] = (
        _mean(x, 304, 305, 659) - _mean(x, 299, 300, 655) + vals["LipShear"]
    )
    vals["JawDepth"] = _mean(z, 304, 305, 659) - _mean(z, 299, 300, 655)
    vals["TongueWidth"] = x[381] - x[721]
    vals["TongueCurl"] = y[393] - _mean(y, 386, 387)
    vals["TongueRoll"] = y[381] - y[721]
    vals["TongueCup"] = y[391] - _mean(y, 383, 723)
    vals["TongueReach"] = z[393] - _mean(z, 233, 234, 603)
    vals["TongueContact"] = y[393] - y[299]
    vals["Vergence"] = pose[7] - pose[10]
    vals["EyeMismatch"] = pose[6] - pose[9]
    vals["JawLipSplit"] = vals["TeethGap"] - vals["LipGap"]
    vals["MouthRound"] = vals["LipGap"] / max(1.0, vals["MouthWidth"])
    vals["ApertureArea"] = area
    for region in ("口", "目"):
        trust[region, ""] = min(trust[region, "L"], trust[region, "R"])
    # GLR can reject the entire tip during protrusion. Retain a reduced
    # contribution from the fitted model only when tongue_out also supports it.
    tip_trust = _mean(q, 393, 391, 381, 721, 383, 723)
    trust["舌", ""] = trust["口", ""]
    for side in ("", "L", "R"):
        trust["歯・顎", side] = min(
            trust["口", side], _mean(q, 299, 300, 655, 304, 305, 659)
        )
    confidence = np.array([trust[c.region, c.side] for c in CHANNELS])
    confidence = np.clip((confidence - 0.25) / 0.55, 0, 1)
    confidence *= min(
        1.0, max(0.0, (48 - abs(pose[1])) / 18), max(0.0, (43 - abs(pose[0])) / 18)
    )
    opening = min(1.0, max(0.0, (vals["LipGap"] - 1.0) / 3))
    confidence[TEETH] *= opening
    confidence[TONGUE] *= (
        opening
        * min(1.0, max(0.0, (tongue_out - 0.05) / 0.25))
        * (0.45 + 0.55 * tip_trust)
    )
    for side, i in [("L", 0), ("R", 1)]:
        eye_open = min(1.0, max(0.0, (detail.lids[i] - 1.3) / 3))
        for key in ("EyeFan" + side, "IrisCover" + side, "Vergence", "EyeMismatch"):
            confidence[INDEX[key]] *= eye_open
    raw = np.array([vals[key] for key in KEYS])
    if not np.isfinite(raw).all() or not np.isfinite(confidence).all():
        return None
    return Sample(raw, confidence)


class Filter:
    def __init__(self):
        self.base = None
        self.previous = None
        self.blink_time = [0.0, 0.0]
        self.recovery = [0.0, 0.0]

    def _brows(self, target, closed, dt, profile, tau):
        # The brow landmarks can follow the lid for one blink. Keep the
        # last open measurement on that side only, without delaying the eyes.
        for i, keys in enumerate(_BROW_SIDES):
            if closed[i] >= 0.17:
                self.blink_time[i] += dt
                self.recovery[i] = 0.046
            else:
                self.blink_time[i] = 0.0
                self.recovery[i] = max(0.0, self.recovery[i] - dt)
            # A deliberate long squeeze must not freeze eyebrow expression.
            if self.recovery[i] and self.blink_time[i] <= 0.17:
                target[keys] = self.previous[keys]
            elif tau is not None:
                # More damping on tilt and inward motion, measured in fractions
                # of a millimetre. Accelerate on a deliberate displacement.
                for key, scale in zip(keys, (0.0015, 0.0023, 0.0026), strict=True):
                    delta = target[key] - self.previous[key]
                    tau[key] = scale * profile.smooth / (1 + 2.8 * abs(delta))

    def update(self, sample, profile, dt, *, closed=None):
        if sample is None:
            self.previous = None
            return None
        if profile.geometry_neutral is not None:
            self.base = np.asarray(profile.geometry_neutral)
        elif self.base is None:
            # Temporary reference only; explicit neutral registration persists the median.
            self.base = sample.raw.copy()
        delta = np.where(LOW < 0, sample.raw - self.base, sample.raw)
        target = np.sign(delta) * np.maximum(0.0, np.abs(delta) - DEAD) / SPAN
        target = np.clip(
            target * profile.geometry_gains * (profile.strength / 100), LOW, 1
        )
        target *= sample.confidence
        continuous = self.previous is not None and 0 < dt < 0.10 and closed is not None
        if not continuous:
            self.blink_time = [0.0, 0.0]
            self.recovery = [0.0, 0.0]
        tau = None
        if self.previous is not None and dt > 0 and profile.smooth:
            tau = 0.0012 * profile.smooth / (1 + 8 * np.abs(target - self.previous))
        if continuous:
            self._brows(target, closed, dt, profile, tau)
        if tau is not None:
            target += (self.previous - target) * np.exp(-min(dt, 0.1) / tau)
        if closed is not None:
            for keys in _BROW_SIDES:
                for key in keys:
                    if not profile.geometry_gains[key] or not profile.strength:
                        target[key] = 0.0
        target[sample.confidence == 0] = 0
        self.previous = target
        return target
