"""CPU-only corrections for the bundled iPhone Mapper, in native camera axes."""

import math

from .chewing import gate
from .geometry import INDEX as GEO
from .outputs import INDEX
from .regional import LID_SHAPE

# Fitted to MediaPipe references for the Hybrid estimator. No teacher runs at inference.
ROUND = (1.2672708, 0.8808555, 0.1742437)
ASYMMETRY = (0.4550753, 0.2675152, 0.1887259, 0.7154333)
SEAL = (0.9894336, 2.7432704, 0.5127572)
RELEASE = (0.4209101, 0.0132552, 0.4326421)
# Measured lid at onset and full effect, squint discount, strength. Chosen against
# GMR on eight clips, since the bundled Mapper was trained on GMR coefficients.
CLOSURE = (0.5, 1.0, 0.3, 0.8)

JAW, CLOSE, PUCKER, PUFF, TONGUE = (
    INDEX[name] for name in ("jawOpen", "mouthClose", "mouthPucker", "cheekPuff", "tongueOut")
)
SMILE, TIGHT, LID = (
    tuple(INDEX[p + side] for side in ("Left", "Right"))
    for p in ("mouthSmile", "eyeSquint", "eyeBlink")
)


def lips(y, raw):
    if raw[TONGUE] >= .09:
        return
    smile = float(max(y[SMILE[0]], y[SMILE[1]]))
    jaw, contact = float(y[JAW]), float(y[CLOSE])
    p, measured = float(y[PUCKER]), float(raw[PUCKER])
    puff = float(y[PUFF])
    allow = (1 - gate(float(raw[TONGUE]), .01, .09)) * (1 - gate(puff, .23, .49))
    # Require direct evidence from the lips. Puffing and chewing can also
    # saturate Face Landmarker, so never copy its response unconditionally.
    rounded = allow * gate(measured, .15, .41) * gate(p, .22, .42) * (1 - gate(smile, .2, .43))
    if rounded:
        target = ROUND[0] * p + ROUND[1] * measured - ROUND[2]
        y[PUCKER] = p + rounded * min(.30, max(0., min(1., target) - p))
    if jaw <= contact:
        return
    # Reduce only a small unsupported opening, keeping actual speech intact.
    gap = jaw - contact
    raw_jaw = float(raw[JAW])
    closed = gate(smile, .20, .39) * (1 - gate(raw_jaw, .015, .11))
    closed *= min(1., max(0., SEAL[0] - SEAL[1] * raw_jaw - SEAL[2] * jaw))
    narrow = rounded * gate(measured, .32, .53) * (1 - gate(raw_jaw, .10, .20))
    y[JAW] = jaw - gap * max(allow * closed, .69 * narrow) * (1 - gate(gap, .075, .15))


def closure(lid, squint):
    """Share of the missing blink to add, only once the measured eyelids are mostly closed."""
    return CLOSURE[3] * gate(lid - CLOSURE[2] * max(0., squint - .25), *CLOSURE[:2])


class Recovery:
    """Per-stream pucker and eyelid corrections without look-ahead."""

    def __init__(self):
        self.stamp = None
        self.closed = [None, None]
        self.last = [0., 0.]
        self.lift = [0., 0.]
        self.pucker = None

    def _steady_pucker(self, y, sample, raw, dt, smooth):
        previous, self.pucker = self.pucker, None
        if not smooth or sample is None or raw[TONGUE] >= .045 or raw[JAW] - raw[CLOSE] >= .07:
            return
        width = float(sample.raw[GEO["MouthWidth"]])
        gap = float(sample.raw[GEO["LipGap"]])
        trust = min(sample.confidence[GEO["MouthWidth"]], sample.confidence[GEO["LipGap"]])
        if not (width > 0 and 0 <= gap < 2.5 and trust > .5):
            return
        # The learned boost magnifies small disagreements on sealed lips.
        # Pass purposeful width changes and strong transitions immediately.
        current = float(y[PUCKER])
        step = 0.
        if previous is not None and 0 < dt < .10:
            prior, span, last, last_step = previous
            step = current - last
            steady = (1 - gate(abs(width - span), 1.8, 3.5)) * (1 - gate(gap, 1.25, 2.5))
            steady *= gate(min(raw[PUCKER], current), .08, .20)
            steady *= 1 - gate(abs(current - prior), .18, .28)
            # Repeated changes in one direction are usually real motion.
            # Look at the unfiltered trajectory to avoid feeding back lag.
            if step * last_step > 0:
                steady *= gate(abs(step - last_step), .025, .10)
            y[PUCKER] += steady * math.exp(-dt / (.0016 * smooth)) * (prior - current)
        self.pucker = float(y[PUCKER]), width, current, step

    def apply(self, y, measurement, now, *, smooth=0):
        raw = measurement.blend
        lips(y, raw)
        sample = measurement.geometry_sample
        dt = now - self.stamp if now is not None and self.stamp is not None else 0.
        continuous = 0 < dt < .1
        self._steady_pucker(y, sample, raw, dt, smooth)
        if not continuous:
            self.closed = [None, None]
            self.lift = [0., 0.]
        self.stamp = now
        if sample is None or now is None:
            self.stamp = None
            return
        gaps = []
        trust = 1.
        for side, (bottom, top, _) in enumerate(LID_SHAPE):
            gap = float(sample.raw[top] - sample.raw[bottom])
            gaps.append(gap)
            quality = gate(float(min(sample.confidence[bottom], sample.confidence[top])), .35, .75)
            trust = min(trust, quality)
            key = LID[side]
            blink, lid = float(y[key]), float(raw[key])
            previous, self.last[side] = self.last[side], lid
            lift = quality * closure(lid, float(raw[TIGHT[side]]))
            if smooth and continuous and lid > CLOSURE[0]:
                # Landmark noise flickers on a held smile. Close at once, ease off
                # while still narrowed, and drop everything when the eye opens.
                lift = max(lift, self.lift[side] * math.exp(-dt / (.002 * smooth)))
            self.lift[side] = lift
            blink += lift * (1. - blink)
            y[key] = blink
            if lid >= .55 and quality:
                self.closed[side] = now
            start = self.closed[side]
            if start is None or now - start > .16 or lid > previous + .04:
                continue
            # A falling prediction alone is not a release. Require an opening
            # anatomical gap and a low current GLR closure estimate as well.
            evidence = quality * gate(gap, 2.3, 4.65) * (1 - gate(lid, .16, .46))
            # The hybrid estimate already reopens quickly. Only remove
            # substantial residual closure relative to the measured eye.
            evidence *= gate(blink - lid, .15, .25) * gate(blink, .16, .25)
            evidence *= 1 - gate(now - start, .085, .16)
            estimate = RELEASE[0] * blink + RELEASE[1] * lid + RELEASE[2] * max(0., 1 - gap / 8)
            y[key] = blink - evidence * min(.23, max(0., blink - estimate))
        left, right = LID
        trust *= 1 - gate(float(max(raw[left], raw[right], y[left], y[right])), .26, .48)
        if trust <= 0. or any(t is not None and now - t < .16 for t in self.closed):
            return
        # Learn the magnitude, then require the observed eye to be narrower.
        # Smile alone, head tilt or a persistent eye-size difference cannot trigger it.
        smile = float(raw[SMILE[0]] - raw[SMILE[1]])
        tight = float(raw[TIGHT[0]] - raw[TIGHT[1]])
        blink = float(y[left] - y[right])
        difference = gaps[1] - gaps[0]
        direction = 1 if difference > 0 else -1
        support = max(smile * direction, tight * direction, blink * direction)
        weight = trust * gate(abs(difference), .26, .90) * gate(support, .045, .15)
        if weight <= 0.:
            return
        magnitude = (ASYMMETRY[0] * abs(smile) + ASYMMETRY[1] * abs(tight)
                     + ASYMMETRY[2] * abs(difference) * .1 + ASYMMETRY[3] * abs(blink))
        eye, other = TIGHT if direction > 0 else TIGHT[::-1]
        delta = max(0., min(.19, magnitude) - max(0., float(y[eye] - y[other])))
        y[eye] = min(1., float(y[eye]) + weight * delta)
