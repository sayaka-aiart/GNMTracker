"""Preserve the lower jaw while restoring contact for small unsupported openings.
Applied to the bundled Hybrid prediction after the learned response.
"""
import math
from .chewing import gate
from .geometry import INDEX as GEO
from .outputs import INDEX

JAW, CLOSE, TONGUE = (INDEX[k] for k in ("jawOpen", "mouthClose", "tongueOut"))
CENTER, LEFT, RIGHT = (GEO[k] for k in ("LipGap", "SideGapL", "SideGapR"))


class Contact:
    """Observe transitions from past samples only. Keep state per tracking stream."""

    def __init__(self):
        self.previous = None

    def apply(self, predicted, measurement, neutral, now):
        prior, self.previous = self.previous, None
        sample = measurement.geometry_sample
        if neutral is None or sample is None:
            return
        motion = 0.
        if now is not None and all(float(sample.confidence[i]) >= .70 for i in (CENTER, LEFT, RIGHT)):
            mid, left, right = (float(sample.raw[i]) for i in (CENTER, LEFT, RIGHT))
            if not all(math.isfinite(x) for x in (mid, left, right)):
                return
            self.previous = (now, mid, left, right)
            if prior is not None and 0 < now - prior[0] < .095:
                _, prev, l0, r0 = prior
                # Require coordinated spreading at all three points, or fast
                # closure from a clear opening. A single noisy gap is insufficient.
                dt = max(.032, now - prior[0])
                spreading = gate((mid-prev)/dt, 8., 15.) * gate(min(left-l0, right-r0)/dt, 1.8, 4.)
                spreading *= gate((left+right) / max(.5, mid), .48, .62)
                closing = gate((prev-mid)/dt, 10., 20.) * gate(prev, 2.15, 2.75)
                motion = max(spreading, closing) * gate(mid, 1., 1.5)
        apply(predicted, measurement, neutral, motion)


def apply(predicted, measurement, neutral, motion=0.):
    sample = measurement.geometry_sample
    if sample is None or neutral is None:
        return
    residual = float(predicted[JAW] - predicted[CLOSE])
    raw = measurement.blend
    tongue = max(float(raw[TONGUE]), float(predicted[TONGUE]))
    measured = float(raw[JAW] - raw[CLOSE])
    if residual <= 0 or residual >= 0.14 or tongue >= 0.045 or measured >= 0.07:
        return
    # The center and both sides must independently support contact.
    # Bounds keep an open-mouth registration from becoming a new "closed".
    confidence = 1.0
    for i, lower, upper, margin, fade in (
        (CENTER, 1.10, 2.15, 0.48, 0.85),
        (LEFT, 0.45, 0.80, 0.32, 0.55),
        (RIGHT, 0.45, 0.80, 0.32, 0.55),
    ):
        value, ref, trust = float(sample.raw[i]), float(neutral[i]), float(sample.confidence[i])
        if not (math.isfinite(value) and math.isfinite(ref) and math.isfinite(trust)):
            return
        threshold = max(lower, min(upper, ref + margin))
        confidence = min(confidence, gate(trust, 0.50, 0.85), 1 - gate(value, threshold, threshold + fade))
        if confidence <= 0:
            return
    weight = confidence * (1 - motion) * (1 - gate(residual, 0.09, 0.14))
    weight *= (1 - gate(tongue, 0.005, 0.045)) * (1 - gate(measured, 0.038, 0.07))
    # Contact is independent from opening the jaw while chewing.
    predicted[CLOSE] = min(float(predicted[JAW]), float(predicted[CLOSE]) + weight * residual)
