"""Shared lip translation and lateral jaw motion, measured in the fitted head frame."""

from __future__ import annotations

import numpy as np

from .detail import LIP_BOTTOM, LIP_TOP, landmark_median
from .outputs import INDEX

# Bilateral groups in the 729-point GNM v4 layout. Exclude moving lip tips,
# the outer cheek (puffing) and the silhouette (unstable when turning).
BRIDGE = np.array([0, 1, 3, 4, 7, 8, 68, 452, 149, 520, 146])
CHIN = np.array([91, 474, 92, 108, 109, 487, 116, 494])
LANDMARKS = np.concatenate((BRIDGE, LIP_TOP, LIP_BOTTOM, CHIN))
LEFT = [INDEX["mouthLeft"], INDEX["jawLeft"]]
RIGHT = [INDEX["mouthRight"], INDEX["jawRight"]]
DEAD = np.array([0.26, 0.25, 0.38])
SPAN = np.array([5.1, 4.5, 5.9])


def measure(offset, axis, up, q, confidence):
    """Mouth X, upper/lower Y, chin X, lip and jaw trust, and chin Y (mm)."""
    # Reuse the rigid projection already computed for cheek tracking.
    points = offset[LANDMARKS] @ np.stack((axis, up), axis=1)
    trust = q[LANDMARKS]
    stable = min(float(min(confidence)), float(trust[:11].mean()))
    if stable <= 0.15:
        return None
    nose = landmark_median(points[:11].T)
    top, bottom = landmark_median(points[11:21].reshape(2, 5, 2).transpose(0, 2, 1)) - nose
    chin, height = landmark_median(points[21:].T) - nose
    mouth_q = min(stable, float(trust[11:16].mean()), float(trust[16:21].mean()))
    jaw_q = min(stable, float(trust[21:].mean()))
    return np.array(
        [(top[0] + bottom[0]) * 0.5, top[1], bottom[1], chin, mouth_q, jaw_q, height]
    )


def reliable(sample):
    return sample is not None and sample.shape in ((6,), (7,)) and np.isfinite(sample).all()


def neutral(samples):
    valid = [
        s
        for s in samples
        if reliable(s) and min(s[4:6]) > 0.55 and abs(s[1] - s[2]) < 4
    ]
    if len(valid) < 4:
        return None
    base = np.median([s[:4] for s in valid], axis=0).tolist()
    heights = [s[6] for s in valid if len(s) == 7]
    if len(heights) >= 4:
        base.append(float(np.median(heights)))
    return base


class PositionFilter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.reference = None
        self.warmup = []
        self.state = np.zeros(3)

    def update(self, sample, profile, gains, dt):
        if dt <= 0 or dt > 0.35:
            self.reset()
        target = np.zeros(3)
        if reliable(sample):
            if profile.mouth_neutral is not None:
                self.reference = np.asarray(profile.mouth_neutral[:4])
            elif (
                self.reference is None
                and min(sample[4:6]) > 0.55
                and abs(sample[1] - sample[2]) < 4
            ):
                # Limit baseline bias when the performer is already chewing at startup.
                self.warmup.append(sample[:4])
                if len(self.warmup) == 6:
                    ref = np.median(self.warmup, axis=0)
                    ref[[0, 3]] = np.clip(ref[[0, 3]], -1.2, 1.2)
                    center = (ref[1] + ref[2]) * 0.5
                    ref[1:3] += np.clip(center, -1.0, 2.7) - center
                    self.reference = ref
            if self.reference is not None:
                x, top, bottom, jaw = sample[:4] - self.reference
                # Opening spreads the rims apart. Only their common vertical motion
                # can translate the whole mouth. A small tolerance covers lip jitter.
                mid = (top + bottom) * 0.5
                y = np.sign(mid) * max(
                    0, abs(mid) - max(0, abs(top - bottom) * 0.5 - 0.32)
                )
                v = np.array([x, y, jaw])
                trust = np.clip((sample[[4, 4, 5]] - 0.32) / 0.48, 0, 1)
                amount = np.maximum(0, np.abs(v) - DEAD) / SPAN
                scale = np.where(v[[0, 2]] >= 0, gains[LEFT], gains[RIGHT])
                amount[[0, 2]] *= scale
                amount[1] *= profile.strength * 0.01
                # Keep small chewing excursions linear; soften wide grins before the stop.
                amount = np.minimum(amount, 0.60) + 0.40 * np.tanh(
                    np.maximum(0, amount - 0.60) / 0.40
                )
                target = np.sign(v) * amount * trust
        if profile.smooth and 0 < dt < 0.35:
            delta = target - self.state
            tau = profile.smooth * (0.00025 + 0.0011 / (1 + (delta / 0.14) ** 2))
            target = self.state - np.expm1(-dt / tau) * delta
        self.state = target
        return target
