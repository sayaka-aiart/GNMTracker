"""Estimate each lip tip independently in the pose-normalized head frame."""

from __future__ import annotations

import math

import numpy as np

from .cheeks import CLOSE, JAW, LIFT, PUCKER, PUFF, QUALITY, SMILE
from .outputs import INDEX

FROWN = (INDEX["mouthFrownLeft"], INDEX["mouthFrownRight"])


def _unit(x):
    return min(1.0, max(0.0, x))


def estimate(sample, reference, blend, gains, calibrated, *, subtle=False):
    """Return signed anatomical L/R. No mouth-X or contralateral channel is used."""
    trusted = sample is not None and sample.shape == (2, 10) and np.isfinite(sample).all()
    closure = _unit((0.22 - (blend[JAW] - blend[CLOSE])) / 0.16)
    round_lips = max(_unit((blend[PUCKER] - 0.18) / 0.30), _unit(blend[PUFF] / 0.45))
    # Rounding pulls the lip center forward. A falling corner relative to
    # this moving reference alone is poor evidence of a deliberate frown.
    reliability = 1.0 - 0.96 * round_lips
    result = np.empty(2)
    for i, (up, down) in enumerate(zip(SMILE, FROWN, strict=True)):
        native_up = _unit((blend[up] - (0.02 if calibrated else 0.22)) / 0.53)
        native_down = _unit((blend[down] - 0.015) / 0.65)
        lift = native_up * reliability
        fall = native_down
        if trusted:
            confidence = _unit((sample[i, QUALITY] - 0.28) / 0.52)
            base = reference[i, LIFT] if reference is not None else 1.15
            dy = sample[i, LIFT] - base
            # The two measurements are in mm relative to the lip center.
            # Keep the dead band absolute even at high user gains.
            pull = _unit((dy - 0.40) / 4.25 * gains[up])
            # Only lower the threshold for a reliable, neutral-referenced
            # measurement. Motion of the other corner must not create a frown.
            precise = subtle and calibrated and reference is not None and confidence > 0.8
            dead, scale = (0.42, 3.85) if precise else (0.68, 4.4)
            drop = _unit((-dy - dead) / scale * gains[down])
            support = _unit((blend[up] - (0 if calibrated else 0.15)) / 0.28)
            # A wide open jaw also lowers the center, especially in speech.
            pull *= (0.24 + 0.76 * support) * (0.48 + 0.52 * closure)
            mix = confidence * 0.94
            lift = (1.0 - mix) * lift + mix * pull * reliability
            fall = max(fall, confidence * drop * closure * reliability)
        result[i] = min(1.0, max(-1.0, lift - fall))
    return result


def smooth(target, previous, dt, strength):
    if previous is None or not strength or not 0 < dt < 0.35:
        return target
    output = target.copy()
    for i, value in enumerate(target):
        delta = value - previous[i]
        tau = strength * (0.00012 + 0.00086 / (1 + (delta / 0.11) ** 2))
        output[i] = previous[i] - math.expm1(-dt / tau) * delta
    return output
