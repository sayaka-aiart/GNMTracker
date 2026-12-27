"""Couple closed-lip chin travel, lip translation and local cheek volume for VTS.

The standard ARKit channels and measured puffs remain available unmodified.
All state is causal, in seconds, without look-ahead or an animation clock.
"""

from __future__ import annotations

import math

import numpy as np

from .cheeks import (
    CLOSE,
    EDGE_Q,
    EDGE_X,
    GAP,
    JAW,
    LIFT,
    OUTER_X,
    PATCH_X,
    PITCH,
    PUCKER,
    PUFF,
    QUALITY,
    SMILE,
    WIDTH,
    YAW,
)
from .mouth_position import reliable


def gate(value, low, high):
    x = min(1.0, max(0.0, (value - low) / (high - low)))
    return x * x * (3.0 - 2.0 * x)


def _transfer(sample, ref, d, i):
    """One cheek moves out while the other relaxes, in sensor coordinates."""
    side, other = d[i], d[1 - i]
    edge, rim, patch = side[EDGE_X], side[OUTER_X], side[PATCH_X]
    trust = gate(min(sample[i, EDGE_Q], ref[i, EDGE_Q]), .42, .79)
    trust *= gate(min(sample[i, QUALITY], ref[i, QUALITY]), .45, .79)
    trust *= 1 - gate(abs(side[YAW]), 2., 5.)
    trust *= 1 - gate(abs(side[PITCH]), 3., 7.)
    trust *= 1 - gate(sample[i, GAP], 1.4, 3.)
    # A wide smile can pull both cheeks outward, even with the mouth shut.
    trust *= 1 - gate(.5 * (side[WIDTH] + other[WIDTH]), .9, 1.8)
    trust *= gate(patch, .25, 1.25) * gate(patch - other[PATCH_X], .55, 1.75)
    trust *= gate(rim, .15, .95) * gate(rim - other[OUTER_X], .05, .60)
    trust *= gate(edge - other[EDGE_X], 1., 3.1) * (1 - gate(abs(edge - rim), 6., 10.))
    return min(1., max(0., edge - .6) / 6 * trust)


class PuffFilter:
    """Add visible transfers and sustained bilateral pressure to local cheek controls."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.pressure = self.duration = self.support = 0.
        self.transfer = [0., 0.]

    def apply(self, motion, sample, profile, now):
        gain = profile.gains[PUFF] * profile.strength / 110
        # A user-measured full puff already defines the response range.
        if (not gain or profile.cheek_neutral is None or profile.cheek_full is not None
                or motion.chewing is None
                or sample is None or not np.isfinite(sample).all()
                or min(sample[:, QUALITY]) < .45):
            self.reset()
            return
        dt = now - self.last if self.last is not None else 0.
        if not 0 < dt < .15:
            self.reset()
            dt = 0.
        self.last = now
        ref = np.asarray(profile.cheek_neutral)
        d = sample - ref
        a, b = d
        narrowing = -.5 * (a[WIDTH] + b[WIDTH])
        drop = -.5 * (a[LIFT] + b[LIFT])
        narrow = gate(narrowing, 1., 2.65)
        lower = gate(drop, .25, 1.55)
        balanced = 1 - gate(abs(a[LIFT] - b[LIFT]), 1., 2.5)
        sealed = (1 - gate(sample[0, GAP], 2.7, 4.3)) * (
            1 - gate(motion.blend[JAW] - motion.blend[CLOSE], .055, .12)
        )
        front = (1 - gate(abs(a[YAW]), 4., 7.)) * (1 - gate(abs(a[PITCH]), 6., 10.))
        quality = gate(min(sample[:, QUALITY]), .45, .79)
        cue = narrow * lower * balanced * sealed * front * quality
        smooth = profile.smooth / 38
        alpha = -math.expm1(-dt / (.07 * smooth)) if dt and smooth else 1.
        self.pressure += alpha * (cue - self.pressure)
        # Fitted on neutral-relative cheek recordings. Require sustained evidence
        # before adding volume, so a passing pucker does not inflate both cheeks.
        amount = .79682274 * self.pressure
        volume = motion.chewing[:2]
        # A narrowing, still-open mouth is often a vowel. Let small changes
        # in the fitted gap through only after a fully closed onset.
        if amount * (1 - min(volume)) > .10 and (self.duration > 0 or sealed >= .99):
            self.duration += dt
        else:
            self.duration = 0.
        # A frown can lower the corners without much narrowing. Also check
        # that the outline isn't moving inward as the cheeks deflate.
        outline = .5 * (a[EDGE_X] + b[EDGE_X])
        support = gate(narrowing - .8 * drop, -.38, .20) * gate(outline, -.45, .15)
        # Avoid amplifying an already strong bilateral puff on pursed lips.
        support *= 1 - gate(min(volume), .12, .55) * gate(narrowing, 3., 5.)
        alpha = -math.expm1(-dt / (.04 * smooth)) if dt and smooth else 1.
        self.support += alpha * (support - self.support)
        amount *= gate(self.duration, .10, .30)
        amount *= self.support
        alpha = -math.expm1(-dt / (.055 * smooth)) if dt and smooth else 1.
        result = motion.chewing.copy()
        for i in range(2):
            self.transfer[i] += alpha * (_transfer(sample, ref, d, i) - self.transfer[i])
            # The calibrated output has already been reflected by response.apply.
            j = 1 - i if profile.iphone_axes else i
            boosted = volume[j] + amount * max(0., gain - volume[j])
            result[j] = min(1., max(boosted, self.transfer[i] * gain))
        motion.chewing = result


def measure_bite(motion, baseline, step):
    """Closed-lip support and shared chin/lip travel in the head frame."""
    s, g, b = motion.position_sample, motion.cheek_sample, motion.blend
    if (
        not reliable(s)
        or len(s) < 7
        or g is None
        or not np.isfinite(g).all()
        or min(s[4:6]) < 0.40
        or min(g[:, QUALITY]) < 0.40
    ):
        return None

    # A chin descending behind sealed lips is observable even when ARKit
    # jawOpen is cancelled by mouthClose. Never count visible opening twice.
    seal = 1 - gate(g[0, GAP], 1.8, 3.8)
    seal *= 1 - gate(b[JAW] - b[CLOSE], 0.045, 0.13)
    seal *= 1 - gate(max(b[SMILE]), 0.40, 0.57)
    seal *= (1 - gate(abs(g[0, YAW]), 13, 26)) * (1 - gate(abs(g[0, PITCH]), 15, 28))
    seal *= gate(min(s[4:6]), 0.40, 0.80)
    width = (g[0, WIDTH] + g[1, WIDTH]) * 0.5
    contact = seal * max(gate(-width, 0.8, 3.1), gate(b[PUCKER], 0.08, 0.27))

    measured = np.array([s[6], 0.5 * (s[1] + s[2])])
    if baseline is None:
        baseline = measured
    delta = measured - baseline
    baseline += -math.expm1(-step / 0.36) * delta
    # A horizontal slide, a held pucker, or a puff alone is insufficient.
    common = min(abs(delta[0]), 1.5 * abs(delta[1])) if delta[0] * delta[1] > 0 else 0
    drive = contact * gate(common, 0.48, 1.95)
    return baseline, delta, seal, drive


class ChewCycle:
    """Confirm a vertical reversal under sealed lips, independent of VTS routing."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.baseline = None
        self.direction = 0
        self.since = None
        self.sealed_for = 0.0
        self.reversal = None
        self.weight = 0.0

    def update(self, motion, now, dt):
        if not 0 < dt < 0.10:
            self.reset()
            dt = 0.0
        bite = measure_bite(motion, self.baseline, dt) if motion is not None else None
        if bite is None:
            self.reset()
            return 0.0
        self.baseline, delta, seal, drive = bite
        # A single press or a held puff should not change the eyes. Require
        # the chin and lips to move together in both directions in one bite.
        sealed = 1 - gate(motion.cheek_sample[0, GAP], 0.95, 1.65)
        # A briefly closing pucker can reverse direction as it releases.
        # Require sustained contact before treating the reversal as chewing.
        if seal * sealed < 0.1:
            self.sealed_for = 0.0
            self.direction = 0
            self.reversal = None
        else:
            self.sealed_for += dt
            direction = 1 if delta[0] > 0 else -1
            if drive * sealed > 0.20 and direction != self.direction:
                if self.sealed_for >= 0.30 and self.direction and 0.075 <= now - self.since < 1.05:
                    self.reversal = now
                self.direction, self.since = direction, now

        # Carry through the quiet part of a bite, without pulsing with the jaw.
        target = 0.0 if self.reversal is None else 1 - gate(now - self.reversal, 0.55, 1.0)
        tau = 0.085 if target > self.weight else 0.14
        self.weight += -math.expm1(-dt / tau) * (target - self.weight)
        return self.weight


class ChewingFilter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.baseline = None
        self.activity = 0.0
        self.edge_bias = None
        self.cheek_rest = [None, None]
        self.travel = np.zeros(3)
        self.position = np.zeros(3)
        self.values = np.zeros(3)

    def cheek_load(self, g, s, b, active, step, calibrated):
        """Measure local expansion against each side's own moving reference."""
        loads = [0.0, 0.0]
        for i, sign in enumerate((1, -1)):
            trust = gate(g[i, EDGE_Q], 0.33, 0.74)
            residual = g[i, EDGE_X] - g[i, OUTER_X]
            trust *= 1 - gate(abs(residual), 4.0, 7.0)
            if trust <= 0:
                # Never prime the next bite with the edge of an occluder.
                self.cheek_rest[i] = None
                continue
            # Cancel the lateral part of the chin motion in the silhouette.
            # Pursing pulls the central patch inward even with a full cheek.
            edge = g[i, EDGE_X]
            patch = g[i, PATCH_X] - 0.54 * g[i, WIDTH]
            rim = g[i, OUTER_X]
            rest = self.cheek_rest[i]
            if rest is None or active <= 0.001:
                self.cheek_rest[i] = (edge, patch, rim, s[3], g[i, WIDTH])
                continue
            slide = max(0.0, sign * (s[3] - rest[3]))
            de = edge - rest[0] - 0.16 * slide
            dp = patch - rest[1] - 0.16 * slide
            dr = rim - rest[2] - 0.10 * slide
            # A weak bulge needs *both* a visible outward boundary and local
            # tissue support. An inward movement on the far side cannot add it.
            support = max(0.65 * dr + 0.35 * dp, 0.65 * dp, dr)
            contact = gate(support, 0.025, 0.32) * gate(de, 0.055, 0.34)
            if not calibrated and self.edge_bias is not None:
                trust *= 1 - 0.70 * gate(abs(self.edge_bias), 1.6, 4.0)
            trust *= 1 - gate(b[SMILE[i]], 0.34, 0.52)
            # Opening out of a pursed shape can stretch both cheek patches.
            stretch = gate(g[i, WIDTH] - rest[4], 0.6, 2.8)
            trust *= 1 - max(gate(g[i, WIDTH], -0.2, 1.0),
                             stretch * gate(g[i, WIDTH], -4.2, -1.4))
            trust *= 1 - gate(g[i, GAP], 1.65, 2.8)
            trust *= 1 - gate(abs(de - dr), 1.6, 3.8)
            magnitude = 0.72 * max(0.0, de - 0.055) + 0.28 * min(support, de + 0.4)
            loads[i] = trust * contact * math.tanh(magnitude / 1.04)
            # Retain supported pressure across a bite. Follow slow head-fit
            # drift normally when the local contour is no longer expanding.
            tau = 0.36 + 1.05 * active * contact
            k = -math.expm1(-step / tau)
            self.cheek_rest[i] = (
                rest[0] + k * (edge - rest[0]), rest[1] + k * (patch - rest[1]),
                rest[2] + k * (rim - rest[2]), rest[3] + k * (s[3] - rest[3]),
                rest[4] + k * (g[i, WIDTH] - rest[4]),
            )
        return loads

    def update(self, motion, position, sides, profile, puff_gain, dt, reference):
        if dt <= 0 or dt >= 0.35:
            self.reset()
        s, g, b = motion.position_sample, motion.cheek_sample, motion.blend
        raw = np.zeros(3)
        if sides is not None and puff_gain:
            raw[:2] = sides
        step = min(dt, 0.1) if dt > 0 else 0.0
        bite = measure_bite(motion, self.baseline, step)
        if bite is None:
            self.reset()
            self.position, self.values = position, raw
            return position, raw

        self.baseline, delta, seal, drive = bite
        height = s[6]
        skew = (g[0, EDGE_X] - g[1, EDGE_X]) - (g[0, OUTER_X] - g[1, OUTER_X])
        if min(g[:, EDGE_Q]) > 0.5:
            if self.edge_bias is None:
                self.edge_bias = skew
            else:
                self.edge_bias += -math.expm1(-step / 0.40) * (skew - self.edge_bias)
        self.activity = max(drive, self.activity * math.exp(-step / 0.31)) * (
            1 if seal > 0.1 else 0
        )
        active = self.activity * seal if reference is not None else 0.0
        calibrated = profile.cheek_neutral is not None
        loads = self.cheek_load(g, s, b, active, step, calibrated)
        follow = gate(active, 0.015, 0.62)
        if active > 0.001:
            ref = profile.mouth_neutral
            # Before registering chin height, use the lips' neutral position
            # plus the slowly-varying separation of the chin and lip centres.
            y0 = (reference[1] + reference[2]) * 0.5 + self.baseline[0] - self.baseline[1]
            if ref is not None and len(ref) == 5:
                y0 = ref[4]
            y = (height - y0) * 0.70 + delta[0] * 0.30
            output = math.copysign(max(0.0, abs(y) - 0.20), y) / 4.5
            raw[2] = active * math.tanh(output * profile.strength * 0.01)
            x, up, jaw = position
            # Ease the coupling through centre without dragging a resting
            # channel along or cancelling a real lead of the lips over the jaw.
            position = position.copy()
            together = follow * gate(x * jaw, 0, 0.032)
            position[0] += together * 0.12 * (jaw - x)
            position[2] += together * 0.14 * (x - jaw)
            position[1] += 0.17 * gate(up * raw[2], 0, 0.035) * (raw[2] - active * up)
            if sides is not None:
                for i, sign in enumerate((1, -1)):
                    lateral = (x * 0.4 + jaw * 0.6) * sign
                    if not calibrated and self.edge_bias is not None:
                        uncertain = gate(abs(self.edge_bias), 1.6, 4.0)
                        raw[i] *= 1 - 0.69 * uncertain * active
                    weight = 0.42 + 0.58 * gate(lateral, -0.24, 0.32)
                    pressure = 0.52 * loads[i] * (active + follow) * 0.5 * weight * puff_gain
                    raw[i] += min(1.0, pressure) * (1.0 - raw[i])

        if profile.smooth and 0 < dt < 0.35:
            # One short elastic response for soft tissue only. No buffer or
            # fixed phase shift. Let go quickly on speech and tracking loss.
            tau = profile.smooth / 38
            if follow > 0:
                # Follow sustained travel sooner than a one-frame deflection.
                # Only advance along the observed segment, never past the target.
                move = position - self.position
                carry = np.clip(self.travel * dt, np.minimum(0, move), np.maximum(0, move))
                mix = follow * math.exp(-dt / (0.052 * tau))
                position = position - mix * (move - 0.70 * carry)
                velocity = (position - self.position) / dt
                self.travel += -math.expm1(-dt / 0.046) * (velocity - self.travel)
            else:
                self.travel.fill(0)
            for i in (0, 1, 2):
                lag = 0.041
                if i < 2:
                    # Release sooner only when the other cheek takes over.
                    handoff = gate(loads[1-i] - loads[i], 0.035, 0.45) * follow
                    lag = 0.061 if raw[i] >= self.values[i] else 0.089 - 0.046 * handoff
                if i == 2 or active > 0.001 or self.values[i] > raw[i]:
                    lag = lag if seal > 0.1 else 0.018
                    raw[i] += math.exp(-dt / (lag * tau)) * (self.values[i] - raw[i])
        if puff_gain == 0:
            raw[:2] = 0
        self.position, self.values = position, raw
        return position, raw
