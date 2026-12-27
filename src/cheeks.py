"""Bilateral cheek expansion in the neutral GNM head frame. CPU only."""

from __future__ import annotations

import cv2
import numpy as np

from . import mouth_position
from .detail import landmark_median
from .outputs import INDEX

# Performer left and right, in GNM v4's 729-point order.
PATCH = np.array([[23, 56, 73, 144, 55, 76, 77], [409, 441, 457, 518, 440, 460, 461]])
RIM = np.array([[57, 87, 97, 153, 103], [442, 470, 478, 524, 483]])
UPPER = np.array([[15, 16, 17, 25, 26, 34, 35], [401, 402, 403, 411, 412, 419, 420]])
UPPER_PATCH = np.stack((UPPER, PATCH))
CORNERS = np.array([135, 510])
SIGN = np.array([1.0, -1.0], np.float32)
# Cheek centre, outer cheek, image contour, contour reliability, mouth half-width,
# mouth corner lift, lip opening, sample quality, yaw and pitch.
PATCH_X, OUTER_X, EDGE_X, EDGE_Q, WIDTH, LIFT, GAP, QUALITY, YAW, PITCH = range(10)
SHAPE = (2, 10)
PROFILE_X = np.arange(-9.0, 20.01, 0.5, dtype="f")
# Scan down the lateral cheek from just above the lips to just below.
_BLEND = np.linspace(0.0, 2.0, 9, dtype="f")
ROWS = np.maximum(0.0, 1.0 - np.abs(_BLEND[:, None] - np.arange(3, dtype="f")))
PUFF = INDEX["cheekPuff"]
PUCKER = INDEX["mouthPucker"]
CHIN = INDEX["mouthShrugLower"]
JAW = INDEX["jawOpen"]
CLOSE = INDEX["mouthClose"]
SMILE = [INDEX["mouthSmile" + s] for s in ("Left", "Right")]
SQUINT = [INDEX["cheekSquint" + s] for s in ("Left", "Right")]


def ramp(x, low, high):
    u = np.clip((x - low) / (high - low), 0.0, 1.0)
    return u * u * (3 - 2 * u)


PROFILE_WEIGHT = 1 - 0.40 * ramp(np.abs(PROFILE_X[3:-3] - 2.0), 3.0, 14.0)


def outline(bgr, projected, axis, pixels):
    """Find a coherent skin boundary along nine short colour profiles per side."""
    anchors = ROWS @ projected[RIM[:, :3]]
    direction = SIGN[:, None] * axis
    grid = anchors[:, :, None, :] + direction[:, None, None, :] * (
        PROFILE_X[None, None, :, None] * pixels[:, None, None, None]
    )
    grid = grid.reshape(-1, len(PROFILE_X), 2).astype(np.float32, copy=False)
    inside = (
        (grid[:, :, 0] >= 1)
        & (grid[:, :, 0] < bgr.shape[1] - 2)
        & (grid[:, :, 1] >= 1)
        & (grid[:, :, 1] < bgr.shape[0] - 2)
    )
    bands = cv2.remap(bgr, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(
        "f"
    )
    # Compare colour on opposite sides of a candidate edge, not skin colour.
    bands = cv2.blur(bands, (5, 1))
    steep = np.linalg.norm(bands[:, 6:] - bands[:, :-6], axis=2)
    score = steep * (inside[:, 6:] & inside[:, :-6]) * PROFILE_WEIGHT
    idx = score.argmax(axis=1)
    loc = PROFILE_X[3 + idx].reshape(2, -1)
    peak = score[np.arange(len(idx)), idx].reshape(2, -1)
    center = landmark_median(loc)
    support = ramp(peak, 15.0, 55.0) * (1 - ramp(np.abs(loc - center[:, None]), 2.0, 6.0))
    return (
        (support * loc).sum(axis=1) / np.maximum(0.01, support.sum(axis=1)),
        support.mean(axis=1),
    )


def measure(bgr, pts, sigma, valid, fit, face, center, K, angles, *, median=None, with_position=False):
    """Cancel pose, perspective, distance and side-specific upper-face motion."""
    neutral = (fit.neutral - fit.pivots[1]) @ face.T + center
    if neutral[:, 2].min() <= 0.02:
        return (None, None) if with_position else None
    uv = neutral[:, :2] / neutral[:, 2:]
    proj = uv * K[0, 0] + K[:2, 2]
    # Image horizontal perpendicular to the projected vertical axis, positive to performer left.
    vertical = face[:2, 1] - face[2, 1] * uv[3]
    axis = np.array([-vertical[1], vertical[0]], dtype="f")
    axis /= max(1e-6, float(np.linalg.norm(axis)))
    up = np.array([axis[1], -axis[0]], dtype="f")
    ppm = K[0, 0] / (1000.0 * neutral[:, 2])
    offset = np.where(valid[:, None], pts - proj, 0.0) / ppm[:, None]
    dx = offset @ axis
    upper, middle = landmark_median(dx[UPPER_PATCH])
    patch = SIGN * (middle - upper)
    rim = SIGN * (landmark_median(dx[RIM]) - upper)
    edge, edge_q = outline(bgr, proj, axis, ppm[RIM].mean(1))
    edge -= SIGN * upper
    lip_center = offset[[226, 233]].mean(0)
    lip_off = offset[CORNERS] - lip_center
    width = SIGN * (lip_off @ axis)
    lift = lip_off @ up
    scale = max(float(np.median(sigma[valid]) if median is None else median), 1.0e-6)
    q = np.where(valid, 1.0 - ramp(sigma / scale, 1.7, 3.2), 0.0)
    confidence = np.minimum.reduce([q[PATCH].mean(1), q[RIM].mean(1), q[UPPER].mean(1), q[CORNERS]])
    confidence *= min(q[226], q[233]) * (1.0 - ramp(scale, 0.006, 0.013))
    confidence *= ramp(ppm[0], 0.33, 0.72)
    confidence *= 1.0 - ramp(abs(angles[1]), 21, 39)
    confidence *= 1.0 - ramp(abs(angles[0]), 23, 40)
    sample = np.column_stack(
        (
            patch,
            rim,
            edge,
            edge_q,
            width,
            lift,
            np.full(2, fit.detail.mouth),
            confidence,
            np.full(2, angles[1]),
            np.full(2, angles[0]),
        )
    )
    if with_position:
        return sample, mouth_position.measure(offset, axis, up, q, confidence)
    return sample


def neutral_sample(samples):
    """Return a compact numerical reference, never an image or a skin template."""
    good = [
        m
        for m in samples
        if m is not None
        and np.isfinite(m).all()
        and min(m[:, QUALITY]) > 0.55
        and abs(m[0, YAW]) < 18
        and abs(m[0, PITCH]) < 22
        and m[0, GAP] < 5.5
    ]
    if len(good) < 4:
        return None
    return np.median(np.asarray(good), axis=0).tolist()


def expansion(sample, neutral, blend, rest_smile=None):
    """Return left/right outward travel and observation confidence independently."""
    delta = sample - np.asarray(neutral)
    # Lip corners drag nearby skin sideways. Compensate their contribution
    # before comparing the cheek patch with the outermost landmarks.
    width = delta[:, WIDTH]
    lift = delta[:, LIFT]
    bulge = delta[:, PATCH_X] - 0.53 * width
    rim = delta[:, OUTER_X]
    mesh = 0.63 * rim + 0.37 * np.maximum(bulge, -1.0)
    contour = np.minimum(sample[:, EDGE_Q], np.asarray(neutral)[:, EDGE_Q])
    # Avoid using a jump to a lock of hair or a background edge as a puff.
    border = np.clip(delta[:, EDGE_X], mesh - 3.5, mesh + 7.0)
    agreement = 1.0 - ramp(np.abs(delta[:, EDGE_X] - mesh), 6.0, 11.0)
    # Do not let a background edge alone activate a cheek. Require some
    # outward evidence from the landmarks on the same side.
    outward = np.maximum(mesh, delta[:, PATCH_X] - 0.18 * np.maximum(width, 0.0))
    mix = 0.80 * ramp(contour, 0.30, 0.68) * agreement * ramp(outward, 0.0, 0.4)
    travel = np.maximum(0.0, mesh + (border - mesh) * mix)
    # A grin lifts and stretches corners. Do not suppress the smile channels:
    # an actual smile and a puff on the other side may occur at the same time.
    stretch = ramp(width, 0.6, 3.4)
    raised = ramp(lift, 0.65, 3.5)
    smile = ramp(blend[SMILE], 0.16, 0.48)
    squint = ramp(blend[SQUINT], 0.12, 0.52)
    # The lips can also stretch sideways on a puff. Require additional lift
    # or squint for a moderate smile to dominate the lateral signal.
    grin = np.maximum(stretch * raised, smile * np.maximum.reduce([0.4 * stretch, raised, squint]))
    grin = np.maximum(grin, ramp(blend[SMILE], 0.32, 0.55))
    if rest_smile is not None:
        # A naturally lifted mouth can have a high absolute score even at rest.
        # Detect a rise from the performer's own neutral expression, per side.
        rise = ramp(blend[SMILE] - rest_smile, 0.05, 0.16)
        grin = np.maximum(grin, rise * ramp(blend[SMILE], 0.20, 0.39))
    # A turn with a raised, stretched mouth corner can reveal a new outline.
    turning = ramp(np.abs(delta[:, YAW]), 3.0, 9.0)
    grin = np.maximum(grin, turning * ramp(width, 1.0, 2.6) * ramp(lift, 0.6, 1.9))
    # A wide open mouth, frown or pronounced rotation can shift the outline.
    contact = 1 - ramp(sample[:, GAP], 2.5, 6.0)
    frown = ramp(-lift, 2.0, 5.0) * stretch
    pose = (1 - ramp(np.abs(delta[:, YAW]), 8, 22)) * (1 - ramp(np.abs(delta[:, PITCH]), 10, 24))
    valid = sample[:, QUALITY] * contact * pose * (1.0 - grin) * (1.0 - frown)
    return travel, valid


def subtle_response(held, sample, neutral, full):
    """Recover small sustained outward deflections of the lower cheek.

    The photographed edge often moves farther than the regularised landmarks.
    Require local support, a consistent boundary and a near-reference pose
    before allowing the more sensitive response.
    """
    delta = held - neutral
    patch = delta[:, PATCH_X] - 0.10 * np.maximum(delta[:, WIDTH], 0.0)
    rim = delta[:, OUTER_X]
    edge = delta[:, EDGE_X]
    support = ramp(np.maximum(patch, 0.65 * rim + 0.35 * patch), 0.04, 0.34)
    border_q = np.minimum(np.minimum(held[:, EDGE_Q], sample[:, EDGE_Q]), neutral[:, EDGE_Q])
    support *= ramp(border_q, 0.35, 0.67)
    # Compare with both interior and rim motion. Large discontinuities suggest
    # hair, a hand, or a new background boundary, not skin movement.
    extra = edge - (0.55 * rim + 0.45 * delta[:, PATCH_X])
    support *= ramp(extra, 0.22, 1.02) * (1.0 - ramp(extra, 4.5, 7.0))
    support *= 1.0 - ramp(np.abs(sample[:, EDGE_X] - held[:, EDGE_X]), 0.65, 1.9)
    turn = np.hypot(delta[:, YAW], 0.8 * delta[:, PITCH])
    support *= 1.0 - ramp(turn, 1.5, 6.0)
    support *= 1.0 - ramp(np.abs(delta[:, LIFT]), 0.8, 2.2)
    # Restrict this path to subtle motion and release immediately on deflation.
    distance = np.minimum(edge, sample[:, EDGE_X] - neutral[:, EDGE_X] + 0.25)
    signal = support * ramp(distance, 0.5, full + 0.55) ** 0.76
    # A gradual roll-off keeps small and medium puffs distinguishable.
    return signal / (1.0 + signal)


def rounded_cheeks(sample, blend, reference=None):
    """Secondary cue for a sealed, pursed mouth, even before neutral calibration.

    The regularised mouth patch moves inward as the lips narrow. Look for a
    cheek that stays round against that motion. A strong contour can substitute
    for a weak lower-lip signal. Pursing alone is insufficient.
    """
    # ARKit jaw rotation can be substantial behind closed lips. Use the measured
    # gap as a second veto even when mouthClose cancels most of jawOpen.
    opening = max(0.0, blend[JAW] - blend[CLOSE])
    if blend[PUCKER] <= 0.14 or opening >= 0.14 or sample[0, GAP] >= 4.0:
        return 0.0
    contact = (1.0 - ramp(opening, 0.045, 0.14)) * (1.0 - ramp(sample[0, GAP], 2.6, 4.0))
    seal = ramp(blend[PUCKER], 0.22, 0.48) * ramp(blend[CHIN], 0.04, 0.20)
    # Distances are in the fitted neutral head frame. Score each side separately.
    narrow = ramp(-sample[:, WIDTH], 2.7, 4.8)
    if reference is not None:
        narrow *= ramp(reference[:, WIDTH] - sample[:, WIDTH], 0.6, 2.4)
    lowered = 1.0 - ramp(sample[:, LIFT], 0.7, 2.4)
    relaxed = 1.0 - ramp(blend[SMILE], 0.39, 0.56)
    rim = sample[:, OUTER_X]
    border = sample[:, EDGE_X]
    support = ramp(sample[:, EDGE_Q], 0.30, 0.67)
    support *= 1.0 - ramp(np.abs(border - rim), 3.5, 7.0)
    fullness = sample[:, PATCH_X] - 0.78 * sample[:, WIDTH]
    amount = ramp(fullness, 0.45, 3.35)
    chin = seal * amount * ramp(rim, 0.25, 2.1) * ramp(border, -1.5, 0.8)
    # A blink or change of lip shape can momentarily erase the chin cue.
    # Only substitute it where the mesh AND the visible edge are still round.
    contour = ramp(rim, 2.25, 5.0) * ramp(border, 2.3, 5.2)
    contour *= ramp(blend[PUCKER], 0.14, 0.33) * ramp(fullness, 0.5, 2.3)
    # When the lips draw inward, keep the measured partial release even if
    # the rim still projects outwards. Do not hold the previous peak.
    contour *= 1.0 - 0.55 * ramp(-sample[:, WIDTH], 6.4, 8.6)
    if reference is not None:
        # A naturally broad face must still grow beyond its own resting contour.
        contour *= ramp(border - reference[:, EDGE_X], 0.3, 1.8)
    return (
        0.88
        * contact
        * narrow
        * lowered
        * relaxed
        * support
        * sample[:, QUALITY]
        * np.maximum(chin, contour)
    )


class CheekFilter:
    def __init__(self):
        self.warmup = []
        self.warmup_smile = []
        self.rest_smile = None
        self.held = None
        self.smile_extent = np.zeros(2)
        self.reference = None
        self.values = np.zeros(2)
        self.support = np.zeros(2)
        self.previous_target = np.zeros(2)
        self.last = None

    def reset(self):
        self.__init__()

    def interrupt(self):
        """Do not reuse contour evidence after tracking or visibility is lost."""
        self.warmup.clear()
        self.warmup_smile.clear()
        self.held = None
        self.smile_extent.fill(0.0)
        self.previous_target.fill(0.0)
        self.support.fill(0.0)

    def new_growth(self, sample, blend, dt):
        # When teeth disappear after a grin, the cheeks may still be stretched.
        # Measure how much the outline has grown *since* that smile. Each side
        # becomes fully available again as soon as it relaxes.
        delta = sample - self.reference
        reliable = (sample[:, QUALITY] > 0.55) & (sample[:, EDGE_Q] > 0.45)
        smiling = (blend[SMILE] > 0.20) & (delta[:, WIDTH] > 1.0) & (delta[:, LIFT] > 0.8)
        smiling &= (sample[:, GAP] > 4.0) | (blend[SMILE] > 0.48)
        extent = np.clip(np.minimum(delta[:, EDGE_X], delta[:, PATCH_X] + 1.0), 0.0, 6.0)
        old = self.smile_extent
        old += -np.expm1(-dt / 0.055) * (extent - old) * smiling
        old[~reliable | (extent < 0.55)] = 0.0
        old[:] = np.minimum(old, extent + 0.15)
        return 1.0 - ramp(old, 0.45, 1.15) * (1.0 - ramp(extent - old, 0.25, 1.65))

    def update(self, sample, native, blend, profile, now, scale):
        if self.last is not None and (now - self.last > 0.35 or now < self.last):
            self.reset()
        observed = np.zeros(2)
        native_quality = 1 - ramp(blend[SMILE], 0.32, 0.55)
        dt = np.clip(now - self.last, 0.001, 0.1) if self.last is not None else 0.0
        if sample is not None and np.isfinite(sample).all():
            if profile.cheek_neutral is not None:
                self.reference = np.asarray(profile.cheek_neutral)
                self.rest_smile = np.asarray(profile.neutral)[SMILE]
            elif (
                self.reference is None
                and max(blend[SMILE]) < 0.4
                and sample[0, GAP] < 4.0
                and blend[PUCKER] < 0.28
                and np.mean(sample[:, WIDTH]) > -3.5
            ):
                # Without an explicit calibration, estimate a temporary relaxed
                # baseline. Do not let the reference follow a sustained puff.
                self.warmup.append(sample)
                self.warmup = self.warmup[-10:]
                self.warmup_smile.append(blend[SMILE])
                self.warmup_smile = self.warmup_smile[-10:]
                if len(self.warmup) >= 8:
                    base = neutral_sample(self.warmup)
                    if base is not None:
                        self.reference = np.asarray(base)
                        self.rest_smile = np.median(self.warmup_smile, axis=0)
            if self.reference is not None:
                displacement, quality = expansion(sample, self.reference, blend, self.rest_smile)
                native_quality = quality
                full = np.array(
                    profile.cheek_full if profile.cheek_full is not None else [4.5, 4.5]
                )
                start = np.clip(0.29 * full, 1.05, 1.4) if profile.cheek_full else 1.7
                if self.held is None:
                    self.held = self.reference.copy()
                # Accumulate short-lived evidence before applying a threshold.
                # Keep a separate fast path for strong movements.
                self.held += -np.expm1(-dt / 0.062) * (sample - self.held)
                if profile.expression_response and profile.cheek_full is None:
                    # A genuine unilateral bulge can be large even without a
                    # pucker. Look for sustained growth of all three surfaces.
                    delta = self.held - self.reference
                    patch = delta[:, PATCH_X] - 0.53 * np.maximum(0, delta[:, WIDTH])
                    rim, edge = delta[:, OUTER_X], delta[:, EDGE_X]
                    travel = np.minimum(np.minimum(patch, rim), edge)
                    agree = 1.0 - ramp(np.abs(edge - rim), 1.2, 3.4)
                    contour = ramp(np.minimum(self.held[:, EDGE_Q], self.reference[:, EDGE_Q]), 0.4, 0.7)
                    self.support = ramp(travel, 0.6, 2.6) * agree * contour * quality
                weak = subtle_response(self.held, sample, self.reference, full)
                growth = self.new_growth(sample, blend, dt)
                observed = np.maximum(ramp(displacement, start, full), weak) * quality * growth
            observed = np.maximum(observed, rounded_cheeks(sample, blend, self.reference))
        else:
            self.interrupt()
        # Native separate scores are normally tiny, but retain genuine GNM responses.
        target = np.clip(np.maximum(observed, native * native_quality) * scale, 0.0, 1.0)
        if self.last is None or not profile.smooth:
            self.values = target
        else:
            # Dampen isolated weak spikes without delaying strong onsets or release.
            first = 0.2 + 0.8 * ramp(target, 0.5, 0.9)
            supported = np.minimum(target, self.previous_target + first * target)
            # Dampen brief changes of the lip fit during an established puff.
            # Keep the fast release on real deflation, occlusion, speech and smiles.
            release = 0.045
            if (
                sample is not None and np.any(self.values > 0.10) and np.isfinite(sample).all()
            ) and (
                sample[0, GAP] < 3.2 and blend[PUCKER] > 0.18 and blend[JAW] - blend[CLOSE] < 0.09
            ):
                reliable = (
                    (sample[:, WIDTH] < -3.0)
                    & (sample[:, EDGE_Q] > 0.55)
                    & (sample[:, QUALITY] > 0.55)
                    & (sample[:, OUTER_X] > 1.0)
                    & (sample[:, EDGE_X] > -0.5)
                    & (blend[SMILE] < 0.43)
                )
                release = np.where(reliable, 0.095, release)
            rise = 0.068
            if profile.expression_response and sample is not None and self.reference is not None:
                # Accelerate a short local bulge only after a second positive
                # observation. Reject isolated outline spikes and lip stretching.
                if max(self.previous_target) > 0.035 and max(target) > 0.08:
                    delta = sample - self.reference
                    patch = delta[:, PATCH_X] - 0.53 * np.maximum(0, delta[:, WIDTH])
                    travel = np.minimum(np.minimum(patch, delta[:, OUTER_X]), delta[:, EDGE_X])
                    trust = ramp(travel, 0.5, 1.8) * ramp(self.previous_target, 0.035, 0.14)
                    trust *= ramp(np.minimum(sample[:, EDGE_Q], sample[:, QUALITY]), 0.45, 0.75)
                    rise = 0.068 - 0.043 * trust
            tau = np.where(supported > self.values, rise, release) * profile.smooth / 38
            self.values += (-np.expm1(-dt / tau)) * (supported - self.values)
        self.previous_target = target.copy()
        self.last = now
        return self.values.copy()
