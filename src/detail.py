"""GNM v4 landmark layout and local, confidence-weighted motion cues."""

from __future__ import annotations

import cv2
import numpy as np

from .outputs import INDEX

# GLR order, anatomical left then right. Each column is a matched pair,
# arranged from the central axis outwards. Distances below are in head space (mm).
UPPER = np.array([[170, 171, 183], [541, 542, 554]])
LOWER = np.array([[179, 178, 180], [550, 549, 551]])
IRIS = np.array([np.arange(291, 299), np.arange(647, 655)])
LIP_TOP = np.array([226, 227, 597, 228, 598])
LIP_BOTTOM = np.array([233, 234, 603, 235, 604])
EYE_RIMS = np.r_[170:187, 541:558]
LIP_RIMS = np.r_[226:240, 597:609]
ANCHORS = np.r_[UPPER.ravel(), LOWER.ravel(), IRIS.ravel(), LIP_TOP, LIP_BOTTOM, 135, 510, 175, 546]
BLINK = np.array([INDEX["eyeBlinkLeft"], INDEX["eyeBlinkRight"]])
JAW, SEAL = INDEX["jawOpen"], INDEX["mouthClose"]


def check_layout(ids):
    if not np.array_equal(
        ids[[170, 179, 183, 541, 554, 291, 647, 226, 233, 597, 604]],
        [1278, 604, 1279, 7406, 7407, 12605, 13026, 12282, 12280, 10755, 10789],
    ):
        raise ValueError("Unexpected GNM v4 landmark layout")


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def landmark_median(groups):
    """Median of the last axis for small, fixed landmark groups."""
    # For 5–11 landmarks sorting is cheaper than a full partition/reduction.
    # Preserve np.median's rejection of a group containing even one NaN.
    size = groups.shape[-1]
    if not size or (size % 2 == 0 and groups.dtype not in (np.float32, np.float64)):
        return np.median(groups, axis=-1)
    ordered = np.sort(groups, axis=-1)
    middle = ordered[..., size // 2]
    if size % 2 == 0:
        middle = (ordered[..., size // 2 - 1] + middle) * 0.5
    return np.minimum(middle, ordered[..., -1])


def lengths_2d(vectors):
    """Euclidean lengths for an N-by-2 array, retaining its float precision."""
    x, y = vectors.T
    return np.sqrt(x * x + y * y)


def scratch_median(values):
    """Median of a disposable vector of float landmark errors, including NaNs."""
    n = values.size
    if not n or n % 2 == 0:
        return np.median(values, overwrite_input=True)
    # The full 729-point fit needs one order statistic. Partitioning the
    # maximum as well retains median's NaN propagation on a bad fit.
    values.partition((n // 2, -1))
    return np.minimum(values[n // 2], values[-1])


class PriorCache:
    """Reuse only the neural prior. Never cache the fitted pose, landmarks or outputs."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.prior = None
        self.age = 0

    def remember(self, prior, pts, stamp):
        self.prior = prior
        self.pts = pts.copy()
        self.stamp = stamp
        self.age = 0

    def reusable(self, pts, valid, size, sigma, stamp, *, pan=False):
        if (
            self.prior is None
            or self.age >= 2
            or not 0 < stamp - self.stamp <= 0.105
            or sigma > 0.009
        ):
            return False
        # Test absolute displacement, then local movement after removing translation.
        # All tests compare to the last neural frame to bound slow accumulated drift.
        count = np.count_nonzero(valid)
        if count < 0.92 * len(valid) or not valid[ANCHORS].all():
            return False
        delta = pts - self.pts
        complete = count == len(valid)
        # Keep the original landmark order for the local tests. Use a
        # contiguous scratch row per axis for the two median selections.
        if complete:
            axes = delta.T.copy(order="C")
            offset = np.array([scratch_median(axes[0]), scratch_median(axes[1])])
        else:
            offset = np.median(delta[valid], axis=0, overwrite_input=True)
        distance = offset @ offset
        moving = distance > (size * 0.030) ** 2
        # During a live backlog only, a single short horizontal pan
        # may share a prior. Tighten every non-rigid test instead of
        # relaxing the eye/lip or residual limits for a head turn.
        if moving and (
            not pan or self.age or count < 0.97 * len(valid) or stamp - self.stamp > 0.024
            or sigma > 0.006 or distance > (size * 0.055) ** 2
            or abs(offset[1]) > size * 0.012
            or not valid[EYE_RIMS].all() or not valid[LIP_RIMS].all()
        ):
            return False
        delta -= offset
        checks = np.concatenate(
            [
                delta[UPPER].mean(1),
                delta[LOWER].mean(1),
                delta[IRIS].mean(1),
                delta[LIP_TOP].mean(0, keepdims=True),
                delta[LIP_BOTTOM].mean(0, keepdims=True),
                delta[[135, 510, 175, 546]],
            ]
        )
        local_limit = size * (0.009 if moving else 0.013)
        if not np.isfinite(checks).all() or np.max(np.sum(checks**2, axis=1)) > local_limit**2:
            return False
        x, y = (delta if complete else delta[valid]).T
        return bool(np.mean(x * x + y * y) <= (size * (0.006 if moving else 0.010)) ** 2)


class LocalDetail:
    def __init__(self, target, sigma, valid, scale, K, refined, face):
        # Use the local perspective Jacobian, so head roll and foreshortening do
        # not directly count as opening/closing. Back off at extreme view angles.
        xy = refined[:, :2] / refined[:, 2:]
        self.proj = K[0, 0] * xy + K[:2, 2]
        self.target = target
        self.refined = refined
        self.face = face
        self.jac = (face[:2] - xy[:, :, None] * face[2]) * (K[0, 0] / refined[:, 2:, None])
        quality = np.where(valid, 1 - ramp(sigma / scale, 0.95, 2.1), 0.0)
        quality *= 1 - ramp(scale, 0.006, 0.014)
        quality *= ramp(-face[2, 2], 0.44, 0.76)
        self.quality = quality
        # A well-localized iris is evidence that a narrow eye is still open.
        # Combine relative and absolute uncertainty to handle different crops.
        iris_noise = np.where(valid[IRIS], sigma[IRIS], 0.0).mean(axis=1)
        self.obscured = 0.5 * (
            ramp(iris_noise / scale, 0.48, 0.84) + ramp(iris_noise, 0.002, 0.0036)
        )
        self.lids, self.lid_weight = self.gap(UPPER, LOWER)
        self.mouth, self.mouth_weight = self.gap(LIP_TOP, LIP_BOTTOM)

    def gap(self, top, bottom):
        q = np.minimum(self.quality[top], self.quality[bottom])
        # Subtract the estimated depth component of the pair, then invert
        # the tangent-plane projection (including off-center viewing).
        jac = (self.jac[top] + self.jac[bottom]) * 0.5
        depth = (self.refined[top] - self.refined[bottom]) @ self.face[:, 2]
        delta = self.target[top] - self.target[bottom] - jac[..., 2] * depth[..., None]
        a, b = jac[..., 0], jac[..., 1]
        det = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        good = (q > 0.2) & (np.abs(det) > 1e-5)
        gap = (
            (a[..., 0] * delta[..., 1] - a[..., 1] * delta[..., 0])
            * 1000
            / np.where(good, det, 1.0)
        )
        # A median rejects a single bad pair. Reject the region if the majority
        # of pairs are occluded instead of treating missing points as contact.
        if good.all():
            # Full visibility is common. The same fixed middle element
            # avoids counting and gathering per eye on this path.
            middle = np.sort(gap, axis=-1)[..., top.shape[-1] // 2]
            use = np.isfinite(middle)
        else:
            order = np.sort(np.where(good, gap, np.inf), axis=-1)
            count = np.sum(good, axis=-1)
            middle = np.take_along_axis(order, (count // 2)[..., None], axis=-1)[..., 0]
            use = (count > top.shape[-1] // 2) & np.isfinite(middle)
        return np.where(use, middle, 0.0), np.where(use, q.mean(axis=-1), 0.0)

    def eye_rotations(self, rot, pivots, center, reused):
        """Solve a small angular correction about each eyeball pivot in head space."""
        result = rot.copy()
        for eye, idx in enumerate(IRIS):
            weight = self.quality[idx]
            trust = float(weight.mean() * self.lid_weight[eye] * ramp(self.lids[eye], 2.1, 4.8))
            if trust < 0.08:
                continue
            j = 2 + eye
            pivot = center + self.face @ (pivots[j] - pivots[1])
            vec = (self.refined[idx] - pivot) @ self.face
            # Derivative of a rotated vertex with respect to pitch and yaw.
            jac = self.jac[idx]
            D = np.stack(
                (
                    jac[:, :, 2] * vec[:, 1:2] - jac[:, :, 1] * vec[:, 2:],
                    jac[:, :, 0] * vec[:, 2:] - jac[:, :, 2] * vec[:, :1],
                ),
                axis=-1,
            )
            error = self.target[idx] - self.proj[idx]
            # Reject outlying parts of the ring. Keep GMR as a weak prior.
            dev = error - landmark_median(error.T)
            weight = weight / (1 + (dev**2).sum(1) / max(1.0, float((D**2).sum()) * 0.0003))
            A = D.reshape(-1, 2)
            Aw = A.T * np.repeat(weight, 2)
            H = Aw @ A
            H.flat[::3] += 0.10 * np.trace(H) + 1e-5
            step = np.linalg.solve(H, Aw @ error.ravel())
            step *= trust * (1.0 if reused else 0.84)
            step *= min(1.0, 0.21 / max(1e-6, float(np.linalg.norm(step))))
            update = cv2.Rodrigues(np.array([*step, 0], dtype="f"))[0]
            result[j] = cv2.Rodrigues(update @ cv2.Rodrigues(rot[j])[0])[0].ravel()
        return result

    def apply(self, blend, eyes):
        # Work before neutral/closed calibration. Retain partial closures and
        # independent winks. Looking down by itself should not trigger a blink.
        base = blend[BLINK]
        down = ramp(eyes[[1, 0], 0], 12, 27)
        gap = self.lids + down * 0.9 * ramp(self.lids, 1.4, 3.9)
        near = 1 - ramp(gap, 1.25, 6.25)
        wink = ramp(gap[::-1] - gap, 1.1, 2.4)
        evidence = np.maximum(self.obscured, 1 - ramp(gap, 1.0, 2.35))
        evidence = np.maximum(evidence, wink * ramp(self.obscured, 0.28, 0.66))
        near *= 0.45 + 0.55 * evidence
        closure = np.maximum(near, base * (1.0 + 0.35 * near))
        blend[BLINK] = base + self.lid_weight * (closure - base)
        # Jaw rotation and lip sealing are distinct. Only adjust their difference
        # to reveal a small opening or preserve lip contact with a lowered jaw.
        if self.mouth_weight > 0.05:
            gap = max(0.0, float(self.mouth) - 0.85)
            opening = min(1.0, gap / 34.0)
            jaw, seal = blend[JAW], blend[SEAL]
            difference = jaw - seal
            # Smile and upper/lower lip motion can expose teeth without jaw drop.
            amount = self.mouth_weight * (0.72 - 0.26 * ramp(gap, 6, 16))
            if difference < opening:
                amount *= ramp(gap, 0, 1.5)
                delta = amount * (opening - difference)
                release = min(
                    float(seal), float(delta) * 0.5 + max(0.0, -difference) * amount * 0.5
                )
                jaw += delta - release
                seal -= release
            elif difference > opening:
                contact = self.mouth_weight * 0.95 * (1 - ramp(gap, 0, 2.5))
                seal += max(contact, amount) * (difference - opening)
            blend[JAW] = np.clip(jaw, 0.0, 1.0)
            blend[SEAL] = np.clip(seal, 0.0, 1.0)
        np.clip(blend, 0.0, 1.0, out=blend)
