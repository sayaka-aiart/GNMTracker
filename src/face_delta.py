"""Hybrid bundled Mapper residuals and sustained cheek puff, before gain and routing.

Both fits use the same 176 inputs, with ARKit in iPhone order and OpenXR and
landmarks in sensor order. Only the last two mouth channels start at the
standard tracker. Neither the reference stream nor the native XR is modified.
"""

import math
from functools import lru_cache
from io import BytesIO

import numpy as np

from . import bundled_mapper
from .chewing import gate
from .outputs import INDEX
from .response import BLEND

KEYS = (
    "cheekPuff",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthLeft",
    "mouthRight",
)
CHANNELS = np.array([INDEX[k] for k in KEYS])
SWAP = np.array([0, 2, 1, 4, 3, 6, 5])
ARKIT = np.r_[5:8, 22:52]
# The exported networks learned this feature permutation, including the two
# shrug slots in reverse order on the second pass. Never swap actual outputs.
ARKIT_MIRROR = BLEND[ARKIT].copy()
ARKIT_MIRROR[ARKIT == INDEX["mouthShrugLower"]] = INDEX["mouthShrugUpper"]
ARKIT_MIRROR[ARKIT == INDEX["mouthShrugUpper"]] = INDEX["mouthShrugLower"]
ARKIT_PAIR = np.stack((ARKIT, ARKIT_MIRROR))
XR = np.r_[2:12, 24:28, 30:57, 61:64]
XR_MIRROR = np.array(
    [
        3,
        2,
        5,
        4,
        7,
        6,
        8,
        9,
        11,
        10,
        24,
        26,
        25,
        27,
        31,
        30,
        33,
        32,
        36,
        37,
        34,
        35,
        39,
        38,
        41,
        40,
        43,
        42,
        46,
        47,
        44,
        45,
        49,
        48,
        50,
        52,
        51,
        54,
        53,
        56,
        55,
        62,
        61,
        63,
    ]
)

# Landmarks are pooled before roll/scale normalization. Keep the input order
# identical to training: face midline, lips, chin, corners, eyes, cheeks.
GROUPS = (
    [0, 1, 3, 4, 7, 8, 68, 452, 149, 520, 146],
    [226, 227, 597, 228, 598],
    [233, 234, 603, 235, 604],
    [91, 474, 92, 108, 109, 487, 116, 494],
    [135],
    [510],
    [175],
    [546],
    [23, 56, 73, 144, 55, 76, 77],
    [409, 441, 457, 518, 440, 460, 461],
    [57, 87, 97, 153, 103],
    [442, 470, 478, 524, 483],
    [15, 16, 17, 25, 26, 34, 35],
    [401, 402, 403, 411, 412, 419, 420],
)
IDS = np.concatenate(GROUPS)
START = np.cumsum([0] + [len(z) for z in GROUPS[:-1]])
SIZE = np.array([len(z) for z in GROUPS], dtype=np.float32)
REFLECT = [0, 1, 2, 3, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12]


@lru_cache(maxsize=1)
def load():
    data = bundled_mapper.DELTA_PATH.read_bytes()
    bundled_mapper.verify_delta(data)
    with np.load(BytesIO(data), allow_pickle=False) as f:
        return {name: f[name] for name in f.files}


def _geometry(points, sigma):
    """Compute both orientations in the same eye-relative coordinate system."""
    centers = np.add.reduceat(points[IDS], START, axis=0) / SIZE[:, None]
    quality = np.add.reduceat(sigma[IDS], START) / SIZE
    p = np.stack((centers, centers[REFLECT]))
    p[1, :, 0] *= -1
    uncertainty = np.log(np.maximum(np.stack((quality, quality[REFLECT])), 0.0001))
    d = p[:, 6] - p[:, 7]
    w = np.maximum(32**2, (d * d).sum(1))
    x, y = (p - p[:, :1]).transpose(2, 0, 1)
    h = (x * d[:, :1] + y * d[:, 1:2]) / w[:, None]
    vertical = (x * d[:, 1:2] - y * d[:, :1]) / w[:, None]
    mx = 0.5 * (h[:, 1] + h[:, 2])
    my = 0.5 * (vertical[:, 1] + vertical[:, 2])
    fx = 0.5 * (h[:, 4] + h[:, 5])
    fy = 0.5 * (vertical[:, 4] + vertical[:, 5])
    mid = 0.5 * (h[:, 6] + h[:, 7])
    ey = 0.5 * (vertical[:, 6] + vertical[:, 7])
    V = [
        h[:, 4] - h[:, 5],
        vertical[:, 1] - vertical[:, 2],
        fy - my,
        vertical[:, 4] - vertical[:, 5],
        vertical[:, 4] - my,
        vertical[:, 5] - my,
        fx - mx,
        mx,
        h[:, 1],
        h[:, 2],
        h[:, 3],
        fx,
        mx - h[:, 3],
        mx - mid,
        fx - mid,
        vertical[:, 3] - my,
        vertical[:, 1] - vertical[:, 3],
        my,
        vertical[:, 1] - ey,
        vertical[:, 2] - ey,
        fy - ey,
        h[:, 1] - h[:, 2],
    ]
    for i in (8, 10, 12):
        V.extend(
            [
                h[:, i] - h[:, i + 1],
                vertical[:, i] + vertical[:, i + 1] - 2 * my,
                vertical[:, i] - vertical[:, i + 1],
                h[:, i] + h[:, i + 1] - 2 * mid,
            ]
        )
    for i in (8, 10):
        V.extend(
            [
                h[:, i] - h[:, 12],
                h[:, 13] - h[:, i + 1],
                h[:, i] - h[:, i + 1] - h[:, 12] + h[:, 13],
                h[:, i] + h[:, i + 1] - h[:, 12] - h[:, 13],
            ]
        )
    geom = np.stack(V, axis=1)
    return geom, uncertainty


def _infer(model, x, base):
    # Two orientations for each of four networks per fit. Avoid starting
    # multiple BLAS workers for these very small matrix products.
    h = np.clip((x[None] - model["mean"][:, None]) * model["scale"][:, None], -4, 4)
    for i in ("1", "2", "3"):
        h = np.einsum("nki,nij->nkj", h, model["w" + i]) + model["b" + i][:, None]
        if i != "3":
            np.maximum(h, 0, out=h)
    paired = h + base
    return 0.5 * (paired[:, 0] + paired[:, 1, SWAP])


def _unit(x):
    return np.clip(x, 0.0, 1.0)


def _calibrate(predictions, b, jaw, trust):
    # Each fit includes a pair focused on active gestures, and a second
    # pair weighted toward rare frowns.
    a, d = [_unit((p + q) * 0.5) for p, q in (predictions[:2], predictions[2:])]
    pred = 0.5 * (a + d)
    pred[1:3] = a[1:3]
    pred[3:5] = 0.25 * a[3:5] + 0.75 * d[3:5]
    down = (pred[3:5] - pred[1:3]).mean()
    pred[3:5] += 0.5 * _unit((down - 0.01) / 0.05) * np.maximum(0, b[3:5] - pred[3:5])
    delta = pred - b
    if delta[0] > 0:
        delta[0] *= (
            _unit((b[0] - 0.075) / 0.065)
            * _unit((pred[0] - 0.12) / 0.25)
            * _unit((0.40 - jaw) / 0.18)
        )
    delta[5:] *= _unit((0.60 - jaw) / 0.25)
    # Keep the unattenuated cheek estimate for the sustained-puff test.
    return _unit(b + delta * trust), float(pred[0])


def _fuse(base, first, expanded):
    # The two-take model preserves larger movements. Near rest, prefer
    # the four-take fit to limit unintended sideways movement.
    y = expanded.copy()
    evidence = _unit((min(first[0], expanded[0]) - 0.07) / 0.21)
    y[0] += evidence * max(first[0] - expanded[0], 0.0)
    strength = _unit((expanded[5:] - 0.20) / 0.20)
    y[5:] += 0.75 * strength * (first[5:] - expanded[5:])

    # Keep some of the original amplitude only when both fits agree.
    def falling(x):
        return (x[3:5] - x[1:3]).mean()

    agreed = _unit((min(falling(first), falling(expanded)) - 0.005) / 0.045)
    y[3:5] += 0.60 * agreed * np.maximum(0.0, base[3:5] - y[3:5])
    return _unit(y)


class CheekHold:
    """Accumulate evidence of a sealed, inflated mouth for one capture stream."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.confidence = 0.0
        self.target = 0.0
        self.contour = 0.0

    def step(self, now, puff, first, expanded, trust, geometry, xr, ref, prediction):
        if now is None or not math.isfinite(now) or trust <= 0:
            self.reset()
            return puff
        # Unmirrored eye-relative measurements from _geometry. The difference
        # in bilateral span compares the outer cheeks with the upper face.
        width, gap, height = map(float, geometry[:3])
        rim = float(geometry[26] - geometry[30])
        chin = float(xr[8])
        pucker = float(xr[40] + xr[41]) * 0.5
        opening = float(ref[INDEX["jawOpen"]] - ref[INDEX["mouthClose"]])
        smile = float(prediction[CHANNELS[1]] + prediction[CHANNELS[2]]) * 0.5
        standard = float(ref[CHANNELS[0]])
        base = float(prediction[CHANNELS[0]])

        seal = (1 - gate(opening, 0.044, 0.14)) * (1 - gate(abs(gap), 0.049, 0.097))
        quality = seal * float(trust) * (1 - gate(smile, 0.24, 0.44))
        dt = now - self.last if self.last is not None else 0.0
        if not 0 < dt <= 0.10 or quality <= 0.035:
            self.reset()
            self.last = now
            return puff
        self.last = now

        # A smile or overlapping lips can also give a narrow mouth. Look
        # for independent cheek motion before increasing either estimate.
        relaxed = 1 - gate(smile, 0.145, 0.245)
        support = max(gate(standard, 0.14, 0.54), relaxed)
        contact = gate(gap, -0.012, 0.0)
        weaker = min(first, expanded)
        estimate = 0.55 * weaker + 0.45 * max(first, expanded)
        shape = (1 - gate(height, 0.001, 0.026)) * gate(rim, -0.027, 0.022)
        agreement = gate(estimate, 0.115, 0.235) * gate(base, 0.078, 0.142)
        agreement *= max(gate(weaker, 0.10, 0.20), 0.90 * gate(estimate, 0.21, 0.36))
        agreement *= max(shape, gate(estimate, 0.27, 0.44))
        agreement *= contact * max(support, 1 - gate(chin, 0.06, 0.23))
        evidence = agreement * quality
        if estimate < 0.145 or (estimate < 0.215 and base < 0.15) or quality < 0.25:
            self.confidence = 0.0
        tau = 0.245 if evidence > self.confidence else 0.135
        self.confidence += (evidence - self.confidence) * -math.expm1(-dt / tau)

        # Smooth the target, then gate it with the current frame. A brief
        # spike cannot latch a peak, and relaxing the mouth releases it.
        compact = 1 - gate(width, 0.395, 0.519)
        amount = 0.31 + 0.38 * compact + 0.13 * gate(base, 0.115, 0.192)
        amount += 0.055 * gate(estimate, 0.23, 0.56) + 0.05 * gate(pucker, 0.24, 0.4)
        self.target += (amount - self.target) * -math.expm1(-dt / 0.11)
        weight = gate(self.confidence, 0.68, 0.88)
        weight *= gate(estimate, 0.10, 0.185) * gate(base, 0.083, 0.135)
        weight *= gate(quality, 0.08, 0.78) * gate(puff, 0.105, 0.198)
        weight *= 1 - gate(abs(gap), 0.033, 0.060)
        weight *= max(gate(pucker, 0.255, 0.41), 1 - gate(width, 0.454, 0.480))
        weight *= 1 - 0.70 * gate(width, 0.448, 0.515)
        weight *= max(0.35, gate(pucker, 0.08, 0.26))
        sustained = puff + weight * max(0.0, self.target - puff)

        # The standard tracker can see a bulge even when both fits are low.
        pursed = gate(pucker, 0.18, 0.40) * (1 - gate(width, 0.452, 0.515))
        bulge = gate(rim, -0.023, 0.028) * (1 - gate(height, 0.012, 0.034))
        measured = gate(standard, 0.20, 0.78)
        pressure = (
            quality
            * pursed
            * max(gate(chin, 0.115, 0.305) * bulge, measured * gate(chin, 0.04, 0.21))
        )
        pressure *= support * contact
        target = pressure * (0.60 + 0.13 * measured + 0.085 * gate(rim, 0.004, 0.04))
        tau = 0.100 if target > self.contour else 0.095
        self.contour += (target - self.contour) * -math.expm1(-dt / tau)
        contour = self.contour * min(1.0, 0.34 + 2.7 * pressure)
        return min(1.0, max(sustained, contour))


def predict(found, standard, prediction, profile, *, cheek_hold=None, now=None, fallback=None):
    """Return seven unscaled iPhone-side values or None for the ordinary mapping.

    prediction must come from the bundled Mapper. fallback holds the values and
    selection of another Mapper, taking over as the measurement loses trust.
    """
    if found is None or not found.hybrid:
        return None
    model = load()
    if not np.array_equal(found.landmark_ids, model["landmark_ids"]):
        return None
    points = np.asarray(found.points, np.float32)
    sigma = np.asarray(found.landmark_sigma, np.float32)
    visible = np.asarray(found.landmark_visible, bool)
    pose = np.asarray(found.motion.pose[:3], np.float32)
    xr = np.asarray(found.xr, np.float32)
    if (
        points.shape != (729, 2)
        or sigma.shape != (729,)
        or visible.shape != (729,)
        or xr.shape != (68,)
        or pose.shape != (3,)
        or visible[IDS].mean() < 0.9
    ):
        return None
    if not all(np.isfinite(x).all() for x in (points[IDS], sigma[IDS], pose, xr[XR])):
        return None
    geometry, uncertainty = _geometry(points, sigma)
    trust = _unit(
        min(
            (45.0 - abs(pose[1])) / 10.0,
            (38.0 - abs(pose[0])) / 10.0,
            (0.021 - np.exp(uncertainty[0, 1:6]).mean()) / 0.008,
        )
    )
    if not trust:
        return None

    # Match mapper_data.snapshot, undo per-output scaling and apply it
    # exactly once in MapperOverride after the left/right conversion.
    ref = np.array(standard.blend, dtype=np.float32, copy=True)
    if standard.cheeks is not None:
        ref[CHANNELS[0]] = max(standard.cheeks)
    if not profile.iphone_axes:
        ref = ref[BLEND]
    gain = np.asarray(profile.gains, np.float32)[BLEND] * (profile.strength / 110.0)
    np.divide(ref, gain, out=ref, where=gain > 0)
    ref[gain <= 0] = 0.0
    np.clip(ref, 0.0, 1.0, out=ref)
    b = prediction[CHANNELS].copy()
    b[5:] = ref[CHANNELS[5:]]
    base = np.stack((b, b[SWAP]))
    x = np.concatenate(
        (
            base,
            prediction[ARKIT_PAIR],
            geometry,
            pose[None] * np.array([[1, 1, 1], [1, -1, -1]], np.float32),
            uncertainty,
            np.stack((xr[XR], xr[XR_MIRROR])),
            ref[ARKIT_PAIR],
        ),
        axis=1,
    ).astype(np.float32, copy=False)
    if not np.isfinite(x).all():
        return None
    y = _infer(model, x, base)
    jaw = ref[INDEX["jawOpen"]]
    first, first_puff = _calibrate(y[:4], b, jaw, trust)
    expanded, expanded_puff = _calibrate(y[4:], b, jaw, trust)
    result = _fuse(b, first, expanded)
    if cheek_hold is not None:
        result[0] = cheek_hold.step(
            now,
            float(result[0]),
            first_puff,
            expanded_puff,
            trust,
            geometry[0],
            xr,
            ref,
            prediction,
        )
    if fallback is not None:
        # Without this the output would jump once trust reaches zero.
        values, selected = fallback
        own = np.where(selected, values, ref)[CHANNELS]
        result += (1.0 - trust) * (_unit(own) - result)
    return result
