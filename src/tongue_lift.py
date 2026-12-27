"""CPU tongue curl estimation. Only scalar observations leave the tracking thread."""

import math
from collections import deque
from typing import NamedTuple

import cv2
import numpy as np

from . import bundled_mapper
from .chewing import gate

# Mouth-width coordinates, aligned with the line between the two lip corners.
_GRID = np.stack(np.meshgrid(np.linspace(-.74, .74, 72), np.linspace(-.56, .78, 64)), -1).astype("f")[8:]
_FLOOR = np.array([6., .02, .02], dtype="f")


class Evidence(NamedTuple):
    score: float
    crown: float
    fill: float
    x: float
    y: float
    gap: float
    depth: float


class CurlModel:
    def __init__(self):
        import onnxruntime as ort

        data = bundled_mapper.LIFT_PATH.read_bytes()
        bundled_mapper.verify_lift(data)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])

    def measure(self, bgr, basis, center, landmarks, mask):
        # Use the same alignment as the color bands, at the model's native sampling density.
        grid = (_GRID @ basis + center).astype("f", copy=False)
        height, width = bgr.shape[:2]
        if not (grid.min() >= 0 and grid[..., 0].max() < width - 1 and grid[..., 1].max() < height - 1):
            return None
        if not np.isfinite(landmarks).all():
            return None
        upper, lower, tip = ((landmarks - center) @ basis.T) / (basis[0] @ basis[0])
        patch = cv2.remap(bgr, grid, None, cv2.INTER_LINEAR)
        b, g, r = patch.astype("f").transpose(2, 0, 1)
        color = np.stack([(b + 2*g + r)*.25, (r - g)/(r + 35.), (b - g)/(r + 35.)], 2)
        z = cv2.resize(color, (36, 28), interpolation=cv2.INTER_AREA)
        z = np.clip((z - z.mean((0, 1))) / (z.std((0, 1), ddof=1) + _FLOOR), -3, 3)
        batch = np.ascontiguousarray(np.stack([z, z[:, ::-1]]).transpose(0, 3, 1, 2))
        score = self.session.run(None, {"mouth": batch})[0][0]
        return Evidence(float(score), float(mask[12:16].mean(0).max()), float(mask[16:20, 6:-6].mean()),
                        float(tip[0]), float(tip[1]), float(lower[1] - upper[1]), float(tip[1] - lower[1]))


def _support(obs, reach, fall, velocity, side, up, down):
    """Combine tip position with upper-lip color, separating a broad open jaw from a fold."""
    p, crown, fill, x, y, gap, depth = obs
    middle = (1 - gate(abs(x), .10, .275)) * (1 - gate(side, .12, .40))
    fold = gate(reach, .24, .42) * gate(gap, .125, .23) * (1 - gate(y, .305, .395))
    fold *= (1 - gate(depth, .046, .103)) * middle * gate(fill, .72, .96) * gate(crown, .44, .88)
    central = gate(p, .023, .076) * gate(fold, .08, .74)

    steady = gate(fill, .73, .92) * gate(fill, .88, .98) * gate(crown, .58, .92)
    steady *= (1 - gate(side, .12, .4)) * (1 - gate(abs(x), .12, .27)) * (1 - gate(velocity, 1.15, 3.5))
    native = gate(up, .001, .008) * gate(fill, .61, .84) * (1 - gate(depth, .015, .09)) * gate(crown, .14, .30)
    cue = gate(reach, .27, .445) * (1 - gate(fall, 1., 3.)) * gate(gap, .13, .235)
    cue *= (1 - gate(y, .315, .42)) * (1 - gate(depth, .06, .115)) * (1 - gate(down, .17, .30))
    return max(central, gate(p, .04, .13) * gate(cue * max(steady, native), .12, .78))


class CurlFilter:
    """Causal correction in default gain units, with no look-ahead or stored images."""

    def __init__(self):
        self.history = deque()
        self.recovery = self.score = self.diagonal = 0.

    def step(self, obs, now, dt, reach, side, up, down, smooth):
        p, crown, fill, x, y, gap, depth = obs
        if not dt:
            self.history.clear()
        last, last_x = self.history[-1][1:] if self.history else (reach, x)
        self.history.append((now, reach, x))
        while now - self.history[0][0] > .13:
            self.history.popleft()
        # While rolling over the lip a visible tip may briefly lose forward projection.
        recent = max(v - .288 * (now - stamp) for stamp, v, _ in self.history)
        available = max(gate(reach, .14, .37), gate(recent, .14, .33) * gate(p, .12, .28))
        rate = 1 / dt if dt else 0.
        geometry = _support(obs, reach, (last - reach)*rate, abs(x - last_x)*rate, side, up, down)
        amount = min(.39, max(0., (p - .019)*1.12))
        amount += geometry * max(0., .275 - amount) * .92
        amount *= 1 - gate(gap, .355, .475) * gate(down, .01, .115) * .85

        # Diagonal lift needs sustained support as the tongue sweeps sideways.
        diagonal = gate(reach, .52, .65) * gate(side, .17, .34) * gate(crown, .42, .7) * gate(fill, .55, .74)
        diagonal *= (1 - gate(gap, .38, .45)) * gate(p, .026, .097) * (1 - gate(depth, .012, .053))
        diagonal *= (1 - gate(y, .32, .38)) * (1 - gate(down, .15, .24))
        self.diagonal += (diagonal - self.diagonal) * (-math.expm1(-dt / .075) if dt else 1.)
        amount = max(amount, diagonal * gate(self.diagonal, .18, .7) * .266)
        lateral = gate(side, .12, .29) * (1 - gate(reach, .49, .65)) * (1 - gate(up, .033, .065))
        amount *= 1 - .35 * lateral * (1 - gate(p, .28, .34) * .45)

        # Retract promptly and protect a downward sweep across the midline.
        self.score += (p - self.score) * (-math.expm1(-dt / .09) if dt else 1.)
        amount *= 1 - .78 * gate(self.score - p, .012, .053) * (1 - gate(p, .09, .23))
        cross = max(gate((abs(last_x) - abs(x))*rate, 1., 3.), 1 - gate(reach, .28, .40))
        conflict = gate(down, .046, .11) * (1 - gate(p, .10, .18)) * cross
        alpha = -math.expm1(-dt / (.024 * smooth)) if dt and smooth else 1.
        self.recovery += alpha * (amount * available - self.recovery)
        return self.recovery * (1 - conflict)
