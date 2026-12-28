"""Predict the v4 prior from Edge landmarks using the bundled CPU regressors."""

from io import BytesIO
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import bundled_mapper


class MotionEstimator:
    def __init__(self, ids):
        weights = bundled_mapper.HYBRID_PATH.read_bytes()
        bundled_mapper.verify_hybrid(weights)
        with np.load(BytesIO(weights), allow_pickle=False) as data:
            if not np.array_equal(data["ids"], ids):
                raise ValueError("Unexpected order of GNM v4 Edge landmarks")
            self.mean, self.inv = data["head_mean"], 1.0 / data["head_scale"]
            self.offset, self.spread = data["head_offset"], data["head_spread"]
            self.layers = [(data[f"head_w{i}"], data[f"head_b{i}"]) for i in (0, 2, 4)]
            self.mu, self.down, self.up, self.bias = (
                data[k] for k in ("mean", "down", "up", "bias")
            )

    def estimate(self, xy, K):
        # Express perspective and pixel positions in the same eye-aligned basis
        # used to train the 383-coefficient student. Keep the true camera ray.
        if not np.isfinite(xy).all() or not np.isfinite(K).all():
            return None
        a = (xy[175] + xy[186]) * 0.5
        b = (xy[546] + xy[557]) * 0.5
        mid = (a + b) * 0.5
        dx, dy = a - b
        d = np.hypot(dx, dy)
        if d < 6 or K[0, 0] <= 0:
            return None
        c, s = dx / d, dy / d
        basis = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]], np.float32)
        ray = np.ones(3, np.float32)
        ray[:2] = (mid - K[:2, 2]) / K[0, 0]
        src = np.empty(1461, np.float32)
        plane = src[:1458]
        plane[:] = ((xy - mid) @ basis[:2, :2] * (64 / d)).ravel()
        # Permit three-quarter views with foreshortened eyes.
        if np.max(np.abs(plane)) > 480:
            return None
        src[-3:-1] = basis[:2, :2] @ ray[:2]
        src[-1] = d / K[0, 0]
        exp = ((plane - self.mu) @ self.down) @ self.up + self.bias
        x = (src - self.mean) * self.inv
        for w, bias in self.layers[:2]:
            x = x @ w + bias
            x /= 1.0 + np.exp(np.clip(-x, -60, 60))
        w, bias = self.layers[2]
        y = (x @ w + bias) * self.spread + self.offset
        if not np.isfinite(y).all() or not np.isfinite(exp).all():
            return None
        if y[3] < 0.019 or y[3] > 0.092 or np.max(np.abs(y[:3])) > 1.5:
            return None
        face = basis @ Rotation.from_euler("xyz", y[:3]).as_matrix().astype(np.float32)
        center = ray * (y[3] / src[-1]) - face @ y[4:7]
        local = y[7:16].reshape(3, 3)
        neck = face @ cv2.Rodrigues(local[0])[0].T
        rot = np.empty((4, 3), np.float32)
        rot[0] = cv2.Rodrigues(neck)[0].ravel()
        rot[1:] = local
        np.clip(rot[2:], -0.75, 0.75, out=rot[2:])
        return exp, y[16:], rot, center, neck

    def predict(self, obs, fit):
        # The eye corners may lie past the image edge, where the detector still places them.
        v = self.estimate(obs.points, obs.camera)
        if v is None:
            return None
        exp, ident, rot, center, neck = v
        # Translation is relative to the neck in the common v4 skinning function.
        # Use the running shape for this conversion once the first frame is valid.
        piv = (
            fit.pivots
            if fit.mean is not None
            else fit.joints + (ident @ fit.jbasis).reshape(4, 3)
        )
        translation = center - piv[0] - neck @ (piv[1] - piv[0])
        return SimpleNamespace(
            identity=ident[None],
            expression=exp[None],
            rotations=rot[None],
            translation=translation[None],
        )
