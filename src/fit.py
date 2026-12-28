"""Online landmark fitting for GNM v4. Uses only CPU BLAS and OpenCV (no JAX)."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.linalg.blas import ssyrk
from scipy.linalg.lapack import sposv

from .detail import (
    EYE_RIMS,
    LIP_RIMS,
    LocalDetail,
    check_layout,
    lengths_2d,
    scratch_median,
)

# After a short loss the averaged face shape is kept, then checked against the
# next fresh estimates. Mean vertex distance in mm, translation removed. Over 8
# estimates one performer reached 3.9 mm at most in the sample clips, typically
# 1.2 to 2.4. Similar faces overlap that range, so never keep it past HOLD_SECONDS.
HOLD_SECONDS = 3.0
CHECK_COUNT = 8
UNSURE_MM = 3.0
OTHER_FACE_MM = 4.0
# A face cut off by the image edge gives a biased shape. Below this visible share,
# keep the shape already learned from the whole face.
WHOLE_FACE = 0.9


class LandmarkFit:
    """Fit small rigid offsets and the most influential PCA modes in one robust step.

    Skin the 729 vertices with Google's 4-joint weights, then linearize perspective
    about the Hybrid estimate. Residuals are in mm at the face, independent of ROI size.
    """

    def __init__(self, path, ids):
        ids = np.asarray(ids, np.int32)
        check_layout(ids)
        with np.load(path, allow_pickle=False) as model:
            if list(model["joint_names"]) != ["neck", "head", "left_eye", "right_eye"]:
                raise ValueError("This fitter requires GNM Head v4")
            # The local bundle keeps only the ordered GLR vertices. Retain the
            # source-model path for development and verify every index on load.
            take = ids
            if "landmark_indices" in model:
                if not np.array_equal(model["landmark_indices"], ids):
                    raise ValueError(
                        "Tracking head and landmark engine have different vertex orders"
                    )
                take = slice(None)
            self.template = model["template_vertex_positions"][take]
            self.joints = model["template_joint_positions"]
            self.jbasis = model["joint_identity_basis"].reshape(253, -1)
            self.identity = np.ascontiguousarray(
                model["vertex_identity_basis"][:, take, :]
            ).reshape(253, -1)
            self.weights = np.ascontiguousarray(model["skinning_weights"][:, take].T)
            self.expr = np.ascontiguousarray(model["expression_basis"][:, take, :]).reshape(383, -1)
            offsets = model["pose_correctives_regressor"].reshape(36, -1, 3)[:, take, :]
            self.correction = (
                np.ascontiguousarray(offsets).reshape(36, -1) if offsets.any() else None
            )
            groups = dict(zip(model["vertex_group_names"], model["vertex_groups"][:, take]))
        self.trust = np.ones(len(ids), dtype=np.float32)
        self.trust[groups["eyes"] > 0] = 0.15
        self.trust[groups["ears"] > 0] = 0.4
        self.trust[groups["tongue"] > 0] = 0.28
        lids = (groups["left_orbital_region"] + groups["right_orbital_region"]) > 0
        self.trust[lids] = 3.0
        self.trust[(groups["upper_lip"] + groups["lower_lip"]) > 0] = 2.1
        self.trust[EYE_RIMS] = 5.0
        self.trust[LIP_RIMS] = 4.0
        # Preserve all remaining coefficients from Hybrid. The low-energy tail is
        # intentionally excluded from the online solve to avoid fitting pixel noise.
        self.active = np.r_[0:20, 100:120, 200:252, 350:358]
        self.basis = np.ascontiguousarray(self.expr[self.active].T.reshape(len(ids), 3, -1) * 1000)
        self.diag = np.r_[np.full(len(self.active), 9.0), [6.0, 6.0, 1.0, 2.0, 2.0, 2.0]].astype(
            "f"
        )
        # The constant identity blocks only need to be filled once. All variable
        # entries are overwritten for every new neural prior.
        self._rigid = np.zeros((len(ids), 3, 6), np.float32)
        self._rigid[:, :, :3] = np.eye(3, dtype="f")
        self._projection = np.broadcast_to(np.eye(2, 3, dtype="f"), (len(ids), 2, 3)).copy()
        self._design = np.empty((len(ids), 2, len(self.diag)), dtype=np.float32)
        self._weighted = np.empty((2 * len(ids), len(self.diag)), dtype=np.float32)
        self._system = np.empty((len(self.diag), len(self.diag)), dtype="f", order="F")
        self.reset()

    def reset(self):
        self._linear_prior = self._linear_geometry = None
        self.count = 0
        self.mean = None
        self.previous = None
        self.held = None
        self.recent = []
        self.partial = False  # Only cut-off faces have contributed to the mean so far.

    def release(self):
        """Forget the motion after a short loss, but not the shape of the face."""
        self._linear_prior = self._linear_geometry = None
        self.previous = None
        if self.mean is not None:
            if self.held is None:
                self.held = self.mean
            self.recent = []

    def _check_shape(self, ident):
        """Start over if somebody else took the seat during the loss."""
        self.recent.append(ident)
        if len(self.recent) < CHECK_COUNT:
            return
        shape = np.mean(self.recent, axis=0)
        offset = ((shape - self.held) @ self.identity).reshape(-1, 3) * 1000
        offset -= offset.mean(axis=0)
        distance = np.sqrt((offset**2).sum(axis=1)).mean()
        if distance > OTHER_FACE_MM:
            self.mean, self.count = shape, CHECK_COUNT
        elif distance > UNSURE_MM:
            # Give the following estimates about half of the average.
            self.count = min(self.count, 12)
        self.held = None
        self.recent = []

    def skin(self, ident, exp, rot, trans, reused, whole=True):
        if not reused:
            if self.mean is None:
                self.partial = not whole
            elif self.partial and whole:
                # Let the first complete views outweigh the provisional shape.
                self.partial = False
                self.count = min(self.count, 4)
            reused = not whole and not self.partial
        if not reused:
            self.count += 1
        update = self.count <= 24 or self.count % 12 == 0
        if not reused and (update or self.held is not None):
            ident = ident / max(1, float(np.sqrt(np.mean(ident**2))) / 1.5)
            if self.mean is None:
                self.mean = ident
            elif update:
                a = 1 / self.count if self.count <= 24 else 0.03
                self.mean = (1 - a) * self.mean + a * ident
            if self.held is not None:
                self._check_shape(ident)
            self.neutral = self.template + (self.mean @ self.identity).reshape(-1, 3)
            self.pivots = self.joints + (self.mean @ self.jbasis).reshape(4, 3)
        pose = np.array([cv2.Rodrigues(v)[0] for v in rot], dtype=np.float32)
        local = self.neutral + (exp @ self.expr).reshape(-1, 3)
        if self.correction is not None:
            local += ((pose - np.eye(3, dtype="f")).ravel() @ self.correction).reshape(-1, 3)
        piv = self.pivots
        world = piv.copy()
        world[0] += trans
        for j, p in ((1, 0), (2, 1), (3, 1)):
            pose[j] = pose[p] @ pose[j]
            world[j] = world[p] + pose[p] @ (piv[j] - piv[p])
        shifts = world - (pose @ piv[:, :, None])[:, :, 0]
        R = (self.weights @ pose.reshape(4, 9)).reshape(-1, 3, 3)
        points = (R @ local[:, :, None])[:, :, 0] + self.weights @ shifts
        return points, R, pose[1], world[1]

    def linearize(self, g, reused, whole=True):
        # The prior and identity mean are fixed until the next estimate.
        # Cache only the projection geometry, never image residuals or fitted motion.
        if reused and self._linear_prior is g:
            return self._linear_geometry
        self._linear_prior = self._linear_geometry = None
        points, rotations, face, center = self.skin(
            g.identity[0], g.expression[0], g.rotations[0], g.translation[0], reused, whole
        )
        if points[:, 2].min() < 0.03:
            return None
        xy = points[:, :2] / points[:, 2:]
        # Rigid motion around the head pivot. Translation in mm, angles in 0.01 rad.
        x, y, z = ((points - center) * 10).T
        rigid = self._rigid
        rigid[:, 0, 4] = z
        rigid[:, 0, 5] = -y
        rigid[:, 1, 3] = -z
        rigid[:, 1, 5] = x
        rigid[:, 2, 3] = y
        rigid[:, 2, 4] = -x
        proj = self._projection
        proj[:, :, 2] = -xy
        design = self._design
        np.matmul(proj @ rotations, self.basis, out=design[:, :, :-6])
        np.matmul(proj, rigid, out=design[:, :, -6:])
        A = design.reshape(len(points) * 2, -1)
        self._linear_geometry = points, rotations, face, center, xy, A
        self._linear_prior = g
        return self._linear_geometry

    def _solve(self, A, err, combined, prior):
        # Weight each pair of image coordinates together. SSYRK writes
        # only the upper triangle consumed by SPOSV. Both calls overwrite
        # the same session-local scratch, including the previous factor.
        Aw = self._weighted
        shape = len(combined), 2, A.shape[1]
        np.multiply(A.reshape(shape), np.sqrt(combined)[:, None, None], out=Aw.reshape(shape))
        system = ssyrk(1.0, Aw.T, c=self._system, lower=0, overwrite_c=True)
        system.ravel(order="K")[:: len(self.diag) + 1] += self.diag
        b = A.T @ (err.reshape(-1, 2) * combined[:, None]).ravel()
        _, delta, info = sposv(system, b + prior, lower=0, overwrite_a=True, overwrite_b=True)
        if info:
            raise np.linalg.LinAlgError(f"GNM fit failed (SPOSV info={info})")
        return delta

    def run(self, g, target, sigmas, valid, K, reused=False, *, median=None):
        complete = valid.all()
        whole = complete or np.count_nonzero(valid) >= WHOLE_FACE * len(valid)
        geometry = self.linearize(g, reused, whole)
        if geometry is None:
            return None
        points, rotations, face, center, xy, A = geometry
        exp = g.expression[0].copy()
        f = K[0, 0]
        scale = np.maximum(np.median(sigmas[valid]) if median is None else median, 1.0e-6)
        confidence = 2 / (1 + (sigmas / scale) ** 2)
        if not complete:
            confidence = np.where(valid, confidence, 0)
            target = np.where(valid[:, None], target, 0)
        weight = self.trust * confidence
        residual = target - (xy * f + K[:2, 2])
        before = float(scratch_median(lengths_2d(residual if complete else residual[valid])))
        err = (residual * (points[:, 2:] * (1000 / f))).ravel()
        # Iteratively reweight large residuals. Downweight partially occluded landmarks.
        prior = np.zeros(A.shape[1], np.float32)
        if self.previous is not None:
            prior[:-6] = 2.75 * (self.previous - exp[self.active])
        estimate = err
        for iteration in range(2):
            robust = np.minimum(
                1.0, 3.0 / np.maximum(0.001, lengths_2d(estimate.reshape(-1, 2)))
            )
            delta = self._solve(A, err, weight * robust, prior)
            if iteration == 0:
                estimate = err - A @ delta
        delta[:-6] = np.clip(delta[:-6], -1.8, 1.8)
        delta[-6:-3] = np.clip(delta[-6:-3], -80, 80)
        delta[-3:] = np.clip(delta[-3:], -14, 14)
        turn = cv2.Rodrigues(delta[-3:] * 0.01)[0]
        corrected = center + delta[-6:-3] * 0.001
        shape = (self.basis @ delta[:-6]) * 0.001
        refined = (points - center + (rotations @ shape[:, :, None])[:, :, 0]) @ turn.T + corrected
        diff = target - (refined[:, :2] / refined[:, 2:] * f + K[:2, 2])
        after = float(scratch_median(lengths_2d(diff if complete else diff[valid])))
        if after <= before and np.isfinite(delta).all():
            exp[self.active] += delta[:-6]
            face, center = turn @ face, corrected
        else:
            after = before
            refined = points
        self.detail = LocalDetail(target, sigmas, valid, scale, K, refined, face)
        self.rotations = self.detail.eye_rotations(g.rotations[0], self.pivots, center, reused)
        return exp, face, center, before, after
