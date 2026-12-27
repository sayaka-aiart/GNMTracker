"""Native Windows pipeline for a single performer. No network or camera I/O here."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, replace

from .paths import MODELS, modules

modules()
import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from gnm.prediction.predictors import gmr, landmarks
from gnm.prediction.predictors.core.camera import PinholeIntrinsics
from gnm.shape.conversion.openxr.pca_to_openxr.eye_look_converter import (
    EyeLookConverter,
)
from gnm_live.trt_backend import TensorRTBackend
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from . import area, cheeks, geometry, openxr
from .detail import ANCHORS, PriorCache, scratch_median
from .fit import HOLD_SECONDS, LandmarkFit
from .head import head_path
from .outputs import Motion, Retarget
from .streaming import GMR_SIGNATURE, CompactGMR, ReplayBackend, StreamedGMR
from .tongue import Tongue


@dataclass
class Observation:
    """One camera frame and its independent 729-point measurement."""

    bgr: np.ndarray
    points: np.ndarray
    sigma: np.ndarray
    visible: np.ndarray
    roi: np.ndarray
    camera: np.ndarray
    median: np.float32
    span: np.float32
    seconds: float
    prior: dict | None = None  # Per-frame raw GMR outputs, decoded in capture order.
    prepared: dict | None = None
    _reuse_check: tuple | None = None
    pan: bool = False

    def cacheable(self):
        return self.visible[ANCHORS].all() and np.isfinite(self.points).all()

    def reusable(self, cache, stamp):
        if cache.prior is None:
            return False
        # Prefetch and the ordered fit usually check the same immutable pair.
        # An extra inference after a bad fit can change the reference or age.
        key = (stamp, cache.stamp, cache.age, self.pan)
        if self._reuse_check is not None:
            previous_key, points, allowed = self._reuse_check
            if previous_key == key and np.array_equal(points, cache.pts):
                return allowed
        allowed = cache.reusable(
            self.points, self.visible, self.span, float(self.median), stamp, pan=self.pan
        )
        self._reuse_check = key, cache.pts, allowed
        return allowed


@dataclass
class Detection:
    motion: Motion
    points: np.ndarray
    xr: np.ndarray
    before: float
    after: float
    sigma: float
    times: list[float]
    refreshed: bool
    # Owned by this fit. Never attach PCA coefficients to outgoing Motion packets.
    expression: np.ndarray | None = None


def load_detector():
    detector = np.frombuffer((MODELS / "yunet.onnx").read_bytes(), dtype=np.uint8)
    return cv2.FaceDetectorYN.create(
        "onnx", detector, np.empty(0, np.uint8), (320, 320), 0.70
    )


class Mapper:
    def __init__(self):
        path = MODELS / "mapper"
        self.names = json.loads((path / "metadata.json").read_text())["output_expression_names"]
        self.xr_ids = openxr.indices(self.names)
        self.tongue_id = self.names.index("tongue_out")
        self.eyes = EyeLookConverter(self.names)
        self.map = Retarget(self.names)
        # The Windows native loaders cannot reliably open non-ASCII paths.
        self.net = Interpreter(model_content=(path / "model.tflite").read_bytes(), num_threads=1)
        self.net.allocate_tensors()
        self.source = self.net.get_input_details()[0]["index"]
        self.destination = self.net.get_output_details()[0]["index"]

    def forward(self, exp, rot):
        self.net.set_tensor(self.source, np.asarray(exp[None], np.float32))
        self.net.invoke()
        xr = self.eyes(self.net.get_tensor(self.destination)[0], rot[2], rot[3])
        return xr, self.map(xr)


def rgb_crop(bgr, roi, mode):
    # GNM's area prescale and warp act on each channel independently. Convert
    # just the output crop, retaining a single BGR image in the live pipeline.
    source = roi.source_rectangle
    dest = roi.destination_rectangle
    if (
        source.width > dest.width * 2.05
        and source.height > dest.height * 2.05
        and dest.left == dest.top == 0
        and mode in (cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE)
    ):
        # INTER_AREA starts at (0, 0). Keep that origin and its exact sampling
        # grid, omitting only rows/columns past the far end of the bilinear
        # footprint. Never move a border that the output relies on.
        pad = 4 * max(source.width / dest.width, source.height / dest.height)
        right, bottom = int(source.right + pad), int(source.bottom + pad)
        if min(right, bottom) >= 128:
            bgr = bgr[:bottom, :right]
            resized = area.crop(bgr, roi, mode, pad)
            if resized is not None:
                return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return cv2.cvtColor(roi.extract_image(bgr, border_mode=mode), cv2.COLOR_BGR2RGB)


class Tracker:
    def __init__(self, preset="edge", fov=65, *, image_threads=3):
        self.pool = threadpool_limits(limits=1, user_api="blas")
        cv2.setNumThreads(image_threads)
        self.fov = fov
        self.intrinsics_key = None
        self.roi_pts = None
        if preset not in ("edge", "large", "full", "fast", "compact"):
            raise ValueError("Unknown tracker")
        self.adaptive = preset in ("edge", "fast", "compact")
        streaming = preset in ("edge", "compact")
        # Graph replay also pays off with every weight resident. It removes the
        # per-call setup and lets the CPU sleep until the results are copied.
        backend = ReplayBackend if self.adaptive else TensorRTBackend
        self.cache = PriorCache()
        self.predict_lock = threading.Lock()
        model = "large" if preset == "large" else "edge"
        engines = MODELS / "engines"
        self.glr = landmarks.LandmarkModel.from_custom_dir(
            engines / model,
            backend_cls=backend,
            signature="serving_default",
        )
        self.detector = load_detector()
        self.gmr = gmr.GMRModel.from_custom_dir(
            engines / ("gmr_stream" if streaming else "gmr"),
            backend_cls={"edge": StreamedGMR, "compact": CompactGMR}.get(preset, backend),
            signature=GMR_SIGNATURE,
        )
        self.mapper = Mapper()
        self.tongue = Tongue()
        self.puff_ids = [self.mapper.names.index("cheek_puff_" + s) for s in ("l", "r")]
        self.fit = LandmarkFit(
            head_path(MODELS / "head"), self.glr.decoder.metadata.landmark_indices
        )
        self.lost = 0
        self.seen = None  # Capture time of the last tracked frame.

    def prime(self, stop):
        """Initialise fixed-shape inference without touching real images or fit state."""
        if not self.adaptive or stop.is_set():
            return
        self.glr.backend.prime(self.glr.signature)
        if not stop.is_set():
            self.gmr.backend.prime(GMR_SIGNATURE)
        if not stop.is_set():
            self.detector.detect(np.zeros((320, 320, 3), dtype=np.uint8))

    def close(self):
        if self.adaptive:
            try:
                self.glr.backend.close()
            finally:
                self.gmr.backend.close()

    def reset(self):
        self.roi_pts = None
        self.reset_fit()

    def reset_fit(self):
        self.cache.clear()
        self.fit.reset()
        self.tongue = Tongue()
        self.lost = 0
        self.seen = None

    def miss(self):
        self.cache.clear()
        if not self.lost:
            self.tongue = Tongue()
        self.lost += 1
        if self.lost >= 4:
            # A hand passing the face must not restart the shape estimate.
            self.fit.release()
        return None

    def process(self, bgr, stamp=None):
        if stamp is None:
            stamp = time.perf_counter()
        obs = self.extract(bgr)
        result = self.resolve(bgr, stamp, obs)
        if result is None:
            self.roi_pts = None
        return result

    def extract(self, bgr):
        """Only this stage owns detector state and the next image crop."""
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        if self.intrinsics_key != (w, h, self.fov):
            f = np.hypot(w, h) / (2 * np.tan(np.deg2rad(self.fov / 2)))
            self.camera = np.array(((f, 0, w * 0.5), (0, f, h * 0.5), (0, 0, 1)), np.float32)
            self.intrinsics_key = w, h, self.fov
        if self.roi_pts is None:
            ratio = min(320 / w, 320 / h)
            rw, rh = round(w * ratio), round(h * ratio)
            small = np.zeros((320, 320, 3), np.uint8)
            left, top = (320 - rw) // 2, (320 - rh) // 2
            small[top : top + rh, left : left + rw] = cv2.resize(bgr, (rw, rh))
            _, boxes = self.detector.detect(small)
            if boxes is None or not len(boxes):
                return None
            x, y, bw, bh = max(boxes, key=lambda b: b[2] * b[3] * b[-1])[:4]
            region = (
                np.array(
                    [[x - left, y - top - bh * 0.12], [x + bw - left, y + bh - top]], np.float32
                )
                / ratio
            )
            crop = self.glr.roi_from_points(region, image_size=(w, h))
        else:
            try:
                crop = self.glr.roi_from_points(
                    self.roi_pts, image_size=(w, h), clip_to_image=self.glr.crop_to_image
                )
            except ValueError:
                self.roi_pts = None
                return None
        # Static single-face GLR has one image input and no refinement pass.
        # Keep the original GNM decoder and coordinate mapping.
        color = rgb_crop(bgr, crop, self.glr.border_mode)
        raw = self.glr.backend({self.glr.image_key: color[None]}, signature=self.glr.signature)
        landmarks = replace(self.glr.decoder(raw), rois=(crop,))
        pts = np.asarray(landmarks.image_coordinates[0], np.float32)
        sigma = np.asarray(landmarks.normalized_sigmas[0], np.float32).mean(-1)
        x, y = pts.T
        visible = np.isfinite(sigma) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
        count = np.count_nonzero(visible)
        if count < 0.58 * len(visible):
            self.roi_pts = None
            return None
        med = scratch_median(sigma[visible])
        roi = pts if count == len(visible) else pts[visible]
        span = max(np.ptp(roi[:, 0]), np.ptp(roi[:, 1]))
        if float(med) > 0.018 or span < 48:
            self.roi_pts = None
            return None
        self.roi_pts = roi
        return Observation(
            bgr, pts, sigma, visible, roi, self.camera, med, span, time.perf_counter() - t0
        )

    def prepare_crop(self, obs):
        # Run GNM's original area prescale and affine crop ahead of the GPU.
        h, w = obs.bgr.shape[:2]
        roi = self.gmr.roi_from_points(obs.roi, image_size=(w, h))
        camera = PinholeIntrinsics(camera_to_image=obs.camera[None]).crop([roi])
        color = rgb_crop(obs.bgr, roi, self.gmr.border_mode)
        obs.prepared = {self.gmr.image_key: color[None], "camera_to_image": camera.camera_to_image}

    def predict(self, obs):
        # One TensorRT context, shared by prefetch and any fit-triggered retry.
        if obs.prepared is None:
            self.prepare_crop(obs)
        with self.predict_lock:
            result = self.gmr.backend(obs.prepared, signature=GMR_SIGNATURE)
        obs.prepared = None
        # Start the next queued inference before converting joint matrices. Each
        # backend returns owned copies, including when replaying a CUDA graph.
        return result

    def _decode_prior(self, outputs):
        g = self.gmr.decoder(outputs)
        if all(
            np.isfinite(a).all() for a in (g.expression, g.identity, g.rotations, g.translation)
        ):
            return g
        return None

    def recover_prior(self, previous, previous_stamp, current, stamp):
        """Use completed GMR work only when normal landmark reuse is safe.

        The identity fit must already be initialized. No temporal state is
        advanced for the dropped frame. Resolve still fits the current 729
        points, checks the residual and can request a fresh prediction.
        """
        if (
            not self.adaptive
            or self.cache.prior is None
            or self.fit.mean is None
            or self.lost
            or previous_stamp <= self.cache.stamp
            or not previous.cacheable()
        ):
            return
        candidate = PriorCache()
        candidate.remember(True, previous.points, previous_stamp)
        if not current.reusable(candidate, stamp):
            return
        g = self._decode_prior(previous.prior)
        if g is not None:
            candidate.prior = g
            self.cache = candidate

    def resolve(self, bgr, stamp, obs):
        """Consume measurements in capture order. Keep the full fit on every frame."""
        if obs is None:
            return self.miss()
        if self.seen is not None and stamp - self.seen > HOLD_SECONDS:
            self.reset_fit()
        pts, sigma, visible, K, med = obs.points, obs.sigma, obs.visible, obs.camera, obs.median
        t1 = time.perf_counter()
        t0 = t1 - obs.seconds
        size = obs.span
        fit = None
        t2 = t1
        if self.adaptive and obs.reusable(self.cache, stamp):
            fit = self.fit.run(self.cache.prior, pts, sigma, visible, K, reused=True, median=med)
            if fit is None or not np.isfinite(fit[-1]) or fit[-1] > size * 0.015:
                fit = None
            else:
                self.cache.age += 1
        refreshed = fit is None
        if refreshed:
            outputs = obs.prior if obs.prior is not None else self.predict(obs)
            g = self._decode_prior(outputs)
            if g is None:
                return self.miss()
            t2 = time.perf_counter()
            fit = self.fit.run(g, pts, sigma, visible, K, median=med)
            if self.adaptive and obs.cacheable():
                self.cache.remember(g, pts, stamp)
            else:
                self.cache.clear()
        if fit is None:
            return self.miss()
        exp, face, center, before, after = fit
        if not np.isfinite(after) or after > 0.055 * size:
            return self.miss()
        self.fit.previous = exp[self.fit.active]
        t3 = time.perf_counter()
        xr, blend = self.mapper.forward(exp, self.fit.rotations)
        # Convert OpenCV camera (down, forward) to performer (up, towards camera).
        flip = np.array([1, -1, -1], np.float32)
        angles = Rotation.from_matrix(flip[:, None] * face).as_euler("xyz", degrees=True)
        eyes = Rotation.from_rotvec(self.fit.rotations[[3, 2]]).as_euler("xyz", degrees=True)
        self.fit.detail.apply(blend, eyes)
        sample, position = cheeks.measure(
            bgr, pts, sigma, visible, self.fit, face, center, K, angles, median=med, with_position=True
        )
        puff = np.clip(xr[self.puff_ids], 0.0, 1.0)
        pose = np.concatenate((angles, flip * center, eyes.ravel()))
        if not np.isfinite(pose).all() or not np.isfinite(blend).all():
            return self.miss()
        # Keep the original 68 mapper values intact for the native XR monitor.
        extra = np.clip(xr[self.mapper.xr_ids], 0, 1)
        self.tongue.apply(blend, extra, pts, sigma, visible, stamp, bgr)
        self.lost = 0
        self.seen = stamp
        times = (np.diff([t0, t1, t2, t3, time.perf_counter()]) * 1000).tolist()
        return Detection(
            Motion(
                blend, pose, puff, sample, position_sample=position,
                xr=extra,
                geometry_sample=geometry.measure(self.fit, pose, xr[self.mapper.tongue_id]),
                native_xr=np.clip(xr, 0, 1),
            ),
            pts, xr, before, after, float(med), times, refreshed, exp
        )
