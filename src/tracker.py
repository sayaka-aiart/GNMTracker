"""Native Windows pipeline for a single performer. No network or camera I/O here."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace

from .paths import MODELS, modules

modules()
import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from gnm.prediction.predictors import landmarks
from gnm.shape.conversion.openxr.pca_to_openxr.eye_look_converter import (
    EyeLookConverter,
)
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from . import area, cheeks, geometry, openxr
from .detail import scratch_median
from .hybrid import MotionEstimator
from .fit import HOLD_SECONDS, LandmarkFit
from .head import head_path
from .outputs import Motion, Retarget
from .directml import DirectMLBackend
from .tongue import Tongue, lift_measurements
from .tongue_lift import CurlModel

# Smallest share of the landmarks inside the image. The detector was trained on crops that
# reach past the image edge, so it still places the hidden part of a face that is cut off.
MIN_VISIBLE = 0.35


@dataclass
class Observation:
    """One camera frame and its independent 729-point measurement."""

    points: np.ndarray
    sigma: np.ndarray
    visible: np.ndarray
    camera: np.ndarray
    median: np.float32
    span: np.float32
    seconds: float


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
    # Per-point quality for comparison recordings, not the scalar median above.
    landmark_sigma: np.ndarray | None = None
    landmark_visible: np.ndarray | None = None
    landmark_ids: np.ndarray | None = None
    hybrid: bool = True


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
        self.jaw_id = self.names.index("jaw_drop")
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
    def __init__(self, fov=65, *, image_threads=3):
        self.pool = threadpool_limits(limits=1, user_api="blas")
        cv2.setNumThreads(image_threads)
        self.fov = fov
        self.intrinsics_key = None
        self.roi_pts = None
        self.glr = landmarks.LandmarkModel.from_custom_dir(
            MODELS / "v4_0/landmarks/head/edge_xxs", backend_cls=DirectMLBackend,
            signature="serving_default",
        )
        try:
            self.landmark_ids = np.array(self.glr.decoder.metadata.landmark_indices, dtype=np.int32)
            self.landmark_ids.setflags(write=False)
            self.detector = load_detector()
            self.estimator = MotionEstimator(self.landmark_ids)
            self.curl_model = CurlModel()
            self.mapper = Mapper()
            self.puff_ids = [self.mapper.names.index("cheek_puff_" + s) for s in ("l", "r")]
            self.fit = LandmarkFit(head_path(MODELS / "head"), self.landmark_ids)
            self.reset()
        except Exception:
            self.glr.backend.close()
            raise

    def prime(self, stop):
        if not stop.is_set():
            self.glr.backend.prime(self.glr.signature)
        if not stop.is_set():
            self.detector.detect(np.zeros((320, 320, 3), dtype=np.uint8))

    def close(self):
        self.glr.backend.close()

    def reset(self):
        self.roi_pts = None
        self.reset_fit()

    def reset_fit(self):
        self.fit.reset()
        self.tongue = Tongue()
        self.lost = 0
        self.seen = None

    def miss(self):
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

    def find_face(self, bgr):
        """Return the corners of the largest face, or None."""
        h, w = bgr.shape[:2]
        # YuNet misses most faces cut off by the image edge. Search once more with
        # an empty margin around the image, but only if the usual search fails.
        for zoom in (1.0, 2 / 3):
            ratio = min(320 / w, 320 / h) * zoom
            rw, rh = round(w * ratio), round(h * ratio)
            small = np.zeros((320, 320, 3), np.uint8)
            left, top = (320 - rw) // 2, (320 - rh) // 2
            small[top : top + rh, left : left + rw] = cv2.resize(bgr, (rw, rh))
            _, boxes = self.detector.detect(small)
            if boxes is not None and len(boxes):
                x, y, bw, bh = max(boxes, key=lambda b: b[2] * b[3] * b[-1])[:4]
                return (
                    np.array(
                        [[x - left, y - top - bh * 0.12], [x + bw - left, y + bh - top]], np.float32
                    )
                    / ratio
                )
        return None

    def extract(self, bgr):
        """Only this stage owns detector state and the next image crop."""
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        if self.intrinsics_key != (w, h, self.fov):
            f = np.hypot(w, h) / (2 * np.tan(np.deg2rad(self.fov / 2)))
            self.camera = np.array(((f, 0, w * 0.5), (0, f, h * 0.5), (0, 0, 1)), np.float32)
            self.intrinsics_key = w, h, self.fov
        face = self.find_face(bgr) if self.roi_pts is None else self.roi_pts
        if face is None:
            return None
        try:
            crop = self.glr.roi_from_points(
                face, image_size=(w, h), clip_to_image=self.glr.crop_to_image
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
        if count < MIN_VISIBLE * len(visible):
            self.roi_pts = None
            return None
        med = scratch_median(sigma[visible])
        # Follow the whole face. A crop around the visible part alone would shrink
        # with every frame at the image edge.
        roi = pts if count == len(visible) else pts[np.isfinite(pts).all(axis=1)]
        span = max(np.ptp(roi[:, 0]), np.ptp(roi[:, 1]))
        if float(med) > 0.018 or span < 48:
            self.roi_pts = None
            return None
        self.roi_pts = roi
        return Observation(
            pts, sigma, visible, self.camera, med, span, time.perf_counter() - t0
        )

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
        g = self.estimator.predict(obs, self.fit)
        if g is None:
            return self.miss()
        t2 = time.perf_counter()
        fit = self.fit.run(g, pts, sigma, visible, K, median=med)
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
        tongue_sample, apex = lift_measurements(bgr, pts, self.curl_model)
        self.lost = 0
        self.seen = stamp
        times = (np.diff([t0, t1, t2, t3, time.perf_counter()]) * 1000).tolist()
        return Detection(
            Motion(
                blend, pose, puff, sample, position_sample=position,
                xr=extra,
                geometry_sample=geometry.measure(self.fit, pose, xr[self.mapper.tongue_id]),
                native_xr=np.clip(xr, 0, 1), tongue_sample=tongue_sample, tongue_apex=apex,
            ),
            pts, xr, before, after, float(med), times, True, exp,
            landmark_sigma=sigma, landmark_visible=visible, landmark_ids=self.landmark_ids,
        )
