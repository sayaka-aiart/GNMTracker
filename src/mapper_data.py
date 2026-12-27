"""Numeric training pairs from a frozen comparison, in the iPhone channel order."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .iphone import POSE
from .outputs import INDEX, NAMES
from .response import BLEND

INPUTS = 383
LANDMARKS = 729
EXPRESSION_SCHEMA = "gnm-head-v4/iphone-pairs/1"
DATA_SCHEMA = "gnm-head-v4/iphone-pairs/2"
TRAIN_FILE = "mapper_training.npz"


@dataclass(frozen=True)
class TrackingFrame:
    points: np.ndarray
    sigma: np.ndarray
    visible: np.ndarray
    ids: np.ndarray
    image_size: tuple[int, int]
    pose: np.ndarray
    iphone_axes: bool
    refreshed: bool
    hybrid: bool = False

    @classmethod
    def capture(cls, detection, image_size, iphone_axes):
        """Own the numeric fit, never the detector, image, or calibrated output."""
        points = np.asarray(detection.points, np.float32)
        pose = np.asarray(detection.motion.pose, np.float32)
        sigma = np.asarray(detection.landmark_sigma, np.float32)
        visible = np.asarray(detection.landmark_visible, bool)
        ids = detection.landmark_ids  # One read-only vertex order shared by the tracker.
        if (
            points.shape != (LANDMARKS, 2) or not np.isfinite(points).all()
            or pose.shape != (len(POSE),) or not np.isfinite(pose).all()
            or sigma.shape != (LANDMARKS,) or visible.shape != (LANDMARKS,)
            or ids is None or ids.shape != (LANDMARKS,)
            or image_size is None or len(image_size) != 2 or min(image_size) <= 0
        ):
            return None
        return cls(
            points.copy(), sigma.copy(), visible.copy(), ids, tuple(image_size),
            pose.copy(), iphone_axes, detection.refreshed, getattr(detection, "hybrid", False),
        )


@dataclass(frozen=True)
class Observation:
    expression: np.ndarray
    reference: np.ndarray
    gain: np.ndarray
    tracking: TrackingFrame | None = None


def snapshot(expression, standard, iphone_axes, profile=None, *, detection=None, image_size=None):
    """Capture a single measured frame, including expression-only legacy inputs."""
    if expression is None:
        return None
    x = np.asarray(expression, dtype=np.float32)
    if x.shape != (INPUTS,) or not np.isfinite(x).all():
        return None
    tracking = None
    if detection is not None:
        tracking = TrackingFrame.capture(detection, image_size, iphone_axes)
        if tracking is None:
            return None
    ref = np.array(standard.blend, dtype=np.float32, copy=True)
    if standard.cheeks is not None:
        ref[INDEX["cheekPuff"]] = max(standard.cheeks)
    if not iphone_axes:
        ref = ref[BLEND]
    # The runtime profile stores gains in sensor order, regardless of UI side.
    gain = (
        np.ones(len(NAMES), np.float32)
        if profile is None
        else np.asarray(profile.gains, np.float32)[BLEND] * (profile.strength / 110)
    )
    return Observation(x.copy(), ref, gain, tracking)


def _tracking_arrays(comparison, selected):
    frames = [comparison.record.web.rows[i].observation.tracking for i in selected]
    raw = np.stack([f.pose for f in frames])
    # Comparison already applied lag, wrapped-angle interpolation, optional
    # centering and gaze alignment. Use its exact rows, not a second resampling.
    web = comparison.web[selected, len(NAMES):].astype(np.float32)
    phone = comparison.phone[selected, len(NAMES):].astype(np.float32)
    return {
        "landmarks": np.stack([f.points for f in frames]),
        "landmark_sigma": np.stack([f.sigma for f in frames]),
        "landmark_visible": np.stack([f.visible for f in frames]),
        "landmark_ids": frames[0].ids,
        "image_size": np.array([f.image_size for f in frames], np.int32),
        "gmr_refreshed": np.array([f.refreshed and not f.hybrid for f in frames], bool),
        "hybrid_estimated": np.array([f.hybrid for f in frames], bool),
        "iphone_axes": np.array([f.iphone_axes for f in frames], bool),
        "pose_channels": POSE,
        "pose_centered": comparison.center,
        "head_pose": raw[:, :6],
        "gaze": raw[:, 6:].reshape(-1, 2, 3),
        "web_head_pose": web[:, :6],
        "web_gaze": web[:, 6:].reshape(-1, 2, 3),
        "iphone_head_pose": phone[:, :6],
        "iphone_gaze": phone[:, 6:].reshape(-1, 2, 3),
        "iphone_pose_valid": np.isfinite(phone),
    }


def save_training(folder, comparison):
    """Use the very same interpolation, gap rejection and manual offset as the UI."""
    rec = comparison.record
    rows = rec.web.rows
    mask = np.array([s.observation is not None for s in rows], bool)
    tracked = np.array([
        s.observation is not None and s.observation.tracking is not None for s in rows
    ], bool)
    # Never mix expression-only records and complete fits in one training matrix.
    full = tracked.any()
    phone = comparison.phone[:, : len(NAMES)]
    observed = np.isfinite(phone) & (phone >= 0) & (phone <= 100)
    selected = np.flatnonzero((tracked if full else mask) & comparison.analysis_mask & observed.any(axis=1))
    info = {
        "schema": DATA_SCHEMA if full else EXPRESSION_SCHEMA,
        "file": None,
        "input": "GNM Head v4 fitted PCA, native axes",
        "target": "iFacialMocap, iPhone axes, 0..1",
        "inputs": INPUTS,
        "outputs": len(NAMES),
        "pairs": len(selected),
        "complete_pairs": int(observed[selected].all(axis=1).sum()),
        "valid_per_channel": dict(zip(NAMES, observed[selected].sum(axis=0).tolist())),
        "web_with_expression": int(mask.sum()),
        "web_with_tracking": int(tracked.sum()),
        "lag_ms": comparison.lag,
    }
    if not len(selected):
        return info
    # Re-exporting one take with another lag must not create a second validation set.
    digest = hashlib.sha256()
    for s in rows:
        if s.observation is not None:
            digest.update(s.observation.expression.tobytes())
    info.update(file=TRAIN_FILE, recording=digest.hexdigest())
    paired = [rows[i] for i in selected]
    valid = observed[selected]
    x = np.stack([s.observation.expression for s in paired])
    baseline = np.stack([s.observation.reference for s in paired])
    y = np.where(valid, phone[selected] * 0.01, np.nan).astype(np.float32)
    extra = _tracking_arrays(comparison, selected) if full else {}
    if full:
        info["hybrid_frames"] = int(extra["hybrid_estimated"].sum())
        pose_valid = extra["iphone_pose_valid"]
        info.update(
            landmarks=LANDMARKS,
            landmark_space="GNM GLR order, original image pixels, x right, y down",
            head_pose="rotation XYZ degrees, position XYZ metres",
            gaze="right then left eye rotation XYZ degrees",
            pose_sources="native fit, web and iPhone as in aligned.csv",
            iphone_head_pairs=int(pose_valid[:, :6].all(axis=1).sum()),
            iphone_gaze_pairs=int(pose_valid[:, 6:].all(axis=1).sum()),
        )
    # Publish after the ZIP directory has been written. A failed export cannot
    # leave a partially written file masquerading as a usable training set.
    path = folder / TRAIN_FILE
    temp = path.with_suffix(".tmp")
    try:
        with temp.open("xb") as fp:
            np.savez(
                fp,
                schema=info["schema"],
                recording=info["recording"],
                channels=NAMES,
                gnm=x,
                arkit=y,
                valid=valid,
                standard=baseline,
                gain=np.stack([s.observation.gain for s in paired]),
                frame=np.array([s.sequence for s in paired], dtype=np.int64),
                capture_ms=np.array([(s.captured - rec.start) * 1000 for s in paired]),
                ready_ms=(rec.web.t[selected] - rec.start) * 1000,
                target_ms=(comparison.phone_time[selected] - rec.start) * 1000,
                lag_ms=comparison.lag,
                **extra,
            )
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return info
