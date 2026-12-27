"""Numeric training pairs from a frozen comparison, in the iPhone channel order."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .outputs import INDEX, NAMES
from .response import BLEND

INPUTS = 383
DATA_SCHEMA = "gnm-head-v4/iphone-pairs/1"
TRAIN_FILE = "mapper_training.npz"


@dataclass(frozen=True)
class Observation:
    expression: np.ndarray
    reference: np.ndarray
    gain: np.ndarray


def snapshot(expression, standard, iphone_axes, profile=None):
    """Copy only the fitted expression and standard output. Keep no image or fit."""
    if expression is None:
        return None
    x = np.asarray(expression, dtype=np.float32)
    if x.shape != (INPUTS,) or not np.isfinite(x).all():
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
    return Observation(x.copy(), ref, gain)


def save_training(folder, comparison):
    """Use the very same interpolation, gap rejection and manual offset as the UI."""
    rec = comparison.record
    rows = rec.web.rows
    mask = np.array([s.observation is not None for s in rows], bool)
    phone = comparison.phone[:, : len(NAMES)]
    observed = np.isfinite(phone) & (phone >= 0) & (phone <= 100)
    selected = np.flatnonzero(mask & comparison.analysis_mask & observed.any(axis=1))
    info = {
        "schema": DATA_SCHEMA,
        "file": None,
        "input": "GNM Head v4 fitted PCA, native axes",
        "target": "iFacialMocap, iPhone axes, 0..1",
        "inputs": INPUTS,
        "outputs": len(NAMES),
        "pairs": len(selected),
        "complete_pairs": int(observed[selected].all(axis=1).sum()),
        "valid_per_channel": dict(zip(NAMES, observed[selected].sum(axis=0).tolist())),
        "web_with_expression": int(mask.sum()),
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
    # Publish after the ZIP directory has been written. A failed export cannot
    # leave a partially written file masquerading as a usable training set.
    path = folder / TRAIN_FILE
    temp = path.with_suffix(".tmp")
    try:
        with temp.open("xb") as fp:
            np.savez(
                fp,
                schema=DATA_SCHEMA,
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
            )
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return info
