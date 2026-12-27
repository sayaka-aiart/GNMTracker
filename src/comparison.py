"""Numeric paired captures, relative timing estimation and per-channel comparisons."""

from __future__ import annotations

import csv
import json
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property

import numpy as np

from .gaze_alignment import EYE_Y, WINDOW, GazeAlignment
from .iphone import FIELDS
from .mapper_data import Observation, save_training, snapshot
from .outputs import INDEX, NAMES

DEPTH_EXCLUDED = ("jawForward", "mouthFunnel", "mouthShrugUpper")
EXPRESSION_INDICES = tuple(INDEX[name] for name in NAMES if name not in DEPTH_EXCLUDED)
ANGLE = np.array([52, 53, 54, 58, 59, 60, 61, 62, 63])
GAP = 0.080
MAX_LAG_MS = 500
SYNC_FIELDS = (
    "jawOpen",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "mouthPucker",
    "mouthSmileLeft",
    "mouthSmileRight",
    "browInnerUp",
    "cheekPuff",
    "headY",
    "headX",
)


@dataclass(frozen=True)
class Sample:
    stamp: float
    values: np.ndarray
    captured: float | None = None
    sequence: int | None = None
    cheeks: tuple = ()
    observation: Observation | None = None


class Capture:
    """Only numeric snapshots. Never keep a camera image or block inference on analysis."""

    def __init__(self):
        self.lock = threading.Lock()
        self.training = False
        self.webcam = deque(maxlen=8192)
        self.iphone = deque(maxlen=8192)

    def web(self, ready, captured, sequence, motion, valid, *, expression=None,
            standard=None, iphone_axes=True, profile=None, detection=None, image_size=None):
        values = np.full(len(FIELDS), np.nan)
        cheeks = ()
        observation = None
        if valid:
            if self.training:
                observation = snapshot(
                    detection.expression if detection is not None else expression,
                    standard if standard is not None else motion, iphone_axes, profile,
                    detection=detection, image_size=image_size,
                )
            values[:52] = motion.blend * 100
            values[52:] = motion.pose
            if motion.cheeks is not None:
                cheeks = tuple(motion.cheeks * 100)
                values[INDEX["cheekPuff"]] = max(cheeks)
        with self.lock:
            self.webcam.append(Sample(ready, values, captured, sequence, cheeks, observation))

    def phone(self, stamp, values):
        with self.lock:
            self.iphone.append(Sample(stamp, values))

    def read(self, start, end):
        with self.lock:
            w, p = tuple(self.webcam), tuple(self.iphone)
        return Recording(start, end, Series(w, start, end), Series(p, start, end))


class Series:
    def __init__(self, samples, start, end):
        self.rows = [s for s in samples if start <= s.stamp <= end]
        self.t = np.array([s.stamp for s in self.rows], float)
        self.x = np.array([s.values for s in self.rows], float).reshape(-1, len(FIELDS))

    def fps(self, end):
        times = self.t[self.t >= end - 1.5]
        # Show the current stream's rate after a pause. Keep the gap in the
        # recording itself for alignment, training and export.
        breaks = np.flatnonzero(np.diff(times) > 0.45)
        if len(breaks):
            times = times[breaks[-1] + 1 :]
        if len(times) < 2 or end - times[-1] > 0.45 or times[-1] - times[0] < 0.2:
            return 0.0
        return (len(times) - 1) / (times[-1] - times[0])

    def sample(self, times):
        """Only interpolate bracketed valid channels. Never bridge an outage."""
        result = np.full((len(times), len(FIELDS)), np.nan)
        if not len(self.t):
            return result
        right = np.searchsorted(self.t, times)
        last = np.minimum(right, len(self.t) - 1)
        first = np.maximum(right - 1, 0)
        step = self.t[last] - self.t[first]
        valid = (step > 0) & (step <= GAP)
        a = self.x[first[valid]]
        diff = self.x[last[valid]] - a
        diff[:, ANGLE] = (diff[:, ANGLE] + 180) % 360 - 180
        result[valid] = a + diff * ((times[valid] - self.t[first[valid]]) / step[valid])[:, None]
        result[:, ANGLE] = (result[:, ANGLE] + 180) % 360 - 180
        # An exact endpoint stands on its own, even next to missing data.
        for k in (first, last):
            exact = np.abs(self.t[k] - times) < 1e-7
            result[exact] = self.x[k[exact]]
        return result


@dataclass
class Recording:
    start: float
    end: float
    web: Series
    phone: Series


@dataclass(frozen=True)
class Estimate:
    lag: int
    score: float
    channels: tuple[str, ...]


def _correlation_curve(a, b, radius):
    # At positive offsets a (webcam result) arrives later than b (phone).
    ma, mb = np.isfinite(a).astype(float), np.isfinite(b).astype(float)
    x, y = np.nan_to_num(a), np.nan_to_num(b)

    def corr(u, v):
        return np.correlate(np.pad(u, radius), v, mode="valid")

    n = corr(ma, mb)
    count = np.maximum(n, 1)
    sx, sy = corr(x, mb), corr(ma, y)
    energy_x = np.maximum(0, corr(x * x, mb) - sx * sx / count)
    energy_y = np.maximum(0, corr(ma, y * y) - sy * sy / count)
    norm = np.sqrt(energy_x * energy_y)
    ok = (n >= max(150, len(a) * 0.55)) & (norm > 1e-6)
    return np.divide(corr(x, y) - sx * sy / count, norm, out=np.zeros_like(norm), where=ok)


def estimate_delay(record):
    """Estimate one common shift, without adjusting gains or fitting individual expressions."""
    w, p = record.web, record.phone
    if min(len(w.t), len(p.t)) < 30:
        raise ValueError("両方のデータが必要です。接続と顔の検出を確認してください。")
    grid = np.arange(max(w.t[0], p.t[0]), min(w.t[-1], p.t[-1]), 0.01)
    if len(grid) < 300:
        raise ValueError("両方で同時に3秒以上、まばたきや口の開閉を試してください。")
    x, y = w.sample(grid), p.sample(grid)
    radius = MAX_LAG_MS // 10
    curves, weights, channels = [], [], []
    for name in SYNC_FIELDS:
        j = FIELDS.index(name)
        a, b = x[:, j], y[:, j]
        va, vb = a[np.isfinite(a)], b[np.isfinite(b)]
        if min(len(va), len(vb)) < 0.60 * len(grid):
            continue
        scale = 2 if j >= 52 else 4
        if j >= 52 and (np.ptp(va) > 180 or np.ptp(vb) > 180):
            continue
        strength = min(np.std(va), np.std(vb)) / scale
        if strength < 0.65 or min(np.ptp(va), np.ptp(vb)) < 3 * scale:
            continue
        curve = _correlation_curve(a, b, radius)
        if max(curve) < 0.45:
            continue
        curves.append(curve)
        weights.append(min(strength, 3) * max(curve) ** 2)
        channels.append(name)
    if not curves:
        raise ValueError(
            "同期の手掛かりが不足しています。間隔を変えてまばたき・口の開閉を数回行ってください。"
        )
    score = np.average(curves, axis=0, weights=weights)
    i = int(score.argmax())
    rival = max(score[np.abs(np.arange(len(score)) - i) >= 12])
    if i in (0, len(score) - 1) or score[i] < 0.58 or score[i] - rival < 0.04:
        raise ValueError("ずれを一つに絞れません。動きの間隔を変えるか、手動で合わせてください。")
    return Estimate((i - radius) * 10, float(score[i]), tuple(channels))


class Comparison:
    """Time-align the phone onto measured webcam frames for a like-for-like comparison."""

    def __init__(self, record, lag, center=False, *, gaze=None):
        self.record = record
        self.lag = lag
        self.center = center
        self.web = record.web.x.copy()
        self.phone_time = record.web.t - lag * 0.001
        self.phone = record.phone.sample(self.phone_time)
        self.offsets = np.zeros((2, len(FIELDS)))
        self.analysis_mask = np.ones(len(self.web), dtype=bool)
        self.gaze = gaze or GazeAlignment()
        if self.gaze.applied:
            # Hold out the calibration window on both clocks, including the
            # earlier interpolation endpoint. Keep the full take for scrubbing.
            k = np.searchsorted(record.phone.t, gaze.until)
            after = (record.web.t >= gaze.until) & (
                self.phone_time >= (record.phone.t[k] if k < len(record.phone.t) else np.inf)
            )
            if np.any(after & np.isfinite(self.web[:, :52] + self.phone[:, :52]).any(axis=1)):
                self.analysis_mask = after
                self._before_gaze = self.phone
                self.phone = self.phone.copy()
                gaze.correct_expressions(self.phone)
                if not center:
                    self.offsets[1, EYE_Y] = -gaze.degrees
                    self.phone[:, EYE_Y] = (self.phone[:, EYE_Y] + gaze.degrees + 180) % 360 - 180
            else:
                self.gaze = GazeAlignment("short", gaze.pairs)
        if center:
            for j in range(52, len(FIELDS)):
                valid = np.flatnonzero(np.isfinite(self.web[:, j]) & np.isfinite(self.phone[:, j]))
                if not len(valid):
                    continue
                first = valid[0]
                for k, stream in enumerate((self.web, self.phone)):
                    self.offsets[k, j] = stream[first, j]
                    stream[:, j] -= stream[first, j]
            for stream in (self.web, self.phone):
                stream[:, ANGLE] = (stream[:, ANGLE] + 180) % 360 - 180
        self.delta = self.web - self.phone
        self.delta[:, ANGLE] = (self.delta[:, ANGLE] + 180) % 360 - 180
        mask = np.isfinite(self.delta) & self.analysis_mask[:, None]
        self.count = mask.sum(axis=0)
        denom = np.where(self.count, self.count, np.nan)
        diff = np.where(mask, self.delta, 0)
        self.mae = np.sum(abs(diff), axis=0) / denom
        self.bias = np.sum(diff, axis=0) / denom
        self.rms = np.sqrt(np.sum(diff**2, axis=0) / denom)

        def centered(z):
            return np.where(mask, z - np.where(mask, z, 0).sum(axis=0) / denom, 0)

        a, b = centered(self.web), centered(self.phone)
        norm = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
        self.corr = np.divide(
            (a * b).sum(axis=0),
            norm,
            out=np.full_like(norm, np.nan),
            where=(self.count >= 3) & (norm > 1e-8),
        )
        # A wrapped angle may have a tiny true error and a misleading linear correlation.
        if len(self.web):
            for z in (self.web, self.phone):
                v = z[:, ANGLE][self.analysis_mask]
                span = np.max(v, axis=0, initial=-np.inf, where=np.isfinite(v)) - np.min(
                    v, axis=0, initial=np.inf, where=np.isfinite(v)
                )
                self.corr[ANGLE[span > 180]] = np.nan

    @cached_property
    def phone_series(self):
        """Native iPhone sampling times for the waveform and phone-only cursor."""
        values = self.record.phone.x - self.offsets[1]
        if self.gaze.applied:
            self.gaze.correct_expressions(values)
        values[:, ANGLE] = (values[:, ANGLE] + 180) % 360 - 180
        return values

    @cached_property
    def expression_score(self):
        return self._score(self.phone)

    @cached_property
    def uncorrected_score(self):
        if not self.gaze.applied:
            return self.expression_score
        return self._score(self._before_gaze)

    def _score(self, phone):
        """Score the same complete, aligned frames for every expression.

        Computed only for review or export. This is independent of the
        per-channel statistics and the waveform score used to estimate lag.
        """
        a = self.web[:, EXPRESSION_INDICES]
        b = phone[:, EXPRESSION_INDICES]
        valid = self.analysis_mask & np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        count = int(valid.sum())
        r = None
        if count >= 3:
            x, y = a[valid], b[valid]
            x -= x.mean()
            y -= y.mean()
            norm = np.sqrt(np.sum(x * x) * np.sum(y * y))
            if norm > 1e-8:
                r = float(np.clip(np.sum(x * y) / norm, -1.0, 1.0))
        return {
            "channels": len(EXPRESSION_INDICES),
            "excluded": list(DEPTH_EXCLUDED),
            "complete_pairs": count,
            "pooled_pearson_r": r,
        }


def save_comparison(directory, comparison, estimate=None, input_settings=None, *, training=False):
    """Make a fresh local directory. Missing observations stay blank, including in Excel."""
    record = comparison.record
    folder = directory / ("GNMTracker-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    folder.mkdir()

    def ms(t):
        return round((t - record.start) * 1000, 3)

    def cells(row):
        return [round(float(x), 6) if np.isfinite(x) else "" for x in row]

    for source, series in (("webcam", record.web), ("iphone", record.phone)):
        with (folder / f"{source}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            if source == "webcam":
                writer.writerow(
                    ["ready_ms", "capture_ms", "frame", "valid", *FIELDS, "puffLeft", "puffRight"]
                )
                for s in series.rows:
                    writer.writerow(
                        [
                            ms(s.stamp),
                            ms(s.captured),
                            s.sequence,
                            int(np.isfinite(s.values).any()),
                            *cells(s.values),
                            *(cells(s.cheeks) if s.cheeks else ("", "")),
                        ]
                    )
            else:
                writer.writerow(["received_ms", *FIELDS])
                for s in series.rows:
                    writer.writerow([ms(s.stamp), *cells(s.values)])
    with (folder / "aligned.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["web_ready_ms", "iphone_target_ms", "web_frame", "lag_ms"]
            + [name + "_" + col for name in FIELDS for col in ("web", "iphone", "diff")]
        )
        for i, s in enumerate(record.web.rows):
            values = np.column_stack((comparison.web[i], comparison.phone[i], comparison.delta[i]))
            writer.writerow(
                [
                    ms(s.stamp),
                    ms(comparison.phone_time[i]),
                    s.sequence,
                    comparison.lag,
                    *cells(values.ravel()),
                ]
            )
    with (folder / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "channel",
                "unit",
                "pairs",
                "mae",
                "bias_web_minus_iphone",
                "rmse",
                "pearson_r",
                "web_origin",
                "iphone_origin",
            ]
        )
        for j, name in enumerate(FIELDS):
            unit = "0-100" if j < 52 else "deg" if j in ANGLE else "position"
            writer.writerow(
                [
                    name,
                    unit,
                    comparison.count[j],
                    *cells(
                        [
                            comparison.mae[j],
                            comparison.bias[j],
                            comparison.rms[j],
                            comparison.corr[j],
                            *comparison.offsets[:, j],
                        ]
                    ),
                ]
            )
    meta = {
        "duration_ms": ms(record.end),
        "web_frames": len(record.web.rows),
        "iphone_packets": len(record.phone.rows),
        "lag_ms": comparison.lag,
        "positive_lag": "webcam result later than iPhone reception",
        "origin": "PC monotonic clock, relative to comparison start",
        "input": "calibrated webcam motion before output interpolation, iFacialMocap UDP",
        "phone_interpolation_max_gap_ms": GAP * 1000,
        "pose_relative_to_first_pair": comparison.center,
        "expression_score": comparison.expression_score,
        "horizontal_gaze": {
            "status": comparison.gaze.status,
            "window_ms": int(WINDOW * 1000),
            "calibration_pairs": comparison.gaze.pairs,
            "iphone_out_left_in_right_shift": comparison.gaze.points,
            "iphone_eye_y_shift_deg": 0.0 if comparison.center else comparison.gaze.degrees,
            "excluded_opening": comparison.gaze.applied,
            "uncorrected_score_same_interval": comparison.uncorrected_score,
        },
        "auto_estimate": vars(estimate) if estimate else None,
    }
    if input_settings is not None:
        meta["settings_at_start"] = input_settings
    web = record.web.rows
    if len(web) > 1 and web[-1].stamp > web[0].stamp:
        elapsed = web[-1].stamp - web[0].stamp
        times = np.array([s.stamp - s.captured for s in web]) * 1000
        meta["analysis_fps"] = round((len(web) - 1) / elapsed, 3)
        meta["valid_web_frames"] = int(np.isfinite(record.web.x).any(axis=1).sum())
        meta["processing_ms"] = dict(zip(
            ("median", "p95", "p99", "max"), np.percentile(times, [50, 95, 99, 100]).round(3).tolist()
        ))
        if web[-1].captured > web[0].captured and web[-1].sequence > web[0].sequence:
            meta["input_fps"] = round(
                (web[-1].sequence - web[0].sequence) / (web[-1].captured - web[0].captured), 3
            )
    if training:
        meta["mapper_training"] = save_training(folder, comparison)
    (folder / "comparison.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return folder
