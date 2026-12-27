"""Fit and select an expression-only mapper using local paired captures."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import pairwise
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .comparison import EXPRESSION_INDICES
from .direct_mapper import (
    FOCUS,
    OUTPUTS,
    PAIR_I,
    PROJECTED,
    WAVED,
    WAVES,
    DirectMapper,
    Interactions,
    Waves,
    cosines,
    features,
    numeric_archive,
    products,
)
from .mapper_data import DATA_SCHEMA, EXPRESSION_SCHEMA, INPUTS
from .outputs import NAMES

# Recordings made in one sitting share the light, the pose and the neutral
# registration. Scoring one with its neighbours in the fit is too optimistic,
# so nonlinear terms have to prove themselves on a session left out entirely.
SESSION_GAP = 300
FOLDER_TIME = re.compile(r"GNMTracker-(\d{8}-\d{6})")


@dataclass(frozen=True)
class Take:
    recording: str
    x: np.ndarray
    y: np.ndarray
    reference: np.ndarray
    ms: np.ndarray
    gain: np.ndarray | None = None
    saved: float | None = None

    def cut(self, s):
        return Take(
            self.recording,
            self.x[s],
            self.y[s],
            self.reference[s],
            self.ms[s],
            None if self.gain is None else self.gain[s],
            self.saved,
        )


def _saved_at(path):
    """The folder keeps its time when copied. Fall back to the file for a renamed one."""
    found = FOLDER_TIME.search(path.parent.name)
    if found:
        try:
            return datetime.strptime(found[1], "%Y%m%d-%H%M%S").timestamp()
        except (ValueError, OSError, OverflowError):
            pass
    return path.stat().st_mtime


def read_take(path):
    # Up to 8192 rows including XY, sigma and visibility for 729 points.
    # NPZ loads lazily. The expression mapper never materializes the geometry.
    with numeric_archive(path, 96 << 20) as data:
        if (
            data["schema"].item() not in (EXPRESSION_SCHEMA, DATA_SCHEMA)
            or data["channels"].tolist() != list(NAMES)
        ):
            raise ValueError("比較画面から保存した mapper_training.npz を選んでください。")
        x, y, ref, ms = (
            np.asarray(data[k], np.float32) for k in ("gnm", "arkit", "standard", "ready_ms")
        )
        valid = data["valid"]
        gain = np.asarray(data["gain"], np.float32)
        n = len(x)
        token = data["recording"].item()
        if (
            not isinstance(token, str)
            or len(token) != 64
            or not 1 <= n <= 8192
            or x.shape != (n, INPUTS)
            or y.shape != (n, OUTPUTS)
            or ref.shape != y.shape
            or valid.shape != y.shape
            or valid.dtype != bool
            or gain.shape != y.shape
            or not np.isfinite(gain).all()
            or gain.min() < 0
            or gain.max() > 100
            or not np.array_equal(valid, np.isfinite(y))
            or not valid.any()
            or (y[valid] < 0).any()
            or (y[valid] > 1).any()
            or ms.shape != (n,)
            or not np.isfinite(ms).all()
            or (np.diff(ms) <= 0).any()
            or not np.isfinite(x).all()
            or np.abs(x).max() > 1e4
            or not np.isfinite(ref).all()
            or (ref < -0.001).any()
            or (ref > 1.001).any()
        ):
            raise ValueError("学習データの時刻、係数または有効範囲を確認してください。")
        return Take(token, x, y, ref, ms, gain)


def _split(takes):
    if len({t.recording for t in takes}) != len(takes):
        raise ValueError("同じ記録が複数回選択されています。時差を決めて1つだけ選んでください。")
    if len(takes) > 1:
        return takes[:-1], takes[-1], "recording"
    t = takes[0]
    pivot = int(len(t.x) * 0.75)
    end = np.searchsorted(t.ms, t.ms[pivot] - 500)
    return [t.cut(slice(0, end))], t.cut(slice(pivot, None)), "time_gap_500ms"


def _sessions(takes):
    """Group recordings saved within minutes of each other. None if there is one group."""
    if any(t.saved is None for t in takes):
        return None
    order = sorted(range(len(takes)), key=lambda i: takes[i].saved)
    folds = [[order[0]]]
    for a, b in pairwise(order):
        if takes[b].saved - takes[a].saved >= SESSION_GAP:
            folds.append([])
        folds[-1].append(b)
    total = sum(len(t.x) for t in takes)
    largest = max(sum(len(takes[i].x) for i in fold) for fold in folds)
    return folds if len(folds) > 1 and total - largest >= 150 else None


def _joined(takes):
    """Score recordings held out together against one fit."""
    if len(takes) == 1:
        return takes[0]
    gains = [np.ones_like(t.y) if t.gain is None else t.gain for t in takes]
    return Take(
        "",
        *(np.concatenate([getattr(t, k) for t in takes]) for k in ("x", "y", "reference", "ms")),
        np.concatenate(gains),
    )


def _score(a, b):
    if not a.size:
        return {"mae": None, "r": None}
    a, b = a.astype(float), b.astype(float)
    mae = np.abs(a - b).mean()
    a -= a.mean()
    b -= b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return {
        "mae": float(mae),
        "r": None if denom < 1e-9 else float(np.clip((a * b).sum() / denom, -1, 1)),
    }


def _solve(f, labels):
    # Reuse the same factorization when several targets have the same gaps.
    groups = {}
    trained = np.zeros(OUTPUTS, bool)
    weights = np.zeros((f.shape[1], OUTPUTS), float)
    bias = np.zeros(OUTPUTS, float)
    for i in range(OUTPUTS):
        present = np.isfinite(labels[:, i])
        if present.sum() < 120 or labels[present, i].std() < 0.006:
            continue
        trained[i] = True
        groups.setdefault(present.tobytes(), []).append(i)
    if not trained.any():
        raise ValueError(
            "変化のある学習ペアが不足しています。表情を変えてもう一度記録してください。"
        )
    for key, cols in groups.items():
        use = np.frombuffer(key, bool)
        x, y = f[use], labels[use][:, cols].astype(float)
        mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
        x -= mean_x
        y -= mean_y
        gram = x.T @ x
        gram.flat[:: len(gram) + 1] += max(10.0, 0.25 * len(x))
        w = np.linalg.solve(gram, x.T @ y)
        weights[:, cols] = w
        bias[cols] = mean_y - mean_x @ w
    return weights.astype(np.float32), bias.astype(np.float32), trained


def _regression(train):
    x = np.concatenate([t.x for t in train])
    y = np.concatenate([t.y for t in train])
    center = x.mean(axis=0, dtype=float).astype(np.float32)
    scale = np.maximum(x.std(axis=0, dtype=float), 0.15).astype(np.float32)
    w, b, trained = _solve(features(x, center, scale).astype(float), y)
    return center, scale, w, b, trained


def _predict_check(check, regression):
    center, scale, w, b, _ = regression
    pred = np.clip(features(check.x, center, scale) @ w + b, 0, 1)
    if check.gain is not None:
        # Apply the output sensitivity from the validation recording only.
        pred = np.clip(pred * check.gain, 0, 1)
    return pred


def _projected(train, center, scale):
    """Estimate each expression first. Local to the training side of this split."""
    x = np.concatenate([t.x for t in train])
    z = np.clip((x - center) / scale, -6, 6)
    y = np.concatenate([t.y for t in train])
    # A missing channel cannot be a proxy label for any other expression.
    valid = np.isfinite(y).all(axis=0)
    y[:, ~valid] = 0
    valid &= y.std(axis=0) >= 0.006
    y[:, ~valid] = 0
    gram = (z.T @ z).astype(float)
    gram.flat[:: INPUTS + 1] += 0.40 * len(z)
    loadings = np.linalg.solve(gram, z.T @ (y[:, PROJECTED] - y[:, PROJECTED].mean(axis=0)))
    pred = z @ loadings
    # A floor on explained variation avoids amplifying almost constant signals.
    floor = np.maximum(0.25 * y[:, PROJECTED].std(axis=0), 1e-6)
    projection = (loadings / np.maximum(pred.std(axis=0), floor)).astype(np.float32)
    return z, y, valid, projection


def _ridge(z, y, terms, count, ratio):
    # Accumulate sufficient statistics in blocks. Never materialise the
    # 60,000 row design matrix or an N x N kernel.
    size = INPUTS + count
    gram = np.zeros((size, size))
    sums = np.zeros(size)
    rhs = np.zeros((size, y.shape[1]))
    for i in range(0, len(z), 2048):
        block = z[i : i + 2048]
        design = np.column_stack((block, terms(block)))
        gram += design.T @ design
        sums += design.sum(axis=0, dtype=float)
        rhs += design.T @ y[i : i + len(block)]
    mean_y = y.mean(axis=0, dtype=float)
    gram -= np.outer(sums, sums / len(z))
    gram.flat[:: size + 1] += ratio * len(z)
    w = np.linalg.solve(gram, rhs - np.outer(sums, mean_y)).astype(np.float32)
    bias = (mean_y - sums @ w / len(z)).astype(np.float32)
    return w, bias


def _interactions(train, center, scale):
    z, y, valid, projection = _projected(train, center, scale)
    w, bias = _ridge(z, y[:, FOCUS], lambda b: products(b @ projection), len(PAIR_I), 0.12)
    # Sparse frown labels spend most of the time at zero. Remove a small
    # positive floor without shrinking intentional presses at 22% and above.
    # Fold the correction into the fit so validation and playback agree.
    for col, i in enumerate(FOCUS):
        if NAMES[i].startswith("mouthFrown") and np.mean(y[:, i] < 0.005) >= 0.5:
            floor = min(0.02, 0.12 * float(np.percentile(y[:, i], 95)))
            gain = 0.22 / (0.22 - floor)
            w[:, col] *= gain
            bias[col] = (bias[col] - floor) * gain
    return w[:INPUTS], bias, Interactions(projection, w[INPUTS:]), valid[FOCUS]


def _waves(train, center, scale):
    """Random cosine features, a compact stand-in for a smooth kernel regression.

    The expressive range is limited by the slow frequencies and the ridge, not
    by the number of terms: doubling WAVES leaves the held-out error unchanged.
    """
    z, y, valid, projection = _projected(train, center, scale)
    rng = np.random.default_rng(INPUTS)
    frequency = rng.normal(scale=0.07, size=(len(PROJECTED), WAVES)).astype(np.float32)
    phase = rng.uniform(0, 2 * np.pi, WAVES).astype(np.float32)
    # Weigh a cosine more than a single coefficient in the shared penalty.
    level = np.float32(np.sqrt(18))
    w, bias = _ridge(
        z,
        y[:, WAVED],
        lambda b: level * cosines(b @ projection, frequency, phase),
        WAVES,
        0.10,
    )
    return w[:INPUTS], bias, Waves(projection, frequency, phase, level * w[INPUTS:]), valid[WAVED]


def _check_waves(train, hold, center, scale):
    w, b, terms, valid = _waves(train, center, scale)
    z = np.clip((hold.x - center) / scale, -6, 6)
    pred = z @ w + b + cosines(z @ terms.projection, terms.frequency, terms.phase) @ terms.weights
    pred = np.clip(pred, 0, 1)
    if hold.gain is not None:
        pred = np.clip(pred * hold.gain[:, WAVED], 0, 1)
    pred[:, ~valid] = np.nan
    return pred


def _check_interactions(train, hold, center, scale):
    w, b, terms, valid = _interactions(train, center, scale)
    z = np.clip((hold.x - center) / scale, -6, 6)
    pred = np.clip(z @ w + b + products(z @ terms.projection) @ terms.weights, 0, 1)
    if hold.gain is not None:
        pred = np.clip(pred * hold.gain[:, FOCUS], 0, 1)
    pred[:, ~valid] = np.nan
    return pred


def _held_out(takes, folds, nonlinear):
    """Predict each recording with fits, including normalization, that never saw its fold."""
    sizes = [len(t.x) for t in takes]
    total = sum(sizes)
    rows = np.split(np.arange(total), np.cumsum(sizes)[:-1])
    pred = np.empty((total, OUTPUTS), np.float32)
    available = np.ones(OUTPUTS, bool)
    paired = curved = None
    if nonlinear and total - max(sum(sizes[i] for i in held) for held in folds) >= 1500:
        paired = np.empty((total, len(FOCUS)), np.float32)
        curved = np.empty((total, len(WAVED)), np.float32)
    for held in folds:
        subset = [t for i, t in enumerate(takes) if i not in held]
        check = _joined([takes[i] for i in held])
        use = np.concatenate([rows[i] for i in held])
        fold = _regression(subset)
        pred[use] = _predict_check(check, fold)
        available &= fold[-1]
        if paired is not None:
            paired[use] = _check_interactions(subset, check, *fold[:2])
            curved[use] = _check_waves(subset, check, *fold[:2])
    return pred, available, paired, curved


def _select_waves(labels, pred, candidates, available):
    """Pick the estimator per channel before any comparison with the standard output."""
    chosen = np.zeros(OUTPUTS, bool)
    for i, new in zip(WAVED, candidates.T):
        y = labels[:, i]
        if not available[i] or not np.isfinite(new).all() or not np.isfinite(y).all():
            continue
        prior, score = _score(pred[:, i], y), _score(new, y)
        chosen[i] = (
            score["r"] is not None
            and (prior["r"] is None or score["r"] > prior["r"])
            and score["mae"] < prior["mae"]
        )
    return chosen


def _improved_on_takes(takes, i, old, new):
    """Require simultaneous improvements on a majority of independent takes."""
    wins = 0
    start = 0
    for t in takes:
        section = slice(start, start + len(t.x))
        start = section.stop
        y = t.y[:, i]
        if not np.isfinite(y).all() or y.std() < 0.006:
            continue
        prior = _score(old[section], y)
        score = _score(new[section], y)
        if (
            score["r"] is not None
            and (prior["r"] is None or score["r"] > prior["r"])
            and score["mae"] < prior["mae"]
        ):
            wins += 1
    return wins > len(takes) // 2


def _select_interactions(takes, labels, working, candidates, stats, score49, selected):
    chosen = np.zeros(OUTPUTS, bool)
    for i, new in zip(FOCUS, candidates.T):
        y = labels[:, i]
        if not np.isfinite(new).all() or not np.isfinite(y).all():
            continue
        # Lateral jaw travel is brief and small. Only accept a low-variance
        # axis if it was clearly exercised in multiple distinct recordings.
        small = y.std() < 0.025
        if small and (
            NAMES[i] not in ("jawLeft", "jawRight")
            or y.std() < 0.0125
            or sum(np.count_nonzero(t.y[:, i] >= 0.05) >= 20 for t in takes) < 2
        ):
            continue
        old = working[:, i].copy()
        prior = _score(old, y)
        score = _score(new, y)
        info = stats[NAMES[i]]
        if (
            score["r"] is None
            or score["r"] < (0.65 if small else 0.50)
            or (prior["r"] is not None and score["r"] < prior["r"] + 0.02)
            or score["mae"] + 0.002 > info["standard"]["mae"]
            or score["mae"] >= prior["mae"]
            or not _improved_on_takes(takes, i, old, new)
        ):
            continue
        working[:, i] = new
        candidate = score49(working)
        if selected["r"] is not None and (candidate["r"] is None or candidate["r"] < selected["r"]):
            working[:, i] = old
            continue
        chosen[i] = True
        selected = candidate
        info.pop("reason", None)
        info.update(approved=True, direct=score, interactions=True)
    return chosen, selected


@threadpool_limits.wrap(limits=1, user_api="blas")
def fit(takes, *, kind, refit_all=False):
    train, check, split = _split(takes)
    if refit_all:
        if len(takes) < 2:
            raise ValueError("記録ごとの交差検証には2件以上の記録が必要です。")
        train = takes
        split = "leave_one_recording_out"
    total = sum(len(t.x) for t in train)
    if refit_all:
        sizes = [len(t.x) for t in takes]
        enough = min(sizes) >= 60 and total - max(sizes) >= 150
    else:
        enough = total >= 150 and len(check.x) >= 60
    if not enough:
        raise ValueError("学習に150組、検証に60組以上必要です。15秒以上の比較を保存してください。")

    paired = curved = sessions = strict = None
    if refit_all:
        # Every prediction for selection comes from an independent fit.
        # The deployed weights are fitted once on all recordings.
        nonlinear = kind == "iphone" and len(takes) >= 3
        pred, available, paired, curved = _held_out(
            takes, [[i] for i in range(len(takes))], nonlinear
        )
        sessions = _sessions(takes)
        if sessions is not None:
            strict = _held_out(takes, sessions, nonlinear)
        labels = np.concatenate([t.y for t in takes])
        reference = np.concatenate([t.reference for t in takes])
        center, scale, w, b, trained = _regression(train)
        available &= trained
    else:
        regression = _regression(train)
        pred = _predict_check(check, regression)
        labels, reference = check.y, check.reference
        center, scale, w, b, trained = regression
        available = trained
    smooth = np.zeros(OUTPUTS, bool)
    if curved is not None:
        # Adoption stays with single recordings: leaving out one of two sessions
        # halves the fit and would reject channels that work once trained on both.
        if strict is not None and strict[3] is not None:
            smooth = _select_waves(labels, strict[0], strict[3], available & strict[1])
        else:
            smooth = _select_waves(labels, pred, curved, available)
        pred[:, WAVED] = np.where(smooth[WAVED], curved, pred[:, WAVED])
    counts = sum(np.isfinite(t.y).sum(axis=0) for t in train)
    approved = np.zeros(OUTPUTS, bool)
    stats = {}
    for i, name in enumerate(NAMES):
        use = np.isfinite(labels[:, i])
        target = labels[use, i]
        direct = _score(pred[use, i], target) if available[i] else None
        base = _score(reference[use, i], target)
        # No automatic replacement for eyeball angles or untested channels.
        if (
            kind == "iphone"
            and direct is not None
            and not name.startswith("eyeLook")
            and len(target) >= 60
            and target.std() >= 0.025
            and direct["r"] is not None
            and direct["r"] >= 0.50
            and (base["r"] is None or direct["r"] >= base["r"] + 0.02)
            and direct["mae"] + 0.002 <= base["mae"]
        ):
            approved[i] = True
        stats[name] = {
            "train": int(counts[i]),
            "validation": len(target),
            "standard": base,
            "direct": direct,
            "trained": bool(trained[i]),
            "approved": bool(approved[i]),
        }
        if smooth[i]:
            stats[name]["nonlinear"] = True
    complete = np.isfinite(labels[:, EXPRESSION_INDICES]).all(axis=1)

    def score49(a):
        return _score(a[complete][:, EXPRESSION_INDICES], labels[complete][:, EXPRESSION_INDICES])

    baseline = score49(reference)
    selected = score49(np.where(approved, pred, reference))
    # Channel-wise gains can still distort the relative sizes of expressions.
    # Keep the whole set if it works together. Otherwise admit only changes
    # that preserve the running pooled score, strongest MAE reduction first.
    if (
        complete.sum() >= 60
        and baseline["r"] is not None
        and (selected["r"] is None or selected["r"] < baseline["r"])
    ):
        working = reference.copy()
        selected = baseline
        candidates = [i for i in EXPRESSION_INDICES if approved[i]]

        def reduction(i):
            s = stats[NAMES[i]]
            return s["standard"]["mae"] - s["direct"]["mae"]

        for i in sorted(candidates, key=reduction, reverse=True):
            working[:, i] = pred[:, i]
            candidate = score49(working)
            if candidate["r"] is not None and candidate["r"] >= selected["r"]:
                selected = candidate
            else:
                working[:, i] = reference[:, i]
                approved[i] = False
                stats[NAMES[i]].update(approved=False, reason="pooled49")
    waves = None
    if smooth.any():
        linear, offset, terms, valid = _waves(train, center, scale)
        cols = smooth[WAVED]
        assert valid[cols].all()
        ids = WAVED[cols]
        w[:INPUTS, ids] = linear[:, cols]
        w[INPUTS:, ids] = 0
        b[ids] = offset[cols]
        waves = terms.selected(smooth)
    interactions = None
    chosen = np.zeros(OUTPUTS, bool)
    if paired is not None:
        chosen, selected = _select_interactions(
            takes,
            labels,
            np.where(approved, pred, reference),
            paired,
            stats,
            score49,
            selected,
        )
        if chosen.any():
            linear, offset, terms, valid = _interactions(train, center, scale)
            cols = chosen[FOCUS]
            assert valid[cols].all()
            # FOCUS groups the axes by motion, not by ARKit's alphabetical order.
            ids = FOCUS[cols]
            w[:INPUTS, ids] = linear[:, cols]
            w[INPUTS:, ids] = 0
            b[ids] = offset[cols]
            interactions = terms.selected(chosen)
            approved |= chosen
    session49 = None
    if strict is not None and not (strict[2] is None and (smooth.any() or chosen.any())):
        # The frozen choice, scored by fits that never saw the session.
        away, known, paired, curved = strict
        if curved is not None:
            away[:, WAVED] = np.where(smooth[WAVED], curved, away[:, WAVED])
            away[:, FOCUS] = np.where(chosen[FOCUS], paired, away[:, FOCUS])
        session49 = score49(np.where(approved & known, away, reference))
    report = {
        "kind": kind,
        "split": split,
        "recordings": len(takes),
        "sessions": None if sessions is None else len(sessions),
        "session49": session49,
        "train": total,
        "validation": len(labels),
        "validation_recording": None if refit_all else check.recording,
        "training_recordings": [t.recording for t in train],
        "complete49": int(complete.sum()),
        "standard49": baseline,
        "selected49": selected,
        "channels": stats,
    }
    return DirectMapper(center, scale, w, b, trained, approved, report, interactions, waves)


def train_files(paths, *, refit_all=False):
    paths = [Path(p) for p in paths]
    if not 1 <= len(paths) <= 32:
        raise ValueError("1〜32件の比較データを選んでください。")
    takes = []
    for path in paths:
        takes.append(replace(read_take(path), saved=_saved_at(path)))
        if sum(len(t.x) for t in takes) > 60000:
            raise ValueError("一度に学習できるのは60,000組までです。")
    return fit(takes, kind="iphone", refit_all=refit_all)
