"""CPU-only GNM Head expression regressor. No landmarks, XR or time history in predict()."""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from . import bundled_mapper, face_delta, lip_contact
from .calibration import GAZE, LIDS, release_factor
from .chewing import ChewCycle, gate
from .mapper_data import INPUTS, TRAIN_FILE
from .outputs import INDEX, NAMES
from .regional import LID_SHAPE, SQUINT
from .response import BLEND
from .teacher_response import Recovery

MODEL_SCHEMA = "gnm-head-v4/direct-arkit/1"
INTERACTION_SCHEMA = "gnm-head-v4/direct-arkit/2"
WAVE_SCHEMA = "gnm-head-v4/direct-arkit/3"
OUTPUTS = len(NAMES)
PUFF = INDEX["cheekPuff"]
# Fixed order on disk. Eye rotations are not part of the 383 PCA coefficients.
PROJECTED = np.array([i for i, k in enumerate(NAMES) if not k.startswith("eyeLook")])
PAIR_I, PAIR_J = np.triu_indices(len(PROJECTED))
FOCUS = np.array(
    [
        INDEX[k]
        for k in (
            "jawLeft",
            "jawRight",
            "mouthFrownLeft",
            "mouthFrownRight",
            "cheekPuff",
            "browInnerUp",
            "mouthRollUpper",
            "mouthRollLower",
        )
    ]
)

# The product terms generalise better on the FOCUS axes. Waves serve the rest.
WAVED = np.setdiff1d(PROJECTED, FOCUS)
WAVES = 1500


def numeric_archive(path, limit):
    """Restrict allocation before loading user-selected numeric arrays."""
    try:
        with ZipFile(path) as archive:
            items = archive.infolist()
            if len(items) > 32 or sum(f.file_size for f in items) > limit:
                raise ValueError("ファイルが大きすぎます。")
            for f in items:
                if not f.filename.endswith(".npy"):
                    raise ValueError("数値ファイルの形式が異なります。")
                with archive.open(f) as stream:
                    if np.lib.format.read_magic(stream) != (1, 0):
                        raise ValueError("配列の形式が異なります。")
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                    if (
                        dtype.hasobject
                        or dtype.kind not in "fiubU"
                        or dtype.itemsize < 1
                        or any(k < 0 for k in shape)
                        or math.prod(shape) * dtype.itemsize + stream.tell() != f.file_size
                    ):
                        raise ValueError("配列のサイズまたは型が不正です。")
        return np.load(path, allow_pickle=False)
    except (BadZipFile, EOFError) as exc:
        raise ValueError("NPZファイルを読み込めません。") from exc


def features(x, center, scale):
    # Linear term plus a separate slope on either side of the training mean.
    z = np.clip((x - center) / scale, -6.0, 6.0)
    return np.concatenate((z, np.abs(z)), axis=-1)


def products(projected):
    # Bound the effect of unusual poses before multiplying two estimates.
    p = np.clip(projected, -9.0, 9.0)
    return p[..., PAIR_I] * p[..., PAIR_J]


def cosines(projected, frequency, phase):
    # Bounded for any input, so an unusual pose can't be extrapolated.
    p = np.clip(projected, -6.0, 6.0)
    return np.cos(np.einsum("...i,ij->...j", p, frequency) + phase)


@dataclass(frozen=True)
class Interactions:
    projection: np.ndarray
    weights: np.ndarray

    def predict(self, z):
        projected = np.einsum("i,ij->j", z, self.projection)
        return np.einsum("i,ij->j", products(projected), self.weights)

    def selected(self, mask):
        weights = np.where(mask[FOCUS], self.weights, np.float32(0))
        return Interactions(self.projection, weights) if weights.any() else None


@dataclass(frozen=True)
class Waves:
    """Smooth nonlinear terms of the projected expressions, for the WAVED outputs."""

    projection: np.ndarray
    frequency: np.ndarray
    phase: np.ndarray
    weights: np.ndarray

    def predict(self, z):
        projected = np.einsum("i,ij->j", z, self.projection)
        terms = cosines(projected, self.frequency, self.phase)
        return np.einsum("i,ij->j", terms, self.weights)

    def selected(self, mask):
        weights = np.where(mask[WAVED], self.weights, np.float32(0))
        return replace(self, weights=weights) if weights.any() else None


@dataclass(frozen=True)
class DirectMapper:
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    trained: np.ndarray
    approved: np.ndarray
    report: dict
    interactions: Interactions | None = None
    waves: Waves | None = None

    def predict(self, expression):
        """Return 52 iPhone-side coefficients from a single native 383-vector."""
        if expression is None:
            return None
        x = np.asarray(expression, np.float32)
        if x.shape != (INPUTS,) or not np.isfinite(x).all():
            return None
        f = features(x, self.center, self.scale)
        # Avoid launching a BLAS worker pool for a single camera frame.
        y = np.einsum("i,ij->j", f, self.weights) + self.bias
        if self.interactions is not None:
            y[FOCUS] += self.interactions.predict(f[:INPUTS])
        if self.waves is not None:
            y[WAVED] += self.waves.predict(f[:INPUTS])
        return np.clip(y, 0.0, 1.0)

    def save(self, path):
        path = Path(path)
        if path.name.lower() == TRAIN_FILE:
            raise ValueError("学習データとは別のファイル名を指定してください。")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
            tmp = Path(fp.name)
        try:
            with tmp.open("wb") as fp:
                extra = {}
                schema = MODEL_SCHEMA
                if self.interactions is not None:
                    schema = INTERACTION_SCHEMA
                    extra["projection"] = self.interactions.projection
                    extra["products"] = self.interactions.weights
                if self.waves is not None:
                    schema = WAVE_SCHEMA
                    extra["wave_projection"] = self.waves.projection
                    extra["wave_frequency"] = self.waves.frequency
                    extra["wave_phase"] = self.waves.phase
                    extra["waves"] = self.waves.weights
                np.savez(
                    fp,
                    schema=schema,
                    channels=NAMES,
                    center=self.center,
                    scale=self.scale,
                    weights=self.weights,
                    bias=self.bias,
                    trained=self.trained,
                    approved=self.approved,
                    report=json.dumps(self.report, ensure_ascii=False, allow_nan=False),
                    **extra,
                )
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with numeric_archive(path, 2 << 20) as data:

            def array(key, shape, flag=False):
                a = data[key]
                if a.shape != shape or (a.dtype.kind != ("b" if flag else "f")):
                    raise ValueError(f"Mapper の {key} の形式が異なります。")
                if not flag and (not np.isfinite(a).all() or np.abs(a).max() > 1e5):
                    raise ValueError(f"Mapper の {key} に異常値があります。")
                return np.ascontiguousarray(a, dtype=bool if flag else np.float32)

            schema = data["schema"].item()
            if schema not in (MODEL_SCHEMA, INTERACTION_SCHEMA, WAVE_SCHEMA) or data[
                "channels"
            ].tolist() != list(NAMES):
                raise ValueError("この版に対応した独自Mapperを選択してください。")
            interactions = waves = None
            # A wave model carries the products only if they were selected too.
            if schema == INTERACTION_SCHEMA or (
                schema == WAVE_SCHEMA and "products" in data.files
            ):
                if not {"projection", "products"}.issubset(data.files):
                    raise ValueError("Mapper の組み合わせ推定の係数が不足しています。")
                interactions = Interactions(
                    array("projection", (INPUTS, len(PROJECTED))),
                    array("products", (len(PAIR_I), len(FOCUS))),
                )
            if schema == WAVE_SCHEMA:
                if not {
                    "wave_projection",
                    "wave_frequency",
                    "wave_phase",
                    "waves",
                }.issubset(data.files):
                    raise ValueError("Mapper の非線形推定の係数が不足しています。")
                waves = Waves(
                    array("wave_projection", (INPUTS, len(PROJECTED))),
                    array("wave_frequency", (len(PROJECTED), WAVES)),
                    array("wave_phase", (WAVES,)),
                    array("waves", (WAVES, len(WAVED))),
                )
            report = json.loads(data["report"].item())
            model = cls(
                array("center", (INPUTS,)),
                array("scale", (INPUTS,)),
                array("weights", (2 * INPUTS, OUTPUTS)),
                array("bias", (OUTPUTS,)),
                array("trained", (OUTPUTS,), True),
                array("approved", (OUTPUTS,), True),
                report,
                interactions,
                waves,
            )
            if (
                not isinstance(report, dict)
                or report.get("kind") not in ("iphone", "video_proxy", "synthetic")
                or model.scale.min() < 1e-5
                or not model.trained.any()
                or (model.approved & ~model.trained).any()
                or model.approved[GAZE].any()
                or (
                    interactions is not None
                    and (
                        report["kind"] != "iphone"
                        or interactions.weights[:, ~model.approved[FOCUS]].any()
                    )
                )
                or (
                    waves is not None
                    and (
                        report["kind"] != "iphone"
                        or waves.weights[:, ~model.trained[WAVED]].any()
                    )
                )
                or (report["kind"] != "iphone" and model.approved.any())
            ):
                raise ValueError("Mapper の出力設定が不正です。")
            return model


class MapperEyelids:
    """Eyelid and Hybrid correction state owned by one capture stream."""

    # Changes below the first threshold are usually fit noise. Larger
    # changes progressively bypass the filter, including on reopening.
    CHANNELS = tuple(
        (INDEX[name + side], quiet, fast)
        for side in ("Left", "Right")
        for name, quiet, fast in (
            ("eyeBlink", 0.045, 0.15),
            ("eyeWide", 0.025, 0.095),
            ("eyeSquint", 0.035, 0.13),
        )
    )

    def __init__(self):
        self.chew = ChewCycle()
        self.reset()

    def reset(self):
        self._reset_smoothing()
        self.recovery = Recovery()
        self.contact = lip_contact.Contact()
        self.cheek_hold = face_delta.CheekHold()

    def _reset_smoothing(self):
        self.stamp = None
        self.previous = None
        self.chew.reset()

    def update(self, values, now, smooth, *, measurement=None, neutral=None):
        if values is None or now is None:
            self.reset()
            return
        if not smooth:
            # Lip motion, cheek puff and blink recovery still need history
            # when the user disables eyelid smoothing.
            self._reset_smoothing()
            return
        dt = now - self.stamp if self.stamp is not None else 0
        if 0 < dt < 0.10:
            retain = math.exp(-dt / (smooth * 0.0017))
            for key, quiet, fast in self.CHANNELS:
                value = float(values[key])
                previous = float(self.previous[key])
                delta = value - previous
                if abs(delta) >= fast:
                    continue
                t = max(0.0, (abs(delta) - quiet) / (fast - quiet))
                if key in LIDS:
                    # The last part of a blink can move very little before
                    # the peak. Pass it and its first release sample intact.
                    t = max(t, (max(previous, value) - 0.36) / 0.20)
                    if t >= 1:
                        continue
                values[key] = value - retain * (1 - t * t * (3 - 2 * t)) * delta
        self.stamp = now
        self.previous = values
        weight = self.chew.update(measurement, now, dt)
        if weight < 0.001 or measurement.geometry_sample is None:
            return
        # Keep the 0.41 filter's history untouched. Only reduce unsupported
        # partial closure on this output, never manufacture an eyeWide signal.
        self.previous = values.copy()
        sample = measurement.geometry_sample
        for side, (bottom, top, _) in enumerate(LID_SHAPE):
            # Raw fit is in sensor order. Predictions are still in iPhone order.
            key = BLEND[LIDS[side]]
            closed = float(values[key])
            if closed <= 0 or closed >= 0.50:
                continue
            trust = min(sample.confidence[bottom], sample.confidence[top])
            gap = sample.raw[top] - sample.raw[bottom]
            ref = neutral[top] - neutral[bottom] if neutral is not None else 7.0
            if not (trust > 0.45 and gap > 0 and ref > 0):
                continue
            support = gate(trust, 0.45, 0.80) * gate(gap / max(5.0, ref), 0.68, 0.92)
            support *= 1 - gate(measurement.blend[LIDS[side]], 0.025, 0.16)
            support *= 1 - gate(measurement.blend[SQUINT[side]], 0.19, 0.34)
            support *= 1 - gate(closed, 0.32, 0.50)
            values[key] *= 1 - 0.76 * weight * support


class MapperHold:
    """Fade the last Mapper output through a loss, in step with the standard outputs.

    The Mapper has no input without a face. Falling back to the standard values for
    those frames would jump between two different estimates of the same expression.
    """

    def __init__(self):
        self.clear()

    def clear(self):
        self.motion = self.mask = self.stamp = None
        self.gaze = False
        self.delta = False

    def keep(self, motion, override, profile, now, *, delta=False):
        self.motion = motion
        self.mask = override.mask if profile.iphone_axes else override.native
        self.delta = delta
        if delta:
            self.mask = self.mask.copy()
            self.mask[face_delta.CHANNELS] = True
        self.gaze = override.trial
        self.stamp = now

    def release(self, standard, now):
        if self.motion is None:
            return standard
        factor = release_factor(now - self.stamp)
        if not factor:
            self.clear()
            return standard
        blend = standard.blend.copy()
        blend[self.mask] = self.motion.blend[self.mask] * factor
        cheeks, pose = standard.cheeks, standard.pose
        if self.mask[PUFF] and self.motion.cheeks is not None:
            cheeks = self.motion.cheeks * factor
        if self.gaze and self.mask[GAZE].any():
            pose = pose.copy()
            for side, indices in enumerate(GAZE):
                eye = 9 if side == 0 else 6  # stored right eye first
                for axis in (0, 1):
                    if self.mask[indices[2 * axis]]:
                        pose[eye + axis] = self.motion.pose[eye + axis] * factor
        result = replace(standard, blend=blend, cheeks=cheeks, pose=pose)
        return _sync_mouth(result) if self.delta else result


def _sync_mouth(motion):
    """Keep the VTS signed inputs in step with the corrected ARKit weights."""
    _, sl, sr, fl, fr, left, right = motion.blend[face_delta.CHANNELS]
    position = motion.mouth_position
    if position is not None:
        position = position.copy()
        position[0] = left - right
    return replace(motion, corners=np.array([sl - fl, sr - fr]), mouth_position=position)


class MapperOverride:
    """Replace only selected ARKit outputs. Keep independent, local rig controls."""

    def __init__(self, model, trial=False, *, bundled=False, teacher=True):
        self.model = model
        self.trial = trial
        self.bundled = bundled
        # Cheeks, mouth corners and sideways travel are refined for either Mapper.
        # Blink and lip contact recovery only offset habits of the bundled fit.
        self.delta = not trial and teacher
        self.teacher = bundled and self.delta
        # The cheek/mouth correction needs the output of its original input layer.
        # Reuse the bundled normalization and interactions. Only the linear terms
        # for approved cheek/mouth inputs are stored in the correction archive.
        if self.delta:
            network = face_delta.load()
            source = bundled_mapper.load()
            indices = face_delta.ARKIT[source.approved[face_delta.ARKIT]]
            weights = np.zeros_like(source.weights)
            bias = np.zeros_like(source.bias)
            weights[:, indices] = network["reference_weights"]
            bias[indices] = network["reference_bias"]
            self.delta_model = replace(source, weights=weights, bias=bias)
        self.mask = model.trained.copy() if trial else model.approved.copy()
        # Keep a measured eye axis if either opposing direction lacks labels.
        for a, b in GAZE.reshape(-1, 2):
            if not (self.mask[a] and self.mask[b]):
                self.mask[[a, b]] = False
        self.native = self.mask[BLEND]
        if not self.mask.any():
            raise ValueError("採用できる項目がありません。標準のままか、試験出力を選べます。")

    def apply(self, standard, expression, profile, *, eyelids=None, now=None, measurement=None,
              hybrid=False, detection=None, hold=None):
        y = self.model.predict(expression)
        # Use the original prediction here, before MP recovery and gain.
        delta = None
        cheek_hold = eyelids.cheek_hold if eyelids is not None else None
        if hybrid and self.delta and detection is not None and y is not None:
            base = self.delta_model.predict(expression)
            own = (y, self.mask)
            if base is not None:
                delta = face_delta.predict(
                    detection, standard, base, profile, cheek_hold=cheek_hold, now=now, fallback=own
                )
        if delta is None and cheek_hold is not None:
            # Includes calibration, unreliable landmarks and disabled correction.
            cheek_hold.reset()
        if eyelids is not None:
            # predict() returns a fresh array. Filter before mirroring, gains
            # and selection so muted and unselected channels never leak.
            eyelids.update(
                y,
                now,
                0 if self.trial else profile.smooth,
                measurement=measurement,
                neutral=profile.geometry_neutral,
            )
        if y is None:
            if hold is not None:
                hold.keep(standard, self, profile, now)
            return standard
        if hybrid and self.teacher and measurement is not None and eyelids is not None:
            # Advanced indexing copies the prediction. Preserve the filter's
            # state, raw training targets, unselected channels and rig controls.
            native = y[BLEND]
            eyelids.recovery.apply(native, measurement, now, smooth=profile.smooth)
            if self.native[lip_contact.CLOSE] and self.native[lip_contact.JAW]:
                eyelids.contact.apply(native, measurement, profile.geometry_neutral, now)
            y = native[BLEND]
        gains = np.asarray(profile.gains)
        if profile.iphone_axes:
            mask = self.mask
            gains = gains[BLEND]  # runtime stores gains in sensor order
        else:
            mask = self.native
            y = y[BLEND]
        gain = gains * (profile.strength / 110)
        blend = standard.blend.copy()
        blend[mask] = np.clip((y * gain)[mask], 0.0, 1.0)
        if delta is not None:
            channels = face_delta.CHANNELS if profile.iphone_axes else BLEND[face_delta.CHANNELS]
            blend[channels] = np.clip(delta * gain[channels], 0.0, 1.0)
        cheeks = standard.cheeks
        if (mask[PUFF] or delta is not None) and cheeks is not None:
            peak = max(cheeks)
            cheeks = cheeks * (blend[PUFF] / peak) if peak > 1e-5 else np.full(2, blend[PUFF])
        pose, scale = standard.pose, standard.gaze_scale
        if self.trial and mask[GAZE].any():
            # Eye rotation isn't a PCA input. Only trial mode can replace it.
            # Resolve opposing channels before 30->60 interpolation.
            pose = pose.copy()
            angles = pose[6:].reshape(2, 3)[::-1]
            scale = scale.copy() if scale is not None else np.ones((2, 4))
            for side, indices in enumerate(GAZE):
                for axis, (a, b) in enumerate((indices[:2], indices[2:])):
                    if not mask[a]:
                        continue
                    signed = blend[a] - blend[b]
                    blend[a], blend[b] = max(0, signed), max(0, -signed)
                    scale[side, 2 * axis : 2 * axis + 2] = 1
                    if axis == 0:
                        angles[side, 0] = -15 * blend[a] + 30 * blend[b]
                    else:
                        angles[side, 1] = (-1 if side == 0 else 1) * (30 * blend[a] - 35 * blend[b])
        result = replace(standard, blend=blend, cheeks=cheeks, pose=pose, gaze_scale=scale)
        if delta is not None:
            result = _sync_mouth(result)
        if hold is not None:
            hold.keep(result, self, profile, now, delta=delta is not None)
        return result
