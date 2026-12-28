"""Per-source neutral reference, channel gains, and motion-adaptive filtering."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import corners as lip_tips
from . import geometry, mouth_position, openxr, response
from .cheeks import PUFF, SHAPE, SMILE, CheekFilter, expansion, neutral_sample
from .chewing import ChewingFilter, PuffFilter, gate
from .outputs import INDEX, NAMES, Motion
from .tongue import LiftFilter


def defaults():
    return [1.0 for _ in NAMES]


@dataclass
class Profile:
    gains: list = field(default_factory=defaults)
    smooth: int = 38
    neutral: list | None = None
    closed: list | None = None
    signs: list = field(default_factory=lambda: [1, 1, 1])
    strength: int = 110
    cheek_neutral: list | None = None
    cheek_full: list | None = None
    mouth_neutral: list | None = None
    xr_gains: list = field(default_factory=lambda: [1.0] * len(openxr.CHANNELS))
    xr_neutral: list | None = None
    geometry_gains: list = field(default_factory=lambda: [1.0] * geometry.COUNT)
    geometry_neutral: list | None = None
    iphone_axes: bool = False
    expression_response: bool = False
    camera_exposure: int = 0

    def validate(self):
        if type(self.iphone_axes) is not bool or type(self.expression_response) is not bool:
            raise ValueError("response")
        if type(self.camera_exposure) is not int or self.camera_exposure not in (0, -6, -7, -8):
            raise ValueError("exposure")
        gains = np.asarray(self.gains, dtype=float)
        if gains.shape != (52,) or not ((gains >= 0) & (gains <= 3)).all():
            raise ValueError("gains")
        self.gains = gains.tolist()
        self.geometry_gains = geometry.vector(self.geometry_gains, 0, 3).tolist()
        if self.geometry_neutral is not None:
            if self.neutral is None:
                raise ValueError("Geometry reference requires neutral")
            self.geometry_neutral = geometry.vector(self.geometry_neutral).tolist()
        self.xr_gains = openxr.checked(self.xr_gains, 3).tolist()
        if self.xr_neutral is not None:
            if self.neutral is None:
                raise ValueError("OpenXR reference requires neutral")
            self.xr_neutral = openxr.checked(self.xr_neutral).tolist()
        if not 0 <= self.smooth <= 100 or not 10 <= self.strength <= 250:
            raise ValueError("settings")
        if self.neutral is not None:
            arr = np.asarray(self.neutral, dtype=float)
            if arr.shape != (64,) or not np.isfinite(arr).all():
                raise ValueError("neutral")
            self.neutral = arr.tolist()
        if self.mouth_neutral is not None:
            base = np.asarray(self.mouth_neutral, dtype=float)
            if self.neutral is None or base.shape not in ((4,), (5,)) or not np.isfinite(base).all():
                raise ValueError("mouth reference")
            self.mouth_neutral = base.tolist()
        if self.closed is not None:
            peaks = np.asarray(self.closed, dtype=float)
            if (
                self.neutral is None
                or peaks.shape != (2,)
                or not np.all((peaks > 0) & (peaks <= 1))
            ):
                raise ValueError("closed")
        if len(self.signs) != 3 or any(s not in (1, -1) for s in self.signs):
            raise ValueError("signs")
        if self.cheek_neutral is not None:
            base = np.asarray(self.cheek_neutral, dtype=float)
            if self.neutral is None or base.shape != SHAPE or not np.isfinite(base).all():
                raise ValueError("cheek reference")
            self.cheek_neutral = base.tolist()
        if self.cheek_full is not None:
            span = np.asarray(self.cheek_full, dtype=float)
            if (
                self.cheek_neutral is None
                or span.shape != (2,)
                or not np.all((span >= 2.0) & (span <= 16.0))
            ):
                raise ValueError("cheek range")
            self.cheek_full = span.tolist()
        return self


MOUTH = [i for i, name in enumerate(NAMES) if name.startswith(("mouth", "jaw"))]
SPEECH = [INDEX[name] for name in ("jawOpen", "mouthClose", "mouthFunnel", "mouthPucker")]
FOLDS = [i for i, name in enumerate(NAMES) if name.startswith(("mouthDimple", "mouthPress"))]
LIDS = [INDEX["eyeBlinkLeft"], INDEX["eyeBlinkRight"]]
TONGUE = INDEX["tongueOut"]
TIP_HEIGHT = geometry.INDEX["TongueContact"]
TIP_REACH = geometry.INDEX["TongueReach"]
LIP_GAP = geometry.INDEX["LipGap"]
GAZE = np.array(
    [
        [INDEX["eyeLook" + direction + side] for direction in ("Up", "Down", "In", "Out")]
        for side in ("Left", "Right")
    ]
)


def gaze_channels(eyes):
    """Convert signed left/right angles to opposing channels only after filtering."""
    pitch = eyes[:, 0]
    inward = eyes[:, 1] * [-1, 1]
    return np.maximum(0.0, np.column_stack((-pitch / 15, pitch / 30, inward / 30, -inward / 35)))


def _unit(value):
    return min(1.0, max(0.0, value))


def _view_offset(move, mean, extent, margin, limit, span):
    # Never create a glance from head motion alone. Limit the correction
    # near centre as well as at the edge of the fitted iris range.
    cap = min(limit, margin + 0.88 * abs(mean)) * _unit((extent - 0.2) / span)
    return min(cap, max(-cap, move))


def _project_eyes(rx, ry, lx, ly, pitch, yaw, weight):
    # Work in signed angles. The vertical fit overstates small changes in
    # elevation when the face is pitched relative to the camera.
    mx, my = (rx + lx) * 0.5, (ry + ly) * 0.5
    vertical = -0.38 * mx - 0.32 * pitch * (1 - 0.20 * _unit((pitch - 1) / 11))
    sx = weight * _view_offset(vertical, mx, max(abs(rx), abs(lx)), 2.7, 8, 1.8)
    dx = weight * 0.42 * (lx - rx)
    # Convergence is meaningful at short distances. An outward split is
    # more likely a fit error. In that case favour the binocular midpoint
    # and rely less on yaw, without swapping the two directions.
    diff = ly - ry
    divergence = _unit((diff - 2) / 10)
    weight *= 1 - _unit((min(ry, -ly) - 3) / 8)
    mix = 0.32 + 0.10 * _unit((abs(diff) - 3) / 11) + 0.08 * divergence
    horizontal = (-0.08 * my - 0.245 * yaw) * (1 - 0.88 * divergence)
    sy = weight * _view_offset(horizontal, my, max(abs(ry), abs(ly)), 3, 9, 2.8)
    dy = weight * mix * diff
    return rx + dx + sx, ry + dy + sy, lx - dx + sx, ly - dy + sy


def align_gaze(m, profile, state=None, now=None):
    """Reduce binocular disagreement on the output, never on the held observations."""
    # A closed eye uses a held sample. Do not let that stale direction
    # influence the seeing eye. A muted blink provides no usable confidence.
    left, right = LIDS
    gl, gr = profile.gains[left], profile.gains[right]
    previous, since = None, None
    if state is not None:
        last, state.gaze = state.gaze, None
        # Unlike measurement history, this state is in output coordinates.
        # An axis switch mid-blink invalidates the held direction.
        if last is not None and now is not None and 0 < now - last[0] < 0.10:
            if last[3] == profile.iphone_axes:
                previous, since = last[1], last[2]
    if m.gaze_scale is None or min(gl, gr) <= 0:
        return
    if profile.iphone_axes:
        gl, gr = gr, gl
    scale = profile.strength * 0.01
    a, b = float(m.blend[left]) / (gl * scale), float(m.blend[right]) / (gr * scale)
    weight = _unit((0.76 - max(a, b)) / 0.32)
    rx, ry, _, lx, ly, _ = m.pose[6:].tolist()
    # The raw fit already holds an occluded iris. Hold the corrected
    # output as well for a bilateral blink, so it cannot jump back to the
    # uncorrected angles. A wink never freezes the seeing eye.
    closure = min(a, b)
    if closure < 0.46 or abs(a - b) > 0.36:
        since = None
    elif since is None:
        since = now
    # A sustained partial squint must still allow looking around. Only
    # keep holding past a short blink when both irises are occluded.
    if previous is not None and since is not None and (closure >= 0.64 or now - since < 0.12):
        corrected = previous
    elif weight > 0:
        pitch = float(m.pose[0]) * profile.signs[0]
        yaw = float(m.pose[1]) * profile.signs[1]
        corrected = _project_eyes(rx, ry, lx, ly, pitch, yaw, weight)
    else:
        return
    if state is not None and now is not None:
        state.gaze = now, corrected, since, profile.iphone_axes
    if corrected == (rx, ry, lx, ly):
        return
    m.pose = m.pose.copy()
    m.pose[6], m.pose[7], m.pose[9], m.pose[10] = corrected
    eyes = m.pose[6:].reshape(2, 3)[::-1]
    m.blend[GAZE] = np.minimum(1.0, gaze_channels(eyes) * m.gaze_scale)


def _hybrid_gaze(eyes, shift, trust, closed, reopening):
    # As the eyes reopen, a shared horizontal glance is more reliable
    # than the visible area of either iris alone.
    low, high = min(closed), max(closed)
    if low <= .30:
        return
    left, right = shift[:, 1]
    if reopening and left * right > 0:
        agree = gate(min(abs(left), abs(right)), 2., 6.)
        agree *= 1 - gate(high, .56, .69)
        eyes[:, 1] += agree * (1 - trust) * shift[:, 1]
    # A closing upper lid hides the top of the iris. Attenuate a downward
    # jump in a bilateral blink without freezing the horizontal gaze.
    blink = gate(low, .40, .58) * gate(high, .65, .90)
    if blink:
        eyes[:, 0] -= .65 * blink * np.maximum(0., shift[:, 0] * trust)


def _raised_tongue(sample, value, previous, gain):
    """Extra filter time for an already extended tongue above the incisors."""
    if sample is None or gain <= 0 or min(value, previous) <= 0:
        return 0.
    # A raised tip can alternate between curling and forward extension.
    # Filter only the forward channel, and release as soon as the tip
    # descends, the mouth shuts or the current extension signal disappears.
    support = gate(min(value, previous) / gain, .05, .11)
    support *= gate(sample.raw[TIP_HEIGHT], 1.5, 3.5)
    support *= gate(sample.raw[LIP_GAP], 3., 5.) * gate(sample.confidence[LIP_GAP], .5, .85)
    if not support:
        return 0.
    # A sudden drop with the tip still up, or a surge while it is behind
    # the lower lip, lacks corroboration from the fitted geometry.
    delta = (value - previous) / gain
    fall = gate(-delta, .08, .22)
    rise = gate(delta, 0., .08) * gate(-sample.raw[TIP_REACH], 0., 1.5)
    return support * (.0012 + .004 * fall + .005 * rise)


def release_factor(elapsed):
    """Hold briefly through occlusion, then release. No frozen smile on disconnect."""
    factor = math.exp(-max(0.0, elapsed - 0.09) / 0.12)
    return factor if factor >= 0.01 else 0.0


class Calibrator:
    def __init__(self, profile, *, independent=False, hybrid=False):
        self.independent = independent
        self.hybrid = hybrid
        self.profile = profile
        self.clear()

    def clear(self):
        self.samples = None
        self.corner_state = None
        self.xr_state = None
        self.geometry = geometry.Filter()
        self.position = mouth_position.PositionFilter()
        self.chewing = ChewingFilter()
        self.lift = LiftFilter()
        self.puff = PuffFilter()
        self.position_samples = []
        self.xr_samples = []
        self.geometry_samples = []
        self.eyes = False
        self.puffing = False
        self.cheek_samples = []
        self.cheeks = CheekFilter()
        self.pressure = response.PressureFilter()
        self.origin = None
        self.prev = None
        self.previous_blink = None
        self.last_time = None
        self.found = None

    def start(self, eyes=False, puff=False):
        self.lift.reset()
        self.puff.reset()
        self.position_samples = []
        self.xr_samples = []
        self.geometry_samples = []
        self.eyes = eyes and self.profile.neutral is not None
        self.puffing = bool(puff)
        self.samples = []
        self.cheek_samples = []
        self.since = None

    def step(self, motion, now):
        """Return adjusted motion, progress (or None), and a completed reference if any."""
        adjusted, progress, ref = self._step(motion, now)
        if ref is not None or (not self.profile.expression_response and self.pressure.last is not None):
            self.pressure = response.PressureFilter()
        adjusted = response.apply(
            adjusted, self.profile, self.cheeks.support, self.pressure,
            now if motion is not None else None,
            sample=motion.geometry_sample if motion is not None else None,
        )
        if self.profile.expression_response and self.profile.neutral is not None:
            align_gaze(adjusted, self.profile, self.pressure, now if motion is not None else None)
        if self.hybrid:
            if motion is None or progress is not None or ref is not None or not self.profile.expression_response:
                self.lift.reset()
                self.puff.reset()
            else:
                self.lift.apply(
                    adjusted, motion.tongue_sample, self.profile, now, apex=motion.tongue_apex,
                )
                self.puff.apply(adjusted, motion.cheek_sample, self.profile, now)
        return adjusted, progress, ref

    def _step(self, motion, now):
        if motion is None:
            self.previous_blink = None
            self.cheeks.interrupt()
            if self.samples is not None:
                self.start(self.eyes, self.puffing)
            return self.missing(now), 0 if self.samples is not None else None, None
        raw = np.concatenate([motion.blend, motion.pose])
        ref = None
        progress = None
        if self.samples is not None:
            if not self.samples:
                self.since = now
            self.samples.append(raw)
            if motion.geometry_sample is not None:
                self.geometry_samples.append(motion.geometry_sample.raw)
            if motion.xr is not None:
                self.xr_samples.append(openxr.checked(motion.xr))
            self.cheek_samples.append(motion.cheek_sample)
            self.position_samples.append(motion.position_sample)
            progress = min(
                1,
                (now - self.since) / (1.8 if self.puffing else 1.6 if self.eyes else 1.2),
                len(self.samples) / 8,
            )
            if progress >= 1:
                if self.puffing:
                    ref = self.register_puff()
                elif self.eyes:
                    # Allow time to close both eyes before measuring the plateau.
                    held = np.asarray(self.samples[len(self.samples) // 3 :])[:, LIDS]
                    peak = np.median(held, axis=0)
                    span = peak - np.asarray(self.profile.neutral)[LIDS]
                    if np.all(span >= 0.18):
                        self.profile.closed = peak.tolist()
                        ref = self.profile.closed
                    else:
                        ref = []
                else:
                    # A blink during neutral registration must not bias the
                    # reference eye angle or compress the available blink range.
                    samples = np.asarray(self.samples)
                    open_eyes = np.max(samples[:, LIDS], axis=1) < 0.55
                    if np.count_nonzero(open_eyes) >= 4:
                        samples = samples[open_eyes]
                    ref = np.median(samples, axis=0).tolist()
                    self.profile.neutral = ref
                    self.profile.geometry_neutral = None
                    if len(self.geometry_samples) == len(self.samples):
                        measurements = np.asarray(self.geometry_samples)
                        if np.count_nonzero(open_eyes) >= 4:
                            measurements = measurements[open_eyes]
                        self.profile.geometry_neutral = np.median(measurements, axis=0).tolist()
                    self.geometry = geometry.Filter()
                    self.profile.xr_neutral = (
                        np.median(self.xr_samples, axis=0).tolist()
                        if len(self.xr_samples) == len(self.samples) else None
                    )
                    self.profile.closed = None
                    self.profile.cheek_neutral = neutral_sample(self.cheek_samples)
                    self.profile.mouth_neutral = mouth_position.neutral(self.position_samples)
                    self.position.reset()
                    self.chewing.reset()
                    self.profile.cheek_full = None
                    self.cheeks.reset()
                self.samples = None
                self.xr_samples = []
                self.geometry_samples = []
                self.position_samples = []
                self.cheek_samples = []
                self.prev = None
        opt = self.profile
        result = raw.copy()
        amp = result[:52]
        if self.origin is None:
            self.origin = raw[55:58].copy()
        if opt.neutral is not None:
            neutral = np.asarray(opt.neutral)
            amp[:] = (raw[:52] - neutral[:52]) / np.maximum(0.3, 1 - neutral[:52])
            if opt.closed is not None:
                span = np.maximum(0.18, np.asarray(opt.closed) - neutral[LIDS])
                amp[LIDS] = (raw[LIDS] - neutral[LIDS]) / span
            result[52:] -= neutral[52:]
        else:
            result[55:58] -= self.origin
        # Gaze confidence follows physical closure, independent of output gains.
        closed = np.clip(amp[LIDS], 0.0, 1.0)
        gains = np.array(opt.gains) * (opt.strength * 0.01)
        amp *= gains
        np.clip(amp, 0, 1, out=amp)
        for s in ("Left", "Right"):
            blink = INDEX["eyeBlink" + s]
            amp[INDEX["eyeWide" + s]] *= 1 - amp[blink]
        result[52:55] *= opt.signs
        continuous = self.prev is not None and 0 <= now - self.last_time < 0.35
        eyes = result[58:].reshape(2, 3)[::-1]
        old = self.prev[58:].reshape(2, 3)[::-1] if continuous else np.zeros((2, 3))
        # Roll off unreliable iris measurements during a wink. Both eye angles
        # and the 8 ARKit gaze signals come from the same held direction.
        trust = np.clip((0.76 - closed) / 0.28, 0.0, 1.0)
        shift = eyes - old
        eyes[:] = old + shift * trust[:, None]
        paired = (
            self.hybrid and continuous and self.previous_blink is not None
            and 0 < now - self.last_time < .10
        )
        if paired:
            _hybrid_gaze(eyes, shift, trust, closed, self.previous_blink)
        self.previous_blink = min(closed) >= .76
        if continuous and opt.smooth:
            dt = np.clip(now - self.last_time, 0.001, 0.1)
            # Reduce lag on fast movements without introducing a multi-frame queue.
            diff = np.abs(result - self.prev)
            diff[52:55] /= 30
            diff[55:58] *= 8
            tau = (0.0006 * opt.smooth) / (1 + 10 * diff)
            # Slow down near the sensor noise floor, but pass sudden closures,
            # small speech movements, and saccades without waiting another frame.
            tau[LIDS] = opt.smooth * (0.00006 + 0.0015 / (1 + (diff[LIDS] / 0.065) ** 2))
            tau[MOUTH] = opt.smooth * (0.00014 + 0.0020 / (1 + (diff[MOUTH] / 0.043) ** 2))
            tau[FOLDS] = opt.smooth * (0.00016 + 0.0028 / (1 + (diff[FOLDS] / 0.085) ** 2))
            tau[SPEECH] = opt.smooth * (0.00012 + 0.0012 / (1 + (diff[SPEECH] / 0.023) ** 2))
            tau[52:55] = opt.smooth * (0.00016 + 0.0012 / (1 + (diff[52:55] / 0.022) ** 2))
            tau[58:] = opt.smooth * (0.00018 + 0.0024 / (1 + (diff[58:] / 2.25) ** 2))
            if paired and amp[TONGUE] > 0:
                extra = _raised_tongue(
                    motion.geometry_sample, amp[TONGUE], self.prev[TONGUE], gains[TONGUE]
                )
                tau[TONGUE] += min(.20, opt.smooth * extra)
            result = self.prev + (result - self.prev) * (-np.expm1(-dt / tau))
        result[GAZE] = np.minimum(1.0, gaze_channels(result[58:].reshape(2, 3)[::-1]) * gains[GAZE])
        if motion.cheeks is not None:
            native = motion.cheeks
            if opt.neutral is not None:
                native = np.maximum(0.0, native - neutral[PUFF]) / max(0.3, 1.0 - neutral[PUFF])
            sides = self.cheeks.update(
                motion.cheek_sample, native, motion.blend, opt, now, gains[PUFF]
            )
            result[PUFF] = sides.max()
        else:
            sides = None
        position = chewing = None
        if self.independent:
            position = self.position.update(
                motion.position_sample, opt, gains, now - self.last_time if continuous else 0
            )
            position, chewing = self.chewing.update(
                motion, position, sides, opt, gains[PUFF], now - self.last_time if continuous else 0,
                self.position.reference,
            )
        elif self.corner_state is not None and not opt.expression_response:
            self.position.reset()
            self.chewing.reset()
        if self.independent or opt.expression_response:
            target = lip_tips.estimate(
                motion.cheek_sample,
                self.cheeks.reference,
                result[:52],
                gains,
                opt.neutral is not None,
                subtle=opt.expression_response,
            )
            self.corner_state = lip_tips.smooth(
                target, self.corner_state, now - self.last_time if continuous else 0, opt.smooth
            )
        else:
            self.corner_state = None
        self.xr_state = openxr.adjust(
            motion.xr, opt, self.xr_state, now - self.last_time if continuous else 0
        )
        geo = self.geometry.update(
            motion.geometry_sample, opt, now - self.last_time if continuous else 0,
            closed=closed,
        )
        self.prev = result
        self.last_time = self.found = now
        return (
            Motion(
                result[:52], result[52:], sides, gaze_scale=gains[GAZE], corners=self.corner_state,
                mouth_position=position, chewing=chewing, xr=self.xr_state,
                geometry=geo, native_xr=motion.native_xr,
            ),
            progress,
            ref,
        )

    def register_puff(self):
        """A bilateral hold measures each cheek separately. Keep a good prior on failure."""
        base = self.profile.cheek_neutral
        if base is None:
            return []
        start = len(self.samples) // 3
        rest_smile = np.asarray(self.profile.neutral)[SMILE]
        measured = []
        for raw, sample in zip(self.samples[start:], self.cheek_samples[start:]):
            if sample is None or not np.isfinite(sample).all():
                continue
            dist, q = expansion(sample, base, raw[:52], rest_smile)
            if min(q) > 0.55:
                measured.append(dist)
        if len(measured) < max(4, (len(self.samples) - start) * 0.6):
            return []
        span = np.median(measured, axis=0)
        if (
            min(span) < 2.0
            or max(span) > 16.0
            or np.any(np.percentile(measured, 25, axis=0) < span * 0.6)
        ):
            return []
        self.profile.cheek_full = span.tolist()
        return self.profile.cheek_full

    def missing(self, now):
        if self.prev is None:
            return Motion.rest()
        factor = release_factor(now - self.found)
        if not factor:
            self.prev = None
            return Motion.rest()
        out = self.prev * factor
        corners = (
            self.corner_state * factor
            if (self.independent or self.profile.expression_response) and self.corner_state is not None
            else None
        )
        return Motion(
            out[:52], out[52:], self.cheeks.values * factor, corners=corners,
            mouth_position=self.chewing.position * factor if self.independent else None,
            chewing=self.chewing.values * factor if self.independent else None,
            xr=self.xr_state * factor if self.xr_state is not None else None,
            geometry=self.geometry.previous * factor if self.geometry.previous is not None else None,
        )
