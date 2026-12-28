"""Independent GNM v4 expression weights lost or averaged in the ARKit projection."""

import math

import numpy as np

# This order is also the on-disk profile order. Resolve model offsets by name.
# All directions are relative to the performer, unaffected by preview mirroring.
CHANNELS = (
    ("cheek_suck_l", "GNMXRCheekSuckLeft", "左頬の吸い込み"),
    ("cheek_suck_r", "GNMXRCheekSuckRight", "右頬の吸い込み"),
    ("lip_tightener_l", "GNMXRLipTightenerLeft", "唇を締める・左"),
    ("lip_tightener_r", "GNMXRLipTightenerRight", "唇を締める・右"),
    ("tongue_left", "GNMXRTongueLeft", "舌を左へ"),
    ("tongue_right", "GNMXRTongueRight", "舌を右へ"),
    ("tongue_up", "GNMXRTongueUp", "舌を上へ"),
    ("tongue_down", "GNMXRTongueDown", "舌を下へ"),
    ("inner_brow_raiser_l", "GNMXRInnerBrowRaiserLeft", "左の眉頭を上げる"),
    ("inner_brow_raiser_r", "GNMXRInnerBrowRaiserRight", "右の眉頭を上げる"),
    ("cheek_puff_l", "GNMXRCheekPuffLeft", "左頬の膨らみ"),
    ("cheek_puff_r", "GNMXRCheekPuffRight", "右頬の膨らみ"),
    ("lip_pucker_l", "GNMXRLipPuckerLeft", "口すぼめ・左"),
    ("lip_pucker_r", "GNMXRLipPuckerRight", "口すぼめ・右"),
    ("lip_funneler_lt", "GNMXRLipFunnelerLeftTop", "唇を突き出す・左上"),
    ("lip_funneler_rt", "GNMXRLipFunnelerRightTop", "唇を突き出す・右上"),
    ("lip_funneler_lb", "GNMXRLipFunnelerLeftBottom", "唇を突き出す・左下"),
    ("lip_funneler_rb", "GNMXRLipFunnelerRightBottom", "唇を突き出す・右下"),
    ("lip_suck_lt", "GNMXRLipSuckLeftTop", "上唇の巻き込み・左"),
    ("lip_suck_rt", "GNMXRLipSuckRightTop", "上唇の巻き込み・右"),
    ("lip_suck_lb", "GNMXRLipSuckLeftBottom", "下唇の巻き込み・左"),
    ("lip_suck_rb", "GNMXRLipSuckRightBottom", "下唇の巻き込み・右"),
)
NAMES, PARAMS, TIPS = zip(*CHANNELS, strict=True)
REST = (0.0,) * len(CHANNELS)
TONGUE = tuple(NAMES.index("tongue_" + name) for name in ("left", "right", "up", "down"))


def indices(model_names):
    if len(model_names) != 68 or len(set(model_names)) != 68:
        raise ValueError("GNM OpenXR mapper requires 68 unique expressions")
    return np.array([model_names.index(n) for n in NAMES])


def checked(values, upper=1.0):
    a = np.asarray(values, dtype=float)
    if a.shape != (len(CHANNELS),) or not ((a >= 0) & (a <= upper)).all():
        raise ValueError("Invalid OpenXR channels")
    return a


def output(motion):
    return REST if motion.xr is None else tuple(checked(motion.xr).tolist())


def _gate(value, start, end):
    return min(1.0, max(0.0, (value - start) / (end - start)))


def tongue_axes(values, out):
    """Compute the VPOYO pose, also used to detect a raised tongue for VTS."""
    left, right, up, down = (values[i] for i in TONGUE)
    x, y = left - right, up - down
    # Curling the tongue reduces its forward projection. Let a clear direction
    # support extension, but never unfold a retracted tongue on direction alone.
    reach = math.hypot(
        _gate(out, .04, .64), _gate(abs(x), .016, .39), _gate(abs(y), .016, .36),
    )
    extension = _gate(out, .02, .165) * min(1., reach)
    # Cancel opposing inputs *after* any frame interpolation, so a sweep
    # crosses the centre cleanly. Bound diagonals before combining VRM morphs.
    x = math.copysign(_gate(abs(x), .016, .39) ** .83, x)
    y = _gate(y, .016, .47) - _gate(-y, .016, .36)
    scale = extension / max(1., math.hypot(x, y) / 1.2)
    return extension, scale * x, scale * y


def raised_tongue_side(side, extension, vertical, apex):
    """Steer the sender's own horizontal input only during a confirmed upward curl."""
    if apex is None or vertical <= .51 or extension <= .66:
        return side
    offset, confidence = apex
    if not math.isfinite(offset) or not 0 < confidence <= 1:
        return side
    amount = _gate(vertical, .51, .86) * _gate(extension, .66, .92) * confidence
    limit = min(extension, math.sqrt(max(0., (1.2 * extension) ** 2 - vertical ** 2)))
    target = max(-limit, min(limit, offset * 2.15 * extension))
    return side + amount * (target - side)


def adjust(raw, profile, previous, dt):
    if raw is None:
        return None
    target = checked(raw)
    if profile.xr_neutral is not None:
        base = np.asarray(profile.xr_neutral)
        target = (target - base) / np.maximum(0.3, 1 - base)
    target = np.clip(target * profile.xr_gains * (profile.strength / 100), 0, 1)
    if previous is not None and dt > 0 and profile.smooth:
        tau = 0.0006 * profile.smooth / (1 + 10 * np.abs(target - previous))
        target += (previous - target) * np.exp(-min(dt, 0.1) / tau)
    return target
