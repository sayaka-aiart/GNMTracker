"""Independent GNM v4 expression weights lost or averaged in the ARKit projection."""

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
