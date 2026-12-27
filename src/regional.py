"""Neutral-relative facial action refinement in sensor space, before mirroring.

The small helper curves here reshape *measured* signals. No per-user
baseline, fitted time index, reference phone stream or future frame is used.
"""

from __future__ import annotations

import math

from . import geometry
from .outputs import INDEX


def _pair(name):
    return tuple(INDEX[name + side] for side in ("Left", "Right"))


BROW = _pair("browDown")
OUTER = _pair("browOuterUp")
INNER = INDEX["browInnerUp"]
CHEEK = _pair("cheekSquint")
SQUINT = _pair("eyeSquint")
WIDE = _pair("eyeWide")
LID_SHAPE = tuple(
    tuple(geometry.INDEX[key + side] for key in ("LidBottom", "LidTop", "UnderEye"))
    for side in ("L", "R")
)
LID = _pair("eyeBlink")
UP = _pair("eyeLookUp")
DOWN = _pair("eyeLookDown")
NOSE = _pair("noseSneer")
SMILE = _pair("mouthSmile")
FROWN = _pair("mouthFrown")
PRESS = _pair("mouthPress")
DIMPLE = _pair("mouthDimple")
STRETCH = _pair("mouthStretch")
LOWER = _pair("mouthLowerDown")
UPPER = _pair("mouthUpperUp")
CHIN = INDEX["mouthShrugLower"]
ROLL_LOWER = INDEX["mouthRollLower"]
ROLL_UPPER = INDEX["mouthRollUpper"]
JAW = INDEX["jawOpen"]
CLOSE = INDEX["mouthClose"]
PUCKER = INDEX["mouthPucker"]
TRAVEL = _pair("mouth")
JAW_TRAVEL = _pair("jaw")
FUNNEL = INDEX["mouthFunnel"]
OUTPUTS = (
    *BROW,
    *OUTER,
    INNER,
    *CHEEK,
    *SQUINT,
    *WIDE,
    *NOSE,
    *FROWN,
    *PRESS,
    *DIMPLE,
    *STRETCH,
    *UPPER,
    CHIN,
    ROLL_LOWER,
    ROLL_UPPER,
    CLOSE,
    JAW,
)


def _ramp(v, lo, hi):
    if v <= lo:
        return 0.0
    if v >= hi:
        return 1.0
    return (v - lo) / (hi - lo)


def _soft(v, scale):
    """Bound the support of small cues, with an exact zero at neutral."""
    return v / (v + scale)


def _keep_peak(raw, mapped, start, end):
    return mapped + (raw - mapped) * _ramp(raw, start, end)


def _squint(
    sq, brow, cheek, lid, lift, opposite, paired, up, down, turn,
    look, lowered, lowered_brow, closed, oblique,
):
    # Keep the two lids independent even with one channel disabled.
    # Require a contraction on this side even with strong head pitch.
    squeeze = (
        0.14 * sq + 0.056 * lid + 0.168 * _soft(sq, 0.017) + 0.085 * lift * lid
    )
    squeeze *= (1 - 0.64 * down) * (1 - 0.44 * closed)
    present = _ramp(sq, 0.002, 0.023)
    # Keep enough slope for a calibrated rise of one lower lid. No
    # signal from the other lid is needed to register that change.
    squeeze += 0.052 * _ramp(sq, 0.14, 0.33) * (1 - 0.50 * closed) * (1 - down)
    squeeze += present * (0.425 * up + 0.05 * look) * (1 - 0.62 * closed)
    squeeze *= 1 - 0.27 * _ramp(brow, 0.065, 0.28) * (1 - 0.48 * lift)
    squeeze *= 1 - 0.10 * lowered_brow * (1 - lift)
    # Share evidence only in an upward view. A turned face can hide
    # the far lower lid, even as the iris still moves upwards. A wink
    # or an isolated contraction in a frontal view gets no such support.
    other = _soft(opposite, 0.014) * paired * (1 - 0.75 * closed)
    tension = sq + cheek + min(brow, sq + cheek)
    support = _soft(tension, 0.001)
    local = _soft(sq + 0.20 * cheek * other * oblique, 0.004)
    effort = 0.068 + 0.068 * look + 0.048 * turn
    effort *= (1 - 0.44 * down) * (1 - 0.55 * lowered) * (1 - 0.22 * closed)
    strength = max(squeeze, sq * _ramp(sq, 0.47, 0.71))
    # Use the uncompressed amplitude again as a real squeeze peaks.
    mild = 0.70 * squeeze + 0.045 * sq + local * effort
    support *= other * oblique * (1 - 0.55 * lowered)
    mild += support * max(0.0, 0.26 + 0.12 * turn + 0.13 * look - mild)
    # Looking up with lowered brows foreshortens the lid. Leave a
    # clearly measured peak alone, including a deliberate one-sided squeeze.
    projection = 0.11 * lowered_brow * up * (1 - look)
    projection *= _ramp(squeeze, 0.30, 0.55) * (1 - _ramp(strength, 0.54, 0.77))
    return max(mild, strength) - projection


def _eyes(v, out, up, down, turn):
    look = _ramp(max(v[UP[0]], v[UP[1]]), 0.05, 0.48)
    lowered = _ramp(min(v[DOWN[0]], v[DOWN[1]]), 0.12, 0.35)
    closed = _ramp(min(v[LID[0]], v[LID[1]]), 0.34, 0.76)
    arch = _soft(max(v[OUTER[0]], v[OUTER[1]]), 0.15)
    opening = _soft(v[WIDE[0]] + v[WIDE[1]], 0.07)
    inner = max(v[INNER], 0.22 * _soft(v[INNER], 0.055) + 0.13 * arch * opening)
    raise_evidence = _soft(v[INNER] + v[OUTER[0]] + v[OUTER[1]], 0.012)
    # A raised chin foreshortens the brow arch. Restore the weak part of
    # the lift only if the fit already sees a moving brow.
    relief = 0.060 + 0.074 * look + 0.045 * (up + down + closed)
    relief += 0.13 * _ramp(up, 0.30, 0.95)
    out[INNER] = _keep_peak(
        v[INNER], 0.36 * inner + relief * raise_evidence, 0.28, 0.65
    )
    cheek_lift = _ramp(max(v[CHEEK[0]], v[CHEEK[1]]), 0.13, 0.22)
    lowered_brow = _ramp(max(v[BROW[0]], v[BROW[1]]), 0.15, 0.33)
    both_brows = _soft(min(v[BROW[0]], v[BROW[1]]), 0.018)
    oblique = _ramp(up + 0.50 * look, 0.05, 0.57)
    paired = 1 - _ramp(abs(v[LID[0]] - v[LID[1]]), 0.12, 0.44)
    raised = _ramp(max(v[OUTER[0]], v[OUTER[1]], v[WIDE[0]], v[WIDE[1]]), 0.02, 0.20)
    for i in (0, 1):
        brow, outer = v[BROW[i]], v[OUTER[i]]
        sq, cheek, wide = v[SQUINT[i]], v[CHEEK[i]], v[WIDE[i]]
        lid = _soft(sq, 0.07)
        lift = _soft(cheek, 0.07)
        knit = _soft(brow, 0.038)

        # Perspective and a lowered gaze both shorten the apparent
        # brow-to-lid distance. A local squeeze can corroborate a frown.
        contraction = _ramp(sq, 0.22, 0.56) * _ramp(cheek, 0.05, 0.20)
        amount = 0.10 * brow + 0.28 * knit + 0.08 * both_brows
        amount += knit * (0.092 * lift + 0.065 * lift * lid + 0.085 * contraction)
        amount *= (1 - 0.46 * up) * (1 - 0.46 * look)
        amount *= 1 - 0.46 * _ramp(max(outer, wide), 0.02, 0.18)
        amount *= 1 - 0.30 * lowered * (1 - contraction)
        # A blink can also pull down both brows. Keep a deliberate wink
        # or strong contraction supported by the cheek on this side.
        firm = _ramp(sq, 0.16, 0.49) * _ramp(brow, 0.05, 0.30)
        firm *= _ramp(cheek, 0.0, 0.02)
        wink = _ramp(v[LID[i]] - v[LID[1 - i]], 0.15, 0.58)
        amount += 0.14 * firm * (0.14 + 0.86 * wink)
        amount += 0.18 * _soft(brow, 0.006) * (1 - knit) * (1 - 0.50 * look)
        shared = _soft(v[BROW[1 - i]], 0.05) * _soft(brow, 0.009)
        amount += 0.12 * shared * (1 - knit) * (1 - up)
        tight = cheek_lift * _ramp(cheek, 0.035, 0.070)
        amount *= 1 - 0.36 * closed * (1 - max(0.55 * firm, tight))
        amount += 0.058 * tight * knit * closed
        amount *= 1 - 0.20 * down * closed
        amount *= 1 - 0.11 * _ramp(v[DOWN[i]], 0.40, 0.62) * (1 - firm)
        # A weak inner brow can be partly hidden by a turn. Allow support
        # from the other brow only with local motion. Keep winks unilateral.
        local = _soft(brow + 0.45 * min(cheek, sq) + 0.016 * min(sq, v[BROW[1 - i]]), 0.0015)
        support = local * (0.165 + 0.096 * paired * _soft(v[BROW[1 - i]], 0.01))
        support *= (1 - 0.29 * raised) * (1 - 0.33 * look) * (1 - 0.24 * up)
        support *= 1 - 0.21 * lowered * (1 - firm)
        amount = 0.39 * amount + support + 0.13 * contraction * knit + 0.06 * wink * firm
        out[BROW[i]] = _keep_peak(brow, amount, 0.68, 0.95)
        # A little isolated outer-brow drift is common. Use the opening
        # of this eye to corroborate it, preserving strong unilateral lifts.
        lift_gain = 0.17 + 0.25 * _ramp(wide, 0.02, 0.21) + 0.13 * up
        out[OUTER[i]] = _keep_peak(outer, lift_gain * outer, 0.44, 0.95)

        out[SQUINT[i]] = _squint(
            sq, brow, cheek, lid, lift, v[SQUINT[1 - i]], paired, up, down, turn,
            look, lowered, lowered_brow, closed, oblique,
        )
        if wide > 0:
            extent = 0.15 * _soft(wide, 0.03) + 0.25 * look * _ramp(wide, 0.003, 0.09)
            out[WIDE[i]] = max(wide, extent * (1 - 0.20 * closed))
        # A lateral pull can raise the tissue on that side. Translation
        # alone must never turn into a cheek raise or an inflated cheek.
        crease = _soft(cheek + 0.18 * sq + 0.05 * brow, 0.008)
        pull = 0.12 * _ramp(v[TRAVEL[i]], 0.02, 0.34) + 0.055 * _soft(v[SMILE[i]], 0.095)
        cheek_lifted = max(cheek, 0.21 * lift + 0.14 * knit * lid + 0.09 * lid * lift)
        cheek_lifted = 0.30 * cheek_lifted + (0.118 + pull) * crease + 0.12 * contraction
        out[CHEEK[i]] = _keep_peak(cheek, cheek_lifted, 0.34, 0.72)
        nose = v[NOSE[i]]
        support = 0.14 * lift * knit + 0.10 * _soft(nose, 0.013) * lid
        wrinkle = max(nose, 0.19 * _soft(nose, 0.045) + support)
        wrinkle = 0.47 * wrinkle + 0.11 * _soft(nose + 0.26 * cheek + 0.075 * brow, 0.006)
        out[NOSE[i]] = _keep_peak(nose, wrinkle + 0.045 * knit * lift, 0.30, 0.68)


def _view_response(v, out, pitch, yaw):
    """Resolve ambiguous upper-face fits using evidence from this frame."""
    turn = _ramp(yaw, 6, 28)
    up, down = _ramp(pitch, 0.5, 16), _ramp(-pitch, 1, 15)
    look = _ramp(max(v[UP[0]], v[UP[1]]), 0.09, 0.50)
    low = _ramp(min(v[DOWN[0]], v[DOWN[1]]), 0.10, 0.55)
    left, right = v[LID[0]], v[LID[1]]
    closed = _ramp(min(left, right), 0.32, 0.80)
    paired = 1 - _ramp(abs(left - right), 0.12, 0.45)
    outer = max(v[OUTER[0]], v[OUTER[1]])
    arched = _ramp(max(outer, v[WIDE[0]], v[WIDE[1]]), 0.03, 0.18)
    relief = (1 - 0.11 * look) * (1 - 0.23 * _soft(outer, 0.021))
    relief *= (1 - 0.14 * up) * (1 - 0.115 * _soft(v[JAW], 0.045))
    together = _soft(min(v[SQUINT[0]], v[SQUINT[1]]), 0.032) * paired
    strain = _ramp(max(v[BROW[0]], v[BROW[1]]), 0.11, 0.34)
    effort = 0.155 + 0.215 * up + 0.08 * look + 0.053 * turn + 0.042 * arched
    effort *= (1 - 0.68 * down) * (1 - 0.39 * low) * (1 - 0.16 * closed)
    # Both sides must read the same pre-correction values.
    brows = out[BROW[0]], out[BROW[1]]
    cheeks = out[CHEEK[0]], out[CHEEK[1]]
    lids = out[SQUINT[0]], out[SQUINT[1]]
    for i in (0, 1):
        j = 1 - i
        brow, other = v[BROW[i]], v[BROW[j]]
        sq, cheek = v[SQUINT[i]], v[CHEEK[i]]
        firm = _ramp(sq, 0.23, 0.56) * _ramp(cheek, 0.07, 0.26)
        wink = _ramp(v[LID[i]] - v[LID[j]], 0.10, 0.44)
        # In a downturned view the far brow is foreshortened. Require
        # measured local motion before admitting contralateral support.
        near = _soft(brow + 0.45 * min(cheek, sq) + 0.06 * min(sq, other), 0.00055)
        support = 0.122 + 0.20 * brows[j] + 0.12 * turn * down
        support += 0.126 * (1 - _soft(brow, 0.012)) * _soft(other, 0.016)
        amount = (0.41 * brows[i] + near * support + 0.064 * firm) * relief
        amount += wink * (0.145 * firm * _soft(brow, 0.03) + 0.105 * _soft(brow, 0.005))
        amount += 0.047 * brow - 0.043 * _soft(brow, 0.12) * (1 - firm)
        amount += 0.058 * together * near * (1 - _soft(brow, 0.07))
        bilateral = _ramp(min(brow, other), 0.24, 0.50)
        amount += 0.13 * bilateral * turn * (1 - down) * paired
        amount += 0.04 * closed * bilateral * together * (1 - down)
        amount += 0.105 * near * turn * _ramp(v[SMILE[i]], 0.15, 0.55) * (1 - closed)
        out[BROW[i]] = _keep_peak(brow, amount, 0.62, 0.91)

        # A lifted upper lip and lateral motion reinforce a local cheek
        # crease. Neither can create one or change the separate puff signal.
        smile = _soft(v[SMILE[i]], 0.09)
        stretch = _soft(v[UPPER[i]], 0.09)
        crease = _soft(cheek + 0.13 * sq + 0.10 * brow, 0.006)
        pull = 0.05 + 0.075 * _ramp(v[TRAVEL[i]], 0.015, 0.28) + 0.082 * up
        pull += 0.034 * smile + 0.045 * _ramp(v[JAW_TRAVEL[i]], 0.008, 0.06)
        pull += stretch * (0.036 + 0.065 * smile)
        pull += paired * (0.104 * cheeks[j] + 0.031 * _soft(v[SQUINT[j]], 0.08))
        lift = 0.31 * cheeks[i] + pull * crease + 0.056 * firm + 0.046 * sq + 0.044 * brow
        lift += 0.123 * _ramp(cheek, 0.06, 0.27) * smile * (1 - closed)
        lift *= 1 - 0.16 * closed * (1 - wink)
        out[CHEEK[i]] = _keep_peak(cheek, lift * (1 - 0.176 * low), 0.34, 0.65)

        # A smiling or downward-looking eye can appear narrow. Keep
        # strong squeezes direct and never copy a wink to the other eye.
        peer = _soft(v[SQUINT[j]], 0.016) * paired
        local = _soft(sq + 0.18 * cheek * peer, 0.0010)
        target = 0.255 * lids[i] + 0.025 * sq + effort * local
        target += (0.19 + 0.07 * turn) * lids[j] * peer * local
        target += 0.18 * up * peer * (1 - local) * _soft(cheek + sq, 0.001)
        target += 0.095 * look * (1 - up) * (1 - down) * local
        target -= 0.106 * up * _soft(brow, 0.065) * (1 - look) * local
        # A lowered brow in a tilted view can hide the lid margin.
        # Ease off the shared correction, preserving deliberate winks.
        target -= 0.21 * up * (1 - 0.45 * look) * strain * local * peer
        target += 0.037 * up * (1 - strain) * local * (1 - _ramp(sq, 0.04, 0.38))
        target *= 1 - 0.135 * smile * (1 - 0.7 * up)
        target *= 1 - 0.195 * _ramp(target, 0.30, 0.57) * (1 - up) * (1 - down)
        # At rest a tiny rise of one calibrated lower lid must remain
        # independent, including when the other channel is muted.
        context = max(up, down, turn, look, low, closed, _soft(cheek + brow, 0.04))
        target = lids[i] + (target - lids[i]) * _ramp(context, 0, 0.42)
        out[SQUINT[i]] = _keep_peak(sq, target, 0.57, 0.76)


def _contact(v, out, up, ceiling):
    """Move the jaw and closed lips together, preserving the measured gap.

    Looking up exaggerates the overlap. Rounding can corroborate existing
    contact. No jaw travel or contact can be created from rest. Avoid
    clipping either channel when a large output gain reduces headroom.
    """
    jaw, close = v[JAW], v[CLOSE]
    ring = _soft(v[FUNNEL], 0.13) * _soft(v[PUCKER], 0.24)
    # A measured overlap with a lowered jaw needs more closure than the
    # same small overlap at rest. Limit the gain near zero contact.
    support = (0.028 + 0.20 * ring + 0.15 * jaw) * _soft(close, 0.016)
    target = 0.36 * close * (1 - 0.83 * up) + min(4.0 * close, support)
    target = _keep_peak(close, target, 0.40, 0.95)
    weight = 1 - _ramp(jaw, 0.55, 1.0)
    shift = weight * min(0.65 * jaw, 0.35, max(-0.90 * jaw, target - close))
    if shift > 0:
        shift = min(shift, max(0.0, ceiling - max(jaw, close)))
    out[CLOSE] = close + shift
    out[JAW] = jaw + shift


def _mouth(v, out, up, down):
    jaw, close = v[JAW], v[CLOSE]
    gap = max(0.0, jaw - close)
    seal = 1 - _ramp(gap, 0.015, 0.12)
    overlap = _soft(close, 0.04)
    contact = seal * overlap
    chin = v[CHIN]
    raise_lower = _soft(chin, 0.012)
    pressure = max(v[PRESS[0]], v[PRESS[1]])
    release = _soft(max(v[LOWER[0]], v[LOWER[1]]), 0.10)
    held = seal * (1 - release)

    # The lower lip can still be raised after the seal breaks. Let that
    # support decay with jaw travel and the actual gap, independently of
    # the stricter contact needed for compression and the lower lip roll.
    tension = pressure + chin + close
    grip = _soft(tension, 0.020)
    travel = _soft(abs(v[TRAVEL[0]] - v[TRAVEL[1]]), 0.10)
    braced = (1 - _ramp(gap, 0.03, 0.30)) * (1 - 0.45 * release)
    carry = 0.55 * (1 - _ramp(jaw, 0.01, 0.38)) + 0.45 * braced
    effort = 0.22 + 0.05 * travel + 0.09 * _soft(v[PUCKER], 0.17)
    effort *= _soft(tension, 0.010)
    effort += 0.13 * raise_lower + 0.076 * _soft(pressure, 0.115)
    out[CHIN] = max(chin, carry * effort)

    # Weak rolls are often below the mouth fit's noise floor. Bound
    # secondary evidence to a small fraction of a directly measured roll.
    lower = 0.076 * grip + 0.077 * _soft(pressure, 0.105) + 0.047 * travel * grip
    tucked = (1 - _ramp(gap, 0.018, 0.20)) * (1 - 0.76 * release)
    out[ROLL_LOWER] = max(v[ROLL_LOWER], tucked * lower)
    # Lip overlap can hide the upper rim. A lifted upper lip exposes it
    # again, especially in a grin. Never suppress a directly measured roll.
    rim = 0.09 * pressure + 0.11 * (v[LOWER[0]] + v[LOWER[1]])
    rolled = _soft(rim + 0.16 * close + 0.03 * chin, 0.008)
    rolled *= 0.022 + 0.085 * _soft(jaw, 0.33)
    rolled *= 1 - 0.59 * _soft(max(v[UPPER[0]], v[UPPER[1]]), 0.04)
    out[ROLL_UPPER] = max(v[ROLL_UPPER], rolled)
    shared = min(v[FROWN[0]], v[FROWN[1]])
    slide = _ramp(abs(v[TRAVEL[0]] - v[TRAVEL[1]]), 0.10, 0.40)
    together = _ramp(v[UPPER[0]] + v[UPPER[1]], 0.10, 0.33)
    compression = _ramp(chin, 0.025, 0.155) * together
    strong_press = compression * _ramp(pressure, 0.33, 0.44)
    relaxed = _ramp(jaw, 0, 0.34)
    for i in (0, 1):
        smile, frown = v[SMILE[i]], v[FROWN[i]]
        press, dimple = v[PRESS[i]], v[DIMPLE[i]]
        stretch, upper = v[STRETCH[i]], v[UPPER[i]]
        pull = _soft(smile, 0.09)
        # A projected drop of both lip tips varies with pitch. Keep a
        # distinct unilateral drop and require same-side motion at all times.
        drop = 0.22 * frown + 0.16 * shared
        drop += (0.042 + 0.035 * overlap) * _soft(frown, 0.007)
        drop += 0.08 * up * _soft(frown, 0.025)
        drop *= (1 - 0.67 * down) * (1 - 0.80 * pull)
        drop *= 1 - 0.32 * _soft(dimple, 0.045)
        unilateral = _ramp(frown - shared, 0.15, 0.35)
        drop += 0.60 * unilateral * max(0.0, frown - drop) * (1 - down) * (1 - pull)
        out[FROWN[i]] = _keep_peak(frown, drop, 0.28, 0.58)

        # Lip compression is often strong in the raw fit during speech.
        # Require a closed gap for reinforcement and keep the side-specific
        # part separate from common chin support.
        local = 0.19 * raise_lower + 0.09 * _soft(press, 0.09) + 0.085 * contact
        measured = press * (0.09 + (0.39 - 0.355 * slide) * _ramp(press, 0.65, 1))
        support = 0.082 * _soft(press, 0.065) * pull + 0.020 * _soft(press, 0.023)
        support += 0.15 * compression * _ramp(press, 0.06, 0.21)
        support += 0.11 * strong_press * _ramp(press, 0.02, 0.11)
        pressed = measured * (0.24 + 0.76 * seal) + held * (local + support)
        # As the jaw releases, keep just a small local cue from the lip
        # edge. An unsupported upper lift cannot create a press.
        edge = _soft(press, 0.020) * (0.060 + 0.040 * _soft(upper, 0.10))
        out[PRESS[i]] = pressed * (1 - 0.45 * relaxed) + edge * (1 - relaxed)

        # The dimple score can saturate during a broad grin or a lateral
        # shift. Use local corner tension there, retaining the full range
        # of a measured, isolated crease.
        crease = _soft(dimple + 0.42 * press + 0.33 * stretch, 0.040)
        amount = 0.014 * _soft(dimple + 0.35 * press * pull, 0.035)
        amount += (
            0.051 * pull + 0.096 * smile + 0.03 * _soft(v[LOWER[i]], 0.14)
        ) * crease
        amount += 0.023 * dimple * (1 - slide)
        isolate = 1 - _ramp(max(smile, stretch, slide), 0.06, 0.21)
        independent = dimple * (0.16 + 0.84 * _ramp(dimple, 0.67, 1.0))
        out[DIMPLE[i]] = amount + isolate * max(0.0, independent - amount)

        # Opening the jaw alone is insufficient. A lowering lip on that
        # side or a smile provides independent evidence of a wider aperture.
        opening = _soft(v[LOWER[i]], 0.14) * _soft(jaw, 0.10)
        drawn = _soft(v[LOWER[i]] + 0.55 * stretch + 0.50 * smile, 0.014)
        # Keep a slope throughout speech instead of saturating at the
        # first small opening. The jaw term still needs a local lip cue.
        spread = 0.075 * stretch + drawn * (
            0.068 + 0.42 * jaw + 0.030 * pull + 0.02 * _ramp(v[TRAVEL[i]], 0.02, 0.34)
        )
        out[STRETCH[i]] = _keep_peak(stretch, spread, 0.44, 0.90)
        raised = 0.43 * upper + 0.055 * pull + 0.098 * opening
        out[UPPER[i]] = _keep_peak(upper, raised, 0.37, 0.82)


def _sustained_lift(value, amount, previous, now):
    """Accumulate only the part of a small opening seen in adjacent samples."""
    # In head-local millimetres, below the immediate response in _steady_wide.
    evidence = _ramp(amount, 0.04, 0.21)
    level, restored = 0.0, 0.0
    if previous is not None and 0 < now - previous[0] < 0.10:
        stamp, last, level, restored = previous
        # One-frame excursions get no extra weight, even with a slow camera.
        step = 1 - math.exp(-(now - stamp) / 0.065)
        level += step * (min(last, evidence) - level)
        weight = _ramp(level, 0.22, 0.82)
        weight *= weight * (3 - 2 * weight)
        # Fade in only the extra sensitivity. Never hold a lid open on release.
        restored = min(value, restored + step * (value * weight - restored))
    return now, evidence, level, restored


def _steady_wide(value, v, side, sample, ref, history, now):
    """Attenuate small, unsupported openings without delaying a raised lid."""
    if history is not None:
        previous, history[side] = history[side], None
    if value <= 0 or sample is None or ref is None:
        return value
    bottom, top, _ = LID_SHAPE[side]
    trust = min(sample.confidence[bottom], sample.confidence[top])
    if trust <= 0.30:
        return value
    # Measure the gap in head-local millimetres. Looking up can move both
    # lids together, and lowering the bottom lid alone is not an upper lift.
    rise = sample.raw[top] - ref[top]
    gap = rise - (sample.raw[bottom] - ref[bottom])
    recovered = 0.0
    amount = min(rise, gap)
    if history is not None and v[LID[side]] < 0.12 and trust >= 0.65 and amount > 0:
        history[side] = _sustained_lift(value, amount, previous, now)
        recovered = history[side][-1] * _ramp(amount, 0.0, 0.08)
    if value >= 0.38:
        return value
    support = max(_ramp(min(rise + 0.08, gap), 0.22, 0.50), _ramp(v[OUTER[side]], 0.06, 0.14))
    # Only corroborate a measured opening. A brow raise cannot create one.
    weak = (1 - _ramp(value, 0.26, 0.38)) * (1 - support)
    weak = weak * weak * (3 - 2 * weak)
    steady = value * (1 - 0.83 * weak * _ramp(trust, 0.30, 0.80))
    return max(steady, recovered)


def adjust(m, profile, state=None, now=None, *, sample=None):
    """Apply the mapped actions to the owned output of response.balance."""
    if profile.neutral is None or (state is not None and now is None):
        return
    gains = profile.gains
    scale = profile.strength * 0.01
    # Finish reading all measurements before any changes. Previous-stage
    # cheek, blink, corner and positional detectors never see this remap.
    v = [q / (g * scale) if g > 0 else 0.0 for q, g in zip(m.blend.tolist(), gains)]
    out = v.copy()
    pitch = float(m.pose[0]) * profile.signs[0]
    yaw = abs(float(m.pose[1]))
    up = _ramp(pitch, 0, 15) * (1 - _ramp(yaw, 19, 36))
    down = _ramp(-pitch, 0.5, 11)
    _eyes(v, out, up, down, _ramp(yaw, 5, 23))
    _view_response(v, out, pitch, yaw)
    _mouth(v, out, up, down)
    if v[JAW] > 0 and v[CLOSE] > 0:
        _contact(v, out, up, 1.0 / (scale * max(gains[JAW], gains[CLOSE])))

    # Causal smoothing of weak actions only. Zero values, clear peaks,
    # blinks, gaze, jaw and mouth travel never wait on a previous sample.
    # Jaw and lip contact also bypass smoothing to keep the gap unchanged.
    previous = None
    if state is not None and profile.smooth:
        if state.regional is not None:
            stamp, last = state.regional
            dt = now - stamp
            if 0 < dt < 0.10:
                previous = last
                retain = min(0.5, math.exp(-dt / (profile.smooth * 0.00042)))
        state.regional = now, out
    for key in OUTPUTS:
        value = out[key]
        if previous is not None and key not in (CLOSE, JAW) and 0 < value < 0.70:
            delta = previous[key] - value
            value += retain * delta * (1 - _ramp(abs(delta), 0.18, 0.48))
            out[key] = value
        if key in WIDE:
            # Keep the original filter history. This frame's suppression
            # must not slow down a genuine widening on the next frame.
            side = int(key == WIDE[1])
            history = state.lid_lift if state is not None and profile.smooth else None
            value = _steady_wide(value, v, side, sample, profile.geometry_neutral, history, now)
        m.blend[key] = min(1.0, max(0.0, value * gains[key] * scale))

    # Keep the signed VTS corner on the same side and preserve any
    # additional geometric drop it measured independently of the blend.
    if m.corners is not None:
        for i, key in enumerate(FROWN):
            if m.corners[i] < 0:
                raw = v[key] * gains[key] * scale
                extra = max(0.0, -float(m.corners[i]) - raw)
                m.corners[i] = (
                    -min(1.0, extra + m.blend[key]) if gains[key] > 0 else 0.0
                )
