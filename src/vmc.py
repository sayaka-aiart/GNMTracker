"""Face tracking over the VMC Protocol (OSC / UDP) for VRM apps. Send only, no dependency."""

from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass, fields
from typing import ClassVar

import numpy as np
from scipy.spatial.transform import Rotation

from . import geometry
from . import openxr as xr
from .outputs import INDEX, NAMES, check_address
from .response import reflect
from .vts import (
    CHEW_PARAMS,
    CHEW_TIPS,
    PARAMS,
    channels,
    chew_channels,
    position_channels,
)

# The protocol asks for at most 1500 bytes per packet. Leave room for IP and UDP headers.
LIMIT = 1400
# A bundle starts with its tag and the "immediately" time tag.
HEAD = b"#bundle\0" + struct.pack(">Q", 1)
# VRM apps rotate the neck and head together. Both parts share one axis, so they add up exactly.
NECK = 0.4
CORNER_TIPS = ("左口角を上げる", "右口角を上げる", "左口角を下げる", "右口角を下げる")
# VRM weights only run from 0 to 1. Send each direction of a signed value under its own name.
SPLIT = (
    ("MTMouthLeft", "MTMouthRight", "口全体を左へ", "口全体を右へ"),
    ("MTMouthUp", "MTMouthDown", "口全体を上へ", "口全体を下へ"),
    ("MTJawLeft", "MTJawRight", "顎と頬を左へ", "顎と頬を右へ"),
    ("MTJawUp", "MTJawDown", "口を閉じたまま顎を上へ", "口を閉じたまま顎を下へ"),
)
EXTRAS = (
    *zip(PARAMS, CORNER_TIPS, strict=True),
    *zip(CHEW_PARAMS[:2], CHEW_TIPS[:2], strict=True),
    *((name, tip) for a, b, ta, tb in SPLIT for name, tip in ((a, ta), (b, tb))),
)
VOWELS = ("A", "I", "U", "E", "O")
STANDARD = (
    ("Blink_L", "左目のまばたき"),
    ("Blink_R", "右目のまばたき"),
    *((v, f"口の形「{kana}」") for v, kana in zip(VOWELS, "あいうえお", strict=True)),
)
LOOK = (("LookUp", "視線を上へ"), ("LookDown", "視線を下へ"),
        ("LookLeft", "視線を左へ"), ("LookRight", "視線を右へ"))
GAZE = tuple(i for i, name in enumerate(NAMES) if name.startswith("eyeLook"))
OPPOSITE = "Neg"
# VPOYO 1.1 maps ARKit inputs to arbitrary VRM expressions, but ignores custom
# VMC input names. Keep this table in the same order as the signed split below.
VPOYO_TONGUE = {
    "mouthDimpleLeft": "GNMXRTongueLeft",
    "mouthDimpleRight": "GNMXRTongueRight",
    "mouthRollUpper": "GNMXRTongueUp",
    "mouthRollLower": "GNMXRTongueDown",
}
# VPOYO 1.1.0 switches the two banks of gaze inputs on reception. Each row is
# (OSC name, assignment shown in VPOYO, target on the avatar). Tested one
# direction at a time. Keep the receiver's assignments stable.
VPOYO_SHARED = (
    ("eyeLookInRight", "eyeLookOutLeft", "EA_lookLeft"),
    ("eyeLookOutRight", "eyeLookInLeft", "EA_lookRight"),
    ("eyeLookUpRight", "eyeLookUpLeft", "EA_lookUp"),
    ("eyeLookDownRight", "eyeLookDownLeft", "EA_lookDown"),
    ("eyeLookOutLeft", "eyeLookInRight", "GNMXRTongueLeft"),
    ("eyeLookInLeft", "eyeLookOutRight", "GNMXRTongueRight"),
    ("eyeLookUpLeft", "eyeLookUpRight", "GNMXRTongueUp"),
    ("eyeLookDownLeft", "eyeLookDownRight", "GNMXRTongueDown"),
)
SHARED_LOOK = [INDEX[key] for key, _, _ in VPOYO_SHARED[:4]]
SHARED_TONGUE = [INDEX[key] for key, _, _ in VPOYO_SHARED[4:]]
# The GNMXRTongue morphs move horizontally opposite to the shared gaze bank.
# Reverse only the two outgoing carriers, after reading the eyes and mirroring.
SHARED_TONGUE_OUTPUT = [SHARED_TONGUE[1], SHARED_TONGUE[0], *SHARED_TONGUE[2:]]
TONGUE_XR = tuple(xr.PARAMS.index(name) for name in VPOYO_TONGUE.values())
TONGUE_INPUTS = [INDEX[name] for name in VPOYO_TONGUE]
OUT = INDEX["tongueOut"]


@dataclass(frozen=True)
class Settings:
    """What to send, and where. The fields map directly to the settings file."""

    host: str = "127.0.0.1"
    port: int = 39539
    names: str = "perfect"
    head: str = "split"
    eyes: str = "both"
    eye_scale: int = 40
    extras: bool = False
    basis: str = "preview"

    CHOICES: ClassVar = {
        "names": ("perfect", "arkit", "standard", "vpoyo", "vpoyo_shared"),
        "head": ("split", "head", "off"),
        "eyes": ("both", "bones", "blend", "off"),
        "basis": ("preview", "source", "mirror"),
    }
    EYE_SCALE: ClassVar = (0, 100)

    def __post_init__(self):
        check_address(self.host, self.port)
        low, high = self.EYE_SCALE
        if (
            any(getattr(self, key) not in options for key, options in self.CHOICES.items())
            or type(self.extras) is not bool
            or type(self.eye_scale) is not int
            or not low <= self.eye_scale <= high
        ):
            raise ValueError("Invalid VMC settings")

    @classmethod
    def from_settings(cls, data):
        """Drop only the entries that are unknown or damaged."""
        options = {}
        for f in fields(cls):
            if not isinstance(data, dict) or type(data.get(f.name)) is not type(f.default):
                continue
            try:
                cls(**{f.name: data[f.name]})
            except ValueError:
                continue
            options[f.name] = data[f.name]
        return cls(**options)

    @property
    def vpoyo(self):
        return self.names in ("vpoyo", "vpoyo_shared")

    def mirrored(self, preview):
        target = preview if self.basis == "preview" else self.basis == "mirror"
        # VPOYO's own preview renders an incoming Left on screen left.
        return target != self.vpoyo


def _text(value):
    data = value.encode("ascii")
    return data + b"\0" * (4 - len(data) % 4)


def message(address, types="", *values):
    """One OSC message: a padded address, a padded type tag, then big-endian arguments."""
    data = _text(address) + _text("," + types)
    for kind, value in zip(types, values, strict=True):
        data += _text(value) if kind == "s" else struct.pack(">" + kind, value)
    return data


def bundles(messages, limit=LIMIT):
    """Pack whole messages in order, so a receiver never needs IP fragments."""
    out, parts, size = [], [HEAD], len(HEAD)
    for data in messages:
        if len(parts) > 1 and size + 4 + len(data) > limit:
            out.append(b"".join(parts))
            parts, size = [HEAD], len(HEAD)
        parts += (struct.pack(">i", len(data)), data)
        size += 4 + len(data)
    out.append(b"".join(parts))
    return out


def quaternions(rotations):
    """Performer axes (left, up, towards the camera) to Unity's (right, up, forward).

    Only X changes sign. Reflecting it keeps rotation about X and reverses the other two.
    """
    return rotations.as_quat() * (1, -1, -1, 1)


def _gate(value, start, end):
    return min(1.0, max(0.0, (value - start) / (end - start)))


def _shared_gaze(b, tracked):
    """Read both eyes before reusing four inputs. A wink leaves the open eye in control."""
    if not tracked:
        b[SHARED_LOOK] = 0
        return
    wl = 1 - _gate(b[INDEX["eyeBlinkLeft"]], .45, .9)
    wr = 1 - _gate(b[INDEX["eyeBlinkRight"]], .45, .9)
    total = max(1., wl + wr)
    left, right, up, down = (b[i] for i in SHARED_TONGUE)
    left2, right2, up2, down2 = (b[i] for i in SHARED_LOOK)
    x = ((left - right) * wl + (left2 - right2) * wr) / total
    y = ((up - down) * wl + (up2 - down2) * wr) / total
    b[SHARED_LOOK] = [max(0., v) for v in (x, -x, y, -y)]


def _vpoyo_smile(b):
    """Keep a closed smile curved when both lip shrugs lift the centre of the mouth."""
    left, right = b[INDEX["mouthSmileLeft"]], b[INDEX["mouthSmileRight"]]
    # Allow an asymmetric smile without turning the other corner up.
    smile = .7 * max(left, right) + .3 * min(left, right)
    if smile <= .23:
        return
    lower, upper = INDEX["mouthShrugLower"], INDEX["mouthShrugUpper"]
    paired = _gate(min(b[lower], b[upper]), .025, .16)
    rounded = max(b[INDEX["mouthPucker"]], b[INDEX["mouthFunnel"]], b[INDEX["cheekPuff"]])
    frown = max(b[INDEX["mouthFrownLeft"]], b[INDEX["mouthFrownRight"]])
    # Leave pursing, speech, a raised tongue and deliberate single-lip movement alone.
    protect = max(_gate(rounded, .13, .36), _gate(b[INDEX["jawOpen"]], .08, .28),
                  _gate(frown, .08, .30), _gate(b[OUT], 0., .20))
    t = _gate(smile, .23, .65) * paired * (1. - protect)
    if t > 0:
        # Smooth the transition on this packet alone. Keep some genuine lip motion.
        keep = 1. - .72 * t * t * (3. - 2. * t)
        b[lower] *= keep
        b[upper] *= keep


def _vpoyo_tongue(b, values, tracked, inputs, apex=None):
    """Replace only the private, clipped VMC copy after calibration and mirroring."""
    if not tracked:
        b[OUT] = 0
        b[inputs] = 0
        return
    left, right, up, down = (values[i] for i in TONGUE_XR)
    x, y = left - right, up - down
    # Curling the tongue reduces its forward projection. Let a clear direction
    # support extension, but never unfold a retracted tongue on direction alone.
    out = float(b[OUT])
    reach = math.hypot(
        _gate(out, .04, .64), _gate(abs(x), .016, .39), _gate(abs(y), .016, .36),
    )
    extension = _gate(out, .02, .165) * min(1., reach)
    # Cancel opposing inputs *after* any frame interpolation, so a sweep
    # crosses the centre cleanly. Bound diagonals before combining VRM morphs.
    x = math.copysign(_gate(abs(x), .016, .39) ** .83, x)
    y = _gate(y, .016, .47) - _gate(-y, .016, .36)
    scale = extension / max(1., math.hypot(x, y) / 1.2)
    side, vertical = scale * x, scale * y
    if apex is not None and vertical > .51 and extension > .66:
        # Only steer a confirmed upward curl. Keep the computed extension,
        # height and diagonal limit even when replacing a strong side input.
        offset, confidence = apex
        amount = _gate(vertical, .51, .86) * _gate(extension, .66, .92) * confidence
        limit = min(extension, math.sqrt(max(0., (1.2 * extension) ** 2 - vertical ** 2)))
        target = max(-limit, min(limit, offset * 2.15 * extension))
        side += amount * (target - side)
    b[OUT] = extension
    b[inputs] = [max(0., v) for v in (side, -side, vertical, -vertical)]


def vowels(b):
    """Reduce the measured lips to the five VRM mouth shapes. Their sum never exceeds 1."""
    opening = max(0.0, b[INDEX["jawOpen"]] - b[INDEX["mouthClose"]])
    pair = [sum(b[INDEX[key + s]] for s in ("Left", "Right")) / 2
            for key in ("mouthSmile", "mouthStretch", "mouthUpperUp", "mouthLowerDown")]
    smile, stretch, upper, lower = pair
    wide = min(1.0, max(smile, stretch) * 1.3)
    pucker = b[INDEX["mouthPucker"]]
    funnel = b[INDEX["mouthFunnel"]]
    narrow = min(1.0, max(pucker, funnel) * 1.3)
    # A closed smile or pressed lips are not a vowel. Look for a real gap first.
    parted = _gate(opening + 0.25 * (upper + lower), 0.03, 0.15)
    drop = _gate(opening, 0.02, 0.55)
    rounded = narrow * (1 - wide * (1 - narrow))
    spread = wide * (1 - narrow)
    a = drop * (1 - rounded) * (1 - spread)
    o = drop * rounded
    # Puckered lips also shape a sealed mouth, but an open jaw turns U into O.
    u = rounded * (1 - drop) * max(parted, _gate(pucker, 0.25, 0.7))
    e = drop * spread
    i = spread * (1 - drop) * parted
    values = np.array([a, i, u, e, o])
    return values / max(1.0, values.sum())


class Stream:
    """One VMC destination. The sender owns the socket and calls this for each frame.

    Only `mirror` may change while sending. Everything else fixes the list of names.
    """

    def __init__(self, settings, *, openxr=False, geometry_keys=(), mirror=False):
        self.settings = settings
        self.host, self.port = settings.host, settings.port
        self.openxr = openxr
        self.shared = settings.names == "vpoyo_shared"
        self.omit = () if settings.eyes in ("both", "blend") else (
            SHARED_LOOK if self.shared else GAZE
        )
        self.xr_indices = tuple(
            i for i in range(len(xr.PARAMS))
            if openxr and (not settings.vpoyo or i not in TONGUE_XR)
        )
        self.geometry = geometry.selection(geometry_keys)
        self.mirror = mirror
        self.started = time.monotonic()
        self.names = tuple(name for name, _ in self.catalog())
        # Names never change during a stream. Append only the new value to each message.
        self.prefixes = [message("/VMC/Ext/Blend/Val", "sf", name, 0.0)[:-4] for name in self.names]
        self.apply = message("/VMC/Ext/Blend/Apply")

    def catalog(self):
        """The expression names in sending order, with a description of each."""
        s = self.settings
        look = s.eyes in ("both", "blend")
        if s.names == "standard":
            rows = [*STANDARD, *(LOOK if look else ())]
        else:
            rows = [
                (name[0].upper() + name[1:] if s.names == "perfect" else name, "ARKit " + name)
                for i, name in enumerate(NAMES) if i not in self.omit
            ]
        if s.names == "vpoyo":
            rows = [(name, VPOYO_TONGUE.get(name, tip)) for name, tip in rows]
        elif self.shared:
            mapping = {name: f"VPOYO  {field} → {target}" for name, field, target in VPOYO_SHARED}
            rows = [(name, mapping.get(name, tip)) for name, tip in rows]
        if s.extras:
            rows += EXTRAS
        rows.extend((xr.PARAMS[i], xr.TIPS[i]) for i in self.xr_indices)
        for c in self.geometry:
            rows.append((c.param, c.label + "（" + c.positive + "）"))
            if c.low < 0:
                rows.append((c.param + OPPOSITE, c.label + "（反対方向）"))
        return rows

    def _weights(self, motion, tracked=True):
        s = self.settings
        b = np.clip(motion.blend, 0, 1)
        values = xr.output(motion) if self.openxr or s.vpoyo else xr.REST
        if s.vpoyo:
            if self.shared:
                _shared_gaze(b, tracked)
            inputs = SHARED_TONGUE_OUTPUT if self.shared else TONGUE_INPUTS
            _vpoyo_tongue(b, values, tracked, inputs, motion.tongue_apex)
            if tracked:
                _vpoyo_smile(b)
        if s.names == "standard":
            out = [b[INDEX["eyeBlinkLeft"]], b[INDEX["eyeBlinkRight"]], *vowels(b)]
            if s.eyes in ("both", "blend"):
                look = {key: b[INDEX["eyeLook" + key]] for key in (
                    "UpLeft", "UpRight", "DownLeft", "DownRight",
                    "OutLeft", "InRight", "InLeft", "OutRight")}
                out += [(look[p] + look[q]) / 2 for p, q in (
                    ("UpLeft", "UpRight"), ("DownLeft", "DownRight"),
                    ("OutLeft", "InRight"), ("InLeft", "OutRight"))]
        elif self.omit:
            out = np.delete(b, self.omit).tolist()
        else:
            out = b.tolist()
        if s.extras:
            chew = chew_channels(motion)
            out += [*channels(motion), *chew[:2]]
            for value in (*position_channels(motion), chew[2]):
                out += [max(0.0, value), max(0.0, -value)]
        if self.openxr:
            out.extend(values[i] for i in self.xr_indices)
        if self.geometry:
            values = geometry.selected_values(motion, [c.key for c in self.geometry])
            for c, value in zip(self.geometry, values, strict=True):
                out.append(max(0.0, value))
                if c.low < 0:
                    out.append(max(0.0, -value))
        return out

    def _bones(self, motion):
        s = self.settings
        turns = {}
        if s.head != "off":
            turn = Rotation.from_euler("xyz", motion.pose[:3], degrees=True)
            if s.head == "split":
                neck, head = Rotation.from_rotvec(np.outer((NECK, 1 - NECK), turn.as_rotvec()))
                turns["Neck"] = neck
                turns["Head"] = head
            else:
                turns["Head"] = turn
        if s.eyes in ("both", "bones"):
            # The irises turn up to 35 degrees. A drawn eye runs out of white far earlier.
            angles = motion.pose[6:].reshape(2, 3) * (s.eye_scale / 100)
            right, left = Rotation.from_euler("xyz", angles, degrees=True)
            turns["LeftEye"] = left
            turns["RightEye"] = right
        # The length of a bone belongs to the avatar and is unknown here, hence zero offsets.
        return [
            message("/VMC/Ext/Bone/Pos", "sfffffff", name, 0, 0, 0, *quaternions(turn).tolist())
            for name, turn in turns.items()
        ]

    def packets(self, motion, tracked=True, cache=None):
        """The datagrams of one frame. The final one tells the receiver to apply the face."""
        if (
            motion.blend.shape != (52,)
            or motion.pose.shape != (12,)
            or not (np.isfinite(motion.blend).all() and np.isfinite(motion.pose).all())
        ):
            raise ValueError("Invalid tracking frame")
        if self.mirror:
            motion = reflect(motion)
        weights = zip(self.prefixes, self._weights(motion, tracked), strict=True)
        return bundles([
            # Loaded, calibrated, normal mode, and whether the face is visible right now.
            message("/VMC/Ext/OK", "iiii", 1, 3, 0, int(bool(tracked))),
            message("/VMC/Ext/T", "f", time.monotonic() - self.started),
            *self._bones(motion),
            *(prefix + struct.pack(">f", value) for prefix, value in weights),
            self.apply,
        ])
