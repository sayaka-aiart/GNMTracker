"""OpenXR to ARKit retargeting and unicast iFacialMocap streams."""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .geometry import Sample

import numpy as np

# When seen from the camera, the performer's left eye is on the right.
# All tracking data below is anatomical. Mirroring is a preview-only option.
PAIR = {
    "browDown": "brow_lowerer",
    "browOuterUp": "outer_brow_raiser",
    "cheekSquint": "cheek_raiser",
    "eyeBlink": "eyes_closed",
    "eyeSquint": "lid_tightener",
    "eyeWide": "upper_lid_raiser",
    "eyeLookUp": "eyes_look_up",
    "eyeLookDown": "eyes_look_down",
    "mouthDimple": "dimpler",
    "mouthFrown": "lip_corner_depressor",
    "mouthLowerDown": "lower_lip_depressor",
    "mouthPress": "lip_pressor",
    "mouthSmile": "lip_corner_puller",
    "mouthStretch": "lip_stretcher",
    "mouthUpperUp": "upper_lip_raiser",
    "noseSneer": "nose_wrinkler",
}
SINGLE = {
    "jawOpen": ("jaw_drop",),
    "jawLeft": ("jaw_sideways_left",),
    "jawRight": ("jaw_sideways_right",),
    "jawForward": ("jaw_thrust",),
    "mouthLeft": ("mouth_left",),
    "mouthRight": ("mouth_right",),
    "mouthClose": ("lips_toward",),
    "mouthPucker": ("lip_pucker_l", "lip_pucker_r"),
    "mouthFunnel": tuple("lip_funneler_" + s for s in ("lb", "lt", "rb", "rt")),
    "mouthRollLower": ("lip_suck_lb", "lip_suck_rb"),
    "mouthRollUpper": ("lip_suck_lt", "lip_suck_rt"),
    "mouthShrugLower": ("chin_raiser_b",),
    "mouthShrugUpper": ("chin_raiser_t",),
    "browInnerUp": ("inner_brow_raiser_l", "inner_brow_raiser_r"),
    "cheekPuff": ("cheek_puff_l", "cheek_puff_r"),
    "tongueOut": ("tongue_out",),
}
MAPPING = {**SINGLE}
for side, tag, inward, outward in (
    ("Left", "l", "right", "left"),
    ("Right", "r", "left", "right"),
):
    for name, source in PAIR.items():
        MAPPING[name + side] = (source + "_" + tag,)
    MAPPING["eyeLookIn" + side] = (f"eyes_look_{inward}_{tag}",)
    MAPPING["eyeLookOut" + side] = (f"eyes_look_{outward}_{tag}",)
NAMES = tuple(sorted(MAPPING))
INDEX = {name: i for i, name in enumerate(NAMES)}
# mouthLeft/jawRight etc. are unsuffixed single channels on the wire.
WIRE = tuple(n if n in SINGLE else n.replace("Left", "_L").replace("Right", "_R") for n in NAMES)
LOOK = [i for i, name in enumerate(NAMES) if name.startswith("eyeLook")]
SMILES = [INDEX["mouthSmile" + side] for side in ("Left", "Right")]


def _lift(value, amount):
    """A monotone midrange lift with exact zero and full-scale endpoints."""
    return value + amount * value * (1.0 - value)


def vbridger_values(blend):
    """Retarget only the selected output, after tracking and interpolation.

    Advanced ARKit reads directional weights rather than the eye rotations.
    Keep the rotations, raw measurements and standard UDP routes untouched.
    """
    out = np.clip(blend, 0.0, 1.0)
    out[LOOK] = _lift(out[LOOK], 0.92)
    puff = out[INDEX["cheekPuff"]]
    out[INDEX["cheekPuff"]] = _lift(puff, 0.60)
    pucker = out[INDEX["mouthPucker"]]
    gap = out[INDEX["jawOpen"]] - out[INDEX["mouthClose"]]
    seal = min(1.0, max(0.0, (0.16 - gap) / 0.10))
    # Keep broad smiles intact. In a closed, pursed mouth the smile channels
    # often track tension at the corners and cancel VBridger's pucker.
    conflict = min(1.0, max(0.0, (pucker - 0.35) / 0.31))
    rounded = seal * max(conflict, puff) * min(1.0, pucker / 0.33)
    out[SMILES] *= 1.0 - 0.85 * rounded
    lips = _lift(pucker, 0.85 * rounded)
    # As the jaw moves behind sealed lips, the generic pucker estimate often
    # drops. Require pucker evidence first so speech cannot create a kiss.
    compression = min(1.0, out[INDEX["mouthClose"]] / 0.13) * seal
    compression *= min(1.0, max(0.0, (pucker - 0.19) / 0.20))
    lips += 0.42 * compression * (1.0 - lips)
    # Midrange pursing otherwise still looks like a short smile on a closed rig.
    pressure = seal * min(1.0, max(0.0, (pucker - 0.18) / 0.25))
    # With both cheeks inflated the enhanced route used to boost the
    # already rounded lips almost to a full kiss. Back off the additional
    # boost only, keeping the measured pucker and independent cheek output.
    boosted = _lift(lips, 0.72 * pressure)
    out[INDEX["mouthPucker"]] = pucker + (boosted - pucker) * (1 - puff) ** 2
    return out


class Retarget:
    def __init__(self, names):
        self.matrix = np.zeros((len(NAMES), len(names)), np.float32)
        for i, key in enumerate(NAMES):
            for part in MAPPING[key]:
                self.matrix[i, names.index(part)] = 1.0 / len(MAPPING[key])

    def __call__(self, xr):
        return np.clip(self.matrix @ xr, 0, 1)


@dataclass
class Motion:
    blend: np.ndarray  # ARKit, 52
    pose: np.ndarray  # face rotation (xyz degrees), position (metres), right/left eye (xyz degrees)
    cheeks: np.ndarray | None = None  # anatomical left and right, independent of preview mirroring
    cheek_sample: np.ndarray | None = None  # local-only geometry, never serialized
    gaze_scale: np.ndarray | None = None  # local-only calibration of opposing directions

    corners: np.ndarray | None = None  # signed anatomical L/R, local VTS plugin only
    position_sample: np.ndarray | None = None  # lip rims and chin relative to the upper face
    mouth_position: np.ndarray | None = None  # signed mouth X/Y and jaw X, local VTS only
    chewing: np.ndarray | None = None  # local VTS only: L/R cheek volume, closed-lip jaw Y
    xr: np.ndarray | None = None  # Independent OpenXR weights, never part of UDP
    geometry_sample: Sample | None = None
    geometry: np.ndarray | None = None  # calibrated geometry, local VTS only
    native_xr: np.ndarray | None = None  # read-only monitor, mapper order
    tongue_sample: tuple[float, ...] | None = None  # local mouth measurements, no pixels
    tongue_apex: tuple[float, float] | None = None  # signed upper-tip offset in mouth widths, confidence

    @classmethod
    def rest(cls):
        return cls(np.zeros(52), np.zeros(12))

    def packet(self, v2=False, puff="max", expressive=False):
        if (
            self.blend.shape != (52,)
            or self.pose.shape != (12,)
            or not (np.isfinite(self.blend).all() and np.isfinite(self.pose).all())
        ):
            raise ValueError("Invalid tracking frame")
        sep = "&" if v2 else "-"
        blend = np.clip(self.blend, 0, 1)
        if puff not in ("max", "left", "right"):
            raise ValueError("Unknown cheek output")
        value = None
        if self.cheeks is not None:
            if self.cheeks.shape != (2,) or not np.isfinite(self.cheeks).all():
                raise ValueError("Invalid cheek values")
            value = max(self.cheeks) if puff == "max" else self.cheeks[0 if puff == "left" else 1]
            value = min(1.0, max(0.0, float(value)))
        elif puff != "max":
            value = 0.0
        if expressive:
            if value is not None:
                blend[INDEX["cheekPuff"]] = value
            blend = vbridger_values(blend)
        values = np.rint(100 * blend).astype(int).tolist()
        if value is not None and not expressive:
            values[INDEX["cheekPuff"]] = round(100 * value)
        parts = [f"{name}{sep}{v}" for name, v in zip(WIRE, values, strict=True)]
        for k, a in (
            ("=head", self.pose[:6]),
            ("rightEye", self.pose[6:9]),
            ("leftEye", self.pose[9:]),
        ):
            parts.append(k + "#" + ",".join(f"{v:.6f}" for v in a))
        return ("|".join(parts) + "|").encode("ascii")


def check_address(host, port):
    ip = ipaddress.IPv4Address(host)
    if ip.is_unspecified or ip.is_multicast or ip.is_reserved or not 1 <= port <= 65535:
        raise ValueError("送信先の IPv4 とポート番号を確認してください。")


@dataclass(frozen=True)
class Route:
    host: str = "127.0.0.1"
    port: int = 49983
    v2: bool = False
    puff: str = "max"
    expressive: bool = False
    independent: bool = False
    openxr: bool = False
    geometry_keys: tuple[str, ...] = ()

    def __post_init__(self):
        if self.puff not in ("max", "left", "right"):
            raise ValueError("Invalid cheek routing")
        if self.geometry_keys:
            from .geometry import selection

            selection(self.geometry_keys)
            object.__setattr__(self, "geometry_keys", tuple(self.geometry_keys))
        if (self.openxr or self.geometry_keys) and not self.independent:
            raise ValueError("OpenXR requires a VTS connection")
        if self.independent and (
            not self.expressive
            or self.host != "127.0.0.1"
            or self.port != 49983
            or self.v2
            or self.puff != "max"
        ):
            raise ValueError("VTS corner output requires the local VBridger route")
        check_address(self.host, self.port)

    def packets(self, motion, tracked, cache):
        key = self.v2, self.puff, self.expressive
        if key not in cache:
            cache[key] = (motion.packet(*key),)
        return cache[key]


class Sender:
    """Push mode. Don't bind 49983: the receiver owns it on this machine.

    A target is a Route or a vmc.Stream, which splits one frame over several packets.
    """

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.targets = ()
        self.count = 0
        self.failure = ""  # Set while the last frame could not reach every target.
        self.corner_link = None

    def set_routes(self, routes):
        routes = tuple(routes)
        if len({(r.host, r.port) for r in routes}) != len(routes):
            raise ValueError("同一の宛先が重複しています。")
        self._send(Motion.rest(), [r for r in self.targets if r not in routes], False, quiet=True)
        self.targets = routes
        self.failure = ""
        linked = [r for r in routes if isinstance(r, Route) and r.independent]
        enabled = bool(linked)
        openxr = any(r.openxr for r in linked)
        keys = next((r.geometry_keys for r in linked), ())
        if self.corner_link is not None and (
            not enabled or self.corner_link.openxr != openxr or self.corner_link.geometry_keys != keys
        ):
            self.corner_link.stop()
            self.corner_link = None
        if enabled and self.corner_link is None:
            from .vts import CornerLink

            self.corner_link = CornerLink(openxr=openxr, geometry_keys=keys)
            self.corner_link.start()

    @property
    def independent(self):
        """Does any target carry the mouth, jaw and cheek controls outside the 52?"""
        return self.corner_link is not None or any(not isinstance(r, Route) for r in self.targets)

    def _send(self, motion, targets, tracked, quiet=False):
        cache = {}
        failure = ""
        for r in targets:
            packets = r.packets(motion, tracked, cache)
            try:
                for packet in packets:
                    self.sock.sendto(packet, (r.host, r.port))
                    self.count += 1
            except OSError as exc:
                # A dropped Wi-Fi link or a full buffer must not stop tracking.
                # Every frame stands alone, so the next one is the retry.
                failure = failure or f"{r.host}:{r.port}　{exc.strerror or exc}"
        if not quiet:
            self.failure = failure

    def send(self, motion, tracked=True):
        self._send(motion, self.targets, tracked)
        if self.corner_link is not None:
            self.corner_link.submit(motion)

    def close(self):
        link = self.corner_link
        self.set_routes(())
        self.sock.close()
        if link is not None:
            link.join(timeout=0.7)
