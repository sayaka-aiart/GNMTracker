"""GNM Tracker's local VTube Studio output. Only the latest pose is queued."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, fields
from functools import lru_cache

import numpy as np

from . import assignments, geometry
from . import openxr as xr
from .outputs import NAMES, Motion
from .response import reflect
from .vts import (
    CHEW_PARAMS,
    CHEW_TIPS,
    PARAMS,
    POSITION_PARAMS,
    POSITION_TIPS,
    Denied,
    Vts,
    VtsError,
    channels,
    check_capacity,
    chew_channels,
    local_socket,
    lower_bound,
    position_channels,
)

IDENTITY = {"pluginName": "GNM Tracker Direct", "pluginDeveloper": "GNM Tracker"}
CUSTOM = {
    "MTDirectCheekPuffLeft": "左頬の膨らみ",
    "MTDirectCheekPuffRight": "右頬の膨らみ",
    "MTDirectMouthSmileLeft": "左口角を上げる",
    "MTDirectMouthSmileRight": "右口角を上げる",
    "MTDirectMouthFrownLeft": "左口角を下げる",
    "MTDirectMouthFrownRight": "右口角を下げる",
    "MTDirectMouthPucker": "口をすぼめる",
    **dict(zip(POSITION_PARAMS, POSITION_TIPS, strict=True)),
    **dict(zip(CHEW_PARAMS, CHEW_TIPS, strict=True)),
}
SIDES = ("Left", "Right")


@dataclass(frozen=True)
class Orientation:
    """Reflect the performer first. The remaining flags override standard VTS directions."""

    mirror: bool = False
    gaze_x: bool = False
    roll: bool = False
    yaw: bool = False
    position_x: bool = False
    mouth_x: bool = False
    jaw_x: bool = False

    @classmethod
    def from_settings(cls, data):
        if not isinstance(data, dict):
            return cls()
        return cls(**{f.name: data.get(f.name) is True for f in fields(cls) if f.name != "mirror"})


DEFAULT_ORIENTATION = Orientation()


@dataclass(frozen=True)
class EyeResponse:
    """Map the current frame to VTS only. No history shared across eyes or routes."""

    mode: str = "compact"
    rest: int = 83
    blink: int = 100
    squint: int = 100
    wide: int = 100

    MODES = ("compact", "full", "legacy")
    RANGES = {"rest": (60, 95), "blink": (70, 130), "squint": (0, 160), "wide": (0, 180)}

    @classmethod
    def from_settings(cls, data):
        if not isinstance(data, dict):
            return cls()
        options = {}
        if data.get("mode") in cls.MODES:
            options["mode"] = data["mode"]
        for key, (low, high) in cls.RANGES.items():
            value = data.get(key)
            if type(value) is int and low <= value <= high:
                options[key] = value
        return cls(**options)

    def transform(self, blink, squint, wide):
        if self.mode == "legacy":
            return 1.0 - blink, squint

        # The mapper has already removed eyelid jitter. Keep slight closure
        # gradual, then give a definite blink priority over residual widening.
        close = blink * self.blink * 0.01
        opening = self.rest * 0.01 - 0.84 * close - 0.70 * max(0.0, close - 0.36)
        # Ease into stronger closure between 0.12 and 0.16, so small changes
        # near rest don't jump. A wide eye can carry some blink signal too.
        if close > 0.12:
            mid = close - 0.14 if close >= 0.16 else 12.5 * (close - 0.12) ** 2
            widening = wide * min(1.0, self.wide * 0.01)
            opening -= 1.8 * mid * min(1.0, max(0.0, (0.25 - widening) * 5.0))
        opening += (self.wide * 0.0086 * max(0.0, wide - 0.035)
                    * min(1.0, max(0.0, (0.54 - blink) / 0.39)))
        # EyeSquint also drives the lower lids on models that have the input.
        # Do not count a full blink as a squint, or close the eye twice.
        tight = self.squint * 0.01 * squint
        opening -= 0.32 * self.squint * 0.01 * max(0.0, squint - 0.07)
        opening = min(1.0, max(0.0, opening), (1.0 - blink) * 2.0)
        tension = min(1.0, tight * (1.8 - 0.8 * squint))
        tension *= min(1.0, max(0.0, (0.78 - blink) / 0.32))
        if self.mode == "compact":
            # VTS maps these EyeOpen input endpoints to closed and open.
            opening = 0.165 + 0.4 * opening
        return opening, tension


DEFAULT_EYES = EyeResponse()


def values(motion, *, openxr=False, geometry_keys=(), orientation=DEFAULT_ORIENTATION,
           eyes=DEFAULT_EYES, tracked=True):
    """Translate calibrated performer coordinates into VTS inputs, before model mapping."""
    if (
        motion.blend.shape != (52,)
        or motion.pose.shape != (12,)
        or not np.isfinite(motion.blend).all()
        or not np.isfinite(motion.pose).all()
    ):
        raise ValueError("Invalid tracking frame")
    if orientation.mirror:
        # Swap the measured sides before selecting channels, including a single
        # selected brow or OpenXR control whose counterpart isn't being sent.
        motion = reflect(motion)
    b = dict(zip(NAMES, np.clip(motion.blend, 0, 1).tolist(), strict=True))
    cheeks = motion.cheeks
    if cheeks is None:
        cheeks = np.full(2, b["cheekPuff"])
    if cheeks.shape != (2,) or not np.isfinite(cheeks).all():
        raise ValueError("Invalid cheek values")
    left, right = np.clip(cheeks, 0, 1).tolist()
    pitch, yaw, roll, x, y, z = motion.pose[:6].tolist()
    # VTS drives positive AngleZ clockwise on screen. GNM roll is positive
    # counterclockwise. Normalize it here even when no mirror is requested.
    out = {
        "FaceAngleX": -yaw if orientation.yaw else yaw,
        "FaceAngleY": -pitch,
        "FaceAngleZ": roll if orientation.roll else -roll,
        "FacePositionX": x * (-100 if orientation.position_x else 100),
        "FacePositionY": y * 100,
        "FacePositionZ": z * 100,
        "CheekPuff": max(left, right),
        "MTDirectCheekPuffLeft": left,
        "MTDirectCheekPuffRight": right,
        "MouthOpen": max(0.0, b["jawOpen"] - b["mouthClose"]),
        "MouthX": b["mouthLeft"] - b["mouthRight"],
        "MouthSmile": 0.5
        + 0.25 * sum(b["mouthSmile" + s] - b["mouthFrown" + s] for s in SIDES),
        "TongueOut": b["tongueOut"],
        "MTDirectMouthPucker": b["mouthPucker"],
        # Optional aliases for the existing VBridger mappings on this PC.
        "MouthPucker": -b["mouthPucker"],
        "MouthFunnel": b["mouthFunnel"],
        "JawOpen": b["jawOpen"],
        "MouthPressLipOpen": -b["mouthClose"],
        "MouthShrug": b["mouthShrugUpper"],
        "BrowInnerUp": b["browInnerUp"],
    }
    # The standard VTS mapping sends positive Eye*X to negative ParamEyeBallX.
    # Looking screen-left is inward for the performer's left eye and outward
    # for the right. A model-specific override never exchanges eye identities.
    for side, sign in zip(SIDES, (1, -1) if orientation.gaze_x else (-1, 1), strict=True):
        out["EyeOpen" + side], out["EyeSquint" + side[0]] = eyes.transform(
            b["eyeBlink" + side], b["eyeSquint" + side], b["eyeWide" + side]
        )
        out["Eye" + side + "X"] = sign * (
            b["eyeLookOut" + side] - b["eyeLookIn" + side]
        )
        out["Eye" + side + "Y"] = b["eyeLookUp" + side] - b["eyeLookDown" + side]
        out["Brow" + side + "Y"] = (
            0.5
            + 0.25 * (b["browInnerUp"] + b["browOuterUp" + side])
            - 0.5 * b["browDown" + side]
        )
    for name, value in zip(PARAMS, channels(motion), strict=True):
        out[name] = out[name.replace("MT", "MTDirect", 1)] = value
    out.update(zip(POSITION_PARAMS, position_channels(motion), strict=True))
    if orientation.mouth_x:
        out["MouthX"] *= -1
        out["MTMouthX"] *= -1
    if orientation.jaw_x:
        out["MTJawX"] *= -1
    out.update(zip(CHEW_PARAMS, chew_channels(motion), strict=True))
    out["Brows"] = (out["BrowLeftY"] + out["BrowRightY"]) / 2
    if openxr:
        weights = xr.output(motion)
        out.update(zip(xr.PARAMS, weights, strict=True))
        if tracked and motion.tongue_apex is not None:
            # VTS keeps its native range and direction. Only borrow VPOYO's
            # lift test and tip correction, after calibration and mirroring.
            extension, _, vertical = xr.tongue_axes(weights, out["TongueOut"])
            side = out["GNMXRTongueLeft"] - out["GNMXRTongueRight"]
            corrected = xr.raised_tongue_side(side, extension, vertical, motion.tongue_apex)
            if corrected != side:
                out["GNMXRTongueLeft"] = max(0., corrected)
                out["GNMXRTongueRight"] = max(0., -corrected)
    if geometry_keys:
        out.update(
            zip(
                ("GNM" + k for k in geometry_keys),
                geometry.selected_values(motion, geometry_keys),
                strict=True,
            )
        )
    return out


@lru_cache(maxsize=1)
def sources():
    return (*values(Motion.rest(), openxr=True), *geometry.BY_PARAM)


def native_range(key, registered):
    if key.startswith(("FaceAngle", "FacePosition")):
        span = {"FaceAngleZ": 90, "FacePositionX": 15, "FacePositionY": 15, "FacePositionZ": 10}.get(key, 30)
        return registered.get(key, (-span, span))
    if key in ("MouthPucker", "MouthPressLipOpen"):
        return -1., 0.
    if key in ("MouthX", "EyeLeftX", "EyeLeftY", "EyeRightX", "EyeRightY"):
        return -1., 1.
    return lower_bound(key), 1.


def input_ranges(inputs):
    return {p["name"]: (p["min"], p["max"])
            for p in inputs["defaultParameters"] + inputs["customParameters"]
            if -1e6 <= p["min"] < p["max"] <= 1e6}


def discover(directory, stopped, status):
    """Read the local registry without sending motion or creating parameters."""
    with local_socket() as ws:
        api = Vts(ws, stopped)
        api.authorize(directory / "vts-direct.dpapi", IDENTITY, status=status)
        inputs = api.call("InputParameterList")
        return inputs.get("modelName", ""), input_ranges(inputs)


def prepare(api, token_file, status, *, openxr=False, geometry_keys=(), prompt=True,
            rules=None, on_inputs=None):
    rules = rules or {}
    plugin = api.authorize(token_file, IDENTITY, prompt=prompt, status=status)
    if api.stopped.is_set():
        return {}
    status("VTS の入力を確認中")
    inputs = api.call("InputParameterList")
    defaults = {p["name"] for p in inputs["defaultParameters"]}
    registered = input_ranges(inputs)
    if not {"FaceAngleX", "MouthOpen", "EyeOpenLeft"} <= defaults & registered.keys():
        raise VtsError("VTS の標準入力を確認できません。")
    owners = {p["name"]: p["addedBy"] for p in inputs["customParameters"]}
    compatible = {"VBridger", "GNM Tracker Corners", IDENTITY["pluginName"],
                  "Mimic Track Corners", "Mimic Track Direct"}
    custom = dict(CUSTOM)
    if openxr:
        custom.update(zip(xr.PARAMS, xr.TIPS, strict=True))
    custom.update(
        (c.param, c.label + "（正方向は" + c.positive + "）")
        for c in geometry.selection(geometry_keys)
    )
    # Reserve selected inputs before optional legacy aliases. Check all limits
    # before creating anything. Only an explicit assignment can use other plugins.
    wanted, create, optional = {}, {}, set()
    original = set()
    for key in values(Motion.rest(), openxr=openxr, geometry_keys=geometry_keys):
        rule = rules.get(key, assignments.DEFAULT)
        if not rule.enabled:
            continue
        name = rule.target or key
        if name in defaults:
            if name in registered:
                wanted[name] = registered[name]
        elif key in custom or rule.target:
            if key == name:
                original.add(name)
                if name in owners and owners[name] not in compatible:
                    raise Denied(name + " の登録元または値の範囲が一致しません。")
            if name in owners:
                if name not in registered:
                    raise Denied(name + " の登録元または値の範囲が一致しません。")
                wanted[name] = registered[name]
            else:
                if not assignments.can_create_vts(name):
                    raise Denied("VTS の送信名を確認してください。登録済みの入力は「VTS から取得」で選べます。")
                bounds = native_range(key, registered)
                if rule.target:
                    bounds = rule.bounds or bounds
                wanted[name] = bounds
                create[name] = custom.get(key, key)
        elif owners.get(name) in compatible and name in registered:
            optional.add(name)
    free = 100 - len(wanted.keys() - defaults)
    if free < 0:
        raise Denied("VTSの登録枠が不足しています。既存入力を残すため追加登録を中止しました。")
    for name in owners:
        if name in optional and free:
            wanted[name] = registered[name]
            free -= 1
    if not wanted:
        raise Denied("送信する入力がありません。割り当てを確認してください。")
    check_capacity(inputs["customParameters"], original | create.keys(),
                   (plugin or IDENTITY)["pluginName"])
    for name, tip in create.items():
        if api.stopped.is_set():
            return {}
        low, high = wanted[name]
        api.call("ParameterCreation", {
            "parameterName": name, "min": low, "max": high,
            "defaultValue": min(high, max(low, 0.)),
            "explanation": "GNM Tracker Direct / 本人の" + tip,
        })
        registered[name] = wanted[name]
    if on_inputs:
        on_inputs(inputs.get("modelName", ""), registered)
    return wanted


class Direct:
    """One authenticated connection. Never wait for the API on the tracking thread.

    The first connection reports every error. Once VTS has accepted a frame, a lost
    connection is retried with the saved permission until the output is stopped.
    """

    RETRY = 1.5

    def __init__(self, directory, *, openxr=False, geometry_keys=(), orientation=DEFAULT_ORIENTATION,
                 eyes=DEFAULT_EYES, rules=None):
        self.rules = dict(rules or {})
        if self.rules:
            assignments.validate(self.rules, sources(), direct=True)
        self.registry = ("", {})
        self.geometry_keys = tuple(geometry_keys)
        self.openxr = openxr
        self.orientation = orientation
        self.eyes = eyes
        self.available_inputs = None
        self.token_file = directory / "vts-direct.dpapi"
        self.stopped = threading.Event()
        self.condition = threading.Condition()
        self.pending = None
        self.thread = threading.Thread(target=self._run, name="VTS Direct", daemon=True)
        self.status = "VTS に接続中"
        self.error = ""
        self.reconnecting = False
        self.times = deque(maxlen=180)
        self.count = self.blended = 0

    def start(self):
        self.thread.start()

    def close(self):
        self.stopped.set()
        with self.condition:
            self.pending = None
            self.condition.notify()

    def push(self, motion, tracked, blended):
        with self.condition:
            if not self.stopped.is_set():
                self.pending = time.monotonic(), motion, tracked, blended
                self.condition.notify()

    def stats(self):
        with self.condition:
            now = time.monotonic()
            while self.times and now - self.times[0] > 1.5:
                self.times.popleft()
            span = now - self.times[0] if self.times else 0
            fps = (len(self.times) - 1) / span if span >= 0.25 else 0
            return self.count, fps, self.count, self.blended

    def _status(self, message):
        self.status = message

    def _registered(self, model, ranges):
        self.registry = model, ranges

    def _prepare(self, api):
        return prepare(
            api,
            self.token_file,
            self._status,
            openxr=self.openxr,
            geometry_keys=self.geometry_keys,
            rules=self.rules,
            on_inputs=self._registered,
            # VTS must never show a permission dialog in the middle of a stream.
            prompt=not self.reconnecting,
        )

    def _packet(self, motion, tracked, limits):
        params = []
        for key, value in values(
            motion, openxr=self.openxr, geometry_keys=self.geometry_keys,
            orientation=self.orientation, eyes=self.eyes, tracked=tracked,
        ).items():
            rule = self.rules.get(key)
            if rule and not rule.enabled:
                continue
            name = (rule.target or key) if rule else key
            if name not in limits:
                continue
            low, high = limits[name]
            if rule:
                value = rule.convert(value, native_range(key, self.registry[1]), (low, high) if rule.target else None)
            if not rule or not rule.bounds:
                value = min(high, max(low, value))
            params.append({"id": name, "value": value})
        return {"mode": "set", "faceFound": bool(tracked), "parameterValues": params}

    def _stream(self):
        with local_socket() as ws:
            if self.stopped.is_set():
                return
            api = Vts(ws, self.stopped)
            limits = self._prepare(api)
            self.available_inputs = frozenset(limits)
            self.status = "VTS 接続済み・入力待ち"
            while not self.stopped.is_set():
                with self.condition:
                    self.condition.wait_for(
                        lambda: self.pending is not None or self.stopped.is_set()
                    )
                    if self.stopped.is_set():
                        break
                    stamp, motion, tracked, blended = self.pending
                    self.pending = None
                if time.monotonic() - stamp > 0.25:
                    continue
                packet = self._packet(motion, tracked, limits)
                if self.stopped.is_set():
                    break
                api.call(
                    "InjectParameterData",
                    packet,
                    timeout=1.0,
                )
                with self.condition:
                    self.times.append(time.monotonic())
                    self.count += 1
                    self.blended += int(blended)
                self.reconnecting = False
                self.status = "VTS 直接接続・送信中"

    def _run(self):
        try:
            while not self.stopped.is_set():
                try:
                    self._stream()
                except Denied:
                    raise
                except VtsError as exc:
                    # A rejected frame needs the user. A starting VTS only needs time.
                    if not self.count or "InjectParameterData" in str(exc):
                        raise
                except Exception:  # Any transport error after an accepted frame.
                    if not self.count:
                        raise
                finally:
                    self.available_inputs = None
                if self.stopped.is_set():
                    break
                self.reconnecting = True
                self.status = "VTS 再接続中"
                self.stopped.wait(self.RETRY)
        except VtsError as exc:
            self.error = str(exc)
            if "InjectParameterData" in self.error:
                self.error += "。VBridger などの送信を止めて再開してください。"
        except Exception:  # noqa: BLE001 - never put a server payload or token in the UI
            self.error = "VTS と通信できません。起動・API 有効・ポート 8001 を確認して再開してください。"
        finally:
            self.close()
