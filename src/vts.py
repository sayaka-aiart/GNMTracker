"""Local VTube Studio plugin for the lip corners, whole mouth and jaw."""

from __future__ import annotations

import ctypes as ct
import json
import math
import os
import socket
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from . import geometry
from . import openxr as xr
from .paths import CONFIG, LEGACY_CONFIG

PLUGIN = {"pluginName": "GNM Tracker Corners", "pluginDeveloper": "GNM Tracker"}
PARAMS = (
    "MTMouthSmileLeft",
    "MTMouthSmileRight",
    "MTMouthFrownLeft",
    "MTMouthFrownRight",
)
NEUTRAL = (0.0, 0.0, 0.0, 0.0)
POSITION_PARAMS = ("MTMouthX", "MTMouthY", "MTJawX")
POSITION_TIPS = (
    "口全体の左右（左が正）",
    "口全体の上下（上が正）",
    "顎と頬の左右（左が正）",
)
CHEW_PARAMS = ("MTCheekPuffLeft", "MTCheekPuffRight", "MTJawY")
CHEW_TIPS = ("左頬のふくらみ", "右頬のふくらみ", "口を閉じた時の顎の上下（上が正）")
SIGNED = (*POSITION_PARAMS, "MTJawY")
REST = NEUTRAL + (0.0,) * 6
TOKEN_FILE = CONFIG / "vts-corners.dpapi"


class VtsError(Exception):
    pass


class Denied(VtsError):
    pass


def _protect(data: bytes, *, decrypt=False):
    """Windows DPAPI, current user scope, no interactive fallback."""

    class Blob(ct.Structure):
        _fields_ = [("size", ct.c_uint32), ("ptr", ct.c_void_p)]

    buffer = ct.create_string_buffer(data)
    source = Blob(len(data), ct.addressof(buffer))
    result = Blob()
    crypt = ct.WinDLL("crypt32", use_last_error=True)
    call = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    if not call(ct.byref(source), None, None, None, None, 1, ct.byref(result)):
        raise ct.WinError(ct.get_last_error())
    try:
        return ct.string_at(result.ptr, result.size)
    finally:
        ct.windll.kernel32.LocalFree(ct.c_void_p(result.ptr))


def save_token(path: Path, token: str):
    encrypted = _protect(token.encode("utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(encrypted)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def local_socket():
    from websockets.sync.client import connect

    # Use only a preconnected loopback socket. Do not follow redirects or use HTTP proxies.
    with socket.create_connection(("127.0.0.1", 8001), timeout=1.5) as sock:
        sock.settimeout(None)
        with connect(
            "ws://127.0.0.1:8001",
            sock=sock,
            proxy=None,
            compression=None,
            open_timeout=2,
            close_timeout=0.25,
            ping_interval=None,
        ) as connection:
            yield connection


def lower_bound(name):
    if name in geometry.BY_PARAM:
        return geometry.BY_PARAM[name].low
    return -1.0 if name in SIGNED else 0.0


def check_capacity(existing, keys, owner):
    # VTS retains registrations across stops. Never delete or repurpose a mapping.
    requested = set(keys)
    found = {row["name"]: row for row in existing}
    missing = len(requested - found.keys())
    used = sum(row["addedBy"] == owner for row in existing)
    if len(requested) > 100 or used + missing > 100 or len(existing) + missing > 300:
        raise Denied(
            "VTSの登録枠が不足しています。既存入力を残すため追加登録を中止しました。"
        )
    for name in requested & found.keys() & geometry.BY_PARAM.keys():
        row = found[name]
        if (
            row["addedBy"]
            not in (
                "GNM Tracker Corners",
                "GNM Tracker Direct",
                "Mimic Track Corners",
                "Mimic Track Direct",
            )
            or row["min"] != lower_bound(name)
            or row["max"] != 1
        ):
            raise Denied(name + " の登録元または値の範囲が一致しません。")


class Vts:
    def __init__(self, ws, stopped=None):
        self.ws = ws
        self.sequence = 0
        self.stopped = stopped or threading.Event()

    def call(self, kind, data=None, timeout=3.0):
        self.sequence += 1
        request_id = "mt" + str(self.sequence)
        self.ws.send(
            json.dumps(
                {
                    "apiName": "VTubeStudioPublicAPI",
                    "apiVersion": "1.0",
                    "requestID": request_id,
                    "messageType": kind + "Request",
                    "data": data or {},
                },
                allow_nan=False,
                separators=(",", ":"),
            )
        )
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(kind)
            try:
                payload = self.ws.recv(timeout=min(0.2, remaining))
            except TimeoutError:
                if self.stopped.is_set():
                    raise
                continue
            response = json.loads(payload)
            if response.get("requestID") != request_id:
                continue
            if response.get("messageType") != kind + "Response":
                if kind == "AuthenticationToken":
                    raise Denied("VTS の接続許可を確認してください。")
                raise VtsError(
                    f"VTS {kind} エラー {response.get('data', {}).get('errorID', '?')}"
                )
            return response["data"]

    def authorize(self, path, identity, *, prompt=True, status=lambda _: None):
        def authenticate(token, plugin):
            return (
                self.call(
                    "Authentication", {**plugin, "authenticationToken": token}
                ).get("authenticated")
                is True
            )

        # VTS binds authorizations to the exact plugin name and developer.
        candidates = [(path, identity)]
        if path.parent == CONFIG and not path.exists():
            old = {
                k: v.replace("GNM Tracker", "Mimic Track") for k, v in identity.items()
            }
            candidates.append((LEGACY_CONFIG / path.name, old))
        for file, plugin in candidates:
            try:
                token = _protect(file.read_bytes(), decrypt=True).decode()
            except (OSError, UnicodeError):
                continue
            if token and authenticate(token, plugin):
                return plugin
        if not prompt or self.stopped.is_set():
            raise Denied("VTS の接続許可が必要です。送信を再開してください。")
        status(f"VTS で「{identity['pluginName']}」を許可してください")
        try:
            token = self.call("AuthenticationToken", identity, timeout=90)[
                "authenticationToken"
            ]
        except TimeoutError:
            raise Denied(
                "VTS の許可待ちが終了しました。送信を再開してください。"
            ) from None
        if self.stopped.is_set() or not token or not authenticate(token, identity):
            raise Denied("VTS の認証を確認してください。")
        save_token(path, token)
        return identity

    def setup(
        self,
        path=TOKEN_FILE,
        *,
        prompt=True,
        status=lambda _: None,
        position=False,
        openxr=False,
        geometry_keys=(),
    ):
        if (openxr or geometry_keys) and not position:
            raise ValueError("OpenXR requires the extended VTS route")
        plugin = self.authorize(path, PLUGIN, prompt=prompt, status=status)
        existing = set()
        registry = []
        if path == TOKEN_FILE and (plugin == PLUGIN or position):
            registry = self.call("InputParameterList")["customParameters"]
            existing = {
                p["name"]
                for p in registry
                if p["addedBy"] in {"Mimic Track Corners", "GNM Tracker Corners"}
                or (
                    (
                        p["name"] in POSITION_PARAMS + CHEW_PARAMS + xr.PARAMS
                        or p["name"] in geometry.BY_PARAM
                    )
                    and p["addedBy"] in {"GNM Tracker Direct", "Mimic Track Direct"}
                )
            }
        tips = ("左口角を上げる", "右口角を上げる", "左口角を下げる", "右口角を下げる")
        keys = PARAMS
        if position:
            tips += POSITION_TIPS + CHEW_TIPS
            keys += POSITION_PARAMS + CHEW_PARAMS
        if openxr:
            keys += xr.PARAMS
            tips += xr.TIPS
        selected = geometry.selection(geometry_keys)
        keys += tuple(c.param for c in selected)
        tips += tuple(c.label + "（正方向は" + c.positive + "）" for c in selected)
        check_capacity(registry, keys, (plugin or PLUGIN)["pluginName"])
        self.injection_keys = keys if selected else None
        for key, tip in zip(keys, tips, strict=True):
            if self.stopped.is_set():
                return
            if key in existing:
                continue
            self.call(
                "ParameterCreation",
                {
                    "parameterName": key,
                    "min": lower_bound(key),
                    "max": 1.0,
                    "defaultValue": 0.0,
                    "explanation": "GNM Tracker / 本人の" + tip,
                },
            )

    def inject(self, values):
        keys = PARAMS if len(values) == 4 else PARAMS + POSITION_PARAMS
        if len(values) in (len(REST), len(REST) + len(xr.PARAMS)):
            keys += CHEW_PARAMS
        if len(values) == len(REST) + len(xr.PARAMS):
            keys += xr.PARAMS
        keys = getattr(self, "injection_keys", None) or keys
        if len(values) != len(keys) or not all(
            math.isfinite(v) and lower_bound(k) <= v <= 1
            for k, v in zip(keys, values, strict=True)
        ):
            raise ValueError("Invalid mouth values")
        self.call(
            "InjectParameterData",
            {
                "mode": "set",
                "parameterValues": [
                    {"id": key, "value": float(v)}
                    for key, v in zip(keys, values, strict=True)
                ],
            },
            timeout=0.55,
        )


def channels(motion):
    """Split signed distances only after interpolation, never mix up/down."""
    corners = motion.corners
    if corners is None:
        from .outputs import INDEX

        corners = tuple(
            motion.blend[INDEX["mouthSmile" + s]]
            - motion.blend[INDEX["mouthFrown" + s]]
            for s in ("Left", "Right")
        )
    if len(corners) != 2 or not all(math.isfinite(v) for v in corners):
        return NEUTRAL
    return tuple(float(min(1.0, max(0.0, k * v))) for k in (1, -1) for v in corners)


def position_channels(motion):
    v = motion.mouth_position
    if v is None or len(v) != 3 or not all(math.isfinite(x) for x in v):
        return REST[4:7]
    return tuple(float(max(-1, min(1, x))) for x in v)


def chew_channels(motion):
    v = motion.chewing
    if v is None and motion.cheeks is not None and len(motion.cheeks) == 2:
        v = (*motion.cheeks, 0.0)
    if v is None or len(v) != 3 or not all(math.isfinite(x) for x in v):
        return REST[7:]
    return tuple(float(max(-1 if i == 2 else 0, min(1, x))) for i, x in enumerate(v))


class CornerLink(threading.Thread):
    """One latest-only slot. Waiting for VTS cannot stall tracking or UDP."""

    def __init__(self, *, openxr=False, geometry_keys=()):
        self.geometry_keys = tuple(geometry_keys)
        super().__init__(name="GNMTracker-VTS", daemon=True)
        self.openxr = openxr
        self.rest = (
            REST + (xr.REST if openxr else ()) + (0.0,) * len(self.geometry_keys)
        )
        self.status = "VTS 接続中"
        self.stopped = threading.Event()
        self.wake = threading.Condition()
        self.pending = None
        self.sent = 0
        self.dropped = 0
        self.last = self.rest

    def submit(self, motion):
        values = channels(motion) + position_channels(motion) + chew_channels(motion)
        if self.openxr:
            values += xr.output(motion)
        if self.geometry_keys:
            values += geometry.selected_values(motion, self.geometry_keys)
        with self.wake:
            if self.pending is not None:
                self.dropped += 1
            self.pending = (time.monotonic(), values)
            self.wake.notify()

    def stop(self):
        self.stopped.set()
        with self.wake:
            self.pending = None
            self.wake.notify()

    def _status(self, text):
        self.status = text

    def _stream(self, api):
        self.status = "VTS 口角待機"
        try:
            while not self.stopped.is_set():
                with self.wake:
                    self.wake.wait_for(
                        lambda: self.pending is not None or self.stopped.is_set(),
                        timeout=0.25,
                    )
                    if self.stopped.is_set():
                        break
                    item, self.pending = self.pending, None
                if item is None and self.last == self.rest:
                    continue
                values = (
                    item[1]
                    if item is not None and time.monotonic() - item[0] < 0.25
                    else self.rest
                )
                api.inject(values)
                self.last = values
                self.sent += 1
                self.status = "VTS 口角・口XY・両頬・顎XY 接続中"
        finally:
            if self.stopped.is_set():
                api.inject(self.rest)

    def run(self):
        prompt = True
        while not self.stopped.is_set():
            try:
                with local_socket() as ws:
                    api = Vts(ws, self.stopped)

                    def notify(text):
                        nonlocal prompt
                        prompt = False
                        self._status(text)

                    api.setup(
                        prompt=prompt,
                        status=notify,
                        position=True,
                        openxr=self.openxr,
                        geometry_keys=self.geometry_keys,
                    )
                    prompt = False
                    self._stream(api)
            except Denied as exc:
                self.status = str(exc)
                return
            except VtsError as exc:
                self.status = str(exc)
            except Exception:  # noqa: BLE001 - isolate transport errors from the UDP worker
                # Never include a message body (it could contain a token) in logs/UI.
                self.status = "VTS 未接続 · API 8001 を確認（再試行中）"
            self.stopped.wait(1.5)
