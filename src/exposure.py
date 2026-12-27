"""Temporary DirectShow camera controls. No video pins, discovery or global defaults."""

from __future__ import annotations

import ctypes as ct
import struct
import uuid
from ctypes import wintypes as wt
from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class Setting:
    value: int
    flags: int
    capabilities: int = 0

    def matches(self, other, name):
        if name == "exposure":
            if self.flags != other.flags:
                return False
            if self.flags == 1:  # Auto can meter a different value on each read.
                return True
        return self.value == other.value


class Driver:
    """ksmedia.h camera control and video proc-amp properties of the selected USB camera."""

    PROPS: ClassVar = {
        "exposure": (uuid.UUID("C6E13370-30AC-11D0-A18C-00A0C9118956").bytes_le, 4),
        "flicker": (uuid.UUID("C6E13360-30AC-11D0-A18C-00A0C9118956").bytes_le, 13),
    }

    def __init__(self, path):
        if not hasattr(ct, "WinDLL") or not path.lower().startswith("\\\\?\\usb#"):
            raise OSError("USB カメラの設定に対応していません")
        self.api = k = ct.WinDLL("kernel32", use_last_error=True)
        ptr = ct.c_void_p
        k.CreateFileW.argtypes = [
            wt.LPCWSTR,
            wt.DWORD,
            wt.DWORD,
            ptr,
            wt.DWORD,
            wt.DWORD,
            wt.HANDLE,
        ]
        k.CreateFileW.restype = wt.HANDLE
        k.DeviceIoControl.argtypes = [
            wt.HANDLE,
            wt.DWORD,
            ptr,
            wt.DWORD,
            ptr,
            wt.DWORD,
            ct.POINTER(wt.DWORD),
            ptr,
        ]
        k.CloseHandle.argtypes = [wt.HANDLE]
        self.handle = k.CreateFileW(path, 0, 3, None, 3, 0, None)
        if self.handle == wt.HANDLE(-1).value:
            raise ct.WinError(ct.get_last_error())

    def property_io(self, name, setting=None):
        guid, prop = self.PROPS[name]
        op = 1 if setting is None else 2  # KSPROPERTY_TYPE_GET / SET
        v = setting or Setting(0, 0)
        # KSIDENTIFIER is 8-byte aligned. Size includes trailing padding on x64.
        raw = struct.pack("<16sIIiII4x", guid, prop, op, v.value, v.flags, 0)
        request = ct.create_string_buffer(raw, len(raw))
        result = ct.create_string_buffer(raw, len(raw))
        count = wt.DWORD()
        if not self.api.DeviceIoControl(
            self.handle,
            0x2F0003,
            request,
            len(raw),
            result,
            len(raw),
            ct.byref(count),
            None,
        ):
            raise ct.WinError(ct.get_last_error())
        if op == 1:
            if count.value < 36:
                raise OSError("カメラの応答が不完全です")
            return Setting(*struct.unpack_from("<iII", result.raw, 24))

    def close(self):
        if self.handle is not None:
            self.api.CloseHandle(self.handle)
            self.handle = None


class Exposure:
    """Scope all writes to a single open reader. Restore in reverse order even on errors."""

    def __init__(self, path, factory=Driver):
        self.driver = factory(path)
        self.saved = {}

    def get(self, name="exposure"):
        return self.driver.property_io(name)

    def _write(self, name, value):
        self.driver.property_io(name, value)
        actual = self.get(name)
        if not value.matches(actual, name):
            raise OSError("カメラが指定値を受け付けませんでした")

    def apply(self, name, value):
        if name == "exposure" and value in (-6, -7, -8):
            requested = Setting(value, 2)
        elif name == "flicker" and value in (0, 1, 2):
            requested = Setting(value, 0)
        else:
            raise ValueError("Unsupported camera setting")
        prior = self.get(name)
        if name == "exposure" and (
            prior.flags not in (1, 2) or not prior.capabilities & 2
        ):
            raise OSError("固定露出を利用できません")
        if name == "flicker" and prior.value not in (0, 1, 2, 3):
            raise OSError("現在のちらつき防止設定を取得できません")
        if requested.matches(prior, name):
            return
        self.saved.setdefault(name, prior)
        self._write(name, requested)

    def close(self):
        failed = []
        try:
            for name, prior in reversed(tuple(self.saved.items())):
                try:
                    if not prior.matches(self.get(name), name):
                        self._write(name, prior)
                except OSError:
                    try:
                        self._write(name, prior)
                    except OSError:
                        failed.append(name)
            self.saved.clear()
        finally:
            self.driver.close()
        if failed:
            raise OSError("カメラの設定を元に戻せませんでした　" + " / ".join(failed))
