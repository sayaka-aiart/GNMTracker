"""iFacialMocap v1/v2 UDP input. The user explicitly selects the device."""

from __future__ import annotations

import errno
import ipaddress
import re
import socket
import threading
import time
from dataclasses import dataclass

import numpy as np

from .outputs import NAMES, WIRE
from .udp_owner import port_owner

PORT = 49983
RETRY_DELAYS = (0.5, 1.0, 2.0, 4.0, 5.0)
STALE_AFTER = 1.0
START = b"iFacialMocap_sahuasouryya9218sauhuiayeta91555dy3719"
POSE = tuple(
    name + axis
    for name in ("head", "position", "rightEye", "leftEye")
    for axis in "XYZ"
)
FIELDS = NAMES + POSE
KEYS = {k: i for names in (NAMES, WIRE) for i, k in enumerate(names)}
_SPLIT = re.compile(r"[|()? \t\r\n]+")
_AXES = {"head": (52, 6), "rightEye": (58, 3), "leftEye": (61, 3)}


def parse_packet(packet):
    """Return wire units, including absent channels as NaN, independent of field order."""
    if not packet or len(packet) > 8192:
        return None
    try:
        text = packet.rstrip(b"\0").decode("ascii").replace(" ", "")
    except UnicodeDecodeError:
        return None
    data = np.full(len(FIELDS), np.nan)
    for part in _SPLIT.split(text):
        if not part:
            continue
        if "#" in part:
            name, _, fields = part.partition("#")
            axes = _AXES.get(name.lstrip("="))
            if axes is None:
                continue
            start, size = axes
            pieces = fields.replace("#", ",").split(",")
            if len(pieces) != size:
                continue
            try:
                values = [float(x) for x in pieces]
            except ValueError:
                continue
            if all(-1e5 < x < 1e5 for x in values):
                data[start : start + size] = values
            continue
        key, _, number = part.partition("&" if "&" in part else "-")
        index = KEYS.get(key)
        if index is None:
            continue
        try:
            value = float(number)
        except ValueError:
            continue
        if 0 <= value <= 100:
            data[index] = value
    return data if np.isfinite(data).any() else None


@dataclass(frozen=True)
class Retry:
    attempts: int
    deadline: float
    issue: str = ""
    owner: str = ""
    code: int | None = None


class PhoneReceiver:
    """Listen on the interface used to reach one phone. No discovery or forwarding."""

    def __init__(self, store):
        self.store = store
        self.stop = threading.Event()
        self.worker = None
        self.sock = None
        self.error = ""
        self.invalid = 0
        self.last_invalid = None
        self.last_valid = None
        self.recoveries = 0
        self.retry: Retry | None = None
        self.local = ""
        self.peer = ""

    def connect(self, host, *, remote_port=PORT, local_port=PORT):
        if self.worker is not None or self.stop.is_set():
            raise RuntimeError("This receiver has already been used.")
        try:
            ip = ipaddress.IPv4Address(host.strip())
        except ValueError as exc:
            raise ValueError(
                "iFacialMocap に表示された iPhone の IPv4 アドレスを入力してください。"
            ) from exc
        if ip.is_unspecified or ip.is_multicast or ip.is_reserved:
            raise ValueError("iPhone 1台の IPv4 アドレスを指定してください。")
        self.peer = str(ip)
        self.remote_port = remote_port
        self.local_port = local_port
        self._attempt()
        worker = threading.Thread(target=self._read, daemon=True, name="iFacialMocap")
        try:
            worker.start()
        except RuntimeError:
            self._release()
            raise
        self.worker = worker

    def _release(self):
        listener, self.sock = self.sock, None
        if listener is not None:
            listener.close()

    def _schedule(self, issue="", owner="", code=None):
        # Once we can actually send again, start the fast response checks
        # from the first request, regardless of time spent waiting for a port.
        previous = self.retry
        count = (
            1
            if previous is None or (previous.issue and not issue)
            else previous.attempts + 1
        )
        delay = RETRY_DELAYS[min(count, len(RETRY_DELAYS)) - 1]
        self.retry = Retry(count, time.perf_counter() + delay, issue, owner, code)

    def _bind(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            listener.settimeout(0.1)
            listener.bind((self.local, self.local_port))
        except OSError as exc:
            listener.close()
            code = getattr(exc, "winerror", None) or exc.errno
            if code not in (10048, 10013, errno.EADDRINUSE, errno.EACCES):
                raise
            owner = port_owner(self.local, self.local_port)
            busy = bool(owner) or code in (10048, errno.EADDRINUSE)
            self._schedule("busy" if busy else "denied", owner, code)
            return False
        self.sock = listener
        return True

    def _attempt(self):
        # Resolve the route again after Wi-Fi changes. Keep the existing
        # listener across ordinary retries so a late reply can still arrive.
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as request:
                request.settimeout(0.1)
                request.connect((self.peer, self.remote_port))
                local = request.getsockname()[0]
                if local == self.peer:
                    raise ValueError("このPCのIPです。iPhone側のIPを入力してください。")
                if local != self.local:
                    self._release()
                    self.local = local
                if self.sock is None and not self._bind():
                    return
                if not self.stop.is_set():
                    request.send(START)
                    self._schedule()
        except OSError as exc:
            self._schedule("network", code=getattr(exc, "winerror", None) or exc.errno)

    def _receive(self):
        try:
            packet, source = self.sock.recvfrom(65535)
        except TimeoutError:
            return
        except OSError as exc:
            self._release()
            self._schedule("network", code=getattr(exc, "winerror", None) or exc.errno)
            return
        stamp = time.perf_counter()
        if source[0] != self.peer or self.stop.is_set():
            return
        data = parse_packet(packet)
        if data is None:
            self.invalid += 1
            self.last_invalid = stamp
            return
        if self.retry is not None and self.last_valid is not None:
            self.recoveries += 1
        self.last_valid = stamp
        self.retry = None
        self.store.phone(stamp, data)

    def _read(self):
        try:
            while not self.stop.is_set():
                # Only valid frames from the selected phone postpone retries.
                # A stream of malformed or unrelated packets cannot starve them.
                due = (
                    self.retry.deadline if self.retry else self.last_valid + STALE_AFTER
                )
                remaining = due - time.perf_counter()
                if remaining <= 0:
                    self._attempt()
                elif self.sock is None:
                    self.stop.wait(remaining)
                else:
                    self._receive()
        except (ValueError, OSError) as exc:
            if not self.stop.is_set():
                self.error = str(exc)
        finally:
            self._release()

    def close(self):
        self.stop.set()
        if self.worker is not None:
            self.worker.join(timeout=0.3)
        if self.worker is not None and self.worker.is_alive():
            listener = self.sock
            if listener is not None:
                listener.close()
            self.worker.join(timeout=0.3)
