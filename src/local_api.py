"""Loopback-only HTTP transport. Widget access is dispatched by the Qt controller."""

import ctypes as ct
import json
import os
import secrets
import socket
import threading
import time
from concurrent.futures import Future, TimeoutError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .gnm_mcp import HOST, OPERATIONS, PORT, TOKEN_FILE, method_for, validate


def process_vram():
    """Sum this PID's dedicated GPU memory on Windows, across adapters."""

    class Item(ct.Structure):
        _fields_ = [("name", ct.c_wchar_p), ("status", ct.c_ulong), ("value", ct.c_longlong)]

    query = ct.c_void_p()
    try:
        pdh = ct.WinDLL("pdh.dll")
        if pdh.PdhOpenQueryW(None, 0, ct.byref(query)):
            return None
        counter = ct.c_void_p()
        path = r"\GPU Process Memory(*)\Dedicated Usage"
        if pdh.PdhAddEnglishCounterW(query, path, 0, ct.byref(counter)) or pdh.PdhCollectQueryData(
            query
        ):
            return None
        size, count = ct.c_ulong(), ct.c_ulong()
        args = counter, 0x400, ct.byref(size), ct.byref(count)
        pdh.PdhGetFormattedCounterArrayW(*args, None)
        if not size.value:
            return None
        buf = ct.create_string_buffer(size.value)
        if pdh.PdhGetFormattedCounterArrayW(*args, buf):
            return None
        rows = ct.cast(buf, ct.POINTER(Item))
        prefix = f"pid_{os.getpid()}_"
        values = [
            rows[i].value
            for i in range(count.value)
            if rows[i].status in (0, 1) and rows[i].name.lower().startswith(prefix)
        ]
        return round(sum(values) / 1048576, 1) if values else None
    except (OSError, AttributeError):
        return None
    finally:
        if query.value:
            pdh.PdhCloseQuery(query)


class LocalAPI(ThreadingHTTPServer):
    allow_reuse_address = False

    def __init__(self, folder, dispatch, port=PORT):
        self.dispatch = dispatch
        self.slots = threading.BoundedSemaphore(8)
        self.active = True
        self.last_sample = 0
        self.vram = None
        self.sample_lock = threading.Lock()
        self.token = secrets.token_urlsafe(32)
        self.file = folder / TOKEN_FILE
        super().__init__((HOST, port), Handler)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            temp = self.file.with_suffix(".tmp")
            temp.write_text(self.token, encoding="ascii")
            temp.replace(self.file)
            threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True).start()
        except Exception:
            self.server_close()
            raise

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        request.settimeout(3)
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def memory(self):
        with self.sample_lock:
            if time.monotonic() - self.last_sample > 1:
                self.vram = process_vram()
                self.last_sample = time.monotonic()
            return self.vram

    def stop(self):
        self.active = False
        self.shutdown()
        try:
            self.file.unlink(missing_ok=True)
        except OSError:
            pass
        self.server_close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # No URLs, request data or credentials in the application logs.

    def reply(self, status, data):
        try:
            raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError):
            status, raw = 500, b'{"error":"Invalid tracking data"}'
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        try:
            self.reply(*self.process())
        except OSError:
            pass  # Client disconnected or timed out.

    do_POST = do_GET

    def process(self):
        api = self.server
        if self.headers.get_all("Host") != [f"{HOST}:{api.server_port}"] or "Origin" in self.headers:
            return 403, {"error": "Only local, non-browser requests are supported"}
        auth = self.headers.get_all("Authorization", [])
        if len(auth) != 1 or not secrets.compare_digest(
            auth[0].encode(), ("Bearer " + api.token).encode()
        ):
            return 401, {"error": "Invalid local API token"}
        key = self.path.removeprefix("/v1/")
        if not self.path.startswith("/v1/") or key not in OPERATIONS:
            return 404, {"error": "Unknown operation"}
        if self.command != method_for(key):
            return 405, {"error": "Wrong method"}
        lengths = self.headers.get_all("Content-Length", ["0"])
        if len(lengths) != 1 or "Transfer-Encoding" in self.headers:
            return 400, {"error": "Invalid request framing"}
        args = {}
        try:
            length = int(lengths[0])
            if not 0 <= length <= 16384:
                return 413, {"error": "Invalid body size"}
            if self.command == "POST":
                if self.headers.get_content_type() != "application/json":
                    return 415, {"error": "Expected application/json"}
                args = json.loads(self.rfile.read(length).decode("utf-8"))
            elif length:
                return 400, {"error": "Unexpected request body"}
            validate(args, OPERATIONS[key]["inputSchema"])
        except (ValueError, RecursionError):
            return 400, {"error": "Invalid JSON, fields or values"}
        if not api.active:
            return 503, {"error": "API disabled"}
        future = Future()
        api.dispatch((api, key, args, future))
        try:
            status, data = future.result(timeout=4)
        except TimeoutError:
            cancelled = future.cancel()
            return 503, {
                "error": "GUI busy, request cancelled" if cancelled else "Check status before retrying"
            }
        if key == "status" and status == 200:
            data["vram_mib"] = api.memory()
        return status, data
