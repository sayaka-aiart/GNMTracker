"""Local-only control, without a camera, GPU, or a running MCP client."""

import http.client
import json
import os
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QCheckBox, QDialog

from src import app, gnm_mcp
from src.control import GNM_NAMES, mcp_config
from src.outputs import Motion
from src.runtime import Preview, Source
from tools import package_windows


@pytest.fixture
def window(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app, "cameras", lambda: [Source("Test camera", "device-path", camera=True)])
    monkeypatch.setattr(app, "SAMPLES", ["demo-path"])
    monkeypatch.setattr(app.Session, "start", lambda self: None)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    w = app.Window(tmp_path / "GNMTracker")
    assert not w.control.server and not w.cfg.get("local_api")
    assert w.control.enable(0)
    monkeypatch.setattr(gnm_mcp, "PORT", w.control.server.server_port)
    try:
        yield w
    finally:
        if w.worker:
            w.worker.events.put(("done", None))
            w.poll()
        w.close()
        qt.processEvents()
        assert not (w.prefs.parent / gnm_mcp.TOKEN_FILE).exists()


def run_client(callback, *args):
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(callback, *args)
        while not future.done():
            QApplication.processEvents()
            time.sleep(0.002)
        return future.result()


def request(w, key, args=None, **headers):
    def send():
        port = w.control.server.server_port
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=6)
        try:
            auth = "Bearer " + w.control.server.token
            h = {"Authorization": auth, "Content-Type": "application/json", **headers}
            body = None if args is None else json.dumps(args)
            client.request("POST" if body else "GET", "/v1/" + key, body, h)
            res = client.getresponse()
            return res.status, json.loads(res.read())
        finally:
            client.close()

    return run_client(send)


def test_auth_and_input_validation(window):
    w = window
    assert request(w, "status", Authorization="")[0] == 401
    assert request(w, "status", Origin="https://example.org")[0] == 403
    assert request(w, "status", Host="example.org")[0] == 403
    assert request(w, "set_tracking")[0] == 405
    assert request(w, "invalid")[0] == 404
    assert request(w, "set_tracking", {"enabled": 1})[0] == 400
    assert request(w, "set_tracking", {"enabled": True, "path": "x"})[0] == 400
    assert request(w, "set_tuning", {"strength": 251})[0] == 400
    assert request(w, "set_input", {"source": -1})[0] == 400
    assert request(w, "set_input", {"source": 1000})[0] == 409
    assert request(w, "set_sending", {"enabled": True})[0] == 409
    assert request(w, "set_tuning", {"gains": {"jawOpen": 128, "unknown": 10}})[0] == 409
    assert request(w, "parameters")[1]["gains"]["jawOpen"] == 100
    assert request(w, "set_tuning", {"gains": {"jawOpen": -1}})[0] == 400
    assert w.worker is None and not hasattr(w, "preset")
    assert request(w, "expressions")[0] == 409
    assert "device-path" not in str(request(w, "sources"))
    assert request(w, "status")[1]["preset"] == "hybrid"
    assert "vram_mib" in request(w, "status")[1]


def test_hybrid_neutral_and_fixed_input(window):
    w = window
    assert not hasattr(w, "preset")
    assert w.profile is w.profiles["device-path|hybrid"]
    w.profile.geometry_neutral = [0.] * 83
    assert w.control.status()["lip_contact_enabled"]
    assert request(w, "set_input", {"preset": "edge"})[0] == 400
    assert "presets" not in w.control.operation("sources", {})
    assert w.profile is w.profiles["device-path|hybrid"]
    assert w.control.status()["lip_contact_enabled"]


def test_bridge_controls_desktop(window):
    w = window
    assert not hasattr(gnm_mcp, "PRESET_IDS")

    def call(name, **args):
        return run_client(gnm_mcp.call_api, name, args)

    assert call("status")["hybrid_correction"] and not call("status")["lip_contact_enabled"]
    call("set_mapper", mode="bundled", hybrid_correction=False)
    assert not call("status")["hybrid_correction"]
    assert request(w, "set_mapper", {"mode": "standard", "hybrid_correction": True})[0] == 409
    call("set_input", source=1, fps=30)
    assert w.source.currentIndex() == 1 and w.limit.currentIndex() == 1
    call("set_input", source=0)
    gains = {"jawOpen": 110, "GNMXRCheekSuckLeft": 30, GNM_NAMES[0]: 144}
    call("set_tuning", smooth=20, strength=118, gains=gains)
    assert w.smooth.value() == 20 and w.strength.value() == 118
    params = call("parameters")["gains"]
    assert len(params) == 157 and all(params[k] == v for k, v in gains.items())
    call("set_mapper", mode="bundled")
    assert w.mapper_override.bundled
    assert request(w, "set_mapper", {"mode": "personal"})[0] == 409
    assert w.mapper_override.bundled and w.cfg["use_saved_mapper"]
    assert call("status")["hybrid_correction"]
    call("set_mapper", mode="standard")
    assert w.mapper_override is None
    assert call("set_tracking", enabled=True)["tracking"] == "waiting"
    original = w.worker
    assert original.limit == 30
    call("set_tracking", enabled=True)
    assert w.worker is original
    assert request(w, "set_input", {"source": 1})[0] == 409
    assert request(w, "calibrate", {"kind": "neutral"})[0] == 409
    original.preview = Preview(
        np.zeros((8, 8, 3)), np.zeros((3, 2)), Motion.rest(), 60, 9, 0.1, None, 0, 33
    )
    w.poll()
    result = call("expressions")
    assert len(result["arkit"]) == 52 and "image" not in result and result["sequence"] == 33
    call("set_output", mode="ifacial")
    assert call("set_sending", enabled=True)["sending"] and w.send.isChecked()
    assert request(w, "set_output", {"mode": "vmc"})[0] == 409
    assert not call("set_sending", enabled=False)["sending"]
    assert request(w, "calibrate", {"kind": "eyes"})[0] == 409
    assert call("calibrate", kind="neutral")["calibration"]["pending"]
    assert request(w, "calibrate", {"kind": "neutral"})[0] == 409
    w.preview_time -= 3
    assert request(w, "expressions")[0] == 409
    assert call("set_tracking", enabled=False)["tracking"] == "stopping"
    assert original.stop.is_set()
    original.events.put(("done", None))
    w.poll()
    assert call("status")["tracking"] == "stopped"


def test_disabled_requests_cannot_run_later(window):
    control = window.control
    old = control.server
    control.stop()
    assert control.enable(0) and old.token != control.server.token
    job = Future()
    control.execute((old, "set_tracking", {"enabled": True}, job))
    assert job.result()[0] == 503
    job = Future()
    job.cancel()
    control.execute((control.server, "set_tracking", {"enabled": True}, job))
    assert window.worker is None


def test_settings_toggle_and_restart(window, monkeypatch):
    from src.control import Control

    w = window
    enable = Control.enable
    monkeypatch.setattr(Control, "enable", lambda self: enable(self, 0))
    monkeypatch.setattr(QDialog, "exec", lambda dialog: dialog.findChild(QCheckBox).click())
    w.control_button.click()
    assert not w.control.server and not json.loads(w.prefs.read_text(encoding="utf8"))["local_api"]
    w.control_button.click()
    assert w.control.server and "●" in w.control_button.text()
    token = w.control.server.token
    assert token not in w.prefs.read_text(encoding="utf8")
    w.close()
    again = app.Window(w.prefs.parent)
    try:
        assert again.control.server.token != token
        assert request(again, "status", Authorization="Bearer " + token)[0] == 401
        assert not again.worker and not again.send.isChecked()
    finally:
        again.close()


def test_busy_port_does_not_overwrite_token(window):
    from src.local_api import LocalAPI

    api = window.control.server
    with pytest.raises(OSError):
        LocalAPI(window.prefs.parent, None, api.server_port)
    assert api.file.read_text(encoding="ascii") == api.token


def test_stdio_protocol_offline(tmp_path):
    config = mcp_config()["mcpServers"]["gnm-tracker"]
    assert config["command"] == sys.executable
    messages = [
        {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call", "params": {"name": "gnm_status"}},
        {"id": 4, "method": "ping"},
    ]
    data = "".join(json.dumps({"jsonrpc": "2.0", **msg}) + "\n" for msg in messages)
    raw = subprocess.check_output(
        [config["command"], *config["args"]],
        cwd=tmp_path,
        env={**os.environ, "LOCALAPPDATA": str(tmp_path)},
        input=data.encode(),
        timeout=10,
    )
    hello, tools, error, ping = map(json.loads, raw.splitlines())
    assert hello["result"]["protocolVersion"] == "2025-11-25"
    assert len(tools["result"]["tools"]) == 11
    assert error["result"]["isError"] and ping["result"] == {}
    assert {"src/gnm_mcp.py", "src/control.py", "src/local_api.py"} <= set(package_windows.app_files())
