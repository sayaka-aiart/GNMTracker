"""Exercise the desktop's real WebSocket client against an isolated loopback VTS fixture."""

import json
import socket
import threading
import time
from contextlib import contextmanager
from unittest.mock import patch

from websockets.sync.server import serve

from src import geometry
from src.openxr import PARAMS as XR_PARAMS
from src.vts import lower_bound
from src.vts_direct import CUSTOM, IDENTITY, Orientation


DEFAULTS = {
    "FaceAngleX": (-30, 30),
    "FaceAngleY": (-30, 30),
    "FaceAngleZ": (-90, 90),
    "FacePositionX": (-10, 10),
    "MouthOpen": (0, 1),
    "CheekPuff": (0, 1),
    "EyeOpenLeft": (0, 1),
    "EyeOpenRight": (0, 1),
    "EyeLeftX": (-1, 1),
    "EyeRightX": (-1, 1),
    "EyeLeftY": (-1, 1),
    "EyeRightY": (-1, 1),
}


class Fixture:
    def __init__(self):
        self.received = []
        self.created = set()
        self.prompts = 0
        self.deny = False
        self.conflict = False
        self.pause = threading.Event()
        self.pause.set()

    def handle(self, ws):
        for raw in ws:
            msg = json.loads(raw)
            assert (
                msg["apiName"] == "VTubeStudioPublicAPI" and msg["apiVersion"] == "1.0"
            )
            kind = msg["messageType"].removesuffix("Request")
            data = msg["data"]
            resp = kind + "Response"
            result = {}
            if kind == "AuthenticationToken":
                assert data == IDENTITY
                self.prompts += 1
                if self.deny:
                    resp, result = "APIError", {"errorID": 50}
                else:
                    result = {"authenticationToken": "local-fixture-only"}
            elif kind == "Authentication":
                result = {
                    "authenticated": data
                    == {**IDENTITY, "authenticationToken": "local-fixture-only"}
                }
            elif kind == "InputParameterList":
                result = {
                    "defaultParameters": [
                        {"name": n, "min": low, "max": high}
                        for n, (low, high) in DEFAULTS.items()
                    ],
                    "customParameters": [
                        {
                            "name": n,
                            "min": lower_bound(n),
                            "max": 1,
                            "addedBy": IDENTITY["pluginName"],
                        }
                        for n in self.created
                    ],
                }
            elif kind == "ParameterCreation":
                assert (
                    data["parameterName"]
                    in CUSTOM.keys() | set(XR_PARAMS) | geometry.BY_PARAM.keys()
                )
                assert data["min"] == lower_bound(data["parameterName"])
                self.created.add(data["parameterName"])
                assert len(self.created) <= 100
            elif kind == "InjectParameterData":
                assert data["mode"] == "set"
                self.received.append(data)
                self.pause.wait(2)
                if self.conflict:
                    resp, result = "APIError", {"errorID": 450}
            else:
                raise AssertionError(kind)
            ws.send(
                json.dumps(
                    {"requestID": msg["requestID"], "messageType": resp, "data": result}
                )
            )
            if resp == "APIError":
                return


@contextmanager
def fixture():
    service = Fixture()
    with serve(service.handle, "127.0.0.1", 0, compression=None) as server:
        address = server.socket.getsockname()
        create = socket.create_connection

        def isolated(target, **kwargs):
            assert target == ("127.0.0.1", 8001)
            return create(address, **kwargs)

        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch("src.vts.socket.create_connection", isolated):
                yield service
        finally:
            service.pause.set()
            server.shutdown()
            thread.join(2)


def check_midpoint():
    """Check 30 -> 60 fps independently of how fast the GPU tracks a demo."""
    from src.outputs import INDEX, Motion
    from src.resample import PERIOD, Timeline

    a, b = Motion.rest(), Motion.rest()
    channel = INDEX["jawOpen"]
    a.blend[channel], b.blend[channel] = 0, 1
    timeline = Timeline()
    timeline.add(0, a)
    timeline.add(2 * PERIOD, b)
    midpoint, blended = timeline.sample(PERIOD)
    assert blended and midpoint.blend[channel] == 0.5
    _, extrapolated = timeline.sample(3 * PERIOD)
    assert not extrapolated


def check(app, w, screenshot=None, *, setup=False):
    def until(test, timeout=6):
        end = time.monotonic() + timeout
        while not test():
            app.processEvents()
            time.sleep(0.007)
            assert time.monotonic() < end, (
                w.notice.text(),
                w.route_text.text(),
                w.net.text(),
                w.error,
            )

    def check_stream(link, minimum, timeout=6):
        # Slow adapters can deliver valid poses too late to interpolate. During
        # setup require new tracked frames and acknowledged packets instead.
        # The developer integration check still requires real blended packets.
        start = w.last.sequence
        until(lambda: link.count >= minimum and w.last.sequence != start
              and w.last.points is not None and (setup or link.blended > 0), timeout)

    check_midpoint()
    with fixture() as service:
        assert not w.send.isChecked() and not w.current().camera
        w.mode.setCurrentIndex(w.mode.findData("direct"))
        assert w.routes() == [] and not w.edit.isEnabled()
        w.interpolate.setChecked(True)
        w.send.click()
        first = w.direct
        assert not w.mode.isEnabled()
        check_stream(first, 40)
        until(lambda: "VTS" in w.net.text())
        default_inputs = CUSTOM.keys() | {"GNM" + key for key in geometry.BROW_KEYS}
        assert service.created == default_inputs and service.prompts == 1
        initial = {p["id"] for p in service.received[-1]["parameterValues"]}
        assert initial == first.available_inputs == default_inputs | DEFAULTS.keys()
        assert b"local-fixture-only" not in first.token_file.read_bytes()
        assert any(p["faceFound"] for p in service.received)
        assert all(
            len(p["parameterValues"]) == len(initial) for p in service.received
        )
        assert w.direct_basis == "preview"
        for mirrored in (False, True, False, True):
            start = first.count
            w.mirror.setChecked(mirrored)
            until(lambda: first.count >= start + 3)
            assert w.view.mirror == mirrored and w.direct is first
            assert first.orientation == Orientation(mirror=mirrored != w.profile.iphone_axes)
            assert service.prompts == 1 and first.available_inputs == initial
        if screenshot:
            assert w.grab().save(str(screenshot))
        w.send.click()
        until(lambda: not first.thread.is_alive())
        assert first.available_inputs is None
        assert w.mode.isEnabled() and not w.send.isChecked()
        count = len(service.received)
        seq = w.last.sequence
        until(lambda: w.last.sequence > seq + 1)
        assert len(service.received) == count
        w.openxr.setChecked(True)
        w.send.click()
        extended = w.direct
        assert not w.openxr.isEnabled()
        check_stream(extended, 8)
        assert service.created == default_inputs | set(XR_PARAMS)
        payload = {p["id"]: p["value"] for p in service.received[-1]["parameterValues"]}
        assert all(0 <= payload[n] <= 1 for n in XR_PARAMS)
        if screenshot:
            assert w.grab().save(str(screenshot.with_name("vts-openxr.png")))
        w.send.click()
        until(lambda: not extended.thread.is_alive())
        for selection in (geometry.PRIMARY, geometry.STANDARD):
            w.geometry_keys = tuple(geometry.KEYS[i] for i in selection)
            w.geo.setChecked(True)
            w.send.click()
            full = w.direct
            check_stream(full, 5, 10)
            assert service.created == default_inputs | set(XR_PARAMS) | {
                geometry.CHANNELS[i].param for i in selection
            }
            packet = {
                p["id"]: p["value"] for p in service.received[-1]["parameterValues"]
            }
            assert all(lower_bound(n) <= packet[n] <= 1 for n in service.created)
            assert service.prompts == 1
            w.send.click()
            until(lambda link=full: not link.thread.is_alive())
        assert len(service.created) == 100
        w.geo.setChecked(False)
        w.openxr.setChecked(False)
        w.interpolate.setChecked(False)
        w.send.click()
        second = w.direct
        until(lambda: second.count >= 2)
        assert not any(
            p["id"] in XR_PARAMS for p in service.received[-1]["parameterValues"]
        )
        assert service.prompts == 1
        service.conflict = True
        until(lambda: not w.send.isChecked())
        assert w.worker and w.mode.isEnabled() and "VBridger" in w.notice.text()
        w.mode.setCurrentIndex(0)
        assert w.routes()[0].expressive
        w.mode.setCurrentIndex(1)
        assert w.edit.isEnabled() and w.routes()
        return {
            "mock": True,
            "acknowledged": first.count,
            "interpolated": first.blended,
            "synthetic_midpoint": True,
            "live_preview_flip": True,
            "openxr_inputs": len(XR_PARAMS),
            "geometry_inputs": len(geometry.STANDARD),
            "custom_total": len(service.created),
            "permissions": service.prompts,
            "token_reuse": True,
            "conflict_recovered": True,
            "udp_selectable": True,
        }
