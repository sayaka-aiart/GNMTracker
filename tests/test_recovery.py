"""A short loss of the face, the network, VTS or the camera must not end the stream."""

import socket
import threading
import time
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src import runtime
from src.calibration import GAZE, Calibrator, Profile, release_factor
from src.direct_mapper import PUFF, MapperHold, MapperOverride
from src.exposure import Exposure, Setting
from src.outputs import INDEX, NAMES, Motion, Route
from src.resample import Output
from src.response import BLEND
from src.vts_direct import Direct
from tools.check_direct import fixture


def wait_for(predicate, timeout=4):
    end = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < end
        time.sleep(0.005)


# --- Mapper output while the face is lost


def override(*, trial=False):
    mask = np.array([trial or not name.startswith("eyeLook") for name in NAMES])
    mask[INDEX["browInnerUp"]] = False
    model = SimpleNamespace(
        approved=mask, trained=mask, predict=lambda x: None if x is None else x.copy()
    )
    return MapperOverride(model, trial)


@pytest.mark.parametrize("axes", [True, False])
@pytest.mark.parametrize("trial", [True, False])
def test_mapper_output_fades_with_the_standard_output(axes, trial):
    profile = Profile(iphone_axes=axes)
    selection = override(trial=trial)
    calibrator, hold = Calibrator(profile), MapperHold()
    raw = Motion(np.full(52, 0.2), np.arange(12.0))
    standard, _, _ = calibrator.step(raw, 0.0)
    standard = replace(standard, cheeks=np.array([0.2, 0.1]))
    shown = selection.apply(standard, np.linspace(0.3, 0.9, 52), profile)
    hold.keep(shown, selection, profile, 0.0)
    mask = selection.mask if axes else selection.native
    assert np.abs(shown.blend - standard.blend)[mask].max() > 0.3
    previous = shown.blend[mask]
    for frame in range(1, 60):
        now = frame / 60
        missing, _, _ = calibrator.step(None, now)
        out = hold.release(missing, now)
        factor = release_factor(now)
        np.testing.assert_allclose(out.blend[mask], shown.blend[mask] * factor)
        np.testing.assert_array_equal(out.blend[~mask], missing.blend[~mask])
        assert np.all(out.blend[mask] <= previous)
        previous = out.blend[mask]
        if factor:
            eyes = shown.pose[6:].copy() * factor
            if not trial:
                eyes = missing.pose[6:]
            np.testing.assert_allclose(out.pose[[6, 7, 9, 10]], eyes[[0, 1, 3, 4]])
            np.testing.assert_allclose(out.cheeks, shown.cheeks * factor)
        np.testing.assert_array_equal(out.pose[:6], missing.pose[:6])
    assert not out.blend.any() and hold.motion is None
    assert mask[PUFF] and mask[GAZE].any() == trial and BLEND[PUFF] == PUFF


def test_cleared_hold_returns_the_standard_output():
    hold = MapperHold()
    rest = Motion.rest()
    assert hold.release(rest, 1.0) is rest
    hold.keep(Motion(np.ones(52), np.zeros(12)), override(), Profile(), 1.0)
    hold.clear()
    assert hold.release(rest, 1.01) is rest


# --- UDP


class Flaky:
    """Fail for one address, as Windows does while a network is unreachable."""

    def __init__(self, sock):
        self.sock = sock
        self.broken = set()

    def sendto(self, data, address):
        if address[1] in self.broken:
            raise OSError(10051, "unreachable")
        return self.sock.sendto(data, address)

    def close(self):
        self.sock.close()


@pytest.mark.parametrize("interpolate", [False, True])
def test_udp_error_keeps_other_targets_and_recovers(interpolate):
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as first,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as second,
        closing(Output()) as out,
    ):
        for s in (first, second):
            s.bind(("127.0.0.1", 0))
            s.settimeout(1)
        flaky = out.sender.sock = Flaky(out.sender.sock)
        flaky.broken.add(first.getsockname()[1])
        out.set_routes([Route(*first.getsockname()), Route(*second.getsockname())], interpolate)
        for _ in range(6):
            out.push(Motion.rest(), time.perf_counter())
            time.sleep(1 / 60)
        assert second.recv(4096) == Motion.rest().packet()
        wait_for(lambda: out.sender.failure)
        assert str(first.getsockname()[1]) in out.sender.failure
        assert out.error is None
        flaky.broken.clear()
        out.push(Motion.rest(), time.perf_counter())
        assert first.recv(4096) == Motion.rest().packet()
        wait_for(lambda: not out.sender.failure)


def test_invalid_frame_is_still_an_error():
    with closing(Output()) as out:
        out.set_routes([Route("127.0.0.1", 50123)])
        bad = Motion.rest()
        bad.blend[0] = np.nan
        with pytest.raises(ValueError):
            out.push(bad, time.perf_counter())


# --- VTube Studio


@pytest.fixture
def direct(tmp_path, monkeypatch):
    monkeypatch.setattr(Direct, "RETRY", 0.02)
    link = Direct(tmp_path)
    yield link
    link.close()
    link.thread.join(3)
    assert not link.thread.is_alive()


def stream(link, until, timeout=6):
    end = time.monotonic() + timeout
    while not until():
        assert time.monotonic() < end, (link.status, link.error)
        link.push(Motion.rest(), True, False)
        time.sleep(0.005)


def test_vts_restart_reconnects_without_a_new_permission_prompt(direct):
    with fixture() as service:
        direct.start()
        stream(direct, lambda: direct.count > 2)
        assert service.prompts == 1
    # The server is gone and port 8001 refuses connections.
    refused = Mock(side_effect=ConnectionRefusedError)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("src.vts.socket.create_connection", refused)
        stream(direct, lambda: refused.call_count > 2)
        assert direct.reconnecting and direct.thread.is_alive() and not direct.error
        assert "再接続" in direct.status
    before = direct.count
    with fixture() as service:
        stream(direct, lambda: direct.count > before + 2)
        assert service.prompts == 0
        assert not direct.reconnecting and "送信中" in direct.status


def test_vts_revoked_permission_stops_instead_of_prompting(direct):
    with fixture() as service:
        direct.start()
        stream(direct, lambda: direct.count > 2)
    direct.token_file.unlink()
    with fixture() as service:
        stream(direct, lambda: not direct.thread.is_alive())
        assert "許可" in direct.error and service.prompts == 0


def test_vts_rejected_frame_still_stops(direct):
    with fixture() as service:
        direct.start()
        stream(direct, lambda: direct.count > 2)
        service.conflict = True
        direct.push(Motion.rest(), True, False)
        direct.thread.join(3)
        assert "InjectParameterData" in direct.error and not direct.thread.is_alive()


# --- Camera


SOURCE = runtime.Source("camera", "fake", (1920, 1080, 60), True, exposure=-6)


class Camera:
    def __init__(self, frames, error=None):
        self.frames = frames
        self.error = error
        self.released = False

    def read(self):
        if not self.frames:
            if self.error:
                raise self.error
            return False, None
        self.frames -= 1
        return True, np.zeros((2, 2, 3), np.uint8)

    def release(self):
        self.released = True


class Control:
    """A driver whose state outlives the handle. 'gone' rejects every access."""

    def __init__(self):
        self.now = Setting(-5, 1, 3)
        self.gone = False

    def property_io(self, name, setting=None):
        if self.gone:
            raise OSError("gone")
        if setting is None:
            return self.now
        self.now = Setting(setting.value, setting.flags, 3)

    def close(self):
        pass


def reader(monkeypatch, opened, control=None):
    """Hand out the given cameras in order. An exception stands for a failed open."""
    monkeypatch.setattr(runtime.Reader, "RETRY", 0.001)
    queue = iter(opened)

    def open_capture(src):
        item = next(queue)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(runtime, "open_capture", open_capture)
    control = control or Control()
    monkeypatch.setattr(runtime, "Exposure", lambda path: Exposure(path, lambda p: control))
    return runtime.Reader(SOURCE, threading.Event())


@pytest.mark.parametrize("error", [None, OSError("unplugged")])
def test_camera_reopens_after_a_read_failure(monkeypatch, error):
    first, second = Camera(3, error), Camera(2)
    r = reader(monkeypatch, [first, RuntimeError("absent"), OSError("busy"), second])
    seen = []

    def finish(cap):
        # Stop inside the second camera's failure, like the user pressing stop.
        r.stop.set()
        seen.append((r.count, r.latest[3], r.reconnecting))
        second.released = True

    second.release = lambda: finish(second)
    r.run()
    assert first.released and second.released and not r.error
    assert seen == [(5, 1, False)]  # five frames, and a new lap drops the old region


def test_camera_gives_up_after_the_limit(monkeypatch):
    monkeypatch.setattr(runtime.Reader, "RECONNECT_SECONDS", 0.05)
    first = Camera(1)
    r = reader(monkeypatch, [first] + [RuntimeError("absent")] * 5000)
    started = time.monotonic()
    r.run()
    assert "接続が切れました" in r.error and r.stop.is_set() and first.released
    assert time.monotonic() - started < 3


def test_camera_that_opens_but_never_delivers_also_gives_up(monkeypatch):
    monkeypatch.setattr(runtime.Reader, "RECONNECT_SECONDS", 0.05)
    cameras = [Camera(1)] + [Camera(0) for _ in range(5000)]
    r = reader(monkeypatch, cameras)
    r.run()
    assert "接続が切れました" in r.error
    assert all(c.released for c in cameras[: 1 + 1])


def test_first_open_failure_and_diagnostics_do_not_retry(monkeypatch):
    r = reader(monkeypatch, [RuntimeError("absent")])
    r.run()
    assert r.error == "absent" and not r.reconnecting
    r = reader(monkeypatch, [Camera(2)])
    r.max_seconds = 60
    r.run()
    assert "フレームを取得できません" in r.error and not r.reconnecting


def test_original_exposure_survives_an_unplug(monkeypatch):
    control = Control()
    first, second = Camera(1), Camera(1)
    r = reader(monkeypatch, [first, second], control)
    read = first.read

    def unplug():
        ok, frame = read()
        control.gone = not ok  # The restore fails, so our fixed value stays.
        return ok, frame

    first.read = unplug
    opened = runtime.open_capture

    def replug(src):
        control.gone = False
        return opened(src)

    monkeypatch.setattr(runtime, "open_capture", replug)
    second.release = r.stop.set
    r.run()
    assert not r.error and r.count == 2
    assert (control.now.value, control.now.flags) == (-5, 1)


# --- What the window reports


@pytest.fixture
def window(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QWidget

    from src import app

    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app, "cameras", list)
    monkeypatch.setattr(app, "Viewfinder", QWidget)
    w = app.Window(tmp_path)
    w.worker = SimpleNamespace(
        events=runtime.queue.SimpleQueue(),
        commands=runtime.queue.SimpleQueue(),
        preview=None,
        stop=threading.Event(),
    )
    yield w
    w.worker = None
    w.close()
    qt.processEvents()


def preview(**changes):
    values = {
        "image": np.zeros((2, 2, 3), np.uint8),
        "points": np.zeros((729, 2)),
        "motion": Motion.rest(),
        "fps": 60.0,
        "ms": 16.0,
        "error": 1.0,
        "progress": None,
        "sent": 1,
        "sequence": 1,
    }
    return runtime.Preview(**(values | changes))


@pytest.mark.parametrize(
    "started,expected", [(False, "開始できませんでした。"), (True, "トラッキングが止まりました。")]
)
def test_error_text_tells_a_failed_start_from_a_later_stop(window, started, expected):
    if started:
        window.worker.preview = preview()
        window.poll()
        window.worker.preview = None
    window.worker.events.put(("error", "理由"))
    window.worker.events.put(("done", None))
    window.poll()
    assert window.notice.text() == expected + "理由"


def test_tracking_warning_requires_sustained_slow_tracking(window, monkeypatch):
    from src import app

    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(app, "time", clock)
    window.limit.setCurrentIndex(0)

    def tick(at, **changes):
        nonlocal now
        now = at
        window.worker.preview = preview(**({"fps": 13.4, "input_fps": 60.0} | changes))
        window.poll()
        return not window.rate_warning.isHidden()

    now = 0
    assert not tick(0)
    assert not tick(2.9)
    assert not tick(3, fps=48)
    assert not tick(4)
    assert tick(7)
    assert "GPU" in window.rate_warning.text()
    assert tick(8, fps=48)
    assert not tick(9, fps=55)
    assert not tick(10)
    assert not tick(13, points=None, error=None)
    assert not tick(14)
    assert tick(17)
    window.reset_monitor()
    assert window.rate_warning.isHidden()
    assert not tick(20)


@pytest.mark.parametrize("limit,input_fps,fps", [
    (0, 30, 30), (1, 60, 30), (2, 60, 20), (0, 0, 13.4), (0, 60, 0),
])
def test_tracking_warning_respects_input_and_cap(window, limit, input_fps, fps):
    window.limit.setCurrentIndex(limit)
    for now in (1, 5):
        window.preview_time = now
        window.update_rate_warning(preview(input_fps=input_fps, fps=fps))
    assert window.rate_warning.isHidden()


def test_output_trouble_is_shown_until_it_recovers(window):
    window.mode.setCurrentIndex(0)
    window.send.setChecked(True)
    window.worker.preview = preview(output_failure="192.0.2.1:49983")
    window.poll()
    assert "再試行中" in window.net.text() and "192.0.2.1" in window.net.toolTip()
    window.worker.preview = preview(ticks=3, output_fps=60.0)
    window.poll()
    assert "60.0 fps" in window.net.text() and "192.0.2.1" not in window.net.toolTip()
    window.direct = SimpleNamespace(
        error="", status="VTS 再接続中", count=4, reconnecting=True, close=lambda: None
    )
    window.worker.preview = preview()
    window.poll()
    assert "再接続中" in window.net.text() and window.send.isChecked()
