"""Use only loopback addresses and private test ports."""

import errno
import os
import socket
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src import iphone
from src.comparison import Capture, Comparison
from src.iphone import START, PhoneReceiver, Retry
from src.mapper_data import save_training
from src.outputs import INDEX, Motion
from src.udp_owner import port_owner


def wait_for(check, timeout=2):
    until = time.perf_counter() + timeout
    while not check():
        assert time.perf_counter() < until
        time.sleep(0.005)


@pytest.fixture
def phone():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer:
        peer.bind(("127.0.0.2", 0))
        peer.settimeout(2)
        yield peer


@pytest.fixture
def receiver(monkeypatch):
    monkeypatch.setattr(iphone, "RETRY_DELAYS", (0.12, 0.25, 0.5))
    monkeypatch.setattr(iphone, "STALE_AFTER", 0.32)
    rx = PhoneReceiver(Capture())
    yield rx
    rx.close()
    assert not rx.worker or not rx.worker.is_alive()
    assert rx.sock is None


def dial(rx, phone, port=0):
    host, remote = phone.getsockname()
    rx.connect(host, remote_port=remote, local_port=port)


def test_schedule_backs_off_and_is_bounded(monkeypatch):
    rx = PhoneReceiver(Capture())
    monkeypatch.setattr(iphone, "time", SimpleNamespace(perf_counter=lambda: 10))
    for i, delay in enumerate((0.5, 1, 2, 4, 5, 5, 5), 1):
        rx._schedule()
        assert rx.retry == Retry(i, 10 + delay)
    rx._schedule("busy")
    rx._schedule()
    assert rx.retry == Retry(1, 10.5)


def test_current_fps_restarts_after_outage_without_changing_the_capture():
    store = Capture()
    for t in [0.01, 0.02, 1.0, 1.0 + 1 / 60]:
        store.phone(t, iphone.parse_packet(b"jawOpen-30|"))
    assert store.read(0, 1.06).phone.fps(1.06) == 0
    for i in range(2, 21):
        store.phone(1.0 + i / 60, iphone.parse_packet(b"jawOpen-20|"))
    rec = store.read(0, 1.4)
    assert rec.phone.fps(1.4) == pytest.approx(60)
    assert len(rec.phone.t) == 23
    assert np.isnan(rec.phone.sample(np.array([0.5]))).all()


def test_lost_start_invalid_packets_and_uninterrupted_stream(phone, receiver):
    dial(receiver, phone)
    dest = receiver.sock.getsockname()
    assert phone.recv(4096) == START
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as stranger:
        stranger.bind(("127.0.0.3", 0))
        stranger.sendto(b"jawOpen-77|", dest)
        phone.sendto(b"not a frame", dest)
    assert phone.recv(4096) == START
    assert receiver.invalid == 1 and not receiver.store.iphone
    assert receiver.sock.getsockname() == dest
    # Stay healthy for longer than both the initial retry and the idle timeout.
    for _ in range(12):
        phone.sendto(b"jawOpen&43|", dest)
        time.sleep(0.04)
    wait_for(lambda: len(receiver.store.iphone) == 12)
    assert receiver.retry is None and receiver.recoveries == 0
    with pytest.raises(TimeoutError):
        phone.settimeout(0.03)
        phone.recv(4096)
    assert all(s.values[INDEX["jawOpen"]] == 43 for s in receiver.store.iphone)


def test_idle_reconnect_keeps_record_and_excludes_outage_from_training(
    phone, receiver, tmp_path
):
    dial(receiver, phone)
    dest = receiver.sock.getsockname()
    store = receiver.store
    store.training = True
    assert phone.recv(4096) == START
    phone.sendto(b"jawOpen-18|", dest)
    wait_for(lambda: len(store.iphone) == 1)
    # The simulated phone ignores the first recovery request too.
    assert phone.recv(4096) == START
    assert phone.recv(4096) == START
    phone.sendto(b"jawOpen-82|", dest)
    wait_for(lambda: len(store.iphone) == 2)
    assert receiver.recoveries == 1 and receiver.retry is None
    assert receiver.store is store and store.training
    first, last = [s.stamp for s in store.iphone]
    middle = (first + last) / 2
    for i, stamp in enumerate((first, middle, last)):
        store.web(stamp, stamp, i, Motion.rest(), True, expression=np.full(383, i))
    pair = Comparison(store.read(first, last), 0)
    assert np.isnan(pair.phone[1]).all()
    report = save_training(tmp_path, pair)
    assert report["pairs"] == 2
    with np.load(tmp_path / report["file"]) as saved:
        np.testing.assert_array_equal(saved["frame"], [0, 2])
        np.testing.assert_allclose(saved["arkit"][:, INDEX["jawOpen"]], [0.18, 0.82])


def test_busy_port_no_requests_until_release_then_rebind(phone, receiver):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as other:
        other.bind(("127.0.0.1", 0))
        addr, port = other.getsockname()
        dial(receiver, phone, port)
        assert receiver.retry.issue == "busy"
        assert receiver.sock is None
        if sys.platform == "win32":
            assert f"PID {os.getpid()}" in receiver.retry.owner
            assert (
                os.path.basename(sys.executable).lower() in receiver.retry.owner.lower()
            )
            assert not port_owner("127.0.0.2", port)
        phone.settimeout(0.16)
        with pytest.raises(TimeoutError):
            phone.recv(4096)
    phone.settimeout(2)
    assert phone.recv(4096) == START
    phone.sendto(b"jawOpen-12|", (addr, port))
    wait_for(lambda: len(receiver.store.iphone) == 1)
    assert receiver.error == "" and receiver.retry is None
    receiver.close()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind((addr, port))


def test_cancel_while_port_busy_never_sends_after_release(phone, receiver, monkeypatch):
    monkeypatch.setattr(iphone, "RETRY_DELAYS", (5,))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as other:
        other.bind(("127.0.0.1", 0))
        dial(receiver, phone, other.getsockname()[1])
        assert receiver.retry.issue == "busy"
        receiver.close()
        assert not receiver.worker.is_alive()
    phone.settimeout(0.1)
    with pytest.raises(TimeoutError):
        phone.recv(4096)


def test_transient_network_error_then_lost_listener(phone, receiver, monkeypatch):
    original = receiver._bind
    calls = 0

    def bind():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError(errno.ENETUNREACH, "network unavailable")
        return original()

    monkeypatch.setattr(receiver, "_bind", bind)
    dial(receiver, phone)
    assert receiver.retry.issue == "network" and not receiver.error
    assert phone.recv(4096) == START
    first = receiver.sock
    phone.sendto(b"jawOpen-12|", first.getsockname())
    wait_for(lambda: len(receiver.store.iphone) == 1)
    first.close()
    assert phone.recv(4096) == START
    assert receiver.sock is not first
    phone.sendto(b"jawOpen-80|", receiver.sock.getsockname())
    wait_for(lambda: len(receiver.store.iphone) == 2)
    assert receiver.recoveries == 1 and not receiver.error


def test_cancel_during_response_wait_stops_retries(phone, receiver):
    dial(receiver, phone)
    assert phone.recv(4096) == START
    receiver.close()
    phone.settimeout(0.35)
    with pytest.raises(TimeoutError):
        phone.recv(4096)


def test_comparison_shows_conflict_loss_and_recovery_without_ending_take(monkeypatch):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QWidget

    from src import compare_ui

    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    parent.tick = QTimer(parent)
    parent.worker = None
    parent.command = Mock()
    clock = Mock(return_value=2.0)
    monkeypatch.setattr(compare_ui, "time", SimpleNamespace(perf_counter=clock))
    dialog = compare_ui.CompareDialog(parent)
    rx = dialog.receiver = PhoneReceiver(dialog.store)
    rx.retry = Retry(1, 2.5, "busy", "Other.exe (PID 42)")
    dialog.refresh()
    assert "Other.exe" in dialog.status.text() and "PID 42" in dialog.status.text()
    assert not dialog.record_btn.isEnabled() and dialog.connect_btn.text() == "中止"
    rx.retry = Retry(1, 2.5, "denied")
    dialog.refresh()
    assert "受信権限" in dialog.status.text()
    rx.retry = Retry(1, 2.5)
    rx.invalid = 1
    rx.last_invalid = 1.98
    dialog.refresh()
    assert "読み取れません" in dialog.status.text()
    rx.retry = None
    rx.last_valid = 1.99
    dialog.store.phone(1.99, iphone.parse_packet(b"jawOpen-8|"))
    dialog.refresh()
    dialog.record_btn.click()
    assert dialog.started == 2.0
    dialog.store.phone(2.1, iphone.parse_packet(b"jawOpen-9|"))
    clock.return_value = 4.0
    rx.retry = Retry(1, 4.5)
    dialog.refresh()
    assert "再接続中" in dialog.phone_status.text()
    assert dialog.record_btn.isEnabled() and dialog.started == 2.0
    rx.recoveries = 1
    rx.retry = None
    rx.last_valid = 4.0
    dialog.store.phone(4.0, iphone.parse_packet(b"jawOpen-21|"))
    dialog.refresh()
    assert "自動復帰 1 回" in dialog.status.text()
    dialog.record_btn.click()
    assert list(dialog.frozen.phone.t) == [2.1, 4.0]
    assert "欠損区間" in dialog.note.text()
    dialog.disconnect_phone()
    assert dialog.export.isEnabled()
    dialog.reject()
    parent.close()
    app.processEvents()
