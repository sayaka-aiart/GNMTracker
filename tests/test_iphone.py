import csv
import json
import socket
import time

import numpy as np
import pytest

from src.comparison import Capture, Comparison, estimate_delay, save_comparison
from src.iphone import FIELDS, START, PhoneReceiver, parse_packet
from src.outputs import INDEX, Motion


@pytest.mark.parametrize("v2", [False, True])
def test_roundtrip_with_native_names_and_signed_pose(v2):
    m = Motion(np.arange(52) / 100, np.arange(-6, 6, dtype=float))
    packet = m.packet(v2)
    values = parse_packet(b"|".join(reversed(packet.split(b"|"))))
    assert list(values) == list(range(52)) + list(range(-6, 6))
    assert len(FIELDS) == 64
    assert values[INDEX["jawRight"]] == 100 * m.blend[INDEX["jawRight"]]
    assert values[INDEX["eyeBlinkLeft"]] == 100 * m.blend[INDEX["eyeBlinkLeft"]]


def test_partial_frame_and_unknowns_are_not_zeros():
    x = parse_packet(
        b"mouthSmile_R-7(eyeLookIn_L&13)|?jawOpen-5|junk|eyeBlinkLeft&12|cheekPuff-101|=head#1#-2#3#4#5#6|leftEye#0,0,nan|"
    )
    assert x[INDEX["mouthSmileRight"]] == 7 and x[INDEX["eyeLookInLeft"]] == 13
    assert x[INDEX["eyeBlinkLeft"]] == 12 and x[INDEX["jawOpen"]] == 5
    assert np.isnan(x[INDEX["cheekPuff"]]) and np.isnan(x[INDEX["mouthSmileLeft"]])
    assert list(x[52:58]) == [1, -2, 3, 4, 5, 6] and np.isnan(x[61:]).all()
    for p in (b"", b"junk", b"jawOpen-nan", b"=head#0,1,2", b"jawOpen-100|" * 900, bytes([255])):
        assert parse_packet(p) is None


def test_actual_udp_request_filter_and_rebind():
    cap = Capture()
    r = PhoneReceiver(cap)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as fake:
        fake.bind(("127.0.0.2", 0))
        fake.settimeout(1)
        try:
            r.connect("127.0.0.2", remote_port=fake.getsockname()[1], local_port=0)
            local = r.sock.getsockname()
            assert fake.recvfrom(4096)[0] == START
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as other:
                other.sendto(b"jawOpen-99|", local)
            fake.sendto(b"noise", local)
            fake.sendto(b"jawOpen-17|", local)
            deadline = time.perf_counter() + 1
            while not cap.iphone and time.perf_counter() < deadline:
                time.sleep(0.01)
        finally:
            r.close()
    assert not r.worker.is_alive()
    assert len(cap.iphone) == 1 and r.invalid == 1
    assert cap.iphone[0].values[INDEX["jawOpen"]] == 17
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as free:
        free.bind(local)


@pytest.mark.parametrize(
    "host", ["", "bad.example", "255.255.255.255", "0.0.0.0", "239.0.0.1", "127.0.0.1"]
)
def test_refuse_invalid_or_self(host):
    with pytest.raises(ValueError):
        PhoneReceiver(Capture()).connect(host)


def signals(t):
    return np.array(
        [
            sum(np.exp(-(((t - p) / width) ** 2)) for p in peaks)
            for width, peaks in (
                (0.16, [0.43, 1.7, 2.08, 3.45, 5.32, 6.48, 7.6]),
                (0.066, [0.83, 1.06, 2.62, 4.75, 6.52]),
            )
        ]
    )


def fake_pair(shift=0, rate=30):
    capture = Capture()
    idx = [INDEX[k] for k in ("jawOpen", "eyeBlinkLeft")]
    rng = np.random.default_rng(93)
    for i in range(rate * 8):
        stamp = i / rate
        m = Motion.rest()
        m.blend[idx] = 0.68 * signals(stamp) + 0.04
        m.pose[0] = 17
        captured = stamp + shift - 0.035
        capture.web(
            stamp + shift + rng.uniform(-0.004, 0.004), captured, i, m, not (2.78 < stamp < 2.96)
        )
    for i in range(60 * 8):
        stamp = i / 60
        if 5.77 < stamp < 6.05 or rng.random() < 0.04:
            continue
        values = np.zeros(64)
        values[idx] = np.rint(100 * signals(stamp))
        values[52] = 24
        capture.phone(stamp + rng.uniform(-0.004, 0.004), values)
    return capture.read(0, 8)


@pytest.mark.parametrize(
    "shift,rate", [(0.08, 30), (-0.13, 60), (0.034, 60), (0.28, 30), (-0.31, 30), (0, 30)]
)
def test_relative_delay_both_directions_even_with_dropout(shift, rate):
    clip = fake_pair(shift, rate)
    estimate = estimate_delay(clip)
    assert abs(shift * 1000 - estimate.lag) <= 10
    c = Comparison(clip, estimate.lag, True)
    assert c.corr[INDEX["jawOpen"]] > 0.98
    assert c.mae[52] == 0 and np.isnan(c.corr[52])
    assert Comparison(clip, 0).mae[52] == pytest.approx(7)
    if abs(shift) > 0.05:
        assert c.mae[INDEX["eyeBlinkLeft"]] < Comparison(clip, 0).mae[INDEX["eyeBlinkLeft"]]


def test_refuse_static_short_and_ambiguous_recordings():
    cap = Capture()
    for phase in ("short", "flat", "periodic"):
        for i in range(140 if phase != "short" else 40):
            t = i / 30
            a = Motion.rest()
            if phase == "periodic":
                a.blend[INDEX["jawOpen"]] = 0.5 + 0.4 * np.sin(2 * np.pi * t / 0.4)
            cap.web(t, t - 0.02, i, a, True)
            cap.phone(t, parse_packet(a.packet()))
        with pytest.raises(ValueError):
            estimate_delay(cap.read(0, 5))
        cap = Capture()


def test_angles_and_missing_intervals():
    cap = Capture()
    for i, t in enumerate([0.0, 0.02, 0.04, 0.1, 0.3]):
        m = Motion.rest()
        m.pose[0] = -179
        cap.web(t, t - 0.01, i, m, i != 2)
    for t, rot in [(0, 179), (0.04, -179), (0.3, -179)]:
        a = Motion.rest()
        a.pose[0] = rot
        cap.phone(t, parse_packet(a.packet()))
    c = Comparison(cap.read(0, 0.31), 0)
    assert c.delta[0, 52] == 2 and abs(c.phone[1, 52]) == 180
    assert np.isnan(c.delta[2:4]).all()
    assert c.count[52] == 3 and c.mae[52] == pytest.approx(1)
    assert Comparison(cap.read(0.101, 0.25), 0).count.sum() == 0


def test_export_preserves_raw_values_and_relative_time(tmp_path):
    clip = fake_pair(0.08)
    est = estimate_delay(clip)
    c = Comparison(clip, est.lag, True)
    path = save_comparison(tmp_path, c, est)
    meta = json.loads((path / "comparison.json").read_text())
    assert meta["lag_ms"] == 80 and meta["pose_relative_to_first_pair"]

    def rows(key):
        with (path / (key + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    assert len(rows("summary")) == 64
    assert rows("webcam")[0]["headX"] == "17.0"
    assert rows("iphone")[0]["headX"] == "24.0"
    aligned = rows("aligned")
    assert len(aligned) == len(clip.web.t)
    assert any(a["headX_diff"] == "" for a in aligned)
    assert any(a["headX_diff"] == "0.0" for a in aligned)
    assert float(aligned[2]["web_ready_ms"]) - float(
        aligned[2]["iphone_target_ms"]
    ) == pytest.approx(80)


def test_phone_only_auto_finish_and_disconnect(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QWidget

    from src import compare_ui

    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    parent.tick = QTimer(parent)
    parent.tick.setInterval(32)
    parent.worker = None
    parent.command = Mock()
    clock = Mock(return_value=15.0)
    monkeypatch.setattr(compare_ui, "time", SimpleNamespace(perf_counter=clock))
    d = compare_ui.CompareDialog(parent)
    d.receiver = Mock(
        error="", invalid=0, local="127.0.0.1", last_invalid=None, retry=None, recoveries=0
    )
    d.connected_at = 14.0
    d.duration.setCurrentIndex(0)
    d.refresh()
    assert not d.record_btn.isEnabled()
    d.store.phone(14.99, parse_packet(b"jawOpen-15|"))
    d.refresh()
    assert d.record_btn.isEnabled()
    d.record_btn.click()
    assert d.started == 15 and parent.tick.interval() == 66
    for t in (15.1, 21, 29.99, 30.1):
        d.store.phone(t, parse_packet(b"jawOpen-18|"))
    clock.return_value = 30.2
    d.refresh()
    assert d.frozen and d.export.isEnabled() and d.estimate is None
    assert list(d.frozen.phone.t) == [15.1, 21, 29.99]
    assert parent.tick.interval() == 32
    assert not d.result.count.any()
    d.disconnect_phone()
    assert d.export.isEnabled() and not d.connected
    d.reject()
    parent.close()
    app.processEvents()
