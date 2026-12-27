"""A localhost-only, delayed UDP echo for the comparison screen and CSV integration test."""

import csv
import json
import queue
import socket
import threading
import time
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog

from src.compare_ui import CompareDialog
from src.iphone import START, PhoneReceiver


class PhoneCheck:
    def __init__(self, window, folder, scenario):
        self.folder, self.scenario = folder, scenario
        self.preview_interval = window.tick.interval()
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.2", 0))
        self.socket.settimeout(1)
        self.queue = queue.Queue()
        window.comparison = CompareDialog(window)
        d = self.dialog = window.comparison
        d.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.compare_button.click()
        d.ip.setText("127.0.0.2")
        dial = PhoneReceiver.connect
        with patch.object(
            PhoneReceiver,
            "connect",
            lambda receiver, ip: dial(
                receiver, ip, remote_port=self.socket.getsockname()[1], local_port=0
            ),
        ):
            d.connect_btn.click()
        assert d.connected, d.status.text()
        assert self.socket.recvfrom(4096)[0] == START
        self.destination = d.receiver.sock.getsockname()
        d.duration.setCurrentIndex(2)
        self.thread = threading.Thread(target=self.reply, daemon=True)
        self.thread.start()

    def enqueue(self, stamp, packet):
        self.queue.put((stamp + 0.080, packet))

    def reply(self):
        while (item := self.queue.get()) is not None:
            due, packet = item
            time.sleep(max(0, due - time.perf_counter()))
            self.socket.sendto(packet, self.destination)

    def check(self, interpolate):
        d = self.dialog
        self.queue.put(None)
        self.thread.join(timeout=1)
        self.socket.close()
        assert not self.thread.is_alive()
        assert d.main.tick.interval() >= 66
        d.record_btn.click()
        assert d.main.tick.interval() == self.preview_interval
        assert d.frozen and d.export.isEnabled()
        assert d.grab().save(str(self.folder / f"compare-{self.scenario}.png"))
        est = d.estimate
        assert est is not None, d.sync_hint.text()
        assert -200 <= est.lag <= -95 if interpolate else abs(est.lag + 80) <= 20, est
        auto = d.shift.value()
        d.slider.setValue(auto + 5)
        assert d.result.lag == auto + 5
        d.auto.click()
        assert d.shift.value() == auto
        d.group.setCurrentIndex(1)
        assert d.table.isRowHidden(0) and not d.table.isRowHidden(1)
        d.plot.seek.emit(0.37)
        assert d.scrub.value() == 3700
        d.group.setCurrentIndex(0)
        d.center.setChecked(True)
        assert d.result.center
        d.resize(982, 678)
        assert d.grab().save(str(self.folder / f"compare-small-{self.scenario}.png"))
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.folder)):
            d.export.click()
        path = Path(d.note.toolTip())
        meta = json.loads((path / "comparison.json").read_text())
        assert (
            meta["lag_ms"] == est.lag and meta["web_frames"] > 100 and meta["iphone_packets"] > 200
        )
        for name, count in [
            ("summary", 64),
            ("webcam", meta["web_frames"]),
            ("iphone", meta["iphone_packets"]),
            ("aligned", meta["web_frames"]),
        ]:
            with (path / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
                assert len(list(csv.DictReader(f))) == count
        print("Local iPhone simulator", self.scenario, path, meta, flush=True)
        d.resume.click()
        assert not d.frozen
        d.close()
        assert not d.connected and not d.timer.isActive()
