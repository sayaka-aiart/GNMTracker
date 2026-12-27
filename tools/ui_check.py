"""Offscreen Qt integration test. Only synthetic Google clips, never the user's camera."""

import json
import socket
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QEvent, Qt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2

from src.app import Window, create_app
from src.dialogs import GainDialog, OutputDialog
from src.outputs import Route
from src.paths import ROOT, SAMPLES
from tools.cheek_fixture import deformation


class Portrait:
    """Feed the normal reader a controllable synthetic portrait at 20 Hz."""

    def __init__(self):
        video = cv2.VideoCapture(str(SAMPLES[1]))
        ok, self.base = video.read()
        video.release()
        assert ok
        self.frame = self.base

    def get(self, prop):
        assert prop == cv2.CAP_PROP_FPS
        return 20

    def read(self):
        return True, self.frame

    def release(self):
        pass


def main():
    qa = ROOT / "qa/english-ui/integration"
    qa.mkdir(parents=True, exist_ok=True)
    app = create_app()
    with (
        tempfile.TemporaryDirectory() as temp,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock,
    ):
        sock.bind(("127.0.0.1", 0))
        sock.setblocking(False)
        original = Path(temp) / "settings.json"
        data = json.dumps(
            dict(
                profiles={
                    "test|0": {
                        "neutral": [0.0] * 64,
                        "closed": [0.64, 0.81],
                        "strength": 123,
                        "cheek_neutral": [[0.0] * 10] * 2,
                        "cheek_full": [3.4, 4.8],
                    }
                },
                destinations=[dict(port=49983), dict(port=49984)],
                use_second=False,
            )
        )
        original.write_text(data, encoding="utf8")
        prev = Path(temp) / "settings-v011.json"
        prev.write_text(data, encoding="utf8")
        new_config = Path(temp) / "GNMTracker"
        with (
            patch("src.app.CONFIG", new_config),
            patch("src.app.LEGACY_CONFIG", Path(temp)),
        ):
            w = Window(new_config)
        assert w.windowTitle().startswith("GNM Tracker 0.52.2")
        assert app.applicationName() == "GNM Tracker"
        assert w.routes() == [Route(expressive=True)]
        w.mode.setCurrentIndex(2)
        assert w.routes() == [Route()]
        w.mode.setCurrentIndex(0)
        assert w.profiles["test|0"].strength == 123
        assert w.profiles["test|0"].neutral == [0.0] * 64
        assert w.profiles["test|0"].closed == [0.64, 0.81]
        assert w.profiles["test|0"].cheek_full == [3.4, 4.8]
        assert w.worker is None and not w.send.isChecked()
        assert not w.interpolate.isChecked() and w.interpolate.isEnabled()

        def until(test, seconds=5):
            start = time.monotonic()
            while not test():
                app.processEvents()
                if time.monotonic() - start > seconds:
                    raise AssertionError((w.error, w.notice.text(), w.badge.text()))
                time.sleep(0.008)

        def grab(obj, name):
            for _ in range(5):
                app.processEvents()
            pix = obj.grab()
            assert pix.save(str(qa / (name + ".png")))
            print(name, pix.size(), flush=True)

        w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        w.show()
        grab(w, "home")
        assert w.view.frame is None
        assert (
            w.source.mapTo(w, w.source.rect().center()).x()
            < w.view.mapTo(w, w.view.rect().topLeft()).x()
        )
        assert (
            w.levels.mapTo(w, w.levels.rect().topLeft()).x()
            > w.view.mapTo(w, w.view.rect().topRight()).x()
        )
        assert (
            w.start.mapTo(w, w.start.rect().center()).y()
            > w.view.mapTo(w, w.view.rect().bottomLeft()).y()
        )
        for index in (3, 4, 0):
            w.preset.setCurrentIndex(index)
            assert w.preset.toolTip()
        assert "VRAM" in w.inference.text()
        w.resize(950, 638)
        grab(w, "small")
        assert not w.openxr.isVisible() and not w.openxr.isChecked()
        w.mode.setCurrentIndex(w.mode.findData("corners"))
        w.openxr.setChecked(True)
        assert w.routes()[0].openxr and w.openxr.isVisible()
        assert not w.geo.isChecked() and len(w.geometry_keys) == 18
        from src import geometry
        assert w.routes()[0].geometry_keys == geometry.BROW_KEYS
        w.geo.setChecked(True)
        assert w.routes()[0].geometry_keys == geometry.with_brows(w.geometry_keys)
        grab(w, "small-xr")
        w.geo.setChecked(False)
        w.openxr.setChecked(False)
        w.resize(1180, 805)
        w.source.setCurrentIndex(
            next(i for i, s in enumerate(w.sources) if s.path == str(SAMPLES[2]))
        )
        assert not w.current().camera
        w.destinations[0] = Route(port=sock.getsockname()[1])
        w.mode.setCurrentIndex(1)
        w.start.click()
        until(lambda: w.last is not None and w.last.points is not None, 25)
        assert not w.send.isChecked()
        w.interpolate.setChecked(True)
        w.send.click()
        assert not w.interpolate.isEnabled()
        w.calibrate.click()
        until(lambda: w.profile.neutral is not None, 6)
        until(lambda: w.last.sent >= 18)
        until(lambda: w.last.output_fps > 50 and w.last.blended > 0)
        assert "実追跡" in w.fps.text() and "入力" in w.res.text()
        assert "うち補間" in w.net.text()
        assert 33 <= w.last.playout_ms <= 84 and "自動調整" in w.net.toolTip()
        assert 1 <= w.last.refreshes <= w.last.history <= 30
        assert "3D推論" in w.inference.text()
        assert w.last.motion.cheeks.shape == (2,)
        assert tuple(w.levels.cheeks) == tuple(w.last.motion.cheeks)
        packet = sock.recv(4096)
        assert b"jawOpen-" in packet and b"|=head#" in packet
        w.eventFilter(w.ms, QEvent(QEvent.Type.ToolTip))
        assert "直近5秒の実追跡" in w.ms.toolTip() and "最大" in w.ms.toolTip()
        grab(w, "live")
        worker, profile, source, sent = w.worker, w.profile, w.current(), w.last.sent
        w.language_button.click()
        assert w.worker is worker and w.profile is profile and w.current() is source
        assert w.send.isChecked() and w.send.text() == "Stop output"
        assert "Last 5 s" in w.ms.toolTip() and "peak" in w.ms.toolTip()
        until(lambda: w.last.sent > sent + 10)
        assert "Tracking" in w.fps.text() and "Input" in w.res.text()
        assert "interpolated" in w.net.text() and "adaptive" in w.net.toolTip()
        assert "3D inference" in w.inference.text()
        grab(w, "live-english")
        w.language_button.click()
        assert w.worker is worker and w.send.isChecked() and "うち補間" in w.net.text()
        assert b"jawOpen-" in sock.recv(4096)
        w.privacy.click()
        assert w.view.hide_video
        grab(w, "points")
        # With video hidden, toggling the overlay cannot expose the source pixels.
        w.tick.stop()
        before = w.view.grab().toImage()
        w.overlay.click()
        assert not w.view.overlay and w.view.grab().toImage() == before
        w.privacy.click()
        assert not w.view.hide_video and w.view.grab().toImage() != before
        w.overlay.click()
        w.privacy.click()
        w.tick.start()
        w.advanced = GainDialog(w)
        w.advanced.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        w.advanced.show()
        w.advanced.rows[0][2].setValue(135)
        until(lambda: w.last.sent >= 24)
        grab(w.advanced, "gains")
        assert len(w.profile.xr_neutral) == 22
        d = w.advanced
        d.tabs.button(1).click()
        assert len(d.xr_rows) == 22 and d.rows[0][0].isHidden()
        d.xr_rows[0][2].setValue(155)
        assert w.profile.xr_gains[0] == 1.55
        grab(d, "openxr")
        d.search.setText("舌")
        assert sum(not r[0].isHidden() for r in d.xr_rows) == 4
        d.reset()
        assert w.profile.xr_gains[0] == 1 and w.profile.gains[0] == 1.35
        d.tabs.button(0).click()
        assert not d.rows[0][0].isHidden() and d.xr_rows[0][0].isHidden()
        d.tabs.button(2).click()
        assert len(d.geo_rows) == len(w.profile.geometry_neutral) == 83
        assert not d.selection.isEnabled()
        d.geo_rows[0][2].setValue(171)
        assert w.profile.geometry_gains[0] == 1.71
        d.tabs.button(3).click()
        assert len(d.raw_rows) == 68 and not d.reset_btn.isVisible()
        grab(d, "native")
        w.send.click()
        w.advanced.close()
        w.advanced = d = GainDialog(w)
        d.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        d.show()
        d.tabs.button(2).click()
        d.pick65.click()
        assert len(w.geometry_keys) == 65 and not d.geo_rows[-1][0].isEnabled()
        d.geo_rows[0][0].click()
        d.geo_rows[-1][0].click()
        assert len(w.geometry_keys) == 65 and "TongueContact" in w.geometry_keys
        d.pick18.click()
        d.region.setCurrentText("眉")
        assert sum(not r[0].isHidden() for r in d.geo_rows) == 16
        grab(d, "geometry")
        d.region.setCurrentText("選択中")
        assert sum(not r[0].isHidden() for r in d.geo_rows) == 18
        d.reset()
        assert w.profile.geometry_gains[0] == 1
        d.close()
        w.advanced = None
        w.mode.setCurrentIndex(w.mode.findData("direct"))
        w.geo.setChecked(True)
        w.openxr.setChecked(True)
        grab(w, "gnm-live")
        w.geo.setChecked(False)
        w.openxr.setChecked(False)
        w.mode.setCurrentIndex(1)
        assert w.interpolate.isEnabled()
        w.start.click()
        until(lambda: w.worker is None)
        assert not w.send.isChecked()
        w.eventFilter(w.ms, QEvent(QEvent.Type.ToolTip))
        assert "直近5秒" not in w.ms.toolTip()
        dialog = OutputDialog(w)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        dialog.show()
        grab(dialog, "routing")
        assert not dialog.lines[1][3].isEnabled()
        dialog.second.setChecked(True)
        dialog.lines[0][3].setCurrentIndex(1)
        dialog.lines[1][3].setCurrentIndex(2)
        dialog.save()
        assert [r.puff for r in dialog.routes] == ["left", "right"]
        w.destinations = dialog.routes
        w.use_second = True
        w.output_line()
        w.privacy.setChecked(False)
        w.source.setCurrentIndex(
            next(i for i, s in enumerate(w.sources) if s.path == str(SAMPLES[1]))
        )
        assert not w.current().camera and not w.send.isChecked()
        fixture = Portrait()
        with patch("src.runtime.open_capture", return_value=fixture):
            w.start.click()
            until(lambda: w.calibrate.isEnabled(), 25)
            assert not w.cheek_register.isEnabled()
            warp = deformation(w.last.points, fixture.base.shape)
            w.calibrate.click()
            until(lambda: w.cheek_register.isEnabled())
            assert w.profile.cheek_neutral is not None
            fixture.frame = warp(fixture.base, 7, 7, 1)
            w.cheek_register.click()
            until(lambda: w.last.puffing and w.last.progress is not None)
            assert not w.cheek_register.isEnabled()
            grab(w, "register")
            until(lambda: w.profile.cheek_full is not None)
            assert w.profile.closed is None
            previous = w.profile.cheek_full.copy()
            for side, amounts in enumerate(((7, 0), (0, 7))):
                fixture.frame = warp(fixture.base, *amounts, 2)
                until(
                    lambda side=side: (
                        w.levels.cheeks[side] > 0.6 and w.levels.cheeks[1 - side] < 0.01
                    )
                )
                grab(w, "left" if side == 0 else "right")
            fixture.frame = fixture.base
            until(lambda: max(w.levels.cheeks) < 0.01)
            fixture.frame = warp(fixture.base, 4, 0, 4)
            until(lambda: w.levels.cheeks[0] > 0.15 and w.levels.cheeks[1] < 0.02)
            grab(w, "subtle")
            fixture.frame = fixture.base
            until(lambda: max(w.levels.cheeks) < 0.01)
            w.cheek_register.click()
            until(lambda: "測れませんでした" in w.notice.text())
            assert w.profile.cheek_full == previous
            w.clear.click()
            assert w.profile.cheek_full is None and w.profile.cheek_neutral is None
            assert not w.cheek_register.isEnabled()
            w.start.click()
            until(lambda: w.worker is None)
            assert not any(w.levels.cheeks) and not w.send.isChecked()
            print(
                "Bilateral registration, rejection, reset and individual meters passed"
            )
        w.close()
        app.processEvents()
        assert original.read_text(encoding="utf8") == data
        # Use the newest profile without overwriting it or starting a camera.
        migration = Path(temp) / "upgrade"
        migration.mkdir()
        (migration / "settings-v016.json").write_text(data, encoding="utf8")
        old_prefs = migration / "settings-v051.json"
        old_prefs.write_text(
            json.dumps(dict(json.loads(data), privacy=True)), encoding="utf8"
        )
        old_contents = old_prefs.read_bytes()
        upgrade = Window(migration)
        assert (
            upgrade.view.hide_video
            and not upgrade.worker
            and not upgrade.send.isChecked()
        )
        assert upgrade.profiles["test|0"].strength == 123
        assert not upgrade.openxr.isChecked()
        upgrade.profiles["test|0"].xr_gains[2] = 1.8
        upgrade.openxr.setChecked(True)
        upgrade.geo.setChecked(True)
        upgrade.profiles["test|0"].geometry_gains[3] = 2.1
        upgrade.geometry_keys = ("BrowInnerYL", "MouthWidth")
        upgrade.close()
        restored = Window(migration)
        assert (
            restored.openxr.isChecked()
            and restored.profiles["test|0"].xr_gains[2] == 1.8
        )
        assert (
            restored.geo.isChecked()
            and restored.profiles["test|0"].geometry_gains[3] == 2.1
        )
        assert restored.geometry_keys == ("BrowInnerYL", "MouthWidth")
        restored.close()
        assert old_prefs.read_bytes() == old_contents
        assert (migration / "settings-v052.json").exists()
        assert prev.read_text(encoding="utf8") == data
        saved = json.loads(
            (new_config / "settings-v052.json").read_text(encoding="utf8")
        )
        assert saved["interpolate"]
        assert saved["profiles"]["test|0"]["cheek_full"] == [3.4, 4.8]
        assert [r["puff"] for r in saved["destinations"]] == ["left", "right"]
        print("GUI integration passed")


if __name__ == "__main__":
    main()
