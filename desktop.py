"""Entry point for the Windows build. No camera is opened at startup."""

import importlib
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = (
    Path(sys.executable).parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
sys.path.insert(0, str(ROOT))
LOG = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "GNMTracker"


def check(ui):
    Qt = importlib.import_module("PySide6.QtCore").Qt
    tracker = importlib.import_module("src.tracker")
    report = {}
    app = ui.create_app()
    with tempfile.TemporaryDirectory() as td:
        w = ui.Window(td)
        w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        w.show()
        app.processEvents()
        assert w.worker is None and not w.send.isChecked()
        compare = importlib.import_module("src.compare_ui")
        w.comparison = compare.CompareDialog(w)
        w.comparison.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        w.compare_button.click()
        app.processEvents()
        assert w.comparison.table.rowCount() == 64
        assert not w.comparison.connected and not w.comparison.record_btn.isEnabled()
        assert w.comparison.training.isChecked()
        w.language_button.click()
        assert w.start.text() == "Start tracking"
        assert w.comparison.table.horizontalHeaderItem(0).text() == "Channel"
        assert json.loads(w.prefs.read_text(encoding="utf8"))["language"] == "en"
        w.language_button.click()
        assert w.start.text() == "トラッキング開始"
        assert w.comparison.table.horizontalHeaderItem(0).text() == "項目"
        report["ui_language"] = "Japanese / English switch and save passed"
        w.comparison.close()
        report["comparison"] = "64 channels, offline at startup"
        mapper_ui = importlib.import_module("src.mapper_ui")
        mapper = mapper_ui.MapperDialog(w)
        assert not hasattr(w, "preset") and not hasattr(w, "model_button")
        assert w.mapper_override.bundled and w.mapper_override.teacher
        assert mapper.modes.checkedId() == mapper_ui.BUNDLED and mapper.teacher.isChecked()
        mapper.choose(mapper_ui.STANDARD)
        assert mapper.use.isEnabled()
        mapper.choose(mapper_ui.BUNDLED)
        assert mapper.use.isEnabled() and mapper.model.approved.any()
        report["bundled_mapper_channels"] = int(mapper.model.approved.sum())
        np = importlib.import_module("numpy")
        bundled = importlib.import_module("src.bundled_mapper")
        assert not (Path(td) / mapper_ui.STARTUP_FILE).exists()
        assert mapper.table.rowCount() == 52 and mapper.model.report["inference_only"]
        assert int(mapper.model.approved.sum()) == 39
        probe = w.mapper_override.model.predict(np.zeros(383, np.float32))
        assert probe.shape == (52,) and np.isfinite(probe).all()
        report["expression_mapper"] = "bundled Hybrid, 383 to 52"
        report["mapper_asset"] = bundled.FILE
        report["mapper_sha256"] = bundled.SHA256
        mapper.close()
        report["window"] = w.windowTitle()
        report["cameras_found"] = sum(s.camera for s in w.sources)
        av = importlib.import_module("av")
        report["av"] = av.__version__
        from src.runtime import VideoFile
        report["dshow"] = "dshow" in av.formats_available
        if not report["dshow"]:
            raise RuntimeError("Missing DirectShow input")
        for clip in ui.SAMPLES:
            sample = VideoFile(clip)
            try:
                ok, first = sample.read()
                assert ok and sample.set(tracker.cv2.CAP_PROP_POS_FRAMES, 0)
                ok, again = sample.read()
                assert ok and np.array_equal(first, again)
            finally:
                sample.release()
        report["demo_rewinds"] = len(ui.SAMPLES)
        t = tracker.Tracker()
        try:
            cap = VideoFile(ui.SAMPLES[0])
            ok, im = cap.read()
            cap.release()
            assert ok
            for i in range(7):
                f = t.process(im, i / 30)
                assert f and f.hybrid and f.refreshed and len(f.points) == 729
                assert len(f.xr) == 68 and b"jawOpen-" in f.motion.packet()
                assert f.motion.cheek_sample.shape == (2, 10) and f.motion.cheeks.shape == (2,)
                assert f.motion.xr.shape == (22,) and f.expression.shape == (383,)
                assert f.motion.geometry_sample.raw.shape == (83,)
            backend = t.glr.backend
            provider = backend.session.get_providers()[0]
            if provider != "DmlExecutionProvider":
                raise RuntimeError(f"Expected DirectML, got {provider}")
            report["hybrid"] = dict(
                backend=type(backend).__name__, provider=provider, gpu_selection=backend.config,
                geometry=83, openxr=len(f.xr), openxr_separate=len(f.motion.xr),
                landmarks=len(f.points), channels=len(f.motion.blend), residual=f.after,
                cheeks=len(f.motion.cheeks), cpu_prior=True,
            )
        finally:
            t.close()
        del t
        w.source.setCurrentIndex(
            next(i for i, s in enumerate(w.sources) if s.path == str(ui.SAMPLES[0]))
        )
        assert not w.current().camera
        w.start.click()
        end = time.monotonic() + 25
        while (w.last is None or w.last.sequence < 6) and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.01)
        assert w.last and w.last.points is not None, w.error
        assert w.last.motion.cheeks.shape == (2,)
        assert w.mapper_override.bundled and w.mapper_override.delta
        assert np.isfinite(w.last.motion.blend).all()
        report["direct"] = importlib.import_module("tools.check_direct").check(app, w, setup=True)
        w.start.click()
        end = time.monotonic() + 25
        while w.worker and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.01)
        assert w.worker is None
        w.close()
        app.processEvents()
        report["session"] = "pass"
    (ROOT / "self-test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def run():
    LOG.mkdir(parents=True, exist_ok=True)
    test = "--self-test" in sys.argv
    setup_test = test and os.environ.get("GNM_INSTALL_TEST") == "1"
    path = ROOT / "runtime/setup.log" if setup_test else LOG / "startup-v053.log"
    sys.stdout = sys.stderr = path.open("a" if setup_test else "w", encoding="utf-8", buffering=1)
    try:
        if getattr(sys, "frozen", False):
            paths = importlib.import_module("src.paths")
            sys.path.insert(1, str(paths.RUNTIME))
        ui = importlib.import_module("src.app")
        return check(ui) if test else ui.main()
    except Exception:
        traceback.print_exc()
        if not test:
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                None,
                "起動できませんでした。 / GNM Tracker could not start.\n"
                "ログ / Log  " + str(LOG / "startup-v053.log"),
                "GNM Tracker",
                16,
            )
        return 1


if __name__ == "__main__":
    sys.exit(run())
