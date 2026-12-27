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


def check_prior_reuse(tracker, image, mode):
    """Exercise the real detector-to-tracker crop transition and refresh policy."""
    tracker.reset()
    adaptive = mode in ("edge", "fast", "compact")
    reused = False
    consecutive = 0
    for frame in range(7):
        result = tracker.process(image, frame / 30)
        if result is None:
            raise RuntimeError(f"{mode}: lost synthetic face at frame {frame}")
        if result.refreshed:
            consecutive = 0
        else:
            consecutive += 1
            if frame == 0 or not adaptive or consecutive > 2:
                raise RuntimeError(f"{mode}: unexpected prior reuse at frame {frame}")
            reused = True
    # Cropping and per-GPU TensorRT tactics can shift the first reusable frame.
    if adaptive and not reused:
        raise RuntimeError(f"{mode}: no prior reused across seven stationary frames")
    return reused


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
        assert w.mapper_override is None and not mapper.use.isEnabled()
        mapper.choose(mapper_ui.BUNDLED)
        assert mapper.use.isEnabled() and mapper.model.approved.any()
        report["bundled_mapper_channels"] = int(mapper.model.approved.sum())
        trainer = importlib.import_module("src.mapper_train")
        assert trainer.INPUTS == 383 and trainer.OUTPUTS == 52
        np = importlib.import_module("numpy")
        x = np.zeros((360, 383), np.float32)
        x[:, 0] = np.sin(np.arange(360) * .1)
        y = np.zeros((360, 52), np.float32)
        y[:, 0] = .5 + .4 * x[:, 0]
        trial = trainer.Take("self-test", x, y, np.zeros_like(y), np.arange(360) * 16.67)
        model = trainer.fit([trial], kind="synthetic")
        weights = Path(td) / "self-test.npz"
        model.save(weights)
        probe = trainer.DirectMapper.load(weights)
        assert probe.predict(x[0]).shape == (52,) and not probe.approved.any()
        mapper.show_model(probe)
        assert mapper.table.rowCount() == 52
        report["expression_mapper"] = "383 to 52, synthetic fit/load passed, off at startup"
        mapper.close()
        report["window"] = w.windowTitle()
        report["cameras_found"] = sum(s.camera for s in w.sources)
        report["av"] = importlib.import_module("av").__version__
        presets = {mode for mode, _, _ in ui.PRESETS}
        if "GNM_TEST_PRESETS" in os.environ:
            selected = set(os.environ["GNM_TEST_PRESETS"].split(","))
            if not selected or not selected <= presets:
                raise RuntimeError("Invalid tracking modes for self-test")
            presets = selected
        for mode, _, _ in ui.PRESETS:
            if mode not in presets:
                continue
            t = tracker.Tracker(mode)
            cap = tracker.cv2.VideoCapture(str(ui.SAMPLES[0]))
            ok, im = cap.read()
            cap.release()
            assert ok
            f = t.process(im)
            assert (
                f and len(f.points) == 729 and len(f.xr) == 68 and b"jawOpen-" in f.motion.packet()
            )
            assert f.motion.cheek_sample.shape == (2, 10) and f.motion.cheeks.shape == (2,)
            assert f.motion.xr.shape == (22,)
            assert f.expression.shape == (383,)
            assert f.motion.geometry_sample.raw.shape == (83,)
            report[mode] = dict(
                geometry=83,
                openxr=len(f.xr),
                openxr_separate=len(f.motion.xr),
                landmarks=len(f.points),
                channels=len(f.motion.blend),
                residual=f.after,
                cheeks=len(f.motion.cheeks),
            )
            reused = check_prior_reuse(t, im, mode)
            streaming = isinstance(t.gmr.backend, tracker.StreamedGMR)
            assert streaming == (mode in ("edge", "compact"))
            report[mode]["streaming"] = streaming
            report[mode]["reused_prior"] = reused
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
        report["direct"] = importlib.import_module("tools.check_direct").check(app, w)
        w.start.click()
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
    # A model download can run the smoke test while the main window is open.
    setup_test = test and "GNM_TEST_PRESETS" in os.environ and not os.environ.get("GNM_MANAGED_MODELS")
    path = ROOT / "runtime/setup.log" if setup_test else LOG / "startup-v052.log"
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
                "ログ / Log  " + str(LOG / "startup-v052.log"),
                "GNM Tracker",
                16,
            )
        return 1


if __name__ == "__main__":
    sys.exit(run())
