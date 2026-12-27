"""Windows distribution model selection, migration and recovery without GPU or network."""

import json
import os
import runpy
import time

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from src import app, model_sets as sets, model_ui
from src.control import Conflict
from src.paths import ROOT
from tools import download, pack_head, package_windows


def write_files(folder, names, content=b"data"):
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def publish(folder, engines):
    write_files(folder, sets.required_files(engines))
    (folder / ".complete").write_text(json.dumps(sets.inventory(folder, engines)))


@pytest.fixture
def setup():
    # Functions from run_path reference their own globals, not the returned copy.
    return runpy.run_path(str(ROOT / "packaging/setup_runtime.py"))["install_models"].__globals__


def test_legacy_manifest_and_optional_corruption(tmp_path):
    publish(tmp_path, ("edge", "gmr", "gmr_stream", "large"))
    assert sets.complete(tmp_path)
    assert sets.available(sets.installed(tmp_path)) == set(sets.PRESETS)
    (tmp_path / sets.engine_files("large")[1]).write_bytes(b"truncated")
    assert sets.complete(tmp_path)
    assert sets.available(sets.installed(tmp_path)) == {"edge", "compact", "fast", "full"}
    (tmp_path / sets.engine_files("gmr")[0]).unlink()
    assert sets.available(sets.installed(tmp_path)) == {"edge", "compact"}
    (tmp_path / "head/tracking_head.npz").unlink()
    assert not sets.complete(tmp_path)
    assert not sets.installed(tmp_path)


@pytest.mark.parametrize("group,previous,keys,tested", [
    (None, (), sets.BASE, {"edge"}),
    ("gmr", sets.BASE, ("gmr",), {"fast", "full"}),
    ("large", sets.BASE, ("gmr", "large"), {"fast", "full", "large"}),
    ("large", sets.BASE + ("gmr",), ("large",), {"large"}),
])
def test_downloads_only_required_pins(tmp_path, setup, monkeypatch, group, previous, keys, tested):
    if previous:
        publish(tmp_path, previous)
    pins = download.pinned_models(setup["MODEL_LOCK"], tmp_path)
    fetched, built, checked = [], [], []
    monkeypatch.setattr(download, "verified_model", lambda *args: fetched.append(args))
    monkeypatch.setattr(pack_head, "pack_head", lambda *args: write_files(tmp_path, sets.COMMON))
    monkeypatch.setitem(setup, "dependencies", lambda *args: None)
    monkeypatch.setitem(setup, "restore_builders", lambda: None)
    monkeypatch.setitem(setup, "cleanup", lambda *args: None)

    def build(models, converter, requested):
        built.extend(requested)
        for key in requested:
            write_files(models, sets.engine_files(key))

    def check(modes):
        # The running application can only observe the old, tested set.
        assert sets.installed(tmp_path) == set(previous)
        checked.append(modes)

    monkeypatch.setitem(setup, "build_engines", build)
    monkeypatch.setitem(setup, "test_modes", check)
    setup["install_models"](tmp_path, tmp_path / "converter", group)
    sources = set(keys) if group else {"mapper", "edge", "head", "gmr", "detector"}
    assert fetched == [spec for label, spec in pins.items() if label.split("/")[0] in sources]
    assert tuple(built) == keys
    assert checked == [tested]
    assert sets.installed(tmp_path) == set(previous + keys)


def test_reuse_never_downloads_or_overwrites(tmp_path, setup, monkeypatch):
    publish(tmp_path, sets.BASE + sets.EXTRAS)
    original = (tmp_path / ".complete").read_bytes()
    monkeypatch.setitem(setup, "prepare_models", lambda *a, **kw: pytest.fail("unexpected download"))
    checked = []
    monkeypatch.setitem(setup, "test_modes", checked.append)
    for group in (None, "large", "gmr"):
        setup["install_models"](tmp_path, tmp_path / "converter", group)
    assert checked == [{"edge"}]
    assert (tmp_path / ".complete").read_bytes() == original


def test_failed_upgrade_keeps_light_and_retry_replaces_untested_plan(tmp_path, setup, monkeypatch):
    publish(tmp_path, sets.BASE)
    manifest = tmp_path / ".complete"
    original = manifest.read_bytes()
    write_files(tmp_path, sets.engine_files("gmr"), b"unpublished")
    monkeypatch.setattr(download, "verified_model", lambda *args: None)
    monkeypatch.setattr(pack_head, "pack_head", lambda *args: pytest.fail("rewrote shared head"))
    monkeypatch.setitem(setup, "dependencies", lambda *args: None)
    monkeypatch.setitem(setup, "restore_builders", lambda: None)
    monkeypatch.setitem(setup, "cleanup", lambda *args: None)

    def build(models, converter, requested):
        assert requested == ("gmr",)
        assert not (models / sets.engine_files("gmr")[1]).exists()
        write_files(models, sets.engine_files("gmr"))

    def fail(modes):
        raise RuntimeError("self-test failed")

    monkeypatch.setitem(setup, "build_engines", build)
    monkeypatch.setitem(setup, "test_modes", fail)
    with pytest.raises(RuntimeError, match="self-test"):
        setup["install_models"](tmp_path, tmp_path / "converter", "gmr")
    assert manifest.read_bytes() == original and sets.complete(tmp_path)
    assert sets.installed(tmp_path) == set(sets.BASE)
    monkeypatch.setitem(setup, "test_modes", lambda modes: None)
    setup["install_models"](tmp_path, tmp_path / "converter", "gmr")
    assert sets.installed(tmp_path) == set(sets.BASE + ("gmr",))


@pytest.mark.skipif(os.name != "nt", reason="Windows setup lock")
def test_only_one_concurrent_model_setup(tmp_path, setup, monkeypatch):
    runtime = tmp_path / "shared/runtime/test"
    runtime.mkdir(parents=True)
    monkeypatch.setitem(setup, "RUNTIME", runtime)
    with setup["setup_lock"]():
        with pytest.raises(OSError), setup["setup_lock"]():
            pytest.fail("concurrent install")
    with setup["setup_lock"]():
        pass


def test_packaged_selector_opt_in_and_migration(tmp_path, monkeypatch):
    assert {"src/model_sets.py", "src/model_ui.py"} <= set(package_windows.FILES)
    qt = QApplication.instance() or QApplication([])
    models = tmp_path / "models"
    publish(models, sets.BASE)
    monkeypatch.setattr(app, "cameras", lambda: [])
    monkeypatch.setenv("GNM_MANAGED_MODELS", "1")
    monkeypatch.setattr(app, "MODELS", models)
    monkeypatch.setattr(model_ui, "MODELS", models)
    w = app.Window(tmp_path, default_language="en")
    assert w.control.operation("sources", {})["presets"] == ("edge",)
    source = w.source.currentIndex()
    with pytest.raises(Conflict, match="Enable this preset"):
        w.control.change("set_input", {"source": 1, "preset": "large"})
    assert w.source.currentIndex() == source and w.preset.currentIndex() == 0
    assert all(w.preset.view().isRowHidden(i) for i in range(1, 5))
    assert not w.preset.model().item(3).isEnabled()
    assert w.model_button.text() == "Models"

    def toggle_compact():
        dialog = QApplication.activeModalWidget()
        dialog.compact.click()
        dialog.done_button.click()

    QTimer.singleShot(0, toggle_compact)
    w.model_button.click()
    assert w.available_presets == {"edge", "compact"}
    assert not w.preset.view().isRowHidden(3)
    w.preset.setCurrentIndex(3)
    w.close()
    qt.processEvents()
    restored = app.Window(tmp_path)
    assert restored.preset.currentIndex() == 3
    QTimer.singleShot(0, toggle_compact)
    restored.model_button.click()
    assert restored.preset.currentIndex() == 0
    restored.close()
    qt.processEvents()
    prefs = json.loads(w.prefs.read_bytes())
    prefs.pop("show_compact", None)
    prefs["preset"] = 1
    w.prefs.write_text(json.dumps(prefs), encoding="utf8")
    fallback = app.Window(tmp_path)
    assert fallback.preset.currentIndex() == 0
    fallback.close()
    qt.processEvents()


@pytest.mark.skipif(os.name != "nt", reason="Uses the Windows Python executable")
def test_model_dialog_handles_contention_and_retries(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    models = tmp_path / "models"
    publish(models, sets.BASE)
    monkeypatch.setattr(app, "cameras", lambda: [])
    monkeypatch.setenv("GNM_MANAGED_MODELS", "1")
    monkeypatch.setattr(app, "MODELS", models)
    monkeypatch.setattr(model_ui, "MODELS", models)
    monkeypatch.setattr(model_ui, "ROOT", tmp_path)
    script = tmp_path / "packaging/setup_runtime.py"
    script.parent.mkdir()
    script.write_text(
        "import sys\nassert sys.argv[1:] == ['--add-models', 'gmr']\n"
        "print('SETUP_BUSY')\nsys.exit(1)\n", encoding="utf8"
    )
    parent = app.Window(tmp_path, default_language="en")
    dialog = model_ui.ModelDialog(parent)

    def attempt():
        dialog.actions["gmr"].click()
        assert dialog.job is not None
        assert not dialog.actions["large"].isEnabled()
        assert not dialog.done_button.isEnabled()
        end = time.monotonic() + 10
        while dialog.job is not None and time.monotonic() < end:
            qt.processEvents()
            time.sleep(0.005)
        assert dialog.job is None and dialog.done_button.isEnabled()

    attempt()
    assert dialog.busy and dialog.actions["gmr"].isEnabled()
    assert "other setup" in dialog.status.text()
    assert sets.installed(models) == set(sets.BASE)
    script.write_text(
        "import json\nfrom pathlib import Path\n"
        "marker = Path('models/.complete')\nsizes = json.loads(marker.read_bytes())\n"
        f"for name in {sets.engine_files('gmr')!r}:\n"
        "    p = Path('models', name)\n    p.parent.mkdir(parents=True, exist_ok=True)\n"
        "    sizes[name] = p.write_bytes(b'new')\n"
        "marker.write_text(json.dumps(sizes))\n", encoding="utf8"
    )
    attempt()
    assert not dialog.busy and not dialog.actions["gmr"].isEnabled()
    assert dialog.actions["large"].isEnabled()
    assert "1.6 GB" in dialog.sizes["large"].text()
    assert "Ready" in dialog.status.text()
    dialog.close()
    parent.close()
    qt.processEvents()
