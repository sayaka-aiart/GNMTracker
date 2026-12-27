"""Windows distribution Hybrid installation, migration and recovery without GPU or network."""

import json
import os
import runpy

import pytest
from PySide6.QtWidgets import QApplication

from src import app, model_sets as sets
from src.paths import ROOT
from tools import package_windows


def write_files(folder, names, content=b"data"):
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


@pytest.fixture
def setup():
    # Functions from run_path reference their own globals, not the returned copy.
    return runpy.run_path(str(ROOT / "packaging/setup_runtime.py"))["install_models"].__globals__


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


def test_reuse_is_validated_and_never_converts(tmp_path, setup, monkeypatch):
    write_files(tmp_path, sets.REQUIRED)
    (tmp_path / ".complete").write_text(json.dumps(sets.inventory(tmp_path)))
    checked = []
    monkeypatch.setitem(setup, "test_hybrid", lambda: checked.append(True))
    monkeypatch.setitem(setup, "prepare_models", lambda *a: pytest.fail("unexpected rebuild"))
    setup["install_models"](tmp_path, tmp_path / "converter")
    assert checked == [True]
    assert len(list(tmp_path.rglob("*.engine"))) == 1


@pytest.mark.parametrize("contents", ["", "{}", "[]", "null", "42"])
def test_invalid_completion_marker_never_skips_setup(tmp_path, contents):
    write_files(tmp_path, sets.REQUIRED)
    (tmp_path / ".complete").write_text(contents)
    assert not sets.complete(tmp_path)


def test_only_successful_self_test_publishes_hybrid(tmp_path, setup, monkeypatch):
    events = []

    def prepare(folder, converter):
        write_files(folder, sets.REQUIRED)
        events.append("build")

    def check():
        events.append("test")
        if events.count("test") == 1:
            raise RuntimeError("test failed")

    monkeypatch.setitem(setup, "prepare_models", prepare)
    monkeypatch.setitem(setup, "test_hybrid", check)
    monkeypatch.setitem(setup, "cleanup", lambda *args: events.append("clean"))
    with pytest.raises(RuntimeError, match="test failed"):
        setup["install_models"](tmp_path, tmp_path / "converter")
    assert not sets.complete(tmp_path)
    setup["install_models"](tmp_path, tmp_path / "converter")
    assert sets.complete(tmp_path)
    assert events == ["build", "test", "build", "test", "clean"]
    assert set(json.loads((tmp_path / ".complete").read_bytes())) == set(sets.REQUIRED)


def test_setup_downloads_only_the_six_hybrid_assets(tmp_path, setup, monkeypatch):
    from tools import download, pack_head

    files, calls = [], []
    monkeypatch.setattr(download, "verified_model", lambda sha, url, path: files.append(path))
    monkeypatch.setattr(pack_head, "pack_head", lambda src, dst, metas: calls.append(metas))
    for name in ["dependencies", "restore_builders"]:
        monkeypatch.setitem(setup, name, lambda *args: None)
    monkeypatch.setitem(setup, "build_engine", lambda *args: calls.append("engine"))
    setup["prepare_models"](tmp_path, tmp_path / "converter")
    assert len(files) == len(set(files)) == 6
    assert calls == [[tmp_path / "v4_0/landmarks/head/edge_xxs"], "engine"]
    assert not any("gmr" in str(f) or "large" in str(f) for f in files)


def test_migration_keeps_user_preferences_and_preserves_previous_file(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app, "cameras", lambda: [])
    previous = tmp_path / "settings-v052.json"
    old = dict(preset=4, show_compact=True, language="en", destinations=[{}, {}],
               use_second=False, profiles={"device|0": {"strength": 143}})
    previous.write_text(json.dumps(old))
    w = app.Window(tmp_path, default_language="ja")
    try:
        assert not hasattr(w, "preset") and not hasattr(w, "model_button")
        assert w.language == "en"
        assert w.profiles["device|0"].strength == 143
        assert "presets" not in w.control.operation("sources", {})
        assert "src/model_ui.py" not in package_windows.FILES
        assert "Hybrid" in w.inference.text()
    finally:
        w.close()
        qt.processEvents()
    assert json.loads(previous.read_bytes()) == old
    saved = json.loads((tmp_path / "settings-v053.json").read_bytes())
    assert "preset" not in saved and "show_compact" not in saved
