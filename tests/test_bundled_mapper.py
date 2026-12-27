import json
from pathlib import Path

import numpy as np

from src import bundled_mapper
from src.calibration import GAZE, Profile
from src.direct_mapper import FOCUS, MapperOverride
from src.mapper_ui import (
    BUNDLED,
    PERSONAL,
    STANDARD,
    STARTUP_FILE,
    MapperDialog,
    remember_mapper,
    startup_mapper,
)
from src.outputs import Motion
from tools.export_bundled_mapper import inference_only


def test_distribution_only_contains_inference_parameters():
    with np.load(bundled_mapper.PATH, allow_pickle=False) as data:
        assert set(data.files) == {
            "schema",
            "channels",
            "center",
            "scale",
            "weights",
            "bias",
            "trained",
            "approved",
            "report",
            "products",
            "projection",
        }
        assert json.loads(data["report"].item()) == {"kind": "iphone", "inference_only": True}
    m = bundled_mapper.load()
    assert m.approved.sum() == 39
    assert m.interactions is not None
    assert m.approved[FOCUS].all()
    assert m.interactions.weights.any(axis=0).all()
    np.testing.assert_array_equal(m.trained, m.approved)
    assert not m.approved[GAZE].any()
    assert not m.weights[:, ~m.approved].any() and not m.bias[~m.approved].any()


def test_export_retains_runtime_outputs_and_discards_private_metadata():
    m = bundled_mapper.load()
    m.trained[:] = True
    m.weights[:, ~m.approved] = 0.2
    m.bias[~m.approved] = 0.35
    m.report.update(training_recordings=["private"], validation_recording="private")
    exported = inference_only(m)
    assert exported.report == {"kind": "iphone", "inference_only": True}
    assert not exported.weights[:, ~m.approved].any()
    assert not exported.bias[~m.approved].any()
    base = Motion(np.linspace(0.01, 0.88, 52), np.zeros(12))
    x = m.center + 0.25 * m.scale
    for axes in (True, False):
        profile = Profile(iphone_axes=axes)
        expected = MapperOverride(m).apply(base, x, profile)
        actual = MapperOverride(exported, bundled=True).apply(base, x, profile)
        np.testing.assert_array_equal(actual.blend, expected.blend)
    assert not np.array_equal(actual.blend, base.blend)


def test_remember_bundled_keeps_personal_file_and_needs_no_file_on_startup(tmp_path):
    cfg = {}
    saved = tmp_path / STARTUP_FILE
    model = MapperOverride(bundled_mapper.load(), bundled=True)
    remember_mapper(tmp_path, cfg, model, True)
    assert not saved.exists()
    assert startup_mapper(tmp_path, cfg).bundled
    saved.write_bytes(b"personal backup")
    remember_mapper(tmp_path, cfg, model, True)
    remember_mapper(tmp_path, cfg, None, False)
    assert startup_mapper(tmp_path, cfg) is None
    assert saved.read_bytes() == b"personal backup"


def test_mapper_tabs_persistence_and_unavailable_asset(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QWidget

    from src import app

    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app, "cameras", list)
    monkeypatch.setattr(app, "Viewfinder", QWidget)
    w = app.Window(tmp_path)
    assert w.mapper_override.bundled and w.mapper_override.teacher
    d = MapperDialog(w)
    assert d.modes.checkedId() == BUNDLED and d.teacher.isChecked()
    d.modes.button(STANDARD).click()
    d.use.click()
    w.set_mapper(d.selection)
    w.close()
    w = app.Window(tmp_path)
    assert w.mapper_override is None
    d = MapperDialog(w)
    assert d.modes.checkedId() == STANDARD and d.teacher.isHidden()
    d.modes.button(BUNDLED).click()
    assert d.use.isEnabled() and d.trial.isHidden()
    assert d.table.rowCount() == 52
    d.teacher.setChecked(False)
    d.remember.setChecked(True)
    d.use.click()
    assert d.selection.bundled
    w.set_mapper(d.selection)
    w.save()
    assert "同梱" in w.mapper_button.text()
    w.close()
    w = app.Window(tmp_path)
    assert w.mapper_override.bundled and not w.mapper_override.teacher
    d = MapperDialog(w)
    assert not d.teacher.isChecked()
    d.modes.button(PERSONAL).click()
    assert not d.use.isEnabled() and not d.training_card.isHidden()
    d.reject()
    assert w.mapper_override.bundled
    w.close()

    broken = Path(tmp_path) / "invalid.npz"
    broken.write_bytes(b"unexpected model")
    monkeypatch.setattr(bundled_mapper, "PATH", broken)
    w = app.Window(tmp_path)
    assert w.mapper_override is None
    d = MapperDialog(w)
    d.modes.button(BUNDLED).click()
    assert not d.use.isEnabled() and "読み込めません" in d.status.text()
    d.reject()
    w.close()
    qt.processEvents()
