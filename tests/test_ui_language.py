"""The desktop language is a display preference, independent of the tracking session."""

import json
import re
from string import Formatter
from unittest.mock import Mock

import pytest
from PySide6.QtWidgets import QApplication

from src import app, geometry, openxr
from src.compare_ui import CompareDialog, LABELS
from src.dialogs import DirectInputsDialog, GainDialog
from src.english import ENGLISH
from src.i18n import english, set_language, status
from src.runtime import Source
from src.vmc_ui import VmcDialog
from tools import package_windows


@pytest.fixture
def window(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    # Deliberately use a camera name which also occurs in the translation catalog.
    monkeypatch.setattr(app, "cameras", lambda: [Source("標準", "device", camera=True)])
    monkeypatch.setattr(app, "SAMPLES", ["demo.mp4"])
    w = app.Window(tmp_path)
    yield w
    w.close()
    qt.processEvents()
    set_language("ja")


def test_language_round_trip_preserves_settings_and_camera(window):
    w = window
    assert w.language_button.text() == "English"
    w.mode.setCurrentIndex(w.mode.findData("direct"))
    w.mirror.setChecked(False)
    w.strength.setValue(124)
    w.openxr.setChecked(True)
    w.save()
    saved = json.loads(w.prefs.read_text(encoding="utf8"))
    w.language_button.click()
    assert w.language_button.text() == "日本語"
    assert w.start.text() == "Start tracking"
    assert w.source.currentText() == w.source.toolTip() == "標準"
    assert w.source.itemText(1).startswith("Demo 1")
    assert w.mode.currentData() == "direct"
    assert w.mirror.text() == "Mirror ○"
    assert json.loads(w.prefs.read_text(encoding="utf8")) == {**saved, "language": "en"}
    w.close()
    restored = app.Window(w.prefs.parent)
    try:
        assert restored.start.text() == "Start tracking"
        assert restored.mode.currentData() == "direct"
        assert restored.strength.value() == 124
        assert restored.openxr.isChecked() and not restored.mirror.isChecked()
        restored.mirror.click()
        restored.language_button.click()
        assert restored.mirror.text() == "左右反転 ●"
        assert restored.start.text() == "トラッキング開始"
        assert restored.source.itemText(1).startswith("デモ 1")
        assert json.loads(restored.prefs.read_text(encoding="utf8"))["language"] == "ja"
    finally:
        restored.close()


@pytest.mark.parametrize("setup, expected", [("en", "en"), ("ja", "ja"), ("unknown", "ja")])
def test_setup_language_initializes_only_an_unsaved_preference(window, setup, expected):
    # A profile from before the language switch existed still carries user settings.
    window.strength.setValue(121)
    window.close()
    prefs = window.prefs
    old = json.loads(prefs.read_text(encoding="utf8"))
    old.pop("language", None)
    prefs.write_text(json.dumps(old), encoding="utf8")
    first = app.Window(prefs.parent, default_language=setup)
    try:
        assert first.language == expected
        assert first.start.text() == ("Start tracking" if expected == "en" else "トラッキング開始")
        assert first.strength.value() == 121
    finally:
        first.close()
    assert json.loads(prefs.read_text(encoding="utf8"))["language"] == expected

    other = "ja" if expected == "en" else "en"
    updated = app.Window(prefs.parent, default_language=other)
    try:
        assert updated.language == expected
        updated.language_button.click()
        assert updated.language == other
    finally:
        updated.close()


def test_switch_keeps_comparison_and_emits_no_tracking_commands(window, monkeypatch):
    w = window
    w.source.setCurrentIndex(1)
    w.comparison = d = CompareDialog(w)
    d.ip.setText("192.168.1.11")
    d.group.setCurrentIndex(1)
    d.shift.setValue(40)
    d.table.selectRow(2)
    store = d.store
    command = Mock()
    monkeypatch.setattr(w, "command", command)
    for _ in range(2):
        w.language_button.click()
        assert w.source.toolTip() == w.source.currentText() == "Demo 1   /   GNM sample"
        assert d.table.horizontalHeaderItem(0).text() == "Channel"
        assert d.shift.value() == 40 and "40 ms" in d.direction.text()
        assert d.ip.text() == "192.168.1.11" and d.store is store
        assert d.group.currentIndex() == 1 and d.table.currentRow() == 2
        w.language_button.click()
        assert d.table.horizontalHeaderItem(0).text() == "項目"
        assert d.shift.value() == 40 and "遅い設定" in d.direction.text()
    command.assert_not_called()


def test_localized_search_and_output_ids(window):
    w = window
    w.language_button.click()
    gains = GainDialog(w)
    gains.tabs.button(2).click()
    gains.region.setCurrentIndex(gains.region.findText("Brows"))
    gains.search.setText("inner brow height")
    assert [geometry.KEYS[i] for i, row in enumerate(gains.geo_rows)
            if not row[0].isHidden()] == ["BrowInnerYL", "BrowInnerYR"]
    gains.tabs.button(1).click()
    for query in ("tongue", "舌"):
        gains.search.setText(query)
        assert sum(not row[0].isHidden() for row in gains.xr_rows) == 4
    gains.close()
    direct = DirectInputsDialog(w)
    direct.search.setText("horizontal gaze")
    assert {row[0].text() for _, row in direct.rows if not row[0].isHidden()} == {"EyeLeftX", "EyeRightX"}
    direct.close()
    vmc = VmcDialog(w)
    for key, combo in vmc.choices.items():
        assert combo.currentData() == getattr(w.vmc_settings, key)
    vmc.close()


def test_catalog_covers_channels_and_formatted_diagnostics():
    japanese = re.compile("[ぁ-んァ-ヶ一-龠]")
    labels = [*LABELS.values(), *openxr.TIPS]
    for channel in geometry.CHANNELS:
        labels.extend((channel.label, channel.positive, channel.note, channel.tag, channel.region))
    assert not [label for label in labels if japanese.search(english(label))]
    for source, translated in ENGLISH.items():
        def fields(template):
            return sorted((key, spec) for _, key, spec, _ in Formatter().parse(template) if key is not None)

        assert fields(source) == fields(translated), source
    assert "1/64 s" in english(status("固定露出 1/64 秒　停止時に元に戻します。"))
    assert english(status("VTS で「GNM Tracker Direct」を許可してください")) == "Allow “GNM Tracker Direct” in VTS"
    assert {"src/i18n.py", "src/english.py"} <= set(package_windows.FILES)
