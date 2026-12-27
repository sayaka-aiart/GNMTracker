"""Display strings for the desktop app. Tracking and output use the original IDs."""

from __future__ import annotations

import re
from functools import lru_cache

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel, QPushButton, QSlider, QSpinBox, QWidget

from .english import ENGLISH

_language = "ja"


def set_language(code):
    global _language
    _language = "en" if code == "en" else "ja"
    return _language


def english(source):
    if isinstance(source, Message):
        return source.en
    # GNM appends a side to the base label when it expands paired channels.
    if isinstance(source, str) and source.endswith(("・左", "・右")) and source not in ENGLISH:
        base = source[:-2]
        if base in ENGLISH:
            return ENGLISH[base] + ENGLISH[source[-2:]]
    return ENGLISH.get(source, source)


def tr(source):
    return english(source) if _language == "en" else str(source)


class Message(str):
    """Preserve a formatted message in both languages until its widget is updated."""

    def __new__(cls, ja, en):
        obj = super().__new__(cls, ja)
        obj.en = en
        return obj

    def __add__(self, other):
        return Message(str(self) + str(other), self.en + english(other))

    def __radd__(self, other):
        return Message(str(other) + str(self), english(other) + self.en)


def phrase(template, *args):
    """Translate a complete template, keeping values separate from the wording."""
    return Message(template.format(*args), english(template).format(*map(english, args)))


def joined(separator, parts):
    parts = list(parts)
    return Message(separator.join(parts), english(separator).join(map(english, parts)))


def literal(value):
    """User file names and device names must be identical in either language."""
    return Message(value, value)


# Camera and VTS workers send already formatted text. Translate only recognized
# complete messages here, without introducing Qt dependencies in the workers.
_STATUS_TEMPLATES = (
    (r"固定露出 1/(\d+) 秒　停止時に元に戻します。", "固定露出 1/{0} 秒　停止時に元に戻します。"),
    (r"VTS で「(.+)」を許可してください", "VTS で「{0}」を許可してください"),
    (r"VTS (\w+) エラー ([\d?]+)", "VTS {0} エラー {1}"),
    (r"Mapper の (\w+) の形式が異なります。", "Mapper の {0} の形式が異なります。"),
    (r"Mapper の (\w+) に異常値があります。", "Mapper の {0} に異常値があります。"),
)


@lru_cache(maxsize=64)
def status(source):
    if not source or source.isascii() or source in ENGLISH:
        return source
    for pattern, template in _STATUS_TEMPLATES:
        match = re.fullmatch(pattern, source)
        if match:
            return phrase(template, *map(literal, match.groups()))
    for prefix in ("固定露出を使えません。元の設定で続行します。 ", "カメラの設定を元に戻せませんでした　"):
        if source.startswith(prefix):
            return phrase(prefix) + status(source[len(prefix):])
    for suffix in (
        "。VBridger などの送信を止めて再開してください。",
        " の登録元または値の範囲が一致しません。",
        "露出が元に戻っていない場合はカメラ側で戻してください。",
    ):
        if source.endswith(suffix):
            return status(source[:-len(suffix)]) + phrase(suffix)
    return source


class Localized:
    """Retain sources on the widget. A language change only updates display properties."""

    def setToolTip(self, source):
        self.source_tip = source
        super().setToolTip(tr(source))

    def setAccessibleName(self, source):
        self.source_name = source
        super().setAccessibleName(tr(source))

    def retranslate(self):
        if hasattr(self, "source_tip"):
            self.setToolTip(self.source_tip)
        if hasattr(self, "source_name"):
            self.setAccessibleName(self.source_name)


class Caption(Localized):
    def __init__(self, title=""):
        super().__init__()
        self.setText(title)

    def setText(self, source):
        self.source_text = source
        super().setText(tr(source))

    def retranslate(self):
        super().retranslate()
        self.setText(self.source_text)


class Label(Caption, QLabel):
    def clear(self):
        self.setText("")


class Button(Caption, QPushButton):
    pass


class CheckBox(Caption, QCheckBox):
    pass


class Slider(Localized, QSlider):
    pass


class SpinBox(Localized, QSpinBox):
    pass


class Combo(Localized, QComboBox):
    """Keep untranslated choices separate from the selected index and Qt user data."""

    def __init__(self):
        super().__init__()
        self.titles = []
        self.tips = {}

    def clear(self):
        self.titles.clear()
        self.tips.clear()
        super().clear()

    def addItem(self, title, userData=None):
        self.titles.append(title)
        super().addItem(tr(title), userData)

    def addItems(self, titles):
        for title in titles:
            self.addItem(title)

    def set_item_tip(self, index, source):
        self.tips[index] = source
        self.setItemData(index, tr(source), Qt.ItemDataRole.ToolTipRole)

    def retranslate(self):
        super().retranslate()
        with QSignalBlocker(self):
            for i, title in enumerate(self.titles):
                self.setItemText(i, tr(title))
            for i, tip in self.tips.items():
                self.set_item_tip(i, tip)


def retranslate(root):
    for widget in root.findChildren(QWidget):
        if isinstance(widget, Localized):
            widget.retranslate()
