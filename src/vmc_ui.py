"""Destination, expression names and head / eye handling for the VMC Protocol output."""

from __future__ import annotations

from typing import ClassVar

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QGridLayout,
    QLineEdit,
    QVBoxLayout,
)

from . import geometry
from .i18n import CheckBox, phrase, tr
from .dialogs import button, combo, label, port, row, slider
from .vmc import OPPOSITE, VPOYO_SHARED, VPOYO_TONGUE, Settings, Stream


class VmcDialog(QDialog):
    TITLES: ClassVar = {
        "names": ("表情の名前", {
            "perfect": "パーフェクトシンク  ·  BrowDownLeft",
            "arkit": "ARKit 名のまま  ·  browDownLeft",
            "standard": "VRM 標準  ·  まばたきと「あいうえお」",
            "vpoyo_shared": "VPOYO  ·  両目共通の視線 ＋ OpenXR 舌4方向",
            "vpoyo": "VPOYO  ·  舌4方向（0.49 口元を使用）",
        }),
        "head": ("頭の向き", {
            "split": "首と頭に分ける",
            "head": "頭だけ",
            "off": "送らない",
        }),
        "eyes": ("視線", {
            "both": "目の骨と表情の両方",
            "bones": "目の骨だけ",
            "blend": "表情だけ",
            "off": "送らない",
        }),
        "basis": ("出力の左右", {
            "preview": "プレビューに合わせる",
            "source": "本人と同じ側を動かす",
            "mirror": "鏡のように動かす",
        }),
    }

    def __init__(self, parent):
        super().__init__(parent)
        self.main = parent
        self.setWindowTitle(tr("VMC  ·  送信の設定"))
        self.setMinimumWidth(540)
        box = QVBoxLayout(self)
        box.setContentsMargins(25, 24, 25, 24)
        box.setSpacing(13)
        box.addWidget(label("VMC Protocol  /  UDP", "h2"))
        self.address = QLineEdit()
        self.address.setAccessibleName(tr("送信先の IPv4"))
        self.port = port(Settings.port)
        self.port.setAccessibleName(tr("送信先のポート"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(11)
        grid.setColumnStretch(1, 1)
        grid.addWidget(label("送信先"), 0, 0)
        grid.addLayout(row((self.address, 1), self.port), 0, 1)
        self.choices = {}
        for i, (key, (title, options)) in enumerate(self.TITLES.items(), 1):
            cb = self.choices[key] = combo([])
            cb.setAccessibleName(title)
            for value, text in options.items():
                cb.addItem(text, value)
            grid.addWidget(label(title), i, 0)
            grid.addWidget(cb, i, 1)
        self.scale = slider(*Settings.EYE_SCALE, Settings.eye_scale)
        self.scale.setAccessibleName(tr("目の骨の動き"))
        self.number = label("", "info")
        self.number.setMinimumWidth(44)
        grid.addWidget(label("目の骨の動き"), len(self.TITLES) + 1, 0)
        grid.addLayout(row((self.scale, 1), self.number), len(self.TITLES) + 1, 1)
        box.addLayout(grid)
        self.extras = CheckBox("口角・口・頬・顎の追加 14 項目も送る")
        self.extras.setToolTip("モデルに同じ名前の表情（カスタム Expression / BlendShapeClip）が必要です。")
        self.count = label("", "sub")
        box.addLayout(row(self.extras, None, self.count, button("項目名をコピー", "link", self.copy)))
        self.note = label(
            "受信アプリで VMC Protocol の受信をオンにし、ポート番号を合わせてください。\n"
            "通常は 39539、バーチャルモーションキャプチャーに送る場合は 39540 です。\n"
            "首が縮む場合は、受信側で骨の「位置」の適用をオフにしてください（回転だけを使います）。\n"
            "目が動きすぎる場合は、視線を「目の骨だけ」か「表情だけ」にします。", "micro"
        )
        self.note.setWordWrap(True)
        box.addWidget(self.note)
        self.vpoyo_note = label(
            phrase("VPOYO で VMC 入力を選び、「表情の割り当てを編集」で次の4項目を設定します。\n")
            + "\n".join(f"{key}   →   {target}" for key, target in VPOYO_TONGUE.items())
            + "\ntongueOut は自動。舌の変換には「OpenXR 差分」のチェックは不要です。\n"
            "えくぼと唇の巻き込みは舌専用になります。通常の送信に戻すときは4項目を自動に戻します。",
            "micro",
        )
        self.vpoyo_note.setWordWrap(True)
        self.vpoyo_note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(self.vpoyo_note)
        self.shared_note = label(
            phrase("VPOYO 1.1 の「表情の割り当てを編集」で、次の8項目を設定します。\n")
            + "\n".join(f"{field}   →   {target}" for _, field, target in VPOYO_SHARED)
            + "\n視線は両目共通です。まばたきは左右別々に動きます。\n"
            "舌出し・左右のえくぼ・上下の唇の巻き込みは「自動」に戻してください。\n"
            "視線は「表情だけ」を推奨します。「OpenXR 差分」はオフでも舌が動きます。",
            "micro",
        )
        self.shared_note.setWordWrap(True)
        self.shared_note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(self.shared_note)
        self.warning = label("", "error")
        box.addWidget(self.warning)
        box.addLayout(row(
            button("初期値に戻す", "link", lambda: self.show_settings(Settings())),
            None,
            button("キャンセル", "", self.reject),
            button("適用", "primary", self.save),
        ))
        self.show_settings(parent.vmc_settings)
        for cb in self.choices.values():
            cb.currentIndexChanged.connect(self.changed)
        self.choices["names"].activated.connect(self.preset_selected)
        self.scale.valueChanged.connect(self.changed)
        self.extras.toggled.connect(self.changed)
        self.address.textChanged.connect(self.changed)
        self.port.valueChanged.connect(self.changed)

    def show_settings(self, settings):
        self.address.setText(settings.host)
        self.port.setValue(settings.port)
        for key, cb in self.choices.items():
            cb.setCurrentIndex(cb.findData(getattr(settings, key)))
        self.scale.setValue(settings.eye_scale)
        self.extras.setChecked(settings.extras)
        self.changed()

    def read(self, **address):
        return Settings(
            **address, eye_scale=self.scale.value(), extras=self.extras.isChecked(),
            **{key: cb.currentData() for key, cb in self.choices.items()},
        )

    def catalog(self):
        try:
            settings = self.read(host=self.address.text().strip(), port=self.port.value())
        except ValueError:
            return Stream(self.read()).catalog()
        return Stream(settings, **self.main.vmc_options(settings)).catalog()

    def preset_selected(self):
        if self.choices["names"].currentData() == "vpoyo_shared":
            eyes = self.choices["eyes"]
            eyes.setCurrentIndex(eyes.findData("blend"))

    def changed(self):
        mode = self.choices["names"].currentData()
        self.note.setVisible(mode not in ("vpoyo", "vpoyo_shared"))
        self.vpoyo_note.setVisible(mode == "vpoyo")
        self.shared_note.setVisible(mode == "vpoyo_shared")
        self.scale.setEnabled(self.choices["eyes"].currentData() in ("both", "bones"))
        self.number.setText(f"{self.scale.value()}%")
        self.count.setText(phrase("表情 {0} 項目", len(self.catalog())))
        self.warning.setText("")

    def copy(self):
        lines = []
        for name, tip in self.catalog():
            channel = geometry.BY_PARAM.get(name.removesuffix(OPPOSITE))
            if channel:
                direction = "反対方向" if name.endswith(OPPOSITE) else channel.positive
                tip = phrase("{0}（{1}）", channel.label, direction)
            lines.append(f"{name}\t{tr(tip)}")
        QApplication.clipboard().setText(
            "\n".join(lines)
        )
        self.count.setText("コピーしました")

    def save(self):
        try:
            self.settings = self.read(host=self.address.text().strip(), port=self.port.value())
        except ValueError:
            self.warning.setText("IPv4アドレスを確認してください。例  127.0.0.1")
            return
        self.accept()
