"""Editable per-channel response and a second independent UDP destination."""

from __future__ import annotations

import csv
import json

from PySide6.QtCore import QSignalBlocker, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .i18n import Button, CheckBox, Combo, Label, Slider, english, phrase, tr
from . import geometry, openxr, vts_direct
from .outputs import MAPPING, NAMES, Motion, Route
from .paths import MODELS, ROOT
from .widgets import ChannelMeter


def label(title, kind="sub"):
    item = Label(title)
    item.setObjectName(kind)
    return item


def button(title, kind="", callback=None):
    b = Button(title)
    b.setObjectName(kind)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    if callback:
        b.clicked.connect(callback)
    return b


def row(*items):
    layout = QHBoxLayout()
    layout.setSpacing(9)
    for entry in items:
        if entry is None:
            layout.addStretch()
        elif isinstance(entry, tuple):
            layout.addWidget(*entry)
        else:
            layout.addWidget(entry)
    return layout


def slider(low, high, value):
    s = Slider(Qt.Orientation.Horizontal)
    s.setRange(low, high)
    s.setValue(value)
    return s


def panel():
    widget = QFrame()
    widget.setObjectName("card")
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(18, 15, 18, 16)
    layout.setSpacing(10)
    return widget, layout


def combo(items):
    cb = Combo()
    cb.setMinimumContentsLength(4)
    cb.setSizeAdjustPolicy(
        QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    cb.addItems(items)
    return cb


def port(value):
    spin = QSpinBox()
    spin.setRange(1, 65535)
    spin.setValue(value)
    spin.setMinimumWidth(92)
    return spin


class OutputDialog(QDialog):
    puff_values = ("max", "left", "right")

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle(tr("送信先の設定"))
        self.setMinimumWidth(510)
        box = QVBoxLayout(self)
        box.setContentsMargins(25, 24, 25, 24)
        box.setSpacing(14)
        box.addWidget(label("iFacialMocap 互換  /  UDP", "h2"))
        self.lines = []
        self.second = CheckBox("もう1つの受信アプリにも送る")
        for i, r in enumerate(parent.destinations):
            if i:
                self.second.setChecked(parent.use_second)
                box.addWidget(self.second)
            else:
                box.addWidget(label("メインの送信先"))
            host = QLineEdit(r.host)
            p = port(r.port)
            fmt = combo(["v1   ハイフン", "v2   アンパサンド"])
            fmt.setCurrentIndex(int(r.v2))
            fmt.setMinimumWidth(154)
            puff = combo(["強い側（標準）", "左頬のみ", "右頬のみ"])
            puff.setCurrentIndex(self.puff_values.index(r.puff))
            self.lines.append((host, p, fmt, puff))
            box.addLayout(row((host, 1), p, fmt))
            box.addLayout(row(label("cheekPuff に送る値（本人基準）"), (puff, 1)))
        self.second.toggled.connect(self.toggle_second)
        self.toggle_second(self.second.isChecked())
        help_ = label(
            "同じPCでは 127.0.0.1 を使用します。複数のアプリで受ける場合は、\\n受信側もそれぞれ別のポートに設定してください。\\n\\nUDPで送るのは顔・眼球の向き、頭の位置、表情の数値です。\\n別PCに送る場合は信頼できるLAN内の宛先を指定してください。".replace(
                "\\n", "\n"
            )
        )
        box.addWidget(help_)
        self.warning = label("", "error")
        box.addWidget(self.warning)
        box.addLayout(
            row(
                button("VBridger の初期値", "link", self.reset),
                None,
                button("キャンセル", "", self.reject),
                button("適用", "primary", self.save),
            )
        )

    def toggle_second(self, on):
        for c in self.lines[1]:
            c.setEnabled(on)

    def reset(self):
        ip, p, v, puff = self.lines[0]
        ip.setText("127.0.0.1")
        p.setValue(49983)
        v.setCurrentIndex(0)
        puff.setCurrentIndex(0)
        self.second.setChecked(False)

    def save(self):
        try:
            self.routes = [
                Route(
                    ip.text().strip(),
                    p.value(),
                    bool(fmt.currentIndex()),
                    self.puff_values[puff.currentIndex()],
                )
                for ip, p, fmt, puff in self.lines
            ]
        except ValueError:
            self.warning.setText("IPv4アドレスを確認してください。例  127.0.0.1")
            return
        if (
            self.second.isChecked()
            and self.routes[0].host == self.routes[1].host
            and self.routes[0].port == self.routes[1].port
        ):
            self.warning.setText("同じ宛先に重複して送信できません。")
            return
        self.accept()


class DirectEyesDialog(QDialog):
    MODES = {
        "compact": "自然  ·  VTS 入力 0.165 ～ 0.565",
        "full": "自然  ·  VTS 入力 0 ～ 1",
        "legacy": "従来  ·  0.46 の開閉",
    }
    TITLES = {"rest": "通常時の開き", "blink": "閉じる感度", "squint": "目細めの強さ", "wide": "見開きの強さ"}

    def __init__(self, parent):
        super().__init__(parent)
        self.host = parent
        self.setWindowTitle(tr("VTube Studio  ·  直接接続の目元"))
        self.setMinimumWidth(490)
        box = QVBoxLayout(self)
        box.setContentsMargins(22, 20, 22, 20)
        box.setSpacing(14)
        self.mode = combo([])
        for key, title in self.MODES.items():
            self.mode.addItem(title, key)
        self.mode.setCurrentIndex(self.mode.findData(parent.direct_eyes.mode))
        box.addLayout(row(label("目の開閉", "h2"), (self.mode, 1)))
        box.addWidget(label(
            "モデルの EyeOpenLeft / Right の入力範囲に合わせて選びます。\n"
            "送信中もすぐに反映されます。VTS 側の設定は変更しません。", "micro"
        ))
        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(12)
        self.controls = {}
        for i, (key, title) in enumerate(self.TITLES.items()):
            control = slider(*vts_direct.EyeResponse.RANGES[key], getattr(parent.direct_eyes, key))
            control.setAccessibleName(tr(title))
            number = label("", "info")
            number.setMinimumWidth(50)
            number.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.controls[key] = (control, number)
            grid.addWidget(label(title), i, 0)
            grid.addWidget(control, i, 1)
            grid.addWidget(number, i, 2)
            control.valueChanged.connect(self.changed)
        grid.setColumnStretch(1, 1)
        box.addLayout(grid)
        box.addWidget(label(
            "自然では左右別々に、まばたき・目細め・見開きを組み合わせます。\n"
            "従来ではまばたきだけで開閉し、目細めは個別に送ります。", "micro"
        ))
        box.addLayout(row(button("初期値に戻す", "link", self.reset), None, button("閉じる", "primary", self.accept)))
        self.mode.currentIndexChanged.connect(self.changed)
        self.changed()

    def reset(self):
        default = vts_direct.DEFAULT_EYES
        with QSignalBlocker(self.mode):
            self.mode.setCurrentIndex(self.mode.findData(default.mode))
        for key, (control, _) in self.controls.items():
            with QSignalBlocker(control):
                control.setValue(getattr(default, key))
        self.changed()

    def changed(self):
        mode = self.mode.currentData()
        options = {}
        for key, (control, number) in self.controls.items():
            control.setEnabled(mode != "legacy")
            number.setText(f"{control.value()}%" if mode != "legacy" else "—")
            options[key] = control.value()
        self.host.set_direct_eyes(vts_direct.EyeResponse(mode=mode, **options))


class OrientationDialog(QDialog):
    BASES = {
        "preview": "プレビューに合わせる",
        "source": "元映像に合わせる",
        "mirror": "鏡像にする（元映像の左右をすべて反転）",
        "tracking": "トラッキング設定に従う",
    }
    AXES = (
        ("gaze_x", "視線の左右", "EyeLeftX / EyeRightX"),
        ("roll", "顔の傾き Z", "FaceAngleZ"),
        ("yaw", "顔の左右向き X", "FaceAngleX"),
        ("position_x", "顔の横移動", "FacePositionX"),
        ("mouth_x", "口の横移動", "MouthX / MTMouthX"),
        ("jaw_x", "顎の横移動", "MTJawX"),
    )

    def __init__(self, parent):
        super().__init__(parent)
        self.host = parent
        self.setWindowTitle(tr("VTube Studio  ·  直接接続の左右設定"))
        self.setMinimumWidth(520)
        box = QVBoxLayout(self)
        box.setContentsMargins(22, 20, 22, 20)
        box.setSpacing(13)
        box.addWidget(label("「プレビューに合わせる」では、画面上部の「左右反転」で映像とモデルが一緒に切り替わります。"))
        self.basis = combo([])
        for key, title in self.BASES.items():
            self.basis.addItem(title, key)
        self.basis.setCurrentIndex(self.basis.findData(parent.direct_basis))
        box.addLayout(row(label("左右の基準", "h2"), (self.basis, 1)))
        self.summary = label("", "sub")
        box.addWidget(self.summary)
        box.addWidget(label(
            "鏡像では顔の向き・傾き・横移動と視線が反転し、ウインク・眉・口角・頬も左右が替わります。\n"
            "横視線と顔の傾き Z は VTS の標準設定に合わせて変換します。通常は下のチェックは不要です。", "micro"
        ))
        self.individual = QWidget()
        grid = QGridLayout(self.individual)
        grid.setContentsMargins(0, 4, 0, 4)
        grid.setVerticalSpacing(10)
        grid.addWidget(label("追加で反転する項目", "h2"), 0, 0)
        grid.addWidget(label("VTS 入力名", "micro"), 0, 1)
        self.checks = {}
        for i, (key, name, inputs) in enumerate(self.AXES, 1):
            check = self.checks[key] = CheckBox(name)
            grid.addWidget(check, i, 0)
            grid.addWidget(label(inputs, "info"), i, 1)
        box.addWidget(self.individual)
        box.addWidget(label("未反転の正面映像では本人の右目（R）が画面左、鏡像では画面右に見えます。", "micro"))
        box.addLayout(row(
            button("追加の反転を解除", "link", lambda: self.apply(vts_direct.Orientation())),
            None, button("閉じる", "", self.accept),
        ))
        self.apply(parent.orientation)
        self.basis.currentIndexChanged.connect(self.changed)
        for check in self.checks.values():
            check.toggled.connect(self.changed)

    def apply(self, orientation):
        # Change the live sender just once when clearing multiple overrides.
        for key, check in self.checks.items():
            with QSignalBlocker(check):
                check.setChecked(getattr(orientation, key))
        self.changed()

    def changed(self):
        axes = {key: check.isChecked() for key, check in self.checks.items()}
        self.host.set_orientation(vts_direct.Orientation(**axes), self.basis.currentData())
        preview = self.host.mirror.isChecked()
        output = self.host.profile.iphone_axes ^ self.host.orientation.mirror
        self.summary.setText(
            phrase("プレビュー　{0}　　　VTS　{1}", '鏡像' if preview else '元映像', '鏡像' if output else '元映像')
        )


def direct_input_rows(keys, xr, available, rules=None, registered=None):
    """Use the same channel selection as the sender, even before connecting."""
    ids = vts_direct.values(Motion.rest(), openxr=xr, geometry_keys=keys)
    catalog = {}
    try:
        with (ROOT / "parameters.csv").open(encoding="utf-8-sig", newline="") as f:
            for item in csv.reader(f):
                if len(item) >= 4 and item[0].startswith("VTS "):
                    catalog[item[1]] = item[2], item[3]
    except (OSError, UnicodeError, csv.Error):
        pass  # The sender's input IDs still work without the reference file.
    catalog.update((c.param, (c.label, "−1〜1" if c.low else "0〜1"))
                   for c in geometry.selection(keys))
    if xr:
        catalog.update((name, (tip, "0〜1")) for _, name, tip in openxr.CHANNELS)
    for name in ids:
        rule = rules.get(name) if rules else None
        if rule and not rule.enabled:
            continue
        target = rule.target if rule and rule.target else name
        if available is None or target in available:
            tip, unit = catalog.get(name, ("", ""))
            if rule:
                bounds = rule.bounds or (registered or {}).get(target)
                if bounds:
                    unit = f"{bounds[0]:g} … {bounds[1]:g}"
                if rule.invert:
                    unit += " ↔"
            yield target, tip, unit


class DirectInputsDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle(tr("VTube Studio  ·  直接接続の入力名"))
        self.resize(720, 540)
        box = QVBoxLayout(self)
        box.setContentsMargins(22, 20, 22, 20)
        box.setSpacing(12)
        link = parent.direct
        available = link.available_inputs if link else None
        self.title = "送信する入力" if available is not None else "入力候補"
        self.count = label("", "h2")
        box.addLayout(row(self.count, None, label(
            "開いた時点の接続内容" if available is not None else "接続後に開くと使用可能な入力だけを表示",
            "micro",
        )))
        box.addWidget(label(
            "VTS の「モデル設定」で下の入力名を選び、モデルの出力に割り当てます。\n"
            "横視線の例　EyeRightX  →  ParamEyeBallX　　出力名はモデルにより異なります。"
        ))
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("動き・入力名で検索　例　横視線 / 頬 / EyeRightX"))
        self.search.setClearButtonEnabled(True)
        box.addWidget(self.search)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        grid = QGridLayout()
        grid.setColumnStretch(0, 1)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(9)
        for col, title in enumerate(("VTS 入力名", "動き", "範囲・単位")):
            grid.addWidget(label(title, "micro"), 0, col)
        self.rows = []
        registry = link.registry if link else parent.vts_registry
        inputs = direct_input_rows(parent.selected_geometry(), parent.openxr.isChecked(), available,
                                   parent.output_rules(), registry[1])
        for i, (name, tip, unit) in enumerate(inputs, 1):
            cells = (label(name, "info"), label(tip), label(unit, "micro"))
            cells[0].setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
            )
            for col, cell in enumerate(cells):
                cell.setTextFormat(Qt.TextFormat.PlainText)
                grid.addWidget(cell, i, col)
            self.rows.append((" ".join((name, tip, english(tip))).casefold(), cells))
        grid.setRowStretch(len(self.rows) + 1, 1)
        content = QWidget()
        content.setLayout(grid)
        scroll.setWidget(content)
        box.addWidget(scroll, 1)
        box.addLayout(row(label("入力名はコピーできます。変更は送信停止後に「割り当て」で行います。", "micro"),
                          None, button("閉じる", "", self.accept)))
        self.search.textChanged.connect(self.filter_rows)
        self.filter_rows("")

    def filter_rows(self, query):
        query = query.strip().casefold()
        count = 0
        for key, cells in self.rows:
            match = query in key
            count += match
            for cell in cells:
                cell.setVisible(match)
        self.count.setText(phrase("{0}　{1} / {2}", self.title, count, len(self.rows)))


class GainDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle(tr("表情ごとの調整"))
        self.resize(884, 685)
        self.host = parent
        self.profile = parent.profile
        outer = QVBoxLayout(self)
        outer.setSpacing(14)
        outer.setContentsMargins(22, 20, 22, 20)
        self.tabs = QButtonGroup(self)
        tabs = []
        for i, text in enumerate(
            ("ARKit   52", "OpenXR 差分   22", "GNM 独自   83", "OpenXR 計測値   68")
        ):
            tab = button(text, "gainTab")
            tab.setCheckable(True)
            self.tabs.addButton(tab, i)
            tabs.append(tab)
        tabs[0].setChecked(True)
        self.reset_btn = button("このタブを100%に戻す", "link", self.reset)
        outer.addLayout(row(*tabs, None, self.reset_btn))
        self.search = QLineEdit()
        self.region = combo(
            [
                "全部位",
                "選択中",
                "優先",
                "眉",
                "目",
                "口",
                "歯・顎",
                "頬・鼻",
                "舌",
                "実験",
            ]
        )
        self.region.setMinimumWidth(112)
        outer.addLayout(row((self.search, 1), self.region))
        signs = []
        for i, axis in enumerate(["上下", "左右", "傾き"]):
            check = CheckBox(phrase("{0}を反転", axis))
            check.setChecked(self.profile.signs[i] < 0)
            check.toggled.connect(lambda on, k=i: self.flip(k, on))
            signs.append(check)
        self.signs = QWidget()
        self.signs.setLayout(row(label("頭の回転"), None, *signs))
        self.signs.layout().setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.signs)
        self.iphone_axes = CheckBox("左右を iPhone に合わせる")
        self.iphone_axes.setToolTip(
            "顔の左右回転・傾き・位置と、両目・口・顎・左右の表情をまとめて反転します。"
            "カメラが鏡像の場合や従来のモデルで動きが逆になる場合はオフにしてください。"
            "プレビュー映像と OpenXR 計測値は変わりません。"
        )
        self.expression_response = CheckBox("目・眉・頬・口元を補正")
        self.expression_response.setToolTip(
            "正面を登録すると、両頬の小さな変化と唇の形から、頬の膨らみと口すぼめを区別します。"
            "両頬を登録済みの場合はその測定範囲を優先します。\n"
            "口を閉じて片側へ圧が移る動きから、頬の膨らみ始めを補います。\n"
            "上を見たときは直前のまぶたの縮みも使い、目の細め方を左右別に補正します。\n"
            "上まつげの揺れを抑え、わずかな見開きが続くと左右別に感度を戻します。\n"
            "まばたきとはっきりした見開きにはすぐに反応します。\n"
            "眉下げや、唇の閉じ方に応じた口の開きも補正します。\n"
            "眉・まぶた・頬の動きを左右別に確認し、笑顔とえくぼ、唇の押し合わせと口の横移動を区別します。\n"
            "口と顎の左右の動きや顔の傾きに伴う口角下げを調整します。"
        )
        self.iphone_axes.setChecked(self.profile.iphone_axes)
        self.expression_response.setChecked(self.profile.expression_response)
        for option in (self.iphone_axes, self.expression_response):
            option.toggled.connect(self.update_response)
        outer.addLayout(row(self.iphone_axes, self.expression_response, None))
        self.selection = QWidget()
        self.counter = label("", "info")
        self.pick18 = button("優先 18", "link", lambda: self.pick(geometry.PRIMARY))
        self.pick65 = button("標準 65", "link", lambda: self.pick(geometry.STANDARD))
        self.selection.setLayout(
            row(
                label("VTS 送信候補"),
                self.counter,
                None,
                self.pick18,
                self.pick65,
                button("選択解除", "link", lambda: self.pick(())),
            )
        )
        self.selection.layout().setContentsMargins(0, 0, 0, 0)
        self.selection.setEnabled(not parent.send.isChecked())
        self.selection.setToolTip(
            tr("上限は65項目です。VTS登録後に選択を外しても登録済みの入力は残ります。")
        )
        outer.addWidget(self.selection)
        area = self.area = QScrollArea()
        area.setWidgetResizable(True)
        content = QWidget()
        grid = self.grid = QGridLayout(content)
        grid.setContentsMargins(0, 4, 15, 4)
        grid.setVerticalSpacing(8)
        self.rows = []
        for i, n in enumerate(NAMES):
            meter = ChannelMeter(n)
            scale = slider(0, 300, round(100 * self.profile.gains[i]))
            val = label(f"{scale.value()}%", "info")
            val.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            val.setMinimumWidth(49)
            item = (label(n, ""), meter, scale, val)
            for j, c in enumerate(item):
                grid.addWidget(c, i, j)
            scale.valueChanged.connect(lambda v, k=i: self.gain(k, v))
            self.rows.append(item)
        self.xr_rows = []
        self.xr_search = []
        for i, (name, param, tip) in enumerate(openxr.CHANNELS):
            parent_name = next(
                (key for key, parts in MAPPING.items() if name in parts), ""
            )
            caption = label(tip, "")
            code = label(param, "micro")
            code.setContentsMargins(10, 0, 0, 0)
            code.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            caption.setToolTip(phrase("{0}  /  {1}", name, parent_name or "ARKit に該当なし"))
            code.setToolTip("VTS の入力名（選択してコピーできます）")
            scale = slider(0, 300, round(100 * self.profile.xr_gains[i]))
            scale.setAccessibleName(tr(tip))
            val = label(f"{scale.value()}%", "info")
            val.setMinimumWidth(49)
            val.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            item = (caption, ChannelMeter(name), scale, val, code)
            for j, c in enumerate(item):
                grid.addWidget(c, len(NAMES) + i, j)
            scale.valueChanged.connect(lambda v, k=i: self.xr_gain(k, v))
            self.xr_rows.append(item)
            self.xr_search.append(" ".join((name, param, tip, english(tip), parent_name)))
        self.geo_rows, self.geo_search = [], []
        start = len(NAMES) + len(self.xr_rows)
        for i, c in enumerate(geometry.CHANNELS):
            caption = CheckBox(phrase(c.label) + (" ＊" if c.tag == "実験" else ""))
            caption.setToolTip(phrase("{0} / {1}　正方向は{2}\n{3}", c.region, c.tag, c.positive, c.note))
            caption.setChecked(c.key in parent.geometry_keys)
            caption.toggled.connect(lambda on, k=i: self.toggle_geo(k, on))
            scale = slider(0, 300, round(100 * self.profile.geometry_gains[i]))
            scale.setAccessibleName(c.label)
            scale.setMinimumWidth(105)
            scale.valueChanged.connect(lambda v, k=i: self.geo_gain(k, v))
            meter = ChannelMeter(
                {"目": "eye", "口": "mouth", "歯・顎": "jaw", "舌": "tongue"}.get(
                    c.region, c.key
                ),
                signed=c.low < 0,
            )
            meter.setAccessibleName(tr(c.label))
            code = label(c.param, "micro")
            code.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            code.setToolTip(caption.toolTip())
            number = label("0", "info")
            number.setMinimumWidth(42)
            percent = label(f"{scale.value()}%", "info")
            percent.setMinimumWidth(50)
            item = (caption, meter, scale, percent, code, number)
            for j, w in enumerate(item):
                grid.addWidget(w, start + i, (0, 1, 3, 4, 5, 2)[j])
            self.geo_rows.append(item)
            terms = (c.label, c.param, c.region, c.tag, c.positive)
            self.geo_search.append(" ".join((*terms, *map(english, terms))))
        self.raw_rows, self.raw_search = [], []
        self.raw_names = json.loads(
            (MODELS / "mapper/metadata.json").read_text(encoding="utf8")
        )["output_expression_names"]
        start += len(self.geo_rows)
        for i, name in enumerate(self.raw_names):
            ark = next((key for key, parts in MAPPING.items() if name in parts), "—")
            param = next((v for n, v, _ in openxr.CHANNELS if n == name), "—")
            item = (
                label(name, ""),
                ChannelMeter(name),
                label("0", "info"),
                label(ark),
                label(param, "micro"),
            )
            for j, w in enumerate(item):
                grid.addWidget(w, start + i, j)
            self.raw_rows.append(item)
            self.raw_search.append(" ".join((name, ark, param)))
        grid.setColumnStretch(2, 1)
        grid.setColumnStretch(3, 1)
        grid.setRowStretch(start + len(self.raw_rows), 1)
        self.region.currentIndexChanged.connect(lambda: self.filter(self.search.text()))
        self.refresh_selection()
        self.search.textChanged.connect(self.filter)
        area.setWidget(content)
        outer.addWidget(area, 1)
        self.hint = label("")
        self.hint.setWordWrap(True)
        self.tabs.idClicked.connect(self.select_tab)
        self.select_tab(0)
        outer.addLayout(
            row(
                (self.hint, 1),
                button("全項目一覧", "link", self.open_catalog),
                button("閉じる", "primary", self.accept),
            )
        )

    def open_catalog(self):
        path = ROOT / "parameters.html"
        if not path.is_file() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.hint.setText("一覧を開けませんでした。アプリのフォルダー内の parameters.csv を確認してください。")

    def select_tab(self, index):
        self.grid.setColumnStretch(2, int(index in (0, 1)))
        self.grid.setColumnStretch(3, int(index in (2, 3)))
        self.search.clear()
        self.signs.setVisible(index in (0, 1))
        self.region.setVisible(index == 2)
        self.selection.setVisible(index == 2)
        self.reset_btn.setVisible(index != 3)
        self.search.setPlaceholderText(
            tr("動き・VTS 入力名で絞り込み  例  舌 / lip / GNMXR"
            if index
            else "名前で絞り込み  例  eyeBlink / mouth / jaw")
        )
        self.hint.setText(
            "右端は VTS の入力名です。直接接続または併用で「OpenXR 差分」をオンにして送信します。"
            if index
            else "メーターは出力値、スライダーは感度です。調整は即時反映されます。"
        )
        if index == 2:
            self.search.setPlaceholderText(tr("独自項目を検索　例　眉頭 / 舌 / LidTop"))
            self.hint.setText(
                "送信停止中に選択し、外部出力の「GNM 独自」をオンにします。数値は100倍表示。＊は実験項目。"
            )
        elif index == 3:
            self.search.setPlaceholderText(tr("OpenXR名 / ARKit名 / VTS入力名"))
            self.hint.setText(
                "左からOpenXR名、補正前の計測値（100倍）、ARKitの変換先、差分のVTS入力名。ここは表示専用です。"
            )
        self.filter("")
        self.area.verticalScrollBar().setValue(0)
        if self.host.last:
            self.show_levels(self.host.last.motion)

    def filter(self, s):
        query = s.lower().strip()
        group = self.region.titles[self.region.currentIndex()]
        for index, (names, rows) in enumerate(
            (
                (NAMES, self.rows),
                (self.xr_search, self.xr_rows),
                (self.geo_search, self.geo_rows),
                (self.raw_search, self.raw_rows),
            )
        ):
            for i, (name, items) in enumerate(zip(names, rows, strict=True)):
                show = index == self.tabs.checkedId() and query in name.lower()
                if show and index == 2:
                    c = geometry.CHANNELS[i]
                    show = group in ("全部位", c.region, c.tag) or (
                        group == "選択中" and items[0].isChecked()
                    )
                for w in items:
                    w.setVisible(show)

    def refresh_selection(self):
        n = len(self.host.geometry_keys)
        self.counter.setText(f"{n} / 65")
        for item in self.geo_rows:
            item[0].setEnabled(
                not self.host.send.isChecked() and (n < 65 or item[0].isChecked())
            )

    def pick(self, indices):
        if self.host.send.isChecked():
            return
        selected = set(indices)
        if len(selected) > 65:
            return
        for i, item in enumerate(self.geo_rows):
            item[0].blockSignals(True)
            item[0].setChecked(i in selected)
            item[0].blockSignals(False)
        self.host.geometry_keys = tuple(
            key for i, key in enumerate(geometry.KEYS) if i in selected
        )
        if not selected:
            self.host.geo.setChecked(False)
        self.refresh_selection()
        self.host.output_line()
        self.filter(self.search.text())

    def toggle_geo(self, k, on):
        self.pick([i for i, item in enumerate(self.geo_rows) if item[0].isChecked()])

    def geo_gain(self, k, v):
        self.geo_rows[k][3].setText(f"{v}%")
        self.profile.geometry_gains[k] = v / 100
        self.host.changed()

    def flip(self, k, on):
        self.profile.signs[k] = -1 if on else 1
        self.host.changed()

    def update_response(self):
        self.profile.iphone_axes = self.iphone_axes.isChecked()
        self.profile.expression_response = self.expression_response.isChecked()
        self.host.changed()

    def gain(self, k, v):
        self.rows[k][3].setText(f"{v}%")
        self.profile.gains[k] = v / 100
        self.host.changed()

    def xr_gain(self, k, v):
        self.xr_rows[k][3].setText(f"{v}%")
        self.profile.xr_gains[k] = v / 100
        self.host.changed()

    def reset(self):
        for item in (self.rows, self.xr_rows, self.geo_rows, ())[self.tabs.checkedId()]:
            item[2].setValue(100)

    def show_levels(self, motion):
        if self.tabs.checkedId() == 2:
            for v, r in zip(geometry.output(motion), self.geo_rows, strict=True):
                value = round(v * 100)
                r[1].setValue(value)
                r[5].setText(f"{value:+d}" if value else "0")
            return
        if self.tabs.checkedId() == 3:
            raw = motion.native_xr if motion.native_xr is not None else (0,) * 68
            for v, r in zip(raw, self.raw_rows, strict=True):
                value = round(v * 100)
                r[1].setValue(value)
                r[2].setText(str(value))
            return
        for v, r in zip(openxr.output(motion), self.xr_rows, strict=True):
            r[1].setValue(round(100 * v))
        for v, r in zip(motion.blend, self.rows):
            r[1].setValue(round(100 * v))
