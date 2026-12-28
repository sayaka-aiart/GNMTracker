"""Edit a private copy of one destination's output presets while sending is stopped."""

from __future__ import annotations

import threading
from queue import Empty, SimpleQueue

from PySide6.QtCore import QLocale, QSignalBlocker, QSize, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QCompleter,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHeaderView,
    QLineEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from . import assignments as mapping
from . import geometry, vmc, vts_direct
from .dialogs import button, combo, direct_input_rows, label, panel, row
from .i18n import CheckBox, english, literal, phrase, status, tr
from .vts import VtsError

GROUPS = ("眉", "目", "口", "頬・鼻", "歯・顎", "舌", "その他")
EXAMPLES = ("高さ・角度", "まばたき・視線", "開閉・口角・唇", "頬の膨らみ・小鼻",
            "顎の開き・左右", "舌出し・上下左右", "頭の向き・位置")


def group_for(key, tip):
    channel = geometry.BY_PARAM.get(key.removesuffix(vmc.OPPOSITE))
    if channel:
        return channel.region
    # Some VPOYO presets carry tongue motion in ARKit eye or mouth slots.
    if "GNMXRTongue" in tip:
        return "舌"
    name = key.lower()
    if "brow" in name:
        return "眉"
    if any(s in name for s in ("eye", "blink", "look")):
        return "目"
    if "tongue" in name:
        return "舌"
    if "cheek" in name or "nose" in name:
        return "頬・鼻"
    if "jaw" in name:
        return "歯・顎"
    if "mouth" in name or "lip" in name or key in vmc.VOWELS:
        return "口"
    return "その他"


def catalog(host, settings):
    keys = host.geometry_keys if host.geo.isChecked() else ()
    xr = host.openxr.isChecked()
    if settings is None:
        tips = {name: tip for name, tip, _ in direct_input_rows((), True, None)}
        tips.update((c.param, c.label) for c in geometry.CHANNELS)
        selected = {n for n, *_ in direct_input_rows(host.selected_geometry(), xr, None)}
    else:
        tips = dict(vmc.all_expressions(settings.names))
        selected = set(vmc.Stream(settings, openxr=xr, geometry_keys=keys).names)
        for key in tips:
            channel = geometry.BY_PARAM.get(key.removesuffix(vmc.OPPOSITE))
            if channel:
                direction = "反対方向" if key.endswith(vmc.OPPOSITE) else channel.positive
                tips[key] = phrase("{0}（{1}）", channel.label, direction)
    return tips, selected


def span_text(span):
    return f"{span[0]:g} … {span[1]:g}"


def spin(direct):
    field = QDoubleSpinBox()
    field.setLocale(QLocale.c())
    field.setDecimals(5)
    field.setRange(*((-1e6, 1e6) if direct else (0., 1.)))
    field.setSingleStep(.05)
    field.setKeyboardTracking(False)
    return field


class AssignmentDialog(QDialog):
    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.direct = host.mode.currentData() == "direct"
        settings = None if self.direct else host.vmc_settings
        self.key, self.active, self.presets = host.output_bank(settings)
        self.kind = "direct" if self.direct else "vmc:" + settings.names
        self.tips, self.selected = catalog(host, settings)
        self.rules = {}
        self.groups, self.items = {}, {}
        self.source = None
        self.loading = False
        self.model, self.registered = host.vts_registry if self.direct else ("", {})
        self.stop = threading.Event()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.finished.connect(self.shutdown)
        self.setWindowTitle(tr("送信パラメーターの割り当て"))
        self.resize(1040, 658)
        box = QVBoxLayout(self)
        box.setContentsMargins(20, 18, 20, 16)
        box.setSpacing(12)
        dest = "VTube Studio  /  Direct" if self.direct else (
            f"VMC  /  {settings.host}:{settings.port}  /  {settings.names}")
        self.read = button("VTS から取得", "link", self.fetch)
        self.read.setVisible(self.direct)
        self.connection = label("", "micro")
        self.connection.setTextFormat(Qt.TextFormat.PlainText)
        box.addLayout(row(label("送信パラメーターの割り当て", "h2"), label(dest, "micro"),
                          None, self.connection, self.read))
        self.picker = combo([])
        self.picker.setMinimumWidth(145)
        self.picker.activated.connect(self.switch)
        self.name = QLineEdit()
        self.name.setMaxLength(80)
        self.name.setToolTip(tr("別の名前で適用すると、元のプリセットを残して保存します。"))
        self.remove = button("削除", "link", self.delete)
        box.addLayout(row(label("プリセット"), (self.picker, 2), self.remove,
                          label("モデル名・保存名"), (self.name, 2),
                          button("読み込み", "link", self.load_file),
                          button("書き出し", "link", self.save_file)))
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("動き・標準名・送信名で検索"))
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter)
        self.filter_by = combo(["現在の候補", "変更した項目", "全項目"])
        self.filter_by.setMinimumWidth(122)
        self.filter_by.currentIndexChanged.connect(self.filter)
        self.count = label("", "micro")
        self.tree = self.build_tree()
        left = QVBoxLayout()
        left.addLayout(row((self.search, 1), self.filter_by, button("展開", "link", self.tree.expandAll),
                           button("折りたたむ", "link", self.tree.collapseAll)))
        left.addWidget(self.tree, 1)
        self.details = self.build_editor()
        self.intro, guide = panel()
        self.intro.setFixedWidth(self.details.width())
        guide.addWidget(label("グループから選択", "h2"))
        for title, hint in (
            ("01   項目を選ぶ", "見出しを開いて動きを選びます。検索すると一致するグループだけが開きます。"),
            ("02   送信名を合わせる",
             "「VTS から取得」で登録済みの入力を選べます。新しい名前は送信開始時に登録します。"
             if self.direct else "受信側の表情名を入力します。骨の名前や送信先は変更されません。"),
            ("03   モデル別に保存", "保存名を入力して「適用」を押します。プリセットは手動で切り替えられます。"),
        ):
            guide.addSpacing(8)
            guide.addWidget(label(title, "h2"))
            note = label(hint)
            note.setWordWrap(True)
            guide.addWidget(note)
        guide.addStretch()
        center = row()
        center.addLayout(left, 1)
        center.addWidget(self.intro)
        center.addWidget(self.details)
        center.setSpacing(16)
        box.addLayout(center, 1)
        self.notice = label("", "micro")
        self.notice.setTextFormat(Qt.TextFormat.PlainText)
        self.notice.setWordWrap(True)
        box.addLayout(row(self.count, (self.notice, 1)))
        box.addLayout(row(button("標準に戻す", "link", lambda: self.choose("")),
                          None, button("キャンセル", "", self.reject),
                          button("適用", "primary", self.apply)))
        for b in self.findChildren(type(self.remove)):
            b.setAutoDefault(False)
        self.populate()
        self.choose(self.active)
        if self.registered:
            self.show_registry()

    def build_tree(self):
        tree = QTreeWidget()
        tree.setObjectName("outputs")
        tree.setColumnCount(3)
        tree.setHeaderLabels([tr("標準名"), tr("送信名"), tr("状態")])
        tree.setRootIsDecorated(False)
        tree.setIndentation(11)
        tree.setExpandsOnDoubleClick(False)
        tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        tree.setMinimumWidth(430)
        head = tree.header()
        head.setStretchLastSection(False)
        for col in (0, 1):
            head.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        head.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        tree.setColumnWidth(2, 94)
        self.headers = {}
        for title, hint in zip(GROUPS, EXAMPLES, strict=True):
            group = self.groups[title] = QTreeWidgetItem(tree)
            group.setFirstColumnSpanned(True)
            group.setFlags(Qt.ItemFlag.ItemIsEnabled)
            group.setText(0, tr(title))
            group.setSizeHint(0, QSize(0, 43))
            bar = QFrame()
            bar.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            bar.setStyleSheet("QFrame#outputGroup {background:#191919;border-bottom:1px solid #363636;}")
            bar.setObjectName("outputGroup")
            icon, count = label("▸"), label("", "micro")
            head_name = label(title, "h2")
            head_name.setMinimumWidth(118)
            layout = row(icon, head_name, label(hint, "micro"), None, count)
            layout.setContentsMargins(13, 2, 16, 2)
            bar.setLayout(layout)
            tree.setItemWidget(group, 0, bar)
            self.headers[tr(title)] = icon, count
        for key, tip in self.tips.items():
            item = self.items[key] = QTreeWidgetItem(self.groups[group_for(key, tip)], [key])
            item.setToolTip(0, key + "\n" + tr(tip))
        tree.itemExpanded.connect(self.group_header)
        tree.itemCollapsed.connect(self.group_header)
        tree.itemClicked.connect(self.toggle_group)
        tree.currentItemChanged.connect(self.select)
        return tree

    def build_editor(self):
        panel_widget, box = panel()
        panel_widget.setFixedWidth(326)
        self.title = label("", "info")
        self.title.setWordWrap(True)
        self.title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.tip = label("")
        self.tip.setWordWrap(True)
        box.addWidget(self.title)
        box.addWidget(self.tip)
        self.enabled = CheckBox("この項目を送信")
        self.invert = CheckBox("反転")
        box.addLayout(row(self.enabled, None, self.invert))
        box.addSpacing(4)
        box.addWidget(label("送信名", "micro"))
        self.target = QComboBox()
        self.target.setEditable(True)
        self.target.completer().setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.target.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        self.target.completer().setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.target.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.target.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.target.setMinimumContentsLength(8)
        self.target.lineEdit().setClearButtonEnabled(True)
        if not self.direct:
            self.target.setStyleSheet("QComboBox::drop-down {width:0px;} QComboBox::down-arrow {image:none;}")
        self.target.setAccessibleName(tr("送信名"))
        box.addWidget(self.target)
        self.hint = label("", "micro")
        self.hint.setWordWrap(True)
        box.addWidget(self.hint)
        self.custom = CheckBox("出力範囲を指定")
        box.addWidget(self.custom)
        self.low, self.high = spin(self.direct), spin(self.direct)
        self.low.setAccessibleName(tr("最小値"))
        self.high.setAccessibleName(tr("最大値"))
        box.addLayout(row((self.low, 1), label("〜"), (self.high, 1)))
        self.preview = label("", "info")
        box.addWidget(self.preview)
        self.help = label("", "micro")
        self.help.setWordWrap(True)
        box.addWidget(self.help)
        box.addStretch()
        box.addWidget(button("この項目を戻す", "link", self.reset_item))
        self.target.editTextChanged.connect(self.edit)
        for check in (self.enabled, self.invert, self.custom):
            check.toggled.connect(self.edit)
        for field in (self.low, self.high):
            field.valueChanged.connect(self.edit)
        return panel_widget

    def group_header(self, group):
        self.headers[group.text(0)][0].setText("▾" if group.isExpanded() else "▸")
        if not group.isExpanded() and self.source and self.items[self.source].parent() == group:
            self.tree.setCurrentItem(None)

    def toggle_group(self, item, column):
        if item.parent() is None:
            item.setExpanded(not item.isExpanded())
            if item.isExpanded():
                first = next((item.child(i) for i in range(item.childCount()) if not item.child(i).isHidden()), None)
                self.tree.setCurrentItem(first)

    def update_item(self, key):
        item = self.items[key]
        rule = self.rules.get(key, mapping.DEFAULT)
        target = rule.target or key
        item.setText(1, target)
        item.setToolTip(1, target)
        if not rule.enabled:
            state = "OFF"
        elif key not in self.selected:
            state = tr("対象外")
        else:
            state = tr("変更済み") if rule != mapping.DEFAULT else "ON"
            if rule.invert:
                state += " ↔"
        item.setText(2, state)
        item.setForeground(1, QColor("#fff" if rule.enabled and key in self.selected else "#929292"))
        item.setForeground(2, QColor("#fff" if rule != mapping.DEFAULT else "#aaa"))

    def filter(self):
        query = self.search.text().strip().casefold()
        mode = self.filter_by.currentIndex()
        self.tree.setUpdatesEnabled(False)
        first, count = None, 0
        for title, group in self.groups.items():
            visible = 0
            for i in range(group.childCount()):
                item = group.child(i)
                key = item.text(0)
                tip = self.tips[key]
                text = " ".join((key, item.text(1), title, english(title), tip, english(tip)))
                shown = (mode == 2 or (key in self.selected if mode == 0 else key in self.rules))
                shown = shown and query in text.casefold()
                item.setHidden(not shown)
                if shown:
                    visible += 1
                    if first is None:
                        first = item
            group.setHidden(not visible)
            self.headers[tr(title)][1].setText(phrase("{0} 項目", visible))
            if query or mode == 1:
                group.setExpanded(bool(visible))
            count += visible
        if self.source is None or self.items[self.source].isHidden():
            self.tree.setCurrentItem(first if first and first.parent().isExpanded() else None)
        self.tree.setUpdatesEnabled(True)
        self.count.setText(phrase("表示 {0} 項目", count))

    def select(self, item, previous=None):
        if item is None or item.parent() is None:
            self.source = None
            self.details.hide()
            self.intro.show()
            return
        self.intro.hide()
        self.details.show()
        self.source = key = item.text(0)
        self.loading = True
        self.title.setText(key)
        self.tip.setText(self.tips[key])
        rule = self.rules.get(key, mapping.DEFAULT)
        self.enabled.setChecked(rule.enabled)
        self.invert.setChecked(rule.invert)
        self.target.setEditText(rule.target or key)
        self.target.lineEdit().setPlaceholderText(key)
        self.target.lineEdit().setCursorPosition(0)
        self.custom.setChecked(rule.bounds is not None)
        self.low.setValue((rule.bounds or self.automatic())[0])
        self.high.setValue((rule.bounds or self.automatic())[1])
        self.loading = False
        self.refresh_editor()

    def native(self):
        return vts_direct.native_range(self.source, self.registered) if self.direct else (0., 1.)

    def automatic(self):
        target = self.target.currentText()
        if target and target != self.source:
            return self.registered.get(target, self.native())
        return self.native()

    def refresh_editor(self):
        rule = self.rules.get(self.source, mapping.DEFAULT)
        self.target.setEnabled(rule.enabled)
        self.invert.setEnabled(rule.enabled)
        self.custom.setEnabled(rule.enabled)
        self.low.setEnabled(rule.enabled and self.custom.isChecked())
        self.high.setEnabled(rule.enabled and self.custom.isChecked())
        if not self.custom.isChecked():
            with QSignalBlocker(self.low), QSignalBlocker(self.high):
                self.low.setValue(self.automatic()[0])
                self.high.setValue(self.automatic()[1])
        span = rule.bounds or self.automatic()
        self.preview.setText(span_text(self.native()) + "   →   " + span_text(span[::-1] if rule.invert else span))
        if self.direct:
            name = rule.target or self.source
            if name in self.registered:
                self.hint.setText(phrase("VTS 登録済み　{0}", span_text(self.registered[name])))
            elif rule.target:
                self.hint.setText("未登録の名前は送信時に作成します。半角英数字4〜32文字。")
            else:
                self.hint.setText("登録済みの入力を選ぶか、送信名を入力します。")
        else:
            self.hint.setText("受信側の表情名を入力します。値の範囲は 0〜1 です。")
        if self.source not in self.selected:
            self.help.setText("現在の送信対象外です。OpenXR・GNM 独自・送信先の設定を確認してください。")
        elif not rule.enabled:
            self.help.setText("この項目の値は送りません。受信側の設定は残ります。")
        else:
            self.help.setText("反転すると、入力の最小値と最大値に対応する出力が入れ替わります。")

    def edit(self):
        if self.loading or not self.source:
            return
        key = self.source
        name = self.target.currentText()
        bounds = (self.low.value(), self.high.value()) if self.custom.isChecked() else None
        rule = mapping.Rule(name if name != key else "", self.enabled.isChecked(), self.invert.isChecked(), bounds)
        if rule == mapping.DEFAULT:
            self.rules.pop(key, None)
        else:
            self.rules[key] = rule
        self.update_item(key)
        self.refresh_editor()
        self.feedback()

    def reset_item(self):
        self.rules.pop(self.source, None)
        self.update_item(self.source)
        self.select(self.items[self.source])
        self.feedback()

    def report(self, exc):
        messages = {
            "name": ("VTS の送信名は半角英数字4〜32文字です。" if self.direct else
                     "送信名は80文字以内です。前後の空白と制御文字は使えません。"),
            "source": "この形式で使えない項目が含まれています。",
            "kind": "送信先の種類または VMC の表情形式が異なります。",
            "format": "割り当てファイルの形式を確認してください。",
            "range": "最小値は最大値より小さくしてください。",
            "duplicate": "送信名が重複しています。一方をオフにするか名前を変えてください。",
            "preset": "未使用の保存名を80文字以内で入力してください。",
        }
        self.notice.setText(phrase(messages[exc.reason]) + "  " + " / ".join(exc.sources))

    def feedback(self):
        try:
            mapping.validate(self.rules, self.tips, direct=self.direct, registered=self.registered or None)
        except mapping.Invalid as exc:
            self.report(exc)
            return False
        self.notice.setText(phrase("変更 {0} 項目　別の保存名で適用すると、プリセットを複製できます。", len(self.rules)))
        return True

    def unique_name(self, base):
        if base not in self.presets:
            return base
        i = 2
        while (name := f"{base[:73]} ({i})") in self.presets:
            i += 1
        return name

    def suggestion(self):
        return self.unique_name(self.model if mapping.valid_name(self.model) else tr("マイ設定"))

    def choose(self, name):
        self.active = name
        self.rules = dict(self.presets.get(name, {}))
        self.picker.clear()
        self.picker.addItem("標準設定", "")
        for saved in self.presets:
            self.picker.addItem(literal(saved), saved)
        self.picker.setCurrentIndex(self.picker.findData(name))
        self.remove.setEnabled(bool(name))
        self.name.setText(name)
        self.name.setPlaceholderText(self.suggestion())
        for key in self.items:
            self.update_item(key)
        self.filter()
        self.select(self.tree.currentItem())
        self.feedback()

    def stash(self):
        if not self.feedback():
            return False
        name = self.name.text().strip() or self.active
        if not name and not self.rules:
            return True
        name = name or self.suggestion()
        if not mapping.valid_name(name) or (name != self.active and name in self.presets):
            self.report(mapping.Invalid("preset"))
            return False
        self.presets[name] = self.rules.copy()
        self.active = name
        return True

    def switch(self, index):
        selected = self.picker.itemData(index)
        if self.stash():
            self.choose(selected)
        else:
            self.picker.setCurrentIndex(self.picker.findData(self.active))

    def delete(self):
        if self.active:
            self.presets.pop(self.active)
            self.choose("")

    def apply(self):
        if self.stash():
            self.accept()

    def result_bank(self):
        return {"active": self.active, "presets": {
            name: mapping.encode(rules) for name, rules in self.presets.items()
        }}

    def load_file(self):
        filename, _ = QFileDialog.getOpenFileName(self, tr("割り当てを読み込む"), "", "JSON (*.json)")
        if not filename:
            return
        try:
            name, rules = mapping.import_preset(filename, self.kind, self.tips)
        except mapping.Invalid as exc:
            self.report(exc)
        except OSError:
            self.notice.setText("ファイルを読み込めません。")
        else:
            if self.stash():
                name = self.unique_name(name)
                self.presets[name] = rules
                self.choose(name)

    def save_file(self):
        if not self.feedback():
            return
        filename, _ = QFileDialog.getSaveFileName(self, tr("割り当てを書き出す"),
                                                   "GNM-outputs.json", "JSON (*.json)")
        if not filename:
            return
        name = self.name.text().strip() or self.active or self.suggestion()
        if not mapping.valid_name(name):
            self.report(mapping.Invalid("preset"))
            return
        try:
            mapping.export_preset(filename, self.kind, name, self.rules)
        except OSError:
            self.notice.setText("ファイルを保存できません。")
        else:
            self.notice.setText("割り当てを書き出しました。")

    def populate(self):
        current = self.target.currentText()
        with QSignalBlocker(self.target):
            self.target.clear()
            self.target.addItems(sorted(self.registered, key=str.casefold))
            self.target.setEditText(current)

    def show_registry(self):
        self.connection.setText(phrase("登録済み {0} 件", len(self.registered)))
        self.connection.setToolTip(literal(self.model))
        self.name.setPlaceholderText(self.suggestion())

    def fetch(self):
        events = self.events = SimpleQueue()
        stopped, directory = self.stop, self.host.prefs.parent
        self.read.setEnabled(False)
        self.connection.setText("VTS に接続中")

        def worker():
            try:
                result = vts_direct.discover(directory, stopped, lambda s: events.put(("status", s)))
            except VtsError as exc:
                events.put(("error", str(exc)))
            except Exception:  # noqa: BLE001 - never expose authentication or transport data
                events.put(("error", "VTS と通信できません。起動・API 有効・ポート 8001 を確認して再開してください。"))
            else:
                events.put(("ready", result))

        self.timer.start(75)
        threading.Thread(target=worker, name="Read VTS inputs", daemon=True).start()

    def poll(self):
        try:
            key, result = self.events.get_nowait()
        except Empty:
            return
        if key == "status":
            self.notice.setText(status(result))
            return
        self.timer.stop()
        self.read.setEnabled(True)
        if key == "error":
            self.connection.clear()
            self.notice.setText(status(result))
            return
        self.host.vts_registry = result
        self.model, self.registered = result
        self.populate()
        self.show_registry()
        self.feedback()
        if self.source:
            self.refresh_editor()

    def shutdown(self):
        self.stop.set()
        self.timer.stop()
