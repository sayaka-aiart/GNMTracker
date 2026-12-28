"""Non-modal iPhone comparison view. All GPU work remains in the original session."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .i18n import CheckBox, Localized, SpinBox, joined, literal, phrase, tr
from .comparison import (
    ANGLE,
    GAP,
    MAX_LAG_MS,
    Capture,
    Comparison,
    estimate_delay,
    save_comparison,
)
from .dialogs import button, combo, label, panel, row, slider
from .gaze_alignment import WINDOW, GazeAlignment, estimate_gaze
from .iphone import FIELDS, PORT, STALE_AFTER, PhoneReceiver

WEB = "#59e2c8"
PHONE = "#f5b474"
PRIORITY = (
    "jawOpen",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "cheekPuff",
    "mouthPucker",
    "mouthFunnel",
    "mouthClose",
    "browInnerUp",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "headY",
    "headX",
)
ORDER = [FIELDS.index(k) for k in dict.fromkeys((*PRIORITY, *FIELDS))]
LABELS = {
    "jawOpen": "口の開き",
    "cheekPuff": "頬の膨らみ",
    "mouthPucker": "口すぼめ",
    "mouthFunnel": "唇の突き出し",
    "mouthClose": "唇の閉じ",
    "browInnerUp": "眉の内側",
    "headX": "頭の上下",
    "headY": "頭の左右",
    "headZ": "頭の傾き",
    "tongueOut": "舌出し",
    "jawLeft": "顎を左へ",
    "jawRight": "顎を右へ",
    "jawForward": "顎を前へ",
    "mouthLeft": "口を左へ",
    "mouthRight": "口を右へ",
    "mouthShrugLower": "下唇を上げる",
    "mouthShrugUpper": "上唇を上げる",
    "mouthRollLower": "下唇を巻く",
    "mouthRollUpper": "上唇を巻く",
}
for suffix, side in (("Left", "左"), ("Right", "右")):
    for key, title in (
        ("eyeBlink", "まばたき"),
        ("eyeSquint", "目を細める"),
        ("eyeWide", "目を見開く"),
        ("eyeLookIn", "視線・内"),
        ("eyeLookOut", "視線・外"),
        ("eyeLookUp", "視線・上"),
        ("eyeLookDown", "視線・下"),
        ("browDown", "眉を下げる"),
        ("browOuterUp", "眉の外側"),
        ("cheekSquint", "頬を上げる"),
        ("mouthSmile", "口角を上げる"),
        ("mouthFrown", "口角を下げる"),
        ("mouthDimple", "えくぼ"),
        ("mouthPress", "唇を押す"),
        ("mouthStretch", "口を横に引く"),
        ("mouthLowerDown", "下唇を下げる"),
        ("mouthUpperUp", "上唇を上げる"),
        ("noseSneer", "鼻にしわ"),
    ):
        LABELS[key + suffix] = phrase("{0}・{1}", title, side)
for stem, title in (
    ("position", "頭の位置"),
    ("rightEye", "右目の角度"),
    ("leftEye", "左目の角度"),
):
    for axis in "XYZ":
        LABELS[stem + axis] = phrase("{0} {1}", title, axis)


def fmt(value, channel, signed=False):
    if not np.isfinite(value):
        return "—"
    digits = 4 if 55 <= channel < 58 else 1
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


class Waveform(Localized, QWidget):
    seek = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(102)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip("記録を終了した後、グラフをクリックするとその時点の数値を確認できます。")
        self.data = None
        self.cursor = None
        self.channel = FIELDS.index("jawOpen")

    def mousePressEvent(self, event):
        self.seek.emit(
            float(np.clip((event.position().x() - 47) / max(1, self.width() - 57), 0, 1))
        )

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        try:
            self.draw(p)
        finally:
            p.end()

    def draw(self, p):
        c, j = self.data, self.channel
        box = QRectF(47, 9, self.width() - 57, self.height() - 35)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#000000"))
        p.drawRoundedRect(box, 6, 6)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if c is None or not (len(c.web) or len(c.record.phone.t)):
            p.setPen(QColor("#aaaaaa"))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, tr("接続後に波形を表示します"))
            return
        rec = c.record
        dt = max(0.1, rec.end - rec.start)
        y = c.phone_series[:, j]
        streams = ((rec.web.t, c.web[:, j], WEB), (rec.phone.t + c.lag / 1000, y, PHONE))
        lo, hi = 0, 100
        if j >= 52:
            v = np.concatenate([vals[np.isfinite(vals)] for _, vals, _ in streams])
            span = max(1 if j in ANGLE else 0.005, np.max(np.abs(v), initial=0))
            lo, hi = -span * 1.05, span * 1.05
        font = p.font()
        font.setPixelSize(11)
        p.setFont(font)
        for frac in (0, 0.25, 0.5, 0.75, 1):
            y = box.bottom() - frac * box.height()
            x = box.left() + frac * box.width()
            p.setPen(QPen(QColor("#333333"), 1))
            p.drawLine(QPointF(box.left(), y), QPointF(box.right(), y))
            p.drawLine(QPointF(x, box.top()), QPointF(x, box.bottom()))
            p.setPen(QColor("#bbbbbb"))
            p.drawText(
                QRectF(0, y - 9, 41, 18),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{lo + (hi - lo) * frac:.3g}",
            )
            if frac in (0, 0.5, 1):
                p.drawText(
                    QRectF(x - 35 if frac < 1 else x - 58, box.bottom() + 5, 66, 18),
                    Qt.AlignmentFlag.AlignCenter,
                    f"{dt * frac:.1f} s",
                )
        p.setClipRect(box.adjusted(-1, -2, 1, 2))
        for times, values, color in streams:
            path = QPainterPath()
            valid = np.isfinite(values)
            selected = times[valid]
            xs = box.left() + (selected - rec.start) * (box.width() / dt)
            ys = box.bottom() - (values[valid] - lo) * (box.height() / (hi - lo))
            # Keep discontinuities, including a single invalid observation.
            breaks = (
                np.flatnonzero((np.diff(selected) > GAP) | (np.diff(np.flatnonzero(valid)) != 1))
                + 1
            )
            start = 0
            for end in (*breaks, len(xs)):
                if end > start:
                    path.moveTo(xs[start], ys[start])
                    line = path.lineTo
                    for x, y in zip(xs[start + 1 : end].tolist(), ys[start + 1 : end].tolist()):
                        line(x, y)
                start = end
            p.setPen(QPen(QColor(color), 2))
            p.drawPath(path)
        if self.cursor is not None:
            x = box.left() + self.cursor * box.width()
            p.setPen(QPen(QColor("#dddddd"), 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(x, box.top()), QPointF(x, box.bottom()))


def metric(title, color):
    layout = QVBoxLayout()
    layout.setSpacing(0)
    name = label(title, "micro")
    name.setStyleSheet("color:" + color)
    number = label("—", "brand")
    number.setStyleSheet("color:" + color)
    layout.addWidget(name)
    layout.addWidget(number)
    return layout, number


class CompareDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.main = parent
        self.resize(1090, 744)
        self.setMinimumSize(982, 678)
        self.receiver = None
        self.store = Capture()
        self.connected_at = 0
        self.started = None
        self.frozen = None
        self.input_settings = None
        self.opening = None
        self.result = None
        self.estimate = None
        self.timer = QTimer(self)
        # Preview and numerical capture use independent rates. Limit GUI work
        # while the main window is also painting the 729 landmarks.
        self.timer.setInterval(180)
        self.timer.timeout.connect(self.refresh)
        self.build()
        self.update_controls()

    @property
    def connected(self):
        return self.receiver is not None

    def build(self):
        box = QVBoxLayout(self)
        box.setContentsMargins(20, 16, 20, 16)
        box.setSpacing(10)
        self.web_status = label("Webカメラ  停止中", "badge")
        self.phone_status = label("iPhone  未接続", "badge")

        box.addLayout(
            row(
                label("iPhone 比較", "brand"),
                label("iFacialMocap   /   UDP 49983", "micro"),
                None,
                self.web_status,
                self.phone_status,
                button("比較の手順", "link", self.help),
            )
        )
        self.ip = QLineEdit()
        self.ip.setFixedWidth(173)
        self.ip.setMaxLength(15)
        self.connect_btn = button("接続", "send", self.toggle_connection)
        self.connect_btn.setMinimumWidth(85)
        self.ip.returnPressed.connect(self.connect_btn.click)
        self.status = label(
            "同じネットワークで iFacialMocap を開き、iPhone の IP を入力してください。"
        )
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        box.addLayout(row(label("iPhone の IP"), self.ip, self.connect_btn, (self.status, 1)))
        body = row()
        body.setSpacing(13)
        box.addLayout(body, 1)
        left, l = panel()
        body.addWidget(left, 6)
        self.group = combo(["全64項目", "目・視線", "口・顎・舌", "頬・眉・鼻", "頭・眼球の姿勢"])
        self.group.setMinimumWidth(148)
        self.expression_score = label("")
        l.addLayout(row(label("計測値", "h2"), self.expression_score, None, self.group))
        self.table = QTableWidget(len(ORDER), 7)
        table = self.table
        table.setStyleSheet("""
          QTableWidget {background:#000000; border:0; outline:0; alternate-background-color:#101010;}
          QTableWidget::item {padding:2px 4px; font:13px 'Segoe UI'; border:0;}
          QTableWidget::item:selected {background:#313131; color:#ffffff;}
          QHeaderView {background:#191919;}
          QHeaderView::section { background:#191919; border:0; padding:6px 1px; color:#cccccc; font-size:12px;}
        """)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(26)
        head = table.horizontalHeader()
        head.setMinimumSectionSize(24)
        head.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        head.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col, width in enumerate([55, 55, 60, 68, 49, 51], 1):
            table.setColumnWidth(col, width)
        for i, j in enumerate(ORDER):
            key = FIELDS[j]
            for col in range(7):
                item = QTableWidgetItem(key if col == 0 else "—")
                if col:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight
                    )
                if col in (1, 2):
                    item.setForeground(QColor(WEB if col == 1 else PHONE))
                table.setItem(i, col, item)
        table.selectRow(0)
        l.addWidget(table, 1)
        self.stats_hint = label("")
        self.stats_hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        l.addWidget(self.stats_hint)
        right = QVBoxLayout()
        right.setSpacing(11)
        body.addLayout(right, 5)
        plot_card, b = panel()
        b.setSpacing(7)
        right.addWidget(plot_card, 1)
        self.title = label("口の開き", "h2")
        self.unit = label("0 – 100", "micro")
        self.range = label("直近 10 秒", "micro")
        b.addLayout(row(self.title, self.unit, None, self.range))
        metrics = row()
        self.numbers = []
        for title, color in [("Webカメラ", WEB), ("iPhone", PHONE), ("差", "#eeeeee")]:
            layout, number = metric(title, color)
            metrics.addLayout(layout, 1)
            self.numbers.append(number)
        b.addLayout(metrics)
        self.plot = Waveform()
        b.addWidget(self.plot, 1)
        self.scrub = slider(0, 10000, 10000)
        self.scrub.setToolTip("記録後にスライダーを動かして、各時点の値を確認できます。")
        self.scrub.setEnabled(False)
        self.clock = label("ライブ", "micro")
        self.clock.setFixedWidth(67)
        self.clock.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        b.addLayout(row((self.scrub, 1), self.clock))
        sync_card, s = panel()
        s.setSpacing(7)
        right.addWidget(sync_card)
        self.shift = SpinBox()
        self.shift.setRange(-MAX_LAG_MS, MAX_LAG_MS)
        self.shift.setSuffix(" ms")
        self.shift.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.shift.setMinimumWidth(94)
        self.shift.setToolTip(
            "正の値はWebカメラの解析結果が遅い場合。矢印キーで1 msずつ調整できます。"
        )
        self.slider = slider(-MAX_LAG_MS, MAX_LAG_MS, 0)
        self.slider.setPageStep(10)
        self.auto = button("自動同期", "", self.align)
        self.zero = button("0に戻す", "link", lambda: self.shift.setValue(0))
        self.delay_title = label("時差の補正", "h2")
        s.addLayout(row(self.delay_title, None, self.zero, self.auto))
        s.addLayout(row((self.slider, 1), self.shift))
        self.direction = label("補正なし  ·  正の値は Web が遅い場合")
        self.center = CheckBox("頭と眼球を最初の対応フレームでゼロ合わせ")
        self.center.setToolTip("記録終了後に有効。眼球の角度にはこちらを優先します。表情52項目は変わりません。")
        s.addWidget(self.direction)
        self.gaze = CheckBox("冒頭3秒で水平視線を補正")
        self.gaze.setChecked(True)
        self.gaze.setToolTip(
            "比較を始めたら正面の一点を見てください。iPhone側の左右の視線と眼球Yを補正します。\n"
            "適用時は冒頭3秒を集計と学習から除きます。元の受信値は iphone.csv に残ります。"
        )
        self.gaze_status = label("正面を見て開始", "micro")
        s.addLayout(row(self.gaze, None, self.gaze_status))
        # A fixed point avoids asking the user to follow a changing counter.
        self.target = label("")
        self.target.setParent(self)
        self.target.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.target.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.target.setFixedSize(204, 116)
        self.target.setStyleSheet(
            "QLabel {background:#12181a; border:1px solid #59e2c8; border-radius:12px;"
            "color:#f4f4f4; font-size:14px;}"
        )
        self.target.hide()
        s.addWidget(self.center)
        self.sync_hint = label("間隔を変えて、まばたきや口の開閉を数回行ってください。")
        self.sync_hint.setWordWrap(True)
        self.sync_hint.setMinimumHeight(34)
        self.sync_hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        s.addWidget(self.sync_hint)
        self.state = label("ライブ", "info")
        self.duration = combo(["15 秒", "30 秒", "60 秒"])
        self.duration.setCurrentIndex(1)
        self.duration.setFixedWidth(96)
        self.record_btn = button("比較を開始", "primary", self.record)
        self.record_btn.setMinimumWidth(144)
        self.resume = button("ライブに戻る", "", self.live)
        self.training = CheckBox("学習用データも保存")
        self.training.setChecked(True)
        self.training.setToolTip(
            "Webカメラの729点・表情383係数・頭部姿勢・両眼の視線を、"
            "iPhoneの52項目・頭部姿勢・視線と同期してNPZに保存します。映像・音声は含みません。"
        )
        self.export = button("CSV を保存", "send", self.save)
        self.training.toggled.connect(self.update_controls)
        box.addLayout(
            row(
                self.state,
                None,
                self.training,
                label("記録時間"),
                self.duration,
                self.record_btn,
                self.resume,
                self.export,
            )
        )
        self.note = label(
            "記録するのは数値のみです。終了時に自動同期します。映像と音声は保存しません。"
        )
        self.note.setWordWrap(True)
        self.note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        box.addWidget(self.note)
        self.slider.valueChanged.connect(self.shift.setValue)
        self.shift.valueChanged.connect(self.adjust)
        self.center.toggled.connect(self.recompute)
        self.gaze.toggled.connect(self.recompute)
        self.table.currentCellChanged.connect(self.selection)
        self.group.currentIndexChanged.connect(self.filter_rows)
        self.scrub.valueChanged.connect(self.display)
        self.plot.seek.connect(
            lambda t: self.scrub.setValue(round(t * 10000)) if self.frozen else None
        )
        for b in self.findChildren(type(self.auto)):
            b.setAutoDefault(False)
            b.setDefault(False)
        self.translate_table()
        self.set_result(None)

    def translate_table(self):
        self.setWindowTitle(tr("iPhone 比較  •  GNM Tracker"))
        self.ip.setPlaceholderText(tr("例  192.168.1.25"))
        headers = ("項目", "Web", "iPhone", "差", "平均絶対差", "相関 r", "組数")
        self.table.setHorizontalHeaderLabels([tr(title) for title in headers])
        for row_index, channel in enumerate(ORDER):
            key = FIELDS[channel]
            tip = tr(LABELS[key]) + "  /  " + key
            for col in range(self.table.columnCount()):
                self.table.item(row_index, col).setToolTip(tip)
        self.plot.update()

    def help(self):
        QMessageBox.information(
            self,
            tr("iPhone と比較する手順"),
            tr("1. WebカメラとiPhoneのレンズを同じ高さに近づけ、顔全体が映るようにします。"
            "両方で正面・無表情の基準を合わせてください。\n\n"
            "2. メイン画面でトラッキングを開始します。外部送信は不要です。"
            "iFacialMocap を開き、表示された iPhone のIPを入力して「接続」を押します。"
            "応答がないときや通信が途切れたときは自動で再接続します。"
            "UDP 49983 が使用中なら、表示されたアプリの受信を止めてください。"
            "iPhoneのIPが変わった場合は「切断」か「中止」を押して入力し直します。\n\n"
            "3. 両方のfpsを確認し「比較を開始」。最初の3秒は顔を正面に向け、中央の点を見ます。"
            "左右の視線のずれを補正した場合、冒頭3秒を集計と学習から除きます。その後、間隔を変えながら"
            "まばたきや口の開閉を数回行い、視線、笑顔、頬も試します。\n\n"
            "4. 終了時に自動同期します。波形を選び、必要なら時差を手動で調整してください。"
            "正の値はWeb側が遅く、負の値はiPhone側が遅い場合です。"
            "同期は比較専用で、外部出力には影響しません。\n\n"
            "5. 「学習用データも保存」をオンにした場合は終了後に「CSV ＋ 学習データを保存」を押します。"
            "追跡を止めて「独自Mapper」→「個人用Mapper」で記録を追加し、「学習して保存」を押します。\n\n"
            "相関 r は動き方の近さ、平均絶対差は値の開きです。未検出や欠けた数値は集計しません。"
            "頬はWeb側の強い方で比較し、左右別の数値もwebcam.csvに保存できます。"
            "比較の基準には、補間前のWebの解析完了時刻とiPhoneの受信時刻を使います。"),
        )

    def showEvent(self, event):
        super().showEvent(event)
        self.timer.start()
        self.refresh()

    def done(self, result):
        self.disconnect_phone()
        self.timer.stop()
        super().done(result)

    def toggle_connection(self):
        if self.connected:
            self.disconnect_phone()
            return
        if self.main.send.isChecked() and any(
            r.port == PORT and r.host == self.ip.text().strip() for r in self.main.routes()
        ):
            self.status.setText("同じiPhoneへの外部送信を停止してから接続してください。")
            return
        store = Capture()
        receiver = PhoneReceiver(store)
        try:
            receiver.connect(self.ip.text())
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.receiver = receiver
        self.store = store
        self.connected_at = time.perf_counter()
        self.main.command("compare", store)
        self.ip.setEnabled(False)
        self.update_controls()
        self.refresh()

    def disconnect_phone(self):
        if not self.connected:
            return
        self.main.command("compare", None)
        self.receiver.close()
        if self.started is not None:
            self.finish()
        self.receiver = None
        self.ip.setEnabled(True)
        self.connect_btn.setText("接続")
        self.phone_status.setText("iPhone  未接続")
        self.status.setText("受信を停止しました。再開するには「接続」を押してください。")
        self.store = Capture()
        if not self.frozen:
            self.set_result(None)
        self.update_controls()

    def web_stopped(self):
        if self.started is not None:
            self.finish()
        if self.connected:
            with self.store.lock:
                self.store.webcam.clear()

    def _phone_recent(self, now):
        with self.store.lock:
            return bool(self.store.iphone) and now - self.store.iphone[-1].stamp < 0.5

    def _waiting(self, now):
        receiver = self.receiver
        retry = receiver.retry
        if retry is not None and retry.issue == "busy":
            owner = retry.owner
            label = phrase("{0} が使用中", literal(owner)) if owner else "他のアプリが使用中"
            return (
                "ポート使用中",
                phrase("UDP {0} は{1}です。受信を止めると自動で接続します。", PORT, label),
            )
        if retry is not None and retry.issue == "denied":
            return (
                "受信不可",
                phrase("UDP {0} を開けません。使用中のアプリや受信権限を確認してください。自動再試行中です。", PORT),
            )
        if retry is not None and retry.issue == "network":
            code = f"（{retry.code}）" if retry.code else ""
            return (
                "通信エラー",
                phrase("ネットワークを確認してください{0}。自動再試行中です。", code),
            )
        bad = receiver.last_invalid
        if bad is not None and now - bad < STALE_AFTER:
            return (
                "形式を確認",
                "データを読み取れません。iFacialMocap の送信形式を確認してください。自動再試行中です。",
            )
        if retry is None:
            return "受信待ち", "iPhone の送信が止まっています。自動で再接続します。"
        first = receiver.last_valid is None
        stage = "接続中" if first else "再接続中"
        hint = phrase("iPhone の応答を待っています。" if first else "通信が途切れました。")
        if retry.attempts >= 3:
            hint += "IP と同じ LAN への接続を確認してください。"
        return stage, phrase("{0}接続要求を送信（{1} 回目）。自動再試行中です。", hint, retry.attempts)

    def update_controls(self):
        recording = self.started is not None
        review = self.frozen is not None
        self.scrub.setEnabled(review)
        self.center.setEnabled(review)
        self.gaze.setEnabled(not recording)
        if not recording:
            self.target.hide()
        self.duration.setEnabled(not recording)
        self.training.setEnabled(not recording and not review)
        self.export.setText("CSV ＋ 学習データを保存" if self.training.isChecked() else "CSV を保存")
        self.resume.setEnabled(review)
        self.export.setEnabled(review)
        self.auto.setEnabled(self.connected or review)
        self.record_btn.setEnabled(
            self.connected and not review and (recording or self._phone_recent(time.perf_counter()))
        )
        self.record_btn.setVisible(not review)
        self.resume.setVisible(review)
        self.record_btn.setText("終了して同期" if recording else "比較を開始")
        self.state.setText("結果を表示中" if review else "記録中" if recording else "ライブ")
        self.range.setText("記録全体" if review else "直近 10 秒")

    def refresh(self):
        now = time.perf_counter()
        worker = self.main.worker
        preview = worker.preview if worker else None
        self.web_status.setText(
            f"Web  {preview.fps:.1f} fps"
            if preview and preview.points is not None
            else "Web  顔を探索中"
            if worker
            else "Web  停止中"
        )
        if not self.connected:
            return
        if self.receiver.error:
            message = self.receiver.error
            self.disconnect_phone()
            self.status.setText(phrase("受信エラー。再接続してください。") + message[:70])
            return
        start = max(self.connected_at, now - 10)
        if self.started is not None:
            elapsed = now - self.started
            if now >= self.until:
                self.finish()
                return
            self.state.setText(
                phrase("数値を記録中    {0} / {1} 秒", f"{elapsed:.1f}", f"{self.until - self.started:.0f}")
            )
            start = max(self.started, start)
        rec = self.store.read(start if not self.frozen else now - 1.5, now)
        recent = self._phone_recent(now)
        self.record_btn.setEnabled(not self.frozen and (recent or self.started is not None))
        self.connect_btn.setText("切断" if recent or self.started is not None else "中止")
        if recent:
            invalid = self.receiver.invalid
            recovered = self.receiver.recoveries
            fps = rec.phone.fps(now)
            self.phone_status.setText(f"iPhone  {fps:.1f} fps" if fps else "iPhone  受信中")
            self.status.setText(
                phrase("受信中   PC  {0}   /   UDP 49983", self.receiver.local)
                + ("   ·   メイン画面でトラッキングを開始してください。" if not worker else "")
                + (phrase("   ·   自動復帰 {0} 回", recovered) if recovered else "")
                + (phrase("   ·   読み取り不可 {0} 件", invalid) if invalid else "")
            )
        else:
            stage, message = self._waiting(now)
            self.phone_status.setText(phrase("iPhone  {0}", stage))
            self.status.setText(message)
        if self.frozen is None:
            self.set_result(self.compare(rec))

    def record(self):
        if self.started is not None:
            self.finish()
            return
        if not self.connected or not self._phone_recent(time.perf_counter()):
            self.update_controls()
            return
        self.input_settings = None
        worker = self.main.worker
        preview = worker.preview if worker else None
        if preview is not None:
            source = worker.source
            self.input_settings = {
                "camera": source.camera,
                "image_size": list(preview.image.shape[1::-1]),
                "requested_fps": source.size[2] if source.camera else None,
                "camera_status": preview.camera_status if source.camera else "",
                "tracking_limit": worker.limit,
                "preset": "hybrid",
                "hybrid_mp_teacher": bool(
                    getattr(self.main.mapper_override, "teacher", False)
                ),
                "hybrid_mouth_correction": bool(
                    getattr(self.main.mapper_override, "delta", False)
                ),
                "hybrid_lip_contact": bool(
                    getattr(self.main.mapper_override, "teacher", False)
                ) and self.main.profile.geometry_neutral is not None,
                "iphone_axes": self.main.profile.iphone_axes,
                "expression_response": self.main.profile.expression_response,
                "mapper": ("standard" if self.main.mapper_override is None else
                           "trial" if self.main.mapper_override.trial else
                           "bundled" if self.main.mapper_override.bundled else "selected"),
            }
        # Only throttle drawing during recording. The session and receiver
        # continue to capture each individual numeric sample on their own clocks.
        self.preview_interval = self.main.tick.interval()
        self.main.tick.setInterval(max(66, self.preview_interval))
        self.timer.setInterval(240)
        self.store.training = self.training.isChecked()
        self.opening = None
        self.started = time.perf_counter()
        self.until = self.started + (15, 30, 60)[self.duration.currentIndex()]
        self.estimate = None
        self.note.setText(
            "最初の3秒は正面で静止します。その後、間隔を変えてまばたきや口の開閉を試してください。"
        )
        self.sync_hint.setText("終了時に自動同期します。時差は後から調整できます。")
        self.update_controls()
        self.refresh()

    def finish(self):
        self.store.training = False
        self.main.tick.setInterval(self.preview_interval)
        self.timer.setInterval(180)
        rec = self.store.read(self.started, min(self.until, time.perf_counter()))
        self.started = None
        self.opening = None
        if not (len(rec.web.t) or len(rec.phone.t)):
            self.note.setText(
                "数値を取得できませんでした。接続とトラッキングの状態を確認してください。"
            )
            self.update_controls()
            return
        self.frozen = rec
        self.scrub.blockSignals(True)
        self.scrub.setValue(5000)
        self.scrub.blockSignals(False)
        self.update_controls()
        gap = np.diff(rec.phone.t, prepend=rec.start, append=rec.end)
        message = (
            "iPhone の受信が途切れました。欠損区間は比較・学習から除外します。"
            if gap.max() >= STALE_AFTER
            else "グラフをクリックして数値を確認できます。"
        )
        self.note.setText(
            phrase("Web {0} 枚   /   iPhone {1} 件　", f"{len(rec.web.t):,}", f"{len(rec.phone.t):,}")
            + message
            + "ライブに戻る前に CSV を保存してください。"
        )
        self.recompute()
        self.align()

    def live(self):
        self.frozen = None
        self.estimate = None
        self.input_settings = None
        self.center.setChecked(False)
        self.note.setText("数値のみを記録します。映像と音声は保存しません。")
        self.sync_hint.setText("時差の設定を維持しています。比較を終了すると再推定します。")
        self.set_result(None)
        self.update_controls()
        self.refresh()

    def align(self):
        if not self.result:
            return
        try:
            estimate = estimate_delay(self.result.record)
        except ValueError as exc:
            self.estimate = None
            self.sync_hint.setToolTip("")
            self.sync_hint.setText(phrase("{0}", str(exc)) + " 現在の補正値を維持します。")
            return
        self.estimate = estimate
        self.shift.setValue(estimate.lag)
        self.show_estimate()

    def show_estimate(self):
        e = self.estimate
        if e:
            self.sync_hint.setText(
                phrase(
                    "自動推定 {0} ms   ·   波形の相関 {1}   ·   {2} 項目",
                    f"{e.lag:+d}", f"{e.score:.2f}", len(e.channels),
                )
                + ("（手動調整中）" if e.lag != self.shift.value() else "")
            )
            self.sync_hint.setToolTip("同期に使った項目　" + joined("、", e.channels))

    def adjust(self, ms):
        self.slider.setValue(ms)
        self.direction.setText(
            phrase("{0} が {1} ms 遅い設定", 'Web の解析完了' if ms > 0 else 'iPhone の受信', abs(ms))
            if ms
            else "補正なし  ·  正の値は Web が遅い場合"
        )
        self.show_estimate()
        self.recompute()

    def compare(self, rec):
        lag = self.shift.value()
        settings = self.input_settings or {}
        gaze = GazeAlignment()
        if self.gaze.isChecked() and (self.started is not None or self.frozen is not None):
            if not settings.get("iphone_axes", True):
                gaze = GazeAlignment("axes")
            elif settings.get("mapper") == "trial":
                # Trial output may synthesize eye rotation from the Mapper.
                gaze = GazeAlignment("trial")
            elif self.frozen is not None:
                gaze = estimate_gaze(rec, lag)
            elif rec.end < self.started + WINDOW:
                gaze = GazeAlignment("pending")
            else:
                # The preview window rolls forward after ten seconds. Retain
                # only the opening estimate, and refit it if the lag changes.
                if self.opening is None or self.opening[0] != lag:
                    opening = self.store.read(self.started, self.started + WINDOW)
                    self.opening = (lag, estimate_gaze(opening, lag))
                gaze = self.opening[1]
        return Comparison(rec, lag, self.center.isChecked(), gaze=gaze)

    def recompute(self):
        if self.frozen:
            self.set_result(self.compare(self.frozen))
        elif self.result:
            self.set_result(self.compare(self.result.record))
        else:
            self.set_result(None)

    def save(self):
        if not self.frozen:
            return
        folder = QFileDialog.getExistingDirectory(self, tr("保存先に比較用フォルダーを新規作成します"))
        if not folder:
            return
        try:
            path = save_comparison(
                Path(folder), self.result, self.estimate, self.input_settings,
                training=self.training.isChecked(),
            )
            message = "CSVを保存しました"
            details = str(path)
            if self.training.isChecked():
                meta = json.loads((path / "comparison.json").read_text(encoding="utf8"))
                training = meta["mapper_training"]
                pairs = training["pairs"]
                message = (phrase("CSVと学習用の {0} 組を保存しました", f"{pairs:,}") if pairs else
                           "CSVのみ保存しました。同期できる表情係数とiPhone値がありません")
                if training.get("landmarks"):
                    details = phrase(
                        "729点・383係数・頭部姿勢・視線  {0} 組\niPhoneの全軸が揃った頭部姿勢  {1} 組、両眼の視線  {2} 組",
                        f"{pairs:,}", f"{training['iphone_head_pairs']:,}", f"{training['iphone_gaze_pairs']:,}",
                    ) + "\n" + str(path)
        except OSError as exc:
            self.note.setText(phrase("保存できませんでした。保存先をご確認ください。") + str(exc)[:90])
            return
        self.note.setText(phrase("{0}　{1}", message, literal(str(path))))
        self.note.setToolTip(details)

    def filter_rows(self, index):
        first = None
        for i, j in enumerate(ORDER):
            key = FIELDS[j]
            group = (
                4
                if j >= 52
                else 1
                if key.startswith("eye")
                else 2
                if key.startswith(("jaw", "mouth", "tongue"))
                else 3
            )
            hidden = bool(index and index != group)
            self.table.setRowHidden(i, hidden)
            if not hidden and first is None:
                first = i
        if first is not None:
            self.table.selectRow(first)
            self.table.scrollToTop()
            self.selection()

    def selection(self):
        i = self.table.currentRow()
        if i < 0:
            return
        j = ORDER[i]
        self.plot.channel = j
        self.title.setText(LABELS[FIELDS[j]])
        self.unit.setText("0 – 100" if j < 52 else "度" if j in ANGLE else "位置")
        self.display()

    def set_result(self, result):
        self.plot.data = self.result = result
        gaze = result.gaze if result else GazeAlignment()
        if gaze.status == "pending":
            seconds = int(np.ceil(self.started + WINDOW - result.record.end))
            self.target.setText(
                phrase(
                    "この点を見てください<br><span style=\"font-size:26px;color:#59e2c8;\">●</span><br>残り {0} 秒",
                    seconds,
                )
            )
            self.target.move(self.rect().center() - self.target.rect().center())
            self.target.show()
            self.target.raise_()
        else:
            self.target.hide()
        self.stats_hint.setText(
            "差は Web − iPhone。冒頭3秒は視線補正に使い、集計と学習から除外します。"
            if gaze.applied else "差は Web − iPhone。平均絶対差と相関は両方の値がある組だけで計算します。"
        )
        if gaze.applied:
            rotation = "" if result.center else f"{gaze.degrees:+.1f}°  /  "
            self.gaze_status.setText(phrase("適用　{0}{1} pt", rotation, f"{gaze.points:+.1f}"))
            self.gaze_status.setToolTip(
                phrase("冒頭の {0} 組で補正。集計と学習には3秒以降のデータを使います。", gaze.pairs)
            )
        else:
            self.gaze_status.setText({
                "off": "正面を見て開始" if self.gaze.isChecked() else "オフ",
                "pending": "測定中",
                "axes": "左右設定を確認",
                "trial": "試験出力中・補正なし",
                "short": "記録不足・補正なし",
                "insufficient": "有効な組が不足",
                "unstable": "不安定・補正なし",
                "small": "ずれ小・補正なし",
            }[gaze.status])
            self.gaze_status.setToolTip(
                "「左右を iPhone に合わせる」をオンにしてください。" if gaze.status == "axes"
                else "独自Mapperの試験出力を解除してください。" if gaze.status == "trial"
                else self.gaze.source_tip
            )
        self.expression_score.clear()
        self.expression_score.setToolTip("")
        if self.frozen is not None and result is not None:
            score = result.expression_score
            r = score["pooled_pearson_r"]
            value = "—" if r is None else f"{r:.3f}"
            self.expression_score.setText(phrase("表情{0}項目　全体相関 {1}", score['channels'], value))
            before = result.uncorrected_score["pooled_pearson_r"]
            detail = ""
            if gaze.applied:
                raw = "—" if before is None else f"{before:.3f}"
                detail = phrase("冒頭3秒を除いた同じ区間で、水平視線の補正前 {0} → 補正後 {1}\n", raw, value)
            self.expression_score.setToolTip(
                detail + phrase("全項目がそろった {0} 組の値をまとめた相関です。\n除外項目　", f"{score['complete_pairs']:,}") + joined("、", score["excluded"]) + "\n"
                "表の絞り込みには影響されません。時差を調整すると再計算します。"
            )
        self.display()

    def display(self):
        c = self.result
        blank = np.full(len(FIELDS), np.nan)
        web = phone = delta = blank
        self.plot.cursor = None
        self.clock.setText("ライブ")
        if c is not None:
            rec = c.record
            if self.frozen:
                self.plot.cursor = self.scrub.value() / 10000
                t = rec.start + (rec.end - rec.start) * self.plot.cursor
                self.clock.setText(phrase("{0} 秒", f"{t - rec.start:.2f}"))
            else:
                t = rec.end
                if len(rec.phone.t) and t - rec.phone.t[-1] < 0.45:
                    t = min(t, rec.phone.t[-1] + c.lag / 1000)
            if len(rec.web.t):
                i = (
                    np.argmin(abs(rec.web.t - t))
                    if self.frozen
                    else np.searchsorted(rec.web.t, t, side="right") - 1
                )
                if i >= 0 and abs(rec.web.t[i] - t) <= GAP:
                    web, phone, delta = c.web[i], c.phone[i], c.delta[i]
            if not np.isfinite(web).any() and not np.isfinite(phone).any() and len(rec.phone.t):
                k = np.argmin(abs(rec.phone.t + c.lag / 1000 - t))
                if abs(rec.phone.t[k] + c.lag / 1000 - t) <= GAP:
                    phone = c.phone_series[k]
        for i, j in enumerate(ORDER):
            if self.table.isRowHidden(i):
                continue
            values = [fmt(web[j], j), fmt(phone[j], j), fmt(delta[j], j, True)]
            if c is not None:
                values.extend(
                    [
                        fmt(c.mae[j], j),
                        f"{c.corr[j]:.2f}" if np.isfinite(c.corr[j]) else "—",
                        str(int(c.count[j])),
                    ]
                )
            else:
                values.extend(["—"] * 3)
            for col, v in enumerate(values, 1):
                item = self.table.item(i, col)
                if item.text() != v:
                    item.setText(v)
            if j == self.plot.channel:
                for widget, value in zip(self.numbers, values):
                    widget.setText(value)
        self.plot.update()
