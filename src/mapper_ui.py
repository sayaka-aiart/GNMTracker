"""Local CPU expression mapper selection. Trial output is always session-only."""

from __future__ import annotations

from pathlib import Path
from zipfile import BadZipFile

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDialog,
    QFileDialog,
    QHeaderView,
    QListWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from .i18n import CheckBox, literal, phrase, status, tr
from . import bundled_mapper, face_delta
from .dialogs import button, label, panel, row
from .direct_mapper import DirectMapper, MapperOverride
from .mapper_data import TRAIN_FILE
from .outputs import NAMES

MODEL_FILE_ERRORS = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    IndexError,
    OverflowError,
    EOFError,
    BadZipFile,
    RuntimeError,
)
STARTUP_FILE = "startup-mapper.npz"
PERSONAL_DELTA = "personal_mouth_correction"
STANDARD, BUNDLED, PERSONAL = range(3)


def bundled_override(teacher=True):
    """Use the same pinned Hybrid weights for startup, UI and remote control."""
    return MapperOverride(bundled_mapper.load(), bundled=True, teacher=teacher)


def startup_mapper(config_dir, cfg):
    if cfg.get("use_saved_mapper") is not True:
        return None
    if cfg.get("mapper_source") == "bundled":
        return bundled_override(cfg.get("hybrid_teacher", True) is True)
    return MapperOverride(
        DirectMapper.load(Path(config_dir) / STARTUP_FILE), teacher=cfg.get(PERSONAL_DELTA, True) is True
    )


def remember_mapper(config_dir, cfg, selection, remember):
    # A trial must neither replace nor disable a previously chosen normal model.
    if selection is not None and selection.trial:
        return
    if selection is not None and remember:
        if selection.bundled:
            cfg["mapper_source"] = "bundled"
        else:
            folder = Path(config_dir)
            folder.mkdir(parents=True, exist_ok=True)
            selection.model.save(folder / STARTUP_FILE)
            cfg["mapper_source"] = "personal"
        cfg["use_saved_mapper"] = True
    else:
        cfg.pop("use_saved_mapper", None)
        cfg.pop("mapper_source", None)


def metric(score, key):
    value = score.get(key) if isinstance(score, dict) else None
    return f"{value:.3f}" if isinstance(value, (int, float)) else "—"


class MapperDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.selection = parent.mapper_override
        self.personal = getattr(parent, "personal_mapper", None)
        current = STANDARD
        if self.selection is not None:
            current = BUNDLED if self.selection.bundled else PERSONAL
            if current == PERSONAL:
                self.personal = self.selection.model
        self.model = None
        self.files = []
        self.setWindowTitle(tr("独自Mapper  •  GNM Tracker"))
        self.resize(810, 716)
        box = QVBoxLayout(self)
        box.setSpacing(9)
        box.setContentsMargins(20, 16, 20, 16)
        sources = ("標準", "同梱Mapper", "個人用Mapper")
        self.open_button = button("学習済みファイルを開く", "", self.load)
        box.addLayout(
            row(
                label("独自Mapper", "h2"),
                label("GNM  383  →  ARKit  52", "tag"),
                None,
                label(
                    phrase("使用中　")
                    + sources[current]
                    + ("（試験）" if self.selection and self.selection.trial else "")
                ),
            )
        )
        self.modes = QButtonGroup(self)
        tabs = row()
        for mode, title in enumerate(sources):
            tab = button(title, "gainTab")
            tab.setCheckable(True)
            self.modes.addButton(tab, mode)
            tabs.addWidget(tab, 1)
        self.modes.idClicked.connect(self.choose)
        box.addLayout(tabs)
        card, group = panel()
        self.training_card = card
        box.addWidget(card)
        group.setSpacing(6)
        group.addLayout(
            row(
                label("iPhone比較の記録を追加します。目安は30〜60秒を3本です。"),
                None,
                self.open_button,
            )
        )
        self.refit = CheckBox("1件ずつ検証し、全件で再学習する（2件以上）")
        self.refit.setToolTip(
            "記録が3件以上あれば、表情の連動と非線形の推定も項目ごとに検証します。10件で1分ほどかかります。\n"
            "保存した時刻が5分以上離れた記録は別の撮影とみなします。撮影が2回以上あれば、\n"
            "非線形の推定を使う項目は、撮影を丸ごと取り分けた検証で選びます。"
        )
        self.refit.setEnabled(False)
        self.refit.toggled.connect(self.refresh_files)
        group.addWidget(self.refit)
        self.listing = QListWidget()
        self.listing.setStyleSheet("""
            QListWidget {background:#101010; border:1px solid #353535; padding:3px;}
            QListWidget::item {padding:3px 6px;}
            QListWidget::item:selected {color:white; background:#383838;}
        """)
        self.listing.setFixedHeight(66)
        group.addWidget(self.listing)
        self.train_btn = button("学習して保存", "primary", self.train)
        self.train_btn.setEnabled(False)
        group.addLayout(
            row(
                button("記録を追加", "", self.add),
                button("フォルダーから一括追加", "", self.add_folder),
                button("選択を外す", "link", self.remove),
                None,
                self.train_btn,
            )
        )
        self.summary = label("", "info")
        self.summary.setWordWrap(True)
        box.addWidget(self.summary)
        self.table = QTableWidget()
        self.table.setStyleSheet("""
            QTableWidget {background:#000; border:1px solid #353535; alternate-background-color:#141414;}
            QTableWidget::item {padding:2px 8px; font:13px 'Segoe UI';}
            QTableWidget::item:selected {background:#303030; color:#fff;}
            QHeaderView {background:#191919;}
            QHeaderView::section {background:#191919; color:#ccc; border:0; padding:6px 2px;}
        """)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setDefaultSectionSize(25)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        box.addWidget(self.table, 1)
        self.remember = CheckBox("次回起動時も採用項目を使う")
        self.remember.setChecked(parent.cfg.get("use_saved_mapper") is True)
        self.remember.setToolTip(
            "同梱版は選択だけを記憶します。個人用はこのPCの設定フォルダーにコピーします。"
        )
        self.trial = CheckBox("試験出力（今回のみ）　学習済みの項目を使う")
        self.trial.setToolTip("視線は上下・内外の両方向がそろった軸のみ切り替えます。")
        self.trial.toggled.connect(self.update_apply)
        self.teacher = CheckBox("MP学習＋唇の接触補正")
        self.teacher.setChecked(
            self.selection.teacher if current == BUNDLED else parent.cfg.get("hybrid_teacher", True) is True
        )
        self.teacher.setToolTip("頬の膨らみ、左右の口角の上下、口の左右移動を補正します。\n唇を閉じて頬を膨らませている間の反応の落ち込みを抑えます。\n正面登録後は唇3か所の間隔から閉じ残りも補正します。\n目は実測で閉じたときだけ閉眼値を補います。追跡中にMediaPipeは動作しません。")
        self.mouth = CheckBox("頬・口元の補正")
        self.mouth.setChecked(
            self.selection.delta
            if current == PERSONAL and not self.selection.trial
            else parent.cfg.get(PERSONAL_DELTA, True) is True
        )
        self.mouth.setToolTip("採用判定にかかわらず、頬の膨らみ、左右の口角の上下、口の左右移動の7項目に補正後の値を使います。\nほかの項目は個人用Mapperのままです。オフにすると7項目も採用判定に従います。")
        box.addLayout(row(self.trial, self.teacher, self.mouth, None, self.remember))
        self.description = label("")
        self.description.setWordWrap(True)
        box.addWidget(self.description)
        self.status = label("")
        self.status.setWordWrap(True)
        box.addWidget(self.status)
        self.use = button("適用", "primary", self.apply)
        box.addLayout(
            row(
                None,
                button("キャンセル", "", self.reject),
                self.use,
            )
        )
        self.current_mode = None
        self.choose(current)
        if current == PERSONAL:
            self.trial.setChecked(self.selection.trial)

    def layout_for(self, mode):
        self.current_mode = mode
        self.modes.button(mode).setChecked(True)
        self.trial.setChecked(False)
        self.trial.setVisible(mode == PERSONAL)
        self.training_card.setVisible(mode == PERSONAL)
        self.remember.setVisible(mode != STANDARD)
        self.teacher.setVisible(mode == BUNDLED)
        self.mouth.setVisible(mode == PERSONAL)
        self.model = None
        self.table.setRowCount(0)
        headers = (
            ["表情", "標準 r", "直接 r", "標準 MAE", "直接 MAE", "採用判定"]
            if mode == PERSONAL
            else ["表情", "ARKit", "出力元"]
        )
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels([tr(title) for title in headers])
        self.table.horizontalHeader().setSectionResizeMode(
            0,
            QHeaderView.ResizeMode.ResizeToContents
            if mode == PERSONAL
            else QHeaderView.ResizeMode.Stretch,
        )
        self.status.setToolTip("")
        self.update_apply()

    def choose(self, mode):
        if self.current_mode == mode:
            return
        self.layout_for(mode)
        if mode == PERSONAL:
            self.summary.setText("個人用Mapperを開くか、比較記録から作成してください。")
            self.description.setText(
                "通常は相関と平均絶対誤差（MAE）が改善した項目を採用します。視線は眼球追跡を優先します。"
            )
            self.status.setText(
                "追跡を停止すると学習できます。"
                if self.parent().worker
                else "1本から作成できます。「学習して保存」を押すと、このPCで学習が始まります。"
            )
            try:
                saved = self.parent().prefs.parent / STARTUP_FILE
                if self.personal is None and saved.is_file():
                    self.personal = DirectMapper.load(saved)
                if self.personal is not None:
                    self.show_model(self.personal)
            except MODEL_FILE_ERRORS as exc:
                self.status.setText(phrase("個人用Mapperを読み込めませんでした。{0}", status(str(exc)[:100])))
            return

        from .compare_ui import LABELS

        if mode == BUNDLED:
            self.summary.setText("同梱Mapper")
            self.description.setText(
                "Hybrid向けに、1人のiPhone記録と、ほかの顔の動画35本で学習しました。"
            )
            try:
                self.model = bundled_mapper.load()
                if self.teacher.isChecked():
                    face_delta.load()
            except MODEL_FILE_ERRORS:
                self.model = None
                self.status.setText(
                    "同梱Mapperを読み込めません。配布版を再展開するか、標準を選んでください。"
                )
                return
            n = int(self.model.approved.sum())
            self.summary.setText(
                phrase("同梱Mapper　{0} 項目を直接推定　／　視線など残り {1} 項目は標準", n, len(NAMES) - n)
            )
            self.status.setText(
                "iPhoneや学習用データは不要です。「同梱Mapperを適用」で切り替わります。"
            )
        else:
            self.summary.setText("標準　52 項目を従来の方式で追跡します。")
            self.description.setText(
                "「同梱Mapper」は学習なしで試せます。「個人用Mapper」では自分の比較記録を使って学習できます。"
            )
            self.status.setText(
                "現在の設定です。"
                if self.selection is None
                else "標準に戻しても保存済みの個人用Mapperは残ります。"
            )
        self.table.setRowCount(len(NAMES))
        for i, key in enumerate(NAMES):
            direct = self.model is not None and self.model.approved[i]
            for j, text in enumerate(
                (LABELS.get(key, key), key, "同梱Mapper" if direct else "標準")
            ):
                item = QTableWidgetItem(tr(text))
                if direct and j == 2:
                    item.setForeground(Qt.GlobalColor.cyan)
                self.table.setItem(i, j, item)
        self.table.scrollToTop()
        self.update_apply()

    def add(self):
        files, _ = QFileDialog.getOpenFileNames(self, tr("比較記録の追加"), "", tr("学習データ (*.npz)"))
        self.append([Path(f) for f in files])

    def add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, tr("比較記録の保存先を選択"))
        if folder:
            paths = [Path(folder) / TRAIN_FILE, *sorted(Path(folder).glob("*/" + TRAIN_FILE))]
            found = [p for p in paths if p.is_file()]
            if not found:
                self.status.setText("このフォルダーと直下のフォルダーに学習データがありません。")
            self.append(found)

    def append(self, paths):
        for path in paths:
            if path not in self.files:
                self.files.append(path)
        self.refresh_files()

    def remove(self):
        index = self.listing.currentRow()
        if index >= 0:
            self.files.pop(index)
            self.refresh_files()

    def refresh_files(self):
        self.refit.setEnabled(len(self.files) >= 2)
        if not self.refit.isEnabled():
            self.refit.setChecked(False)
        self.listing.clear()
        for i, path in enumerate(self.files):
            kind = (
                "学習・検証"
                if len(self.files) == 1 or self.refit.isChecked()
                else "検証"
                if i == len(self.files) - 1
                else "学習"
            )
            self.listing.addItem(f"{tr(kind)}　{path.parent.name}  /  {path.name}")
            self.listing.item(i).setToolTip(str(path))
        self.listing.scrollToBottom()
        self.train_btn.setEnabled(bool(self.files) and self.parent().worker is None)

    def train(self):
        if self.parent().worker is not None or not self.files:
            return
        name, _ = QFileDialog.getSaveFileName(
            self,
            tr("独自Mapperの保存先"),
            str(self.files[0].parent / "my_mapper.npz"),
            "Mapper (*.npz)",
        )
        if not name:
            return
        path = Path(name)
        if path.suffix.lower() != ".npz":
            path = Path(name + ".npz")
        if (
            path.resolve() in [p.resolve() for p in self.files]
            or path.name.lower() == TRAIN_FILE
            or path.resolve() == bundled_mapper.PATH.resolve()
        ):
            self.status.setText("学習データや同梱Mapperとは別のファイル名にしてください。")
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            from .mapper_train import train_files

            model = train_files(self.files, refit_all=self.refit.isChecked())
            model.save(path)
            self.show_model(DirectMapper.load(path))
            self.status.setText(phrase("学習結果と項目ごとの検証値を保存しました　{0}", literal(path.name)))
            self.status.setToolTip(str(path))
        except MODEL_FILE_ERRORS as exc:
            self.status.setText(phrase("学習できませんでした。{0}", status(str(exc)[:130])))
        finally:
            QApplication.restoreOverrideCursor()

    def load(self):
        name, _ = QFileDialog.getOpenFileName(self, tr("独自Mapperを選択"), "", "Mapper (*.npz)")
        if not name:
            return
        try:
            self.show_model(DirectMapper.load(name))
            self.status.setText(phrase("読み込み済み　{0}　「適用」で出力を切り替えます。", literal(Path(name).name)))
        except MODEL_FILE_ERRORS as exc:
            self.status.setText(phrase("読み込めませんでした。{0}", status(str(exc)[:130])))

    def show_model(self, model):
        r = model.report
        if r.get("inference_only"):
            raise ValueError("配布用のモデルです。「同梱Mapper」から選んでください。")
        if self.modes.checkedId() != PERSONAL:
            self.layout_for(PERSONAL)
        source = "iPhone" if r["kind"] == "iphone" else "試験用データ（iPhone実測なし）"
        n = int(model.approved.sum())
        counts = (
            phrase("{0}件", r['recordings'])
            + (phrase("（撮影{0}回）", r['sessions']) if r.get("sessions") else "")
            + phrase("を交差検証し、全{0}組で再学習", f"{r['train']:,}")
            if r.get("split") == "leave_one_recording_out"
            else phrase("学習 {0} 組　検証 {1} 組", f"{r['train']:,}", f"{r['validation']:,}")
        )
        self.summary.setText(
            phrase(
                "{0}　{1}　学習済み {2} / 52　採用 {3} 項目\n選定用の49項目相関（{4} 組）　標準 {5}    採用後 {6}",
                source, counts, int(model.trained.sum()), n, f"{r['complete49']:,}", metric(r['standard49'], 'r'), metric(r['selected49'], 'r'),
            )
            + (
                phrase("    別の撮影での目安 {0}", metric(r['session49'], 'r'))
                if r.get("session49")
                else ""
            )
        )
        self.table.setRowCount(len(NAMES))
        order = sorted(
            range(len(NAMES)), key=lambda i: (not model.approved[i], not model.trained[i])
        )
        for row_index, i in enumerate(order):
            key = NAMES[i]
            s = r["channels"][key]
            reason = (
                (
                    "採用（連動）"
                    if s.get("interactions")
                    else "採用（非線形）"
                    if s.get("nonlinear")
                    else "採用"
                )
                if model.approved[i]
                else "未学習"
                if not model.trained[i]
                else "全体を優先"
                if s.get("reason") == "pooled49"
                else "眼球追跡"
                if key.startswith("eyeLook")
                else "標準"
            )
            for j, text in enumerate(
                (
                    key,
                    metric(s["standard"], "r"),
                    metric(s["direct"], "r"),
                    metric(s["standard"], "mae"),
                    metric(s["direct"], "mae"),
                    reason,
                )
            ):
                item = QTableWidgetItem(tr(text))
                item.setToolTip(tr(phrase("学習 {0} 組　検証 {1} 組", f"{s['train']:,}", f"{s['validation']:,}")))
                if j:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row_index, j, item)
        self.table.scrollToTop()
        self.model = model
        self.personal = model
        self.trial.setChecked(False)
        self.update_apply()

    def update_apply(self):
        mode = self.modes.checkedId()
        if mode == STANDARD:
            self.use.setText("標準に戻す" if self.selection else "標準を使用中")
            self.use.setEnabled(self.selection is not None)
            return
        available = False
        if self.model is not None:
            try:
                MapperOverride(self.model, self.trial.isChecked(), bundled=mode == BUNDLED, teacher=False)
                available = True
            except ValueError:
                pass
        self.use.setEnabled(available)
        self.remember.setEnabled(available and not self.trial.isChecked())
        self.mouth.setEnabled(available and not self.trial.isChecked())
        self.use.setText(
            "同梱Mapperを適用"
            if mode == BUNDLED
            else "試験出力を適用"
            if self.trial.isChecked()
            else "採用項目を適用"
        )

    def apply(self):
        mode = self.modes.checkedId()
        if mode == STANDARD:
            self.reset()
            return
        correction = self.teacher if mode == BUNDLED else self.mouth
        try:
            if mode == BUNDLED:
                selection = bundled_override(correction.isChecked())
            else:
                selection = MapperOverride(
                    self.model, self.trial.isChecked(), teacher=correction.isChecked()
                )
        except MODEL_FILE_ERRORS:
            self.status.setText(
                "同梱Mapperを読み込めません。配布版を再展開するか、標準を選んでください。"
                if mode == BUNDLED
                else "頬・口元の補正を読み込めません。配布版を再展開するか、補正をオフにしてください。"
            )
            return
        try:
            remember_mapper(
                self.parent().prefs.parent,
                self.parent().cfg,
                selection,
                self.remember.isChecked(),
            )
        except MODEL_FILE_ERRORS as exc:
            self.status.setText(phrase("起動用のMapperを保存できませんでした。{0}", status(str(exc)[:130])))
            return
        if self.remember.isChecked() and not selection.trial:
            self.parent().cfg["hybrid_teacher" if mode == BUNDLED else PERSONAL_DELTA] = selection.delta
        self.selection = selection
        self.accept()

    def reset(self):
        self.selection = None
        remember_mapper(self.parent().prefs.parent, self.parent().cfg, None, False)
        self.accept()
