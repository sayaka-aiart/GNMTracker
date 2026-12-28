"""GNM Tracker for Windows."""

from __future__ import annotations

import copy
import json
import os
import sys
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .i18n import CheckBox, Message, joined, literal, phrase, retranslate, set_language, status, tr
from .paths import CONFIG, LEGACY_CONFIG, SAMPLES, modules

modules()
import numpy as np

from . import assignments, geometry, vmc, vts_direct
from .calibration import Profile
from .control import Control
from .dialogs import (
    DirectEyesDialog, DirectInputsDialog, GainDialog, OrientationDialog, OutputDialog,
    button, combo, label, row, slider,
)
from .outputs import Motion, Route
from .pulse import Reading, action, icon, rule, section, symbol
from .runtime import Session, Source, cameras
from .vmc import Settings as VmcSettings
from .vmc import Stream as VmcStream
from .vts_direct import Direct, EyeResponse, Orientation
from .widgets import Gaze, Signals, Viewfinder, logo

RESOLUTIONS = [
    (1280, 720, 30),
    (1920, 1080, 30),
    (1280, 720, 60),
    (1920, 1080, 60),
    (640, 480, 30),
    (0, 0, 0),
]
EXPOSURES = (0, -6, -7, -8)
TRACKING_LIMITS = (60, 30, 20)


def camera_profile(values=None):
    # Preserve explicit axis overrides on older rigs during migration.
    values = values or {}
    defaults = {
        "iphone_axes": values.get("signs", [1, 1, 1])[1:] == [1, 1],
        "expression_response": True,
        "camera_exposure": -6,
    }
    return Profile(**(defaults | values)).validate()

LATENCY_HELP = "映像取得から表情の計算までの時間です。補間出力の待ち時間は含みません。"


def latency_tip(samples, now):
    values = [ms for completed, ms in samples if now - 5 <= completed <= now]
    if not values:
        return LATENCY_HELP
    n = len(values)
    lines = [
        LATENCY_HELP,
        phrase("直近5秒の実追跡  {0}枚　平均 {1} ms　最大 {2} ms", n, f"{sum(values) / n:.1f}", f"{max(values):.1f}"),
    ]
    if n >= 20:
        p95, p99 = np.percentile(values, [95, 99], method="weibull")
        line = phrase("95%のフレームが {0} ms以内", f"{p95:.1f}")
        if n >= 100:
            line += phrase("　99%が {0} ms以内", f"{p99:.1f}")
        lines.append(line)
    return joined("\n", lines)


class Window(QMainWindow):
    def __init__(self, config_dir=CONFIG, *, default_language=None):
        super().__init__()
        self.setWindowTitle("GNM Tracker 0.55.0  •  GNM Head")
        self.setWindowIcon(QIcon(logo(96)))
        self.resize(1280, 800)
        self.setMinimumSize(945, 620)
        self.prefs = Path(config_dir) / "settings-v053.json"
        self.direct = None
        self.vts_registry = ("", {})
        self.vmc = None
        self.cfg = {}
        self.profiles = {}
        self.destinations = [Route(), Route(port=49984)]
        self.use_second = False
        candidates = (
            self.prefs.name,
            "settings-v052.json",
            "settings-v051.json",
            "settings-v050.json",
            "settings-v049.json",
            "settings-v048.json",
            "settings-v047.json",
            "settings-v046.json",
            "settings-v045.json",
            "settings-v044.json",
            "settings-v043.json",
            "settings-v042.json",
            "settings-v041.json",
            "settings-v040.json",
            "settings-v039.json",
            "settings-v038.json",
            "settings-v037.json",
            "settings-v036.json",
            "settings-v035.json",
            "settings-v034.json",
            "settings-v033.json",
            "settings-v032.json",
            "settings-v031.json",
            "settings-v030.json",
            "settings-v029.json",
            "settings-v028.json",
            "settings-v027.json",
            "settings-v026.json",
            "settings-v025.json",
            "settings-v024.json",
            "settings-v023.json",
            "settings-v022.json",
            "settings-v021.json",
            "settings-v020.json",
            "settings-v019.json",
            "settings-v018.json",
            "settings-v017.json",
            "settings-v017-chew.json",
            "settings-v016.json",
            "settings-v015.json",
            "settings-v014.json",
            "settings-v013.json",
            "settings-v012.json",
            "settings-v011.json",
            "settings-v010.json",
            "settings-v09.json",
            "settings-v08.json",
            "settings-v07.json",
            "settings-v06.json",
            "settings-v05.json",
            "settings-v04.json",
            "settings-v03.json",
            "settings-v02.json",
            "settings.json",
        )
        directories = [self.prefs.parent]
        if self.prefs.parent == CONFIG:
            directories.append(LEGACY_CONFIG)
        source = next(
            (d / name for d in directories for name in candidates if (d / name).is_file()),
            self.prefs,
        )
        if not source.is_file():
            self.cfg.update(use_saved_mapper=True,
                            mapper_source="bundled", hybrid_teacher=True)
        if source.is_file():
            try:
                data = json.loads(source.read_text(encoding="utf-8"))
                self.profiles = {k: camera_profile(v) for k, v in data["profiles"].items()}
                if source.name == "settings.json":
                    # The new eyelid and gaze scales need fresh measurements.
                    for profile in self.profiles.values():
                        profile.neutral = profile.closed = None
                a, b = data["destinations"]
                self.destinations = [Route(**a), Route(**b)]
                self.use_second = bool(data["use_second"])
                if source.name == "settings-v045.json":
                    # The 0.45 gaze/roll workaround is now the VTS baseline.
                    # Do not apply it twice. Keep fixed views and unrelated axes.
                    axes = data.get("direct_orientation")
                    if isinstance(axes, dict):
                        axes.pop("gaze_x", None)
                        axes.pop("roll", None)
                    if data.get("direct_basis") == "tracking":
                        data["direct_basis"] = "preview"
                data.pop("preset", None)
                data.pop("show_compact", None)
                self.cfg = data
            except (ValueError, KeyError, TypeError, OSError, AttributeError):
                traceback.print_exc()
        saved = self.cfg.get("language")
        self.language = set_language(saved if saved in ("ja", "en") else default_language)
        self.profile = Profile()
        self.worker = None
        self.mapper_override = None
        self.personal_mapper = None
        self.last = None
        self.preview_time = 0.0
        self.pending_reference = False
        self.advanced = None
        self.comparison = None
        self.closing = False
        self.error = ""
        self.sources = []
        self.timer_save = QTimer(self)
        self.timer_save.setSingleShot(True)
        self.timer_save.timeout.connect(self.save)
        self.build()
        self.refresh()
        if self.cfg.get("use_saved_mapper") is True:
            from .mapper_ui import MODEL_FILE_ERRORS, startup_mapper

            try:
                self.set_mapper(startup_mapper(self.prefs.parent, self.cfg))
            except MODEL_FILE_ERRORS:
                self.note("起動用の独自Mapperを読み込めないため、標準方式で開始しました。", True)
        self.tick = QTimer(self)
        # Preview repainting is independent of capture, fitting and UDP.
        self.tick.setInterval(32)
        self.tick.timeout.connect(self.poll)
        self.tick.start()
        self.control = Control(self)

    def switch_language(self):
        self.language = set_language("en" if self.language == "ja" else "ja")
        self.cfg["language"] = self.language
        retranslate(self)
        if self.comparison is not None:
            self.comparison.translate_table()
        self.view.update()
        self.levels.update()
        self.save()

    def build(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        box = QVBoxLayout(root)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        brand = QLabel()
        brand.setPixmap(logo(39))
        self.badge = label("スタンバイ", "badge")
        self.status_light = label("○", "h2")
        self.compare_button = button("iPhone 比較", "", self.compare)
        self.mapper_button = button("独自Mapper", "", self.edit_mapper)
        self.control_button = button("外部操作", "", lambda: self.control.settings())
        self.control_button.setToolTip("ローカルAPI と MCP の設定")
        self.language_button = button(Message("English", "日本語"), "", self.switch_language)
        self.language_button.setToolTip("表示言語を切り替え")
        self.version_tag = label("    FACE TRACKING   /   0.55.0", "tag")
        self.compare_button.setIcon(icon("phone"))
        header = row(
            brand,
            label("GNM TRACKER", "brand"),
            self.version_tag,
            None,
            self.status_light,
            self.badge,
            self.control_button,
            self.mapper_button,
            self.compare_button,
            self.language_button,
            action("help", "接続ガイド", self.guide),
        )
        header.setContentsMargins(22, 12, 22, 12)
        box.addLayout(header)
        box.addWidget(rule())
        body = QHBoxLayout()
        body.setSpacing(0)
        box.addLayout(body, 1)
        self.build_input(body)
        body.addWidget(rule(True))
        self.build_preview(body)
        body.addWidget(rule(True))
        self.build_monitor(body)
        box.addWidget(rule())
        self.build_output(box)
        self.restore_controls()

    def build_input(self, body):
        side = QScrollArea()
        side.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side.setWidgetResizable(True)
        side.setMinimumWidth(255)
        side.setMaximumWidth(330)
        content = QWidget()
        left = QVBoxLayout(content)
        left.setSpacing(0)
        left.setContentsMargins(0, 0, 0, 0)
        side.setWidget(content)
        body.addWidget(side, 28)
        self.input_sections = []
        self.reload = action("reset", "一覧を更新", self.refresh)
        self.browse = action("folder", "動画を開く", self.open_video)
        b = section(1, "映像入力", self.browse, self.reload)
        self.input_sections.append(b)
        left.addLayout(b, 5)
        self.source = combo([])
        self.source.setMaxVisibleItems(18)
        b.addWidget(self.source)
        self.format = combo(
            [
                "720p / 30 fps",
                "1080p / 30 fps",
                "720p / 60 fps",
                "1080p / 60 fps",
                "480p / 30 fps",
                "自動",
            ]
        )
        self.legacy = CheckBox("互換モード")
        self.legacy.setToolTip("カメラを開けない場合、OpenCV経由で接続します。")
        self.file_format = label("動画の解像度・フレームレートを使用", "micro")
        self.file_format.setMinimumHeight(32)
        b.addLayout(row((self.format, 1), self.legacy, (self.file_format, 1)))
        self.exposure = combo([
            "露出を変更しない", "固定露出 1/64 秒（60 fps）", "固定露出 1/128 秒", "固定露出 1/256 秒",
        ])
        self.exposure.setToolTip(
            "60 fps のカメラ入力時だけ固定し、停止時に元の露出モードに戻します。"
            "暗いときは照明を増やすか「露出を変更しない」を選んでください。"
            "非対応機種では元の設定で続行します。"
        )
        b.addWidget(self.exposure)
        self.limit = combo([f"{fps} fps" for fps in TRACKING_LIMITS])
        self.inference = label("", "micro")
        self.inference.setToolTip(Message(
            "GPUで729点を検出し、CPUで頭部姿勢・視線・頬・表情を推定します。",
            "The GPU detects 729 landmarks. The CPU estimates head pose, gaze, cheeks and expression.",
        ))
        b.addLayout(row(label("推論モデル", "micro"), None, self.inference))
        self.limit.setToolTip(
            "実追跡の上限です。60 fps 入力では追跡上限「60 fps」を推奨します。"
        )
        b.addLayout(row(label("追跡上限"), None, self.limit))
        left.addWidget(rule())
        self.clear = action("reset", "登録を解除", self.clear_ref)
        b = section(2, "基準の登録", self.clear)
        self.input_sections.append(b)
        left.addLayout(b, 3)
        self.calibrate = button("正面・無表情", "", self.reference)
        self.calibrate.setEnabled(False)
        self.calibrate.setToolTip("正面・無表情を登録")
        self.close_eyes = button("閉眼", "", self.eye_reference)
        self.close_eyes.setToolTip("正面の登録後に押して、両目を約1.6秒閉じます。")
        self.close_eyes.setEnabled(False)
        self.cheek_register = button("両頬", "", self.puff_reference)
        self.cheek_register.setToolTip(
            "「正面・無表情」の後に、笑わず唇を閉じて両頬を約1.8秒膨らませます。小さな膨らみの感度も左右別に合わせます。"
        )
        self.cheek_register.setEnabled(False)
        for btn in (self.calibrate, self.close_eyes, self.cheek_register):
            btn.setObjectName("registration")
            btn.setIconSize(QSize(13, 13))
        choices = row((self.calibrate, 2), (self.close_eyes, 1), (self.cheek_register, 1))
        choices.setSpacing(5)
        b.addLayout(choices)
        self.reference_desc = label("", "micro")
        self.reference_desc.setWordWrap(True)
        b.addWidget(self.reference_desc)
        left.addWidget(rule())
        b = section(3, "トラッキング調整")
        self.input_sections.append(b)
        left.addLayout(b, 4)
        self.smooth = slider(0, 100, 38)
        self.smooth.setToolTip(
            "同梱・個人用Mapperでは、閉眼・目細め・見開きの小さな揺れも左右別に抑えます。\n"
            "素早いまばたきはそのまま反映します。0でスムージングをオフにします。"
        )
        self.strength = slider(10, 250, 110)
        self.sval = label("38", "info")
        self.gval = label("110%", "info")
        for name, sl, num in [
            ("表情の強さ", self.strength, self.gval),
            ("滑らかさ", self.smooth, self.sval),
        ]:
            num.setFixedWidth(45)
            num.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            lbl = label(name)
            lbl.setMinimumWidth(70)
            b.addLayout(row(lbl, (sl, 1), num))
            sl.valueChanged.connect(self.changed)
        self.adjust = button("表情ごとの調整", "", self.gains)
        self.adjust.setIcon(icon("tune"))
        b.addWidget(self.adjust)

    def build_preview(self, body):
        center = QVBoxLayout()
        center.setSpacing(10)
        center.setContentsMargins(16, 12, 16, 8)
        body.addLayout(center, 71)
        self.mirror = button("左右反転", "preview")
        self.overlay = button("特徴点", "preview")
        self.privacy = button("映像を隠す", "preview")
        for check, key, glyph in (
            (self.mirror, "mirror", "mirror"),
            (self.overlay, "overlay", "mesh"),
            (self.privacy, "privacy", "hide"),
        ):
            check.setAccessibleName(check.source_text)
            check.setCheckable(True)
            check.setIcon(icon(glyph))
            check.setChecked(bool(self.cfg.get(key, key != "privacy")))
        self.mirror.setToolTip(
            "プレビューを左右反転します。VTS 直接接続と VMC の「プレビューに合わせる」では、"
            "送信の左右も連動します。"
        )
        self.privacy.setToolTip("カメラの入力は続け、特徴点と線だけを表示します。")
        self.preview_title = label("プレビュー", "h2")
        top = row(
            symbol("face"),
            self.preview_title,
            None,
            self.mirror,
            self.overlay,
            self.privacy,
        )
        top.setSpacing(7)
        center.addLayout(top)
        self.view = Viewfinder()
        center.addWidget(self.view, 1)
        self.slow_since = None
        self.rate_warning = label(Message(
            "実追跡が遅れています。使用する GPU と他のアプリの負荷を確認してください。",
            "Tracking is slow. Check the selected GPU and other apps’ GPU usage.",
        ), "micro")
        self.rate_warning.setWordWrap(True)
        self.rate_warning.setStyleSheet("color: #ffc46b")
        self.rate_warning.hide()
        center.addWidget(self.rate_warning)
        self.fps = Reading("実追跡", "fps")
        self.fps.setToolTip("顔を検出し、表情を計算できた入力の枚数です。補間は含みません。")
        self.ms = Reading("解析", "ms")
        self.ms.setToolTip(LATENCY_HELP)
        self.ms.installEventFilter(self)
        self.res = Reading("入力", "")
        self.err = Reading("投影誤差", "px")
        self.err.setToolTip(
            "3Dモデルの投影と検出した2D特徴点の距離の中央値。表情の正解率ではありません。"
        )
        center.addLayout(
            row(
                (self.fps, 4),
                rule(True),
                (self.ms, 4),
                rule(True),
                (self.err, 4),
                rule(True),
                (self.res, 6),
            )
        )

    def build_monitor(self, body):
        side = QWidget()
        side.setMinimumWidth(233)
        side.setMaximumWidth(360)
        body.addWidget(side, 29)
        right = QVBoxLayout(side)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        monitor = section(4, "表情モニター", action("tune", "表情ごとの調整", self.gains))
        right.addLayout(monitor, 1)
        self.levels = Signals()
        monitor.addWidget(self.levels, 1)
        right.addWidget(rule())
        gaze = section(5, "視線・頭の角度")
        right.addLayout(gaze)
        self.gaze = Gaze(self.levels)
        self.angles = [label("—°", "angle") for _ in range(3)]
        angles = QVBoxLayout()
        for title, number in zip(("上下", "左右", "傾き"), self.angles):
            angles.addLayout(row(label(title, "micro"), None, number))
        axes = row(self.gaze)
        axes.addLayout(angles, 1)
        gaze.addLayout(axes)

    def build_output(self, box):
        self.start = button("トラッキング開始", "primary", self.toggle)
        self.start.setIcon(icon("play"))
        self.edit = action("tune", "送信先を編集", self.edit_outputs)
        self.mode = combo(["VBridger  ·  表情強調", "iFacialMocap  ·  UDP", "VBridger  ·  標準"])
        self.mode.addItem("VTube Studio  ·  直接接続", "direct")
        self.mode.addItem("VBridger ＋ VTS · 併用", "corners")
        self.mode.addItem("VMC  ·  VRM アプリ", "vmc")
        self.vmc_settings = VmcSettings.from_settings(self.cfg.get("vmc"))
        saved = self.cfg.get("output_assignments")
        self.output_presets = saved if isinstance(saved, dict) else {}
        self.assign_button = button("割り当て", "", self.edit_assignments)
        self.assign_button.setToolTip("送信を停止して、送信名・範囲・反転・送信の有無を設定します。")
        self.mode.setToolTip(
            "併用時は VBridger の表情強調と、VTS API の眉・口角・口XY・頬・顎XYを同時に送ります。\n"
            "直接接続は同じPCの VTube Studio API に送ります。初回は接続許可が必要です。\n"
            "表情強調は送信時に頬・口すぼめ・視線の反応を強めます。\n"
            "標準は従来の出力です。どちらもこのPCの UDP 49983 に送ります。\n"
            "VMC は VRM モデルを使うアプリに、表情・頭の向き・視線を VMC Protocol で送ります。"
        )
        self.flip_button = button("", "link", self.edit_orientation)
        self.set_orientation(
            Orientation.from_settings(self.cfg.get("direct_orientation")),
            self.cfg.get("direct_basis", "preview"),
        )
        self.eye_button = button("目元", "link", self.edit_direct_eyes)
        self.set_direct_eyes(EyeResponse.from_settings(self.cfg.get("direct_eyes")))
        self.input_names = button("VTS 入力名", "link", self.show_direct_inputs)
        self.input_names.setToolTip("モデル設定で使う入力名を検索・コピーします。")
        selector = QWidget()
        mode_box = QVBoxLayout(selector)
        mode_box.setContentsMargins(0, 0, 0, 0)
        mode_box.setSpacing(5)
        mode_box.addWidget(self.mode)
        self.direct_options = QWidget()
        names = row((self.flip_button, 1), self.eye_button, self.input_names)
        names.setSpacing(5)
        names.setContentsMargins(0, 0, 0, 0)
        self.direct_options.setLayout(names)
        mode_box.addWidget(self.direct_options)
        self.route_text = label("", "micro")
        self.route_text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.route_text.setWordWrap(True)
        self.send = button("送信を開始", "send", self.route)
        self.send.setCheckable(True)
        self.send.setEnabled(False)
        self.interpolate = CheckBox("60 fps 補間")
        self.interpolate.setToolTip(
            "30 fps カメラ向け。表情と姿勢を補間し、解析時間に合わせて送信の遅延を自動調整します。\n"
            "60 fps カメラや低遅延を優先する場合はオフにしてください。"
        )
        self.interpolate.setChecked(bool(self.cfg.get("interpolate", False)))
        self.interpolate.toggled.connect(self.schedule)
        self.geo = CheckBox()
        self.geo.setChecked(self.cfg.get("geo") is True)
        self.geo.setToolTip(
            "「表情ごとの調整」→「GNM 独自」で送信項目を選択します。\n"
            "VTS の同じ接続で最大65項目を追加。初回は正面・無表情を登録してください。\n"
            "VMC では同じ名前の表情として送ります。"
        )
        try:
            self.geometry_keys = tuple(c.key for c in geometry.selection(self.cfg["geometry_keys"]))
        except (KeyError, ValueError, TypeError):
            self.geometry_keys = tuple(geometry.KEYS[i] for i in geometry.PRIMARY)
            self.geo.setChecked(False)
        self.geo.toggled.connect(self.output_line)
        self.openxr = CheckBox("OpenXR 差分")
        self.openxr.setToolTip(
            "VTS に独立した22項目を追加送信します。初回は GNMXR で始まる入力を作成します。\n"
            "「表情ごとの調整」で各項目の動きと感度を確認できます。UDP は従来のままです。\n"
            "VMC では同じ名前の表情として送ります。VPOYO の舌4方向は常時変換し、ここでは残り18項目を追加します。"
        )
        self.openxr.setChecked(self.cfg.get("openxr") is True)
        self.openxr.toggled.connect(self.output_line)
        options = QWidget()
        switches = QVBoxLayout(options)
        switches.setContentsMargins(0, 0, 0, 0)
        switches.setSpacing(4)
        switches.addWidget(self.interpolate)
        switches.addWidget(self.openxr)
        switches.addWidget(self.geo)
        self.send.setIcon(icon("send"))
        self.route_title = label("外部出力", "h2")
        self.mode.setMinimumWidth(236)
        self.start.setMinimumWidth(168)
        self.send.setMinimumWidth(136)
        controls = row(
            (self.start, 8),
            rule(True),
            self.route_title,
            (selector, 10),
            self.edit,
            self.assign_button,
            (self.route_text, 12),
            options,
            (self.send, 7),
        )
        controls.setContentsMargins(16, 12, 16, 6)
        box.addLayout(controls)
        self.notice = label("入力を選んでトラッキングを開始してください。", "micro")
        self.notice.setWordWrap(True)
        self.notice.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.net = label("UDP   オフ", "micro")
        status = row((self.notice, 1), self.net)
        status.setContentsMargins(16, 1, 16, 8)
        box.addLayout(status)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "route_title"):
            compact = self.height() < 735 or self.width() < 1100
            for layout in self.input_sections:
                layout.setContentsMargins(*((11, 7, 11, 7) if compact else (16, 14, 16, 14)))
                layout.setSpacing(5 if compact else 10)
            self.route_title.setVisible(self.width() >= 1100)
            self.preview_title.setVisible(self.width() >= 1040)
            self.version_tag.setVisible(self.width() >= 1100)

    def restore_controls(self):
        for name in ("format", "limit", "mode"):
            cb = getattr(self, name)
            idx = self.cfg.get(name, 0)
            if name == "mode" and self.cfg.get("corner_output") is True:
                idx = cb.findData("corners")
            elif name == "mode" and self.cfg.get("direct_output") is True:
                idx = cb.findData("direct")
            if not isinstance(idx, int) or idx not in range(cb.count()):
                idx = 0
            cb.setCurrentIndex(idx)
            cb.currentIndexChanged.connect(self.schedule)
        self.legacy.setChecked(bool(self.cfg.get("legacy", False)))
        self.legacy.toggled.connect(self.schedule)
        self.format.currentIndexChanged.connect(self.show_exposure)
        self.exposure.currentIndexChanged.connect(self.change_exposure)
        self.source.currentIndexChanged.connect(self.selected)
        self.mode.currentIndexChanged.connect(self.output_line)
        for check in (self.mirror, self.overlay, self.privacy):
            check.toggled.connect(self.display)
        self.display()
        self.output_line()

    def edit_mapper(self):
        from .mapper_ui import MapperDialog

        if self.comparison is not None and self.comparison.started is not None:
            self.note("比較の記録が終了してから独自Mapperを変更できます。")
            return
        dialog = MapperDialog(self)
        if dialog.exec():
            self.set_mapper(dialog.selection)
            self.save()
        dialog.deleteLater()

    def set_mapper(self, selection):
        self.mapper_override = selection
        self.command("mapper", selection)
        title = phrase("独自Mapper")
        if selection is not None:
            if not selection.bundled:
                self.personal_mapper = selection.model
            title += " · 試験" if selection.trial else " · 同梱" if selection.bundled else " · 個人"
        self.mapper_button.setText(title)

    def compare(self):
        if self.comparison is None:
            from .compare_ui import CompareDialog

            self.comparison = CompareDialog(self)
        self.comparison.showNormal()
        self.comparison.raise_()
        self.comparison.activateWindow()

    def guide(self):
        QMessageBox.information(
            self,
            tr("接続ガイド"),
            tr("VTube Studio に直接送る場合\n\n"
            "VBridger の送信を止め、VTube Studio の API を有効にします（8001）。\n"
            "「VTube Studio · 直接接続」を選んでトラッキングを開始し、\n"
            "「送信を開始」を押します。初回は「GNM Tracker Direct」を許可してください。\n"
            "「左右設定」の初期値は「プレビューに合わせる」です。上部の「左右反転」で鏡像と元映像を切り替えます。\n"
            "横視線と顔の傾き Z は自動で VTS に合わせます。通常は個別の反転は不要です。\n"
            "「目元」で EyeOpen の入力範囲と、まばたき・目細め・見開きの強さを選べます。\n"
            "「VTS 入力名」で名前を確認し、VTS のモデル設定で出力に割り当てます。\n"
            "左右の頬や口角はモデル設定で MTDirect の入力を割り当てます。\n\n"
            "直接接続と VBridger ＋ VTS では「OpenXR 差分」をオンにすると、\n"
            "GNMXR で始まる22項目を VTS の入力に追加できます。\n"
            "左右の眉は GNMBrowY（上下）・Tilt（角度）・In（鼻側）に L / R を付けた入力です。\n"
            "「GNM 独自」は眉6項目を含め最大65項目です。超える場合は手動選択を優先します。\n\n"
            "VBridger と同じPCで使う場合\n\n"
            "1. VBridger 左下で「iFacialMocap」を選択。\n"
            "2. IP に 127.0.0.1 を入力し「iPhoneへ接続」。\n"
            "3. こちらで入力を選んでトラッキングを開始。\n"
            "4. 正面・無表情を登録し「送信を開始」。\n"
            "頬・口すぼめ・視線を強く出すには「表情強調」、従来の反応には「標準」を選択します。\n\n"
            "「VBridger ＋ VTS · 併用」はVTSのAPIを有効にし、\n"
            "モデル設定で口角・口・顎・頬の入力を割り当てます。\n"
            "初回は「GNM Tracker Corners」の接続を許可してください。\n\n"
            "60 fps カメラは追跡上限「60 fps」で補間オフ。30 fps カメラは送信前に"
            "「60 fps 補間」をオンにします。遅延の目標値は右下の送信表示にマウスを合わせると確認できます。\n\n"
            "その他の受信アプリには「iFacialMocap · UDP」を選び、"
            "受信側と同じIP・ポート・形式を設定します。基本は v1、UDP 49983 です。\n\n"
            "複数の宛先への同時送信は1回と数えます。受信の成否は相手側で確認してください。"
            " 送信先の変更は送信停止後にできます。\n\n"
            "Qt / PySide6 / Shiboken6（LGPLv3）を使用しています。\n"
            "ライセンスと差し替え方法は RUNTIME.md をご覧ください。"),
        )

    def refresh(self):
        previous = self.current()
        wanted = previous.path if previous and previous.camera else self.cfg.get("camera")
        self.source.blockSignals(True)
        self.source.clear()
        try:
            devices = cameras()
        except Exception:
            devices = []
            traceback.print_exc()
        preferred = next((i for i, d in enumerate(devices) if d.path == wanted), None)
        if preferred is None:
            preferred = next(
                (
                    i
                    for i, d in enumerate(devices)
                    if "camera" in d.name.lower()
                    and not any(x in d.name.lower() for x in ["virtual", "broadcast", "obs"])
                ),
                0,
            )
        self.sources = devices + [
            Source(f"デモ {i + 1}   /   GNM サンプル", str(p)) for i, p in enumerate(SAMPLES)
        ]
        self.source.addItems(literal(s.name) for s in devices)
        self.source.addItems(phrase("デモ {0}   /   GNM サンプル", i + 1) for i in range(len(SAMPLES)))
        self.source.setCurrentIndex(preferred if self.sources else -1)
        self.source.blockSignals(False)
        self.selected()

    def open_video(self):
        file, _ = QFileDialog.getOpenFileName(
            self, tr("動画を選択"), "", tr("動画 (*.mp4 *.mkv *.avi *.mov *.webm *.m4v)")
        )
        if file:
            source = Source(Path(file).name, file)
            self.sources.append(source)
            self.source.addItem(literal(source.name))
            self.source.setCurrentIndex(len(self.sources) - 1)

    def current(self):
        i = self.source.currentIndex()
        return self.sources[i] if 0 <= i < len(self.sources) else None

    def idle_inference(self):
        self.inference.setText("Hybrid   GPU + CPU")

    def selected(self):
        self.idle_inference()
        source = self.current()
        cam = bool(source and source.camera)
        self.format.setVisible(cam)
        self.legacy.setVisible(cam)
        self.file_format.setVisible(not cam)
        self.format.setEnabled(cam)
        self.legacy.setEnabled(cam)
        self.start.setEnabled(bool(source))
        self.source.setToolTip(self.source.titles[self.source.currentIndex()] if source else "")
        if cam:
            self.cfg["camera"] = source.path
            key = source.path + "|hybrid"
            self.profile = self.profiles.setdefault(key, camera_profile())
        else:
            self.profile = Profile(expression_response=True)
        self.show_exposure()
        for sl, v in [
            (self.smooth, self.profile.smooth),
            (self.strength, self.profile.strength),
        ]:
            sl.blockSignals(True)
            sl.setValue(v)
            sl.blockSignals(False)
        self.changed()

    def show_exposure(self):
        source = self.current()
        visible = bool(source and source.camera and self.format.currentIndex() in (2, 3))
        self.exposure.setVisible(visible)
        self.exposure.blockSignals(True)
        self.exposure.setCurrentIndex(EXPOSURES.index(self.profile.camera_exposure))
        self.exposure.blockSignals(False)

    def change_exposure(self, index):
        if index >= 0 and not self.worker:
            self.profile.camera_exposure = EXPOSURES[index]
            self.schedule()

    def changed(self):
        self.profile.smooth = self.smooth.value()
        self.profile.strength = self.strength.value()
        self.sval.setText(str(self.profile.smooth))
        self.gval.setText(f"{self.profile.strength}%")
        self.clear.setEnabled(self.profile.neutral is not None)
        registered = ["正面"]
        if self.profile.closed is not None:
            registered.append("閉眼")
        if self.profile.cheek_full is not None:
            registered.append("両頬")
        desc = joined("・", registered) + "を登録済み"
        if self.profile.cheek_neutral is None:
            desc += "。頬の調整には正面を再登録してください。"
            self.cheek_register.setEnabled(False)
        if self.profile.neutral is None:
            self.close_eyes.setEnabled(False)
            desc = "「正面・無表情」を押して約1.2秒静止します。"
        for control, ref in (
            (self.calibrate, self.profile.neutral),
            (self.close_eyes, self.profile.closed),
            (self.cheek_register, self.profile.cheek_full),
        ):
            control.setIcon(icon("check") if ref is not None else QIcon())
        self.reference_desc.setText(desc)
        self.command("profile", copy.deepcopy(self.profile))
        self.sync_orientation()
        self.schedule()

    def reference(self):
        self.command("reference", None)
        self.note("正面を向き、口を閉じて約1.2秒お待ちください。")

    def eye_reference(self):
        self.command("reference", True)
        self.note("両目を約1.6秒閉じてください。閉じ幅を左右別々に測ります。")

    def puff_reference(self):
        self.command("reference", "puff")
        self.note("正面で唇を閉じ、笑わずに両頬を約1.8秒膨らませてください。")

    def clear_ref(self):
        self.profile.neutral = None
        self.profile.closed = None
        self.profile.cheek_neutral = self.profile.cheek_full = None
        self.profile.mouth_neutral = None
        self.profile.xr_neutral = None
        self.profile.geometry_neutral = None
        self.command("clear", copy.deepcopy(self.profile))
        self.changed()
        self.note("正面・無表情の登録を解除しました。")

    def gains(self):
        self.advanced = GainDialog(self)
        self.advanced.exec()
        self.advanced.deleteLater()
        self.advanced = None

    def display(self):
        for check in (self.mirror, self.overlay, self.privacy):
            check.setText(phrase(check.source_name) + (" ●" if check.isChecked() else " ○"))
        self.view.mirror = self.mirror.isChecked()
        self.view.overlay = self.overlay.isChecked()
        self.view.hide_video = self.privacy.isChecked()
        self.view.update()
        self.sync_orientation()
        self.schedule()

    def schedule(self):
        self.timer_save.start(450)

    def save(self):
        self.cfg.update(
            language=self.language,
            geometry_keys=self.geometry_keys,
            geo=self.geo.isChecked(),
            corner_output=self.mode.currentData() == "corners",
            direct_output=self.mode.currentData() == "direct",
            direct_basis=self.direct_basis,
            direct_eyes=asdict(self.direct_eyes),
            vmc=asdict(self.vmc_settings),
            output_assignments=self.output_presets,
            direct_orientation={key: getattr(self.orientation, key) for key, _, _ in OrientationDialog.AXES},
            profiles={k: asdict(v) for k, v in self.profiles.items()},
            destinations=[asdict(d) for d in self.destinations],
            use_second=self.use_second,
        )
        for k in ("format", "limit", "mode"):
            self.cfg[k] = getattr(self, k).currentIndex()
        for k in ("mirror", "overlay", "privacy", "legacy", "interpolate", "openxr"):
            self.cfg[k] = getattr(self, k).isChecked()
        try:
            self.prefs.parent.mkdir(exist_ok=True, parents=True)
            tmp = self.prefs.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.prefs)
        except OSError as exc:
            self.note(phrase("設定を保存できません。{0}", exc), True)

    def selected_geometry(self):
        return geometry.with_brows(self.geometry_keys if self.geo.isChecked() else ())

    def routes(self):
        if self.mode.currentData() == "corners":
            return [Route(expressive=True, independent=True, openxr=self.openxr.isChecked(),
                          geometry_keys=self.selected_geometry())]
        if self.mode.currentData() in ("direct", "vmc"):
            return []
        return (
            [Route(expressive=self.mode.currentIndex() == 0)]
            if self.mode.currentIndex() != 1
            else self.destinations[: 2 if self.use_second else 1]
        )

    def output_bank(self, settings=None):
        if settings is None:
            key, sources = "direct", vts_direct.sources()
        else:
            key = f"vmc:{settings.names}:{settings.host}:{settings.port}"
            sources = dict(vmc.all_expressions(settings.names))
        active, presets = assignments.presets(self.output_presets.get(key), sources, direct=settings is None)
        return key, active, presets

    def output_rules(self, settings=None):
        _, active, presets = self.output_bank(settings)
        return presets.get(active, {})

    def edit_assignments(self):
        if self.send.isChecked() or self.mode.currentData() not in ("direct", "vmc"):
            return
        from .assignment_ui import AssignmentDialog

        d = AssignmentDialog(self)
        if d.exec():
            self.output_presets[d.key] = d.result_bank()
            self.output_line()
            self.save()
        d.deleteLater()

    def vmc_options(self, settings=None):
        settings = settings or self.vmc_settings
        return dict(
            openxr=self.openxr.isChecked(),
            geometry_keys=self.geometry_keys if self.geo.isChecked() else (),
            mirror=settings.mirrored(self.mirror.isChecked()) != self.profile.iphone_axes,
            rules=self.output_rules(settings),
        )

    def output_line(self):
        direct = self.mode.currentData() == "direct"
        assignable = direct or self.mode.currentData() == "vmc"
        self.assign_button.setVisible(assignable)
        self.assign_button.setEnabled(not self.send.isChecked())
        if assignable:
            _, preset_name, _ = self.output_bank(None if direct else self.vmc_settings)
            self.assign_button.setText("割り当て ●" if preset_name else "割り当て")
            self.assign_button.setToolTip(
                phrase("割り当て　{0}", literal(preset_name)) if preset_name else
                "送信を停止して、送信名・範囲・反転・送信の有無を設定します。"
            )
        self.direct_options.setVisible(direct)
        self.edit.setVisible(not direct)
        self.openxr.setVisible(self.mode.currentData() in ("direct", "corners", "vmc"))
        self.openxr.setEnabled(not self.send.isChecked())
        self.geo.setText(phrase("GNM 独自 {0}", len(self.geometry_keys)))
        self.geo.setVisible(self.mode.currentData() in ("direct", "corners", "vmc"))
        self.geo.setEnabled(not self.send.isChecked() and bool(self.geometry_keys))
        base_count = 13 if self.mode.currentData() == "direct" else 10
        selected = self.selected_geometry()
        total = base_count + (22 if self.openxr.isChecked() else 0) + len(selected)
        count_text = phrase("VTS カスタム入力　{0} / 100", total)
        if not set(geometry.BROW_KEYS).issubset(selected):
            count_text += "（眉は手動選択）"
        active = self.routes()
        if self.mode.currentData() == "corners":
            self.edit.setEnabled(not self.send.isChecked())
            if not self.send.isChecked():
                self.net.setText("UDP   オフ")
                self.net.setToolTip("")
            detail = "眉・口角・口XY・頬・顎XY  /  16項目"
            if self.openxr.isChecked():
                detail = "基本 16 ＋ OpenXR 22項目"
            if self.geo.isChecked():
                detail = count_text
            self.route_text.setText(
                phrase("VBridger 49983  ＋  VTS 8001\n")
                + ("VTS 接続中" if self.send.isChecked() else detail)
            )
            self.schedule()
            return
        self.edit.setEnabled(not direct and not self.send.isChecked())
        if not self.send.isChecked():
            self.net.setText("VTS   オフ" if direct else "UDP   オフ")
            self.net.setToolTip("")
        if direct:
            self.route_text.setText(
                phrase("127.0.0.1   /   WebSocket 8001\n")
                + (phrase("割り当て　{0}", literal(preset_name)) if preset_name else
                   count_text if self.geo.isChecked() or self.openxr.isChecked()
                   else "眉6項目を含む  /  VTS API を有効に")
            )
        elif self.mode.currentData() == "vmc":
            stream = self.vmc or VmcStream(self.vmc_settings, **self.vmc_options())
            preset = {"vpoyo_shared": "VPOYO 視線＋舌", "vpoyo": "VPOYO 舌4方向"}.get(
                self.vmc_settings.names, "VMC"
            )
            self.route_text.setText(
                phrase(
                    "{0}   /   UDP {1}   /   {2}\n表情 {3} 項目",
                    stream.host, stream.port, preset, len(stream.names),
                )
                + ("  ＋  頭" if self.vmc_settings.head != "off" else "")
                + ("  ＋  目" if self.vmc_settings.eyes in ("both", "bones") else "")
            )
        elif self.mode.currentIndex() != 1:
            self.route_text.setText(
                "127.0.0.1   /   UDP 49983   /   iFacialMocap v1\nVBridger 側で「iPhoneへ接続」を選択"
            )
        else:
            self.route_text.setText(
                joined("\n", (
                    phrase("{0}   /   UDP {1}   /   v{2}", r.host, r.port, 2 if r.v2 else 1)
                    + {"max": "", "left": "   /   左頬", "right": "   /   右頬"}[r.puff]
                    for r in active
                ))
            )
        self.schedule()

    def set_orientation(self, orientation, basis):
        self.direct_basis = basis if isinstance(basis, str) and basis in OrientationDialog.BASES else "preview"
        self.orientation = orientation
        self.sync_orientation()
        self.schedule()

    def sync_orientation(self):
        # Camera and file profiles can already have different handedness. Compute
        # the remaining reflection here, outside the tracking and send loops.
        tracked = self.profile.iphone_axes
        target = {
            "tracking": tracked, "preview": self.mirror.isChecked(),
            "source": False, "mirror": True,
        }[self.direct_basis]
        self.orientation = replace(self.orientation, mirror=tracked != target)
        if self.direct is not None:
            self.direct.orientation = self.orientation
        if self.vmc is not None:
            self.vmc.mirror = self.vmc_options()["mirror"]
        enabled = [name for key, name, _ in OrientationDialog.AXES if getattr(self.orientation, key)]
        mode = {"tracking": "追跡", "preview": "連動", "source": "元映像", "mirror": "鏡像"}[self.direct_basis]
        self.flip_button.setText(phrase("左右設定 · ") + ("個別" if enabled else mode))
        self.flip_button.setToolTip(
            phrase(OrientationDialog.BASES[self.direct_basis]) + "\n"
            + ("個別反転　" + joined("、", enabled) if enabled else "個別反転なし")
        )

    def edit_orientation(self):
        dialog = OrientationDialog(self)
        dialog.exec()
        dialog.deleteLater()

    def set_direct_eyes(self, eyes):
        self.direct_eyes = eyes
        if self.direct is not None:
            self.direct.eyes = eyes
        self.eye_button.setToolTip(phrase("まばたき・目細め・見開きの調整\n") + DirectEyesDialog.MODES[eyes.mode])
        self.schedule()

    def edit_direct_eyes(self):
        dialog = DirectEyesDialog(self)
        dialog.exec()
        dialog.deleteLater()

    def show_direct_inputs(self):
        dialog = DirectInputsDialog(self)
        dialog.exec()
        dialog.deleteLater()

    def edit_outputs(self):
        if self.mode.currentData() == "vmc":
            from .vmc_ui import VmcDialog

            d = VmcDialog(self)
            if d.exec():
                self.vmc_settings = d.settings
                self.output_line()
            d.deleteLater()
            return
        d = OutputDialog(self)
        if d.exec():
            self.destinations = d.routes
            self.use_second = d.second.isChecked()
            self.mode.setCurrentIndex(1)
            self.output_line()
        d.deleteLater()

    def route(self):
        on = self.send.isChecked()
        direct = self.mode.currentData() == "direct"
        if self.direct:
            if getattr(self.direct, "registry", ("", {}))[1]:
                self.vts_registry = self.direct.registry
            self.direct.close()
            self.direct = None
        if on and direct:
            self.direct = Direct(
                self.prefs.parent, openxr=self.openxr.isChecked(),
                geometry_keys=self.selected_geometry(),
                orientation=self.orientation, eyes=self.direct_eyes,
                rules=self.output_rules(),
            )
        self.vmc = (
            VmcStream(self.vmc_settings, **self.vmc_options())
            if on and self.mode.currentData() == "vmc" else None
        )
        self.interpolate.setEnabled(not on)
        self.command("interpolate", self.interpolate.isChecked())
        self.command("routes", (self.direct or ([self.vmc] if self.vmc else self.routes())) if on else [])
        self.send.setIcon(icon("stop" if on else "send"))
        self.send.setText("送信を停止" if on else "送信を開始")
        self.mode.setEnabled(not on)
        self.output_line()
        if self.direct:
            self.net.setText("VTS   接続中")
            self.note("VTube Studio に接続しています。")
            return
        if on:
            self.net.setText("UDP   送信準備中")
        self.note(
            "表情と姿勢の数値を送信中です。受信アプリで動きを確認してください。"
            if on
            else "送信を停止しました。"
        )

    def command(self, key, value):
        if self.worker:
            if key in ("reference", "clear"):
                self.pending_reference = key == "reference"
            self.worker.commands.put((key, value))

    def note(self, msg, error=False):
        self.notice.setText(msg)
        self.notice.setStyleSheet("color:white;font-weight:700" if error else "")

    def running(self, active):
        self.start.setEnabled(True)
        self.start.setText("トラッキング停止" if active else "トラッキング開始")
        self.start.setIcon(icon("stop" if active else "play"))
        self.start.setObjectName("stop" if active else "primary")
        self.start.style().unpolish(self.start)
        self.start.style().polish(self.start)
        for c in (self.source, self.reload, self.browse, self.limit):
            c.setEnabled(not active)
        for c in (self.format, self.legacy, self.exposure):
            c.setEnabled(not active and bool(self.current() and self.current().camera))
        self.send.setEnabled(False)
        self.calibrate.setEnabled(False)
        self.close_eyes.setEnabled(False)
        self.cheek_register.setEnabled(False)
        if not active:
            self.pending_reference = False
            self.send.setChecked(False)
            self.route()
            self.last = self.view.frame = None
            self.view.message = "トラッキングを開始すると、ここに映像が表示されます"
            self.view.update()
            self.reset_monitor()
            self.idle_inference()
            self.status_light.setText("○")
            self.badge.setText("スタンバイ")

    def update_rate_warning(self, frame):
        # Compare real tracking to what this source and the user-selected cap allow.
        target = min(frame.input_fps, TRACKING_LIMITS[self.limit.currentIndex()])
        if frame.points is None or frame.fps <= 0 or target <= 0 or frame.fps >= 0.85 * target:
            self.slow_since = None
            self.rate_warning.hide()
        elif frame.fps < 0.75 * target:
            if self.slow_since is None:
                self.slow_since = self.preview_time
            elif self.preview_time - self.slow_since >= 3.0:
                self.rate_warning.show()
        elif self.rate_warning.isHidden():
            self.slow_since = None

    def reset_monitor(self):
        self.slow_since = None
        self.rate_warning.hide()
        for reading in (self.res, self.fps, self.ms, self.err):
            reading.show_value()
        for angle in self.angles:
            angle.setText("—°")
        self.levels.values = Motion.rest().blend
        self.levels.cheeks = (0.0, 0.0)
        self.levels.update()
        self.gaze.update()

    def toggle(self):
        if self.worker:
            self.start.setEnabled(False)
            self.send.setEnabled(False)
            self.badge.setText("停止中")
            self.worker.stop.set()
            return
        source = self.current()
        if source is None:
            return
        self.error = ""
        self.running(True)
        self.badge.setText("準備中")
        self.view.message = "GNM Head を読み込んでいます…"
        self.view.update()
        self.note("初回はモデルの読み込みに数秒かかります。")
        self.worker = Session(
            replace(
                source,
                size=RESOLUTIONS[self.format.currentIndex()],
                legacy=self.legacy.isChecked(),
                exposure=self.profile.camera_exposure if source.camera else 0,
            ),
            self.profile,
            limit=TRACKING_LIMITS[self.limit.currentIndex()],
        )
        if self.comparison is not None and self.comparison.connected:
            self.worker.comparison = self.comparison.store
        self.worker.mapper_override = self.mapper_override
        self.worker.start()

    def poll(self):
        if self.worker is None:
            return
        if self.direct:
            if self.direct.error:
                message = self.direct.error
                self.send.setChecked(False)
                self.route()
                self.note(status(message), True)
            else:
                self.route_text.setText(phrase("127.0.0.1   /   WebSocket 8001\n") + status(self.direct.status))
                if self.direct.count and self.notice.source_text == "VTube Studio に接続しています。":
                    self.note("VTube Studio が表情と姿勢のデータを受理しました。")
        while not self.worker.events.empty():
            tag, val = self.worker.events.get()
            if tag == "error":
                self.error = val
            if tag == "state":
                self.view.frame = None
                self.view.message = val
                self.view.update()
                self.status_light.setText("○")
                self.badge.setText("入力待ち")
                self.reset_monitor()
                if self.send.isChecked():
                    self.net.setText("VTS   入力待ち" if self.direct else "UDP   入力待ち")
            if tag == "reference":
                self.pending_reference = False
                kind, ref, base, mouth, xr, geo = val
                if not ref:
                    self.note(
                        "両頬の張りを測れませんでした。正面で両頬を膨らませたまま再度お試しください。"
                        if kind == "puff"
                        else "両目の閉じ幅が足りません。両目を閉じたまま再度お試しください。",
                        True,
                    )
                    continue
                if kind == "puff":
                    self.profile.cheek_full = ref
                    msg = "左右それぞれの頬の膨らみを登録しました。"
                elif kind == "eyes":
                    self.profile.closed = ref
                    msg = "両まぶたの閉じ幅を登録しました。"
                else:
                    self.profile.neutral = ref
                    self.profile.closed = None
                    self.profile.cheek_neutral = base
                    self.profile.mouth_neutral = mouth
                    self.profile.xr_neutral = xr
                    self.profile.geometry_neutral = geo
                    self.profile.cheek_full = None
                    msg = (
                        "正面・無表情を登録しました。"
                        if base
                        else "正面を登録しました。頬の基準は唇を閉じて再登録してください。"
                    )
                self.changed()
                self.note(phrase(msg) + ("" if self.current().camera else "動画の補正は一時的な設定です。"))
            if tag == "done":
                if self.comparison is not None:
                    self.comparison.web_stopped()
                self.worker = None
                started = self.last is not None
                self.running(False)
                if self.error:
                    head = "トラッキングが止まりました。" if started else "開始できませんでした。"
                    self.note(phrase(head) + status(self.error[:140]), True)
                else:
                    self.note("トラッキングと外部出力を停止しました。")
                if self.closing:
                    self.close()
                    QApplication.instance().quit()
                return
        f = self.worker.preview
        if f is None or f is self.last or self.worker.stop.is_set():
            return
        if self.last is None:
            self.note(status(f.camera_status) or "正面を向いて無表情を登録すると、顔の向きと表情の基準を調整できます。")
        self.last = f
        self.preview_time = time.monotonic()
        self.send.setEnabled(True)
        self.view.frame = f
        self.view.update()
        tracked = f.points is not None
        self.calibrate.setEnabled(tracked and f.progress is None)
        self.close_eyes.setEnabled(self.calibrate.isEnabled() and self.profile.neutral is not None)
        self.cheek_register.setEnabled(
            self.calibrate.isEnabled() and self.profile.cheek_neutral is not None
        )
        self.status_light.setText("●" if tracked else "○")
        self.badge.setText(
            "顔を探索中"
            if not tracked
            else "登録中"
            if f.progress is not None
            else "トラッキング中"
        )
        self.res.show_value(
            f"{f.image.shape[1]} × {f.image.shape[0]}", phrase("入力  {0} fps", f"{f.input_fps:.1f}")
        )
        self.fps.show_value(f"{f.fps:.1f}")
        self.update_rate_warning(f)
        self.ms.show_value(f"{f.ms:.1f}")
        camera = self.current() and self.current().camera
        if camera:
            self.inference.setText(phrase("実入力  {0} fps", f"{f.input_fps:.1f}"))
        else:
            self.idle_inference()
        self.res.setToolTip(status(f.camera_status) or "映像の入力サイズと読み取り速度")
        self.err.show_value(f"{f.error:.1f}" if tracked else "—")
        for l, v in zip(self.angles, f.motion.pose[:3]):
            l.setText(f"{v:+.1f}°" if tracked else "—°")
        self.levels.values = f.motion.blend
        volume = f.motion.chewing[:2] if f.motion.chewing is not None else f.motion.cheeks
        self.levels.cheeks = volume if volume is not None else (0.0, 0.0)
        self.levels.update()
        self.gaze.update()
        if self.advanced:
            self.advanced.show_levels(f.motion)
        if self.send.isChecked():
            if self.mode.currentData() == "corners" and f.corner_status:
                label = "VBridger 49983  ＋  VTS 8001"
                if f.motion.mouth_position is not None and tracked:
                    height = f.motion.chewing[2] if f.motion.chewing is not None else 0
                    label = phrase("口 {:+.2f} / {:+.2f}   顎 {:+.2f} / {:+.2f}",
                        *f.motion.mouth_position, height
                    )
                self.route_text.setText(phrase("{0}\n{1}", label, f.corner_status))
            if f.output_failure:
                self.net.setText("UDP   送信エラー・再試行中")
                self.net.setToolTip(phrase("追跡は続けています。送信先を確認してください。\n") + status(f.output_failure))
                return
            if self.direct and self.direct.reconnecting:
                self.net.setText("VTS   再接続中")
                self.net.setToolTip("追跡は続けています。VTube Studio が応答すると送信を再開します。")
                return
            how = phrase("うち補間 {0} 回", f"{f.blended:,}") if self.interpolate.isChecked() else "追跡に同期"
            if self.direct and not self.direct.count:
                self.net.setText("VTS   応答待ち")
                return
            protocol = "VTS" if self.direct else "VMC" if self.vmc else "UDP"
            self.net.setText(phrase(
                                 "{0}  {1} fps    {2} 回  /  {3}",
                                 protocol, f"{f.output_fps:.1f}", f"{f.ticks:,}", how,
                             ))
            self.net.setToolTip(
                (
                    phrase("VTube Studio が受理した回数 {0} 回。", f"{f.sent:,}")
                    if self.direct
                    else phrase("送信 {0} パケット。複数の宛先への同時送信は1回と数えます。", f"{f.sent:,}")
                )
                + (
                    phrase("\n映像取得から送信までの目標 {0} ms（自動調整）", f"{f.playout_ms:.0f}")
                    if f.playout_ms
                    else ""
                )
            )

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.ToolTip and obj is self.ms:
            samples = self.worker.latencies.copy() if self.worker and self.worker.preview else ()
            self.ms.setToolTip(latency_tip(samples, time.perf_counter()))
        return super().eventFilter(obj, event)

    def closeEvent(self, event):
        self.control.stop()
        if self.comparison is not None:
            self.comparison.close()
        self.save()
        if self.worker:
            self.closing = True
            self.worker.stop.set()
            self.view.frame = self.last = None
            self.hide()
            event.ignore()
        else:
            event.accept()


def create_app():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    folder = Path(__file__).parent
    style = (folder / "theme.qss").read_text(encoding="utf-8")
    for k in ("arrow", "tick"):
        style = style.replace("@" + k, (folder / (k + ".svg")).as_posix())
    app.setStyleSheet(style)
    app.setApplicationName("GNM Tracker")
    return app


def main():
    app = create_app()
    # Only the packaged launcher supplies this fallback. Never override a saved choice.
    window = Window(default_language=os.environ.get("GNM_SETUP_LANGUAGE"))
    screen = window.screen().availableGeometry()
    window.resize(min(screen.width() - 32, 1280), min(screen.height() - 46, 800))
    window.show()
    return app.exec()
