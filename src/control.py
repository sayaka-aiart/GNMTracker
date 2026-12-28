"""GNM Tracker control surface. All state transitions run on the GUI thread."""

import json
import sys
import time
import traceback
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtWidgets import QApplication, QDialog, QVBoxLayout

from .i18n import CheckBox, tr
from . import geometry, openxr
from .dialogs import button, label, row
from .gnm_mcp import HOST, OUTPUT_IDS, PORT, method_for
from .local_api import LocalAPI
from .outputs import NAMES
from .paths import MODELS

FPS = (60, 30, 20)
GNM_NAMES = tuple(c.param for c in geometry.CHANNELS)
CHANNELS = {
    name: (attr, i)
    for attr, names in (("gains", NAMES), ("xr_gains", openxr.PARAMS), ("geometry_gains", GNM_NAMES))
    for i, name in enumerate(names)
}


@lru_cache(maxsize=1)
def raw_names():
    return json.loads((MODELS / "mapper/metadata.json").read_text(encoding="utf8"))[
        "output_expression_names"
    ]


def mcp_config():
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")
    command = "python" if getattr(sys, "frozen", False) else str(python)
    script = Path(__file__).resolve().with_name("gnm_mcp.py")
    return {"mcpServers": {"gnm-tracker": {"command": command, "args": ["-I", str(script)]}}}


class Conflict(Exception):
    pass


def require(ok, message):
    if not ok:
        raise Conflict(message)


class Control(QObject):
    requested = Signal(object)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.server = None
        self.requested.connect(self.execute, Qt.ConnectionType.QueuedConnection)
        if window.cfg.get("local_api") is True:
            self.enable()

    def enable(self, port=PORT):
        if not self.server:
            try:
                self.server = LocalAPI(self.window.prefs.parent, self.requested.emit, port)
            except OSError:
                self.window.note(
                    "ローカルAPIを開始できません。ポートと設定フォルダーを確認してください。", True
                )
                return False
        self.window.control_button.setText("外部操作 ●")
        return True

    def stop(self):
        if self.server:
            self.server.stop()
            self.server = None
            self.window.control_button.setText("外部操作")

    def settings(self):
        dialog = QDialog(self.window)
        dialog.setWindowTitle(tr("外部操作"))
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)
        switch = CheckBox("ローカルAPI を有効にする（次回もこの設定を使用）")
        switch.setChecked(bool(self.server))
        state = label("", "info")
        layout.addWidget(label("ローカルAPI  /  MCP", "h2"))
        layout.addWidget(
            label(
                "このPCの認証済みアプリから、カメラの開始、表情の取得、設定変更、\n"
                "登録済みの送信先への出力ができます。映像は渡しません。\n"
                "信頼できるアプリだけを接続してください。",
                "sub",
            )
        )
        layout.addWidget(switch)
        layout.addWidget(state)
        layout.addWidget(
            label(
                "MCP クライアントには下の設定をコピーしてください。\n"
                "トークンは接続時に自動で読み込みます。",
                "micro",
            )
        )
        copy = button("MCP 設定をコピー")
        layout.addLayout(row(copy, None, button("閉じる", "link", dialog.accept)))

        def refresh(failed=False):
            status = (
                "起動失敗・ポートと保存先を確認" if failed else "接続受付中" if self.server else "停止中"
            )
            state.setText(f"http://{HOST}:{PORT}/v1/    {tr(status)}")

        def toggle(on):
            failed = on and not self.enable()
            if not on:
                self.stop()
            switch.blockSignals(True)
            switch.setChecked(bool(self.server))
            switch.blockSignals(False)
            self.window.cfg["local_api"] = bool(self.server)
            self.window.save()
            refresh(failed)

        def copy_settings():
            QApplication.clipboard().setText(json.dumps(mcp_config(), ensure_ascii=False, indent=2))
            copy.setText("コピーしました")

        switch.toggled.connect(toggle)
        copy.clicked.connect(copy_settings)
        refresh()
        dialog.exec()
        dialog.deleteLater()

    @Slot(object)
    def execute(self, item):
        api, key, args, future = item
        if not future.set_running_or_notify_cancel():
            return
        try:
            if api is not self.server or not api.active or self.window.closing:
                future.set_result((503, {"error": "API disabled"}))
                return
            result = self.operation(key, args)
        except Conflict as exc:
            future.set_result((409, {"error": str(exc)}))
        except Exception:  # noqa: BLE001 - never pass internal exception text to an API client
            traceback.print_exc()
            future.set_result((500, {"error": "Operation failed"}))
        else:
            future.set_result((200, result))

    def frame(self):
        w = self.window
        if w.worker and not w.worker.stop.is_set() and time.monotonic() - w.preview_time < 2:
            return w.view.frame
        return None

    def status(self):
        w = self.window
        f = self.frame()
        mapper = w.mapper_override
        hybrid = bool(mapper and mapper.delta)
        return {
            "tracking": ("error" if w.error else "stopped")
            if not w.worker
            else "stopping"
            if w.worker.stop.is_set()
            else "running"
            if f
            else "waiting",
            "face": bool(f and f.points is not None),
            "source": w.source.currentIndex(),
            "preset": "hybrid",
            "fps_limit": FPS[w.limit.currentIndex()],
            "sending": w.send.isChecked(),
            "can_send": bool(f and w.send.isEnabled()),
            "output": OUTPUT_IDS[w.mode.currentIndex()],
            "mapper": "standard" if mapper is None else "bundled" if mapper.bundled else "personal",
            "trial": bool(mapper and mapper.trial),
            "hybrid_correction": hybrid,
            "lip_contact_enabled": hybrid and mapper.teacher and w.profile.geometry_neutral is not None,
            "smooth": w.profile.smooth,
            "strength": w.profile.strength,
            "calibration": {
                "neutral": w.profile.neutral is not None,
                "eyes": w.profile.closed is not None,
                "cheeks": w.profile.cheek_full is not None,
                "pending": w.pending_reference,
                "progress": float(f.progress) if f and f.progress is not None else None,
            },
            "sequence": int(f.sequence) if f else None,
            "fps": float(f.fps) if f else None,
            "input_fps": float(f.input_fps) if f else None,
            "latency_ms": float(f.ms) if f else None,
            "output_fps": float(f.output_fps) if f and w.send.isChecked() else None,
            "output_failure": bool(f and w.send.isChecked() and f.output_failure),
        }

    def operation(self, key, args):
        w = self.window
        if key == "sources":
            return {
                "sources": [
                    {"id": i, "name": s.name, "camera": s.camera} for i, s in enumerate(w.sources)
                ],
                "outputs": OUTPUT_IDS,
                "fps": FPS,
            }
        if key == "parameters":
            return {
                "smooth": w.profile.smooth,
                "strength": w.profile.strength,
                "gains": {
                    name: round(100 * getattr(w.profile, attr)[i])
                    for name, (attr, i) in CHANNELS.items()
                },
            }
        if key == "expressions":
            f = self.frame()
            require(f and f.points is not None, "No current tracked face")
            m = f.motion

            def named(names, values):
                return None if values is None else dict(zip(names, map(float, values), strict=True))

            return {
                "sequence": int(f.sequence),
                "pose": m.pose.tolist(),
                "arkit": named(NAMES, m.blend),
                "openxr": named(openxr.PARAMS, m.xr),
                "gnm": named(GNM_NAMES, m.geometry),
                "native_openxr": named(raw_names(), m.native_xr) if m.native_xr is not None else None,
            }
        if method_for(key) == "POST":
            require(not QApplication.activeModalWidget(), "Close the settings dialog first")
            if w.comparison is not None and w.comparison.started is not None:
                require(key == "set_sending" and not args["enabled"], "Comparison recording in progress")
            if w.worker and w.worker.stop.is_set():
                require(
                    key in ("set_tracking", "set_sending") and not args["enabled"], "Tracker stopping"
                )
            self.change(key, args)
        return self.status()

    def change(self, key, args):
        w = self.window
        if key == "set_input":
            require(not w.worker, "Stop tracking before changing input")
            if "source" in args:
                require(args["source"] < len(w.sources), "Unknown source, refresh gnm_sources")
                w.source.setCurrentIndex(args["source"])
            if "fps" in args:
                w.limit.setCurrentIndex(FPS.index(args["fps"]))
        elif key == "set_tracking":
            if args["enabled"] != bool(w.worker):
                require(w.start.isEnabled() and w.current(), "No input available")
                w.toggle()
        elif key == "set_output":
            require(not w.send.isChecked(), "Stop sending before changing output")
            w.mode.setCurrentIndex(OUTPUT_IDS.index(args["mode"]))
        elif key == "set_sending":
            if args["enabled"] != w.send.isChecked():
                require(
                    not args["enabled"] or (self.frame() and w.send.isEnabled()),
                    "Wait for tracking input",
                )
                w.send.setChecked(args["enabled"])
                w.route()
        elif key == "calibrate":
            kind = args["kind"]
            target = {
                "neutral": w.calibrate,
                "eyes": w.close_eyes,
                "cheeks": w.cheek_register,
                "clear": w.clear,
            }[kind]
            require(
                not w.pending_reference and target.isEnabled() and (kind == "clear" or self.frame()),
                "Calibration unavailable, check face and neutral reference",
            )
            target.click()
        elif key == "set_tuning":
            gains = args.get("gains", {})
            require(gains.keys() <= CHANNELS.keys(), "Unknown channel, see gnm_parameters")
            for name, percent in gains.items():
                attr, i = CHANNELS[name]
                getattr(w.profile, attr)[i] = percent / 100
            for field in ("smooth", "strength"):
                if field in args:
                    slider = getattr(w, field)
                    slider.blockSignals(True)
                    slider.setValue(args[field])
                    slider.blockSignals(False)
            w.changed()
        elif key == "set_mapper":
            from .direct_mapper import MapperOverride
            from .mapper_ui import MODEL_FILE_ERRORS, PERSONAL_DELTA, startup_mapper

            mode = args["mode"]
            require(mode != "standard" or "hybrid_correction" not in args,
                    "Hybrid correction requires the bundled or personal mapper")
            option = "hybrid_teacher" if mode == "bundled" else PERSONAL_DELTA
            correction = args.get("hybrid_correction", w.cfg.get(option, True) is True)
            try:
                if mode == "personal" and w.personal_mapper is not None:
                    selection = MapperOverride(w.personal_mapper, teacher=correction)
                else:
                    selection = startup_mapper(
                        w.prefs.parent, {
                            "use_saved_mapper": mode != "standard", "mapper_source": mode,
                            option: correction,
                        }
                    )
            except MODEL_FILE_ERRORS:
                raise Conflict("No available approved mapper for this mode") from None
            w.set_mapper(selection)
