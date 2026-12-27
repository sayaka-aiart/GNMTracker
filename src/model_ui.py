"""Optional model setup for the Windows installer and ZIP editions."""

import re
import sys
from pathlib import Path

from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QDialog, QProgressBar, QVBoxLayout

from .dialogs import button, label, panel, row
from .i18n import CheckBox, Message, phrase, tr
from .model_sets import EXTRAS, installed, managed, missing
from .paths import MODELS, ROOT


class ModelDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle(tr(Message("モデル管理", "Models")))
        self.setMinimumWidth(555)
        self.job = None
        self.actions = {}
        self.sizes = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        layout.addWidget(label(Message("軽量 · Edge　標準", "Light · Edge   Default"), "h2"))
        self.compact = CheckBox(Message(
            "推論モデルに「最小VRAM · Edge」も表示する",
            "Show Minimum VRAM · Edge in the model list",
        ))
        self.compact.setChecked(parent.show_compact)
        layout.addWidget(self.compact)
        layout.addWidget(label(Message(
            "同じモデルを使うため、追加の通信はありません。VRAMを節約できますが、遅延が増えます。",
            "Uses the same files. Saves GPU memory at the cost of latency. No download needed.",
        ), "micro"))
        for key, title, hint in (
            ("gmr", Message("速度優先・毎フレーム · Edge", "Speed and Every frame · Edge"),
             Message("3Dモデル全体をGPUに置きます。", "Keeps the full 3D model in GPU memory.")),
            ("large", Message("高精度 · ViT-L", "High accuracy · ViT-L"),
             Message("大きな特徴点モデルで毎フレーム追跡します。",
                     "Runs a larger landmark model on every frame.")),
        ):
            card, box = panel()
            self.actions[key] = button(Message("追加ダウンロード", "Download"), "",
                                       lambda checked=False, k=key: self.start(k))
            self.actions[key].setAutoDefault(False)
            self.sizes[key] = label("", "micro")
            box.addLayout(row(label(title, "h2"), None, self.actions[key]))
            box.addWidget(label(hint))
            box.addWidget(self.sizes[key])
            layout.addWidget(card)
        self.explain = label(Message(
            "モデルのほか、変換ツールを最大約2.4 GB取得します。完了後に一時ファイルを削除します。"
            "GPU用の変換には数分以上かかります。",
            "Setup may also download about 2.4 GB of temporary conversion tools. "
            "Building GPU engines takes several minutes. Temporary files are removed after verification.",
        ), "micro")
        self.explain.setWordWrap(True)
        layout.addWidget(self.explain)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedHeight(5)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.status = label("")
        self.status.setWordWrap(True)
        self.done_button = button(Message("閉じる", "Close"), "", self.accept)
        self.done_button.setDefault(True)
        layout.addLayout(row((self.status, 1), self.done_button))
        self.refresh()

    def refresh(self):
        engines = installed(MODELS)
        for key in EXTRAS:
            need = missing(engines, key)
            action = self.actions[key]
            action.setEnabled(bool(need) and self.job is None)
            action.setText(Message("追加ダウンロード", "Download") if need
                           else Message("導入済み", "Installed"))
            size = {
                (): Message("使用できます", "Ready to use"),
                ("gmr",): Message("モデル 約1.9 GB", "Model download   ~1.9 GB"),
                ("large",): Message("モデル 約1.6 GB", "Model download   ~1.6 GB"),
                EXTRAS: Message("モデル 約3.5 GB（速度優先・毎フレームも使えるようになります）",
                                "Model download   ~3.5 GB, including Speed and Every frame"),
            }
            self.sizes[key].setText(size[need])
        self.explain.setVisible(bool(missing(engines, "large")))
        self.done_button.setEnabled(self.job is None)
        self.progress.setVisible(self.job is not None)

    def start(self, group):
        if self.job is not None or not managed() or self.parent().worker:
            return
        if not missing(installed(MODELS), group):
            self.refresh()
            return
        self.group = group
        self.busy = False
        self.pending = ""
        self.status.setText(Message("必要なファイルを確認しています…", "Checking required files…"))
        self.job = job = QProcess(self)
        self.refresh()
        job.setWorkingDirectory(str(ROOT))
        job.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        job.readyReadStandardOutput.connect(self.read_progress)
        job.errorOccurred.connect(self.failed)
        job.finished.connect(self.finished_setup)
        job.start(str(Path(sys.executable).with_name("python.exe")),
                  ["-u", "packaging/setup_runtime.py", "--add-models", group])

    def read_progress(self):
        self.pending += bytes(self.job.readAllStandardOutput()).decode("utf8", errors="replace")
        *lines, self.pending = re.split(r"[\r\n]", self.pending)
        for line in lines:
            match = re.match(r"(MODEL|CONVERTER) (\[\d+/\d+\])", line)
            if match:
                title = (Message("モデルを確認中 ", "Checking models ") if match[1] == "MODEL"
                         else Message("変換ツールを準備中 ", "Preparing tools "))
                self.status.setText(title + match[2])
            elif line == "BUILDERS":
                self.status.setText(Message("GPU用ツールを準備中…", "Preparing GPU tools…"))
            elif line.startswith("Building TensorRT"):
                self.status.setText(Message("GPU用に変換中です。数分以上かかります。",
                                            "Building GPU engines. This can take several minutes."))
            elif line.startswith("Testing tracking"):
                self.status.setText(Message("合成動画で動作を確認中…", "Testing with synthetic video…"))
            elif line == "SETUP_BUSY":
                self.busy = True
            elif percent := re.search(r"(\d+(?:\.\d+)?)%\s*$", line):
                self.status.setText(Message("ダウンロード中  ", "Downloading  ") + percent[1] + "%")

    def failed(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.finished_setup(-1)

    def finished_setup(self, code, exit_status=QProcess.ExitStatus.NormalExit):
        self.read_progress()
        self.job.deleteLater()
        self.job = None
        self.refresh()
        if (exit_status == QProcess.ExitStatus.NormalExit and code == 0
                and not missing(installed(MODELS), self.group)):
            self.status.setText(Message("追加が完了しました。推論モデルから選べます。",
                                        "Ready. Select the new mode in the model list."))
        elif self.busy:
            self.status.setText(Message("ほかのセットアップの完了後に再試行してください。",
                                        "Wait for the other setup to finish and try again."))
        else:
            self.status.setText(phrase(Message(
                "追加できませんでした。接続と空き容量を確認し、再試行してください。ログ  {0}",
                "Setup failed. Check your connection and free space, then retry. Log  {0}",
            ), "runtime/setup.log"))

    def done(self, result):
        if self.job is None:
            super().done(result)

    def closeEvent(self, event):
        if self.job is not None:
            event.ignore()
        else:
            super().closeEvent(event)
