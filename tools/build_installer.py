"""Create the per-user Japanese installer from a verified public Windows ZIP."""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import bundled_mapper
from tools.package_windows import NAME, validate

VERSION = NAME.split("-")[1]
OUTPUT = f"GNMTracker-{VERSION}-Setup-x64.exe"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(archive, target):
    expected = archive.with_suffix(".zip.sha256").read_text(encoding="ascii").split()[0]
    if sha256(archive) != expected:
        raise ValueError("Windows ZIP SHA-256 mismatch")
    with zipfile.ZipFile(archive) as z:
        files = {}
        for entry in z.infolist():
            prefix, _, name = entry.filename.partition("/")
            if (prefix != NAME or not name or "\\" in name or ":" in name or
                    any(p in ("", ".", "..") for p in name.split("/"))):
                raise ValueError("Unexpected path in Windows ZIP")
            files[name] = entry
        if len({p.casefold() for p in files}) != len(z.infolist()):
            raise ValueError("Duplicate path in Windows ZIP")
        validate(files)
        bundled_mapper.verify(z.read(files[bundled_mapper.FILE]))
        for name, entry in files.items():
            dest = target / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            with z.open(entry) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
    return files


def wizard_art(stage):
    """Render the application's logo and GNM idle geometry at high DPI for Inno."""
    import numpy as np
    from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
    from PySide6.QtWidgets import QApplication

    from src.head import template_edges
    from src.widgets import logo

    _app = QApplication.instance() or QApplication([])
    icon = logo(128)
    if not icon.save(str(stage / "app.ico"), "ICO"):
        raise RuntimeError("Cannot create app icon")
    small = QPixmap(165, 165)
    small.fill(QColor("black"))
    p = QPainter(small)
    p.drawPixmap(18, 18, icon)
    p.end()
    sidebar = QPixmap(492, 942)
    sidebar.fill(QColor("black"))
    p = QPainter(sidebar)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.drawPixmap(46, 62, logo(78))
    p.setPen(QColor("white"))
    title = QFont("Segoe UI")
    title.setPixelSize(40)
    title.setBold(True)
    title.setItalic(True)
    p.setFont(title)
    p.drawText(QRectF(137, 48, 350, 106), Qt.AlignmentFlag.AlignVCenter, "GNM TRACKER")
    # Only the rendered sidebar is included. A model-free checkout can build too.
    head = ROOT / "models/head/gnm_head.npz"
    if head.is_file():
        v, edges, strength = template_edges(head)
        points = [QPointF(*xy) for xy in v[:, :2] * 2220 + np.array([225, 455])]
        for level in range(1, 10):
            p.setPen(QPen(QColor(0, 255, 205, 14 + 16 * level), 1.3))
            p.drawLines([QLineF(points[a], points[b]) for a, b in edges[np.rint(strength * 9) == level]])
    else:
        p.drawPixmap(86, 298, logo(320))
    mono = QFont("Consolas")
    mono.setPixelSize(27)
    p.setFont(mono)
    p.setPen(QColor("white"))
    p.drawText(QRectF(46, 800, 245, 40), Qt.AlignmentFlag.AlignLeft, "FACE TRACKING")
    p.drawText(QRectF(260, 800, 182, 40), Qt.AlignmentFlag.AlignRight, "v" + VERSION)
    for n in range(50):
        p.fillRect(46 + n * 8, 864, 5, 15, QColor.fromHsv(163 + n * 3, 215, 255))
    p.end()
    for name, bitmap in (("sidebar", sidebar), ("small", small)):
        if not bitmap.save(str(stage / (name + ".bmp")), "BMP"):
            raise RuntimeError("Cannot render " + name)


def stage_files(stage, archive):
    payload = stage / "payload"
    files = extract(archive, payload)
    for name in ("packaging/Launcher.cs", "packaging/setup_runtime.py", "packaging/windows.lock",
                 "packaging/models.lock", "packaging/converter.lock", "packaging/builders.lock"):
        if (ROOT / name).read_bytes() != (payload / name).read_bytes():
            raise ValueError("Rebuild the Windows ZIP with tools/package.py first: " + name)
    wizard_art(stage)
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([
        str(compiler), "/nologo", "/target:exe", "/platform:x64", "/codepage:65001",
        "/main:SetupBridge", "/r:System.Windows.Forms.dll", "/r:System.IO.Compression.FileSystem.dll",
        "/out:" + str(stage / "SetupBridge.exe"), str(payload / "packaging/Launcher.cs"),
        str(ROOT / "packaging/SetupBridge.cs"),
    ], check=True)
    terms = """GNM Tracker  """ + VERSION + """

初回はGoogle GNM・OpenCV YuNetのモデル、Python、NVIDIA TensorRT・CUDA、Qt for Python（LGPLv3）、TensorFlowなどを各配布元から取得します。インストール前に各提供元の条件をご確認ください。
Microsoft Visual C++ x64 の実行ファイルが不足している場合は、Microsoft から再頒布可能パッケージを取得してインストールします。この操作には管理者の承認が必要です。Windows 共通のコンポーネントのため、本アプリを削除しても残ります。
モデルと実行ライブラリは同じWindowsユーザーの対応版で共有します。アンインストール後も共有データ、設定とキャリブレーションは残ります。共有データの削除方法はRUNTIME.mdに記載しています。

"""
    runtime = (payload / "RUNTIME.md").read_text(encoding="utf8")
    terms += runtime[runtime.index("## NVIDIA"):]
    for name in ["THIRD_PARTY.md", "NOTICE", "LICENSE", "licenses/GNM.txt", "licenses/YuNet.txt",
                 "licenses/LGPL-3.0.txt", "licenses/GPL-3.0.txt"]:
        terms += "\n\n" + name + "\n\n" + (payload / name).read_text(encoding="utf8")
    (stage / "terms.txt").write_text(terms, encoding="utf-8-sig")
    dirs = sorted({PurePosixPath(p).parent for p in files if p.startswith("vendor/") and p.endswith(".py")})
    (stage / "vendor-cache.iss").write_text(
        "".join('Type: filesandordirs; Name: "{app}\\' + str(p).replace("/", "\\") +
                '\\__pycache__"\n' for p in dirs), encoding="utf-8-sig")


def compile_setup(stage, out):
    iscc = shutil.which("ISCC.exe") or str(Path(os.environ["ProgramFiles(x86)"]) / "Inno Setup 6/ISCC.exe")
    subprocess.run([iscc, "/Q", "/DStage=" + str(stage), "/DOutput=" + str(out),
                    "/DVersion=" + VERSION, str(ROOT / "packaging/windows.iss")], check=True)


def main():
    dist = ROOT / "dist"
    archive = dist / (NAME + ".zip")
    if not archive.is_file():
        raise SystemExit("Run tools/package.py to build the Windows ZIP first.")
    with tempfile.TemporaryDirectory(dir=dist, prefix="installer-") as temp:
        stage = Path(temp)
        stage_files(stage, archive)
        compile_setup(stage, stage)
        output = dist / OUTPUT
        (stage / OUTPUT).replace(output)
    digest = sha256(output)
    output.with_suffix(".exe.sha256").write_text(digest + "  " + OUTPUT + "\n", encoding="ascii")
    print(output, output.stat().st_size, digest)


if __name__ == "__main__":
    main()
