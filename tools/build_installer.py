"""Create the per-user Japanese and English installer from a verified public Windows ZIP."""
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
from tools import offline
from tools.package_windows import NAME, SETUP_REFERENCES, SETUP_SOURCES, SETUP_TERMS, setup_terms, validate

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
        offline.check_archive(z, NAME + "/")
        bundled_mapper.verify(z.read(files[bundled_mapper.FILE]))
        bundled_mapper.verify_hybrid(z.read(files[bundled_mapper.HYBRID_FILE]))
        bundled_mapper.verify_edge(z.read(files[bundled_mapper.EDGE_FILE]))
        bundled_mapper.verify_lift(z.read(files[bundled_mapper.LIFT_FILE]))
        bundled_mapper.verify_delta(z.read(files[bundled_mapper.DELTA_FILE]))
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
    if not set(offline.manifest()).issubset(files):
        raise ValueError("Rebuild the Windows ZIP with the offline payload")
    for name in (*SETUP_SOURCES, "RUNTIME.md", "RUNTIME.en.md", "THIRD_PARTY.md", "THIRD_PARTY.en.md",
                 "packaging/setup_runtime.py", "packaging/windows.lock",
                 "packaging/models.lock", "src/app.py", "src/directml.py", "src/tracker.py",
                 "docs/releases/v" + VERSION + ".md"):
        if (ROOT / name).read_bytes() != (payload / name).read_bytes():
            raise ValueError("Rebuild the Windows ZIP with tools/package.py first: " + name)
    wizard_art(stage)
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([
        str(compiler), "/nologo", "/target:exe", "/platform:x64", "/codepage:65001",
        "/main:SetupBridge", *SETUP_REFERENCES, "/out:" + str(stage / "SetupBridge.exe"),
        *(str(payload / source) for source in SETUP_SOURCES),
    ], check=True)
    for language, name in SETUP_TERMS.items():
        if (payload / name).read_text(encoding="utf-8-sig") != setup_terms(ROOT, language):
            raise ValueError("Rebuild the Windows ZIP with the current terms: " + name)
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
