"""Build the Windows bootstrap ZIP with the bundled DirectML model and CPU weights."""
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import bundled_mapper
from tools import package, offline

NAME = f"GNMTracker-{package.VERSION}-Windows-x64"
VENDORS = {
    "google-gnm": "69a73d4e70c0daacdb2af9e71cc8e52260868781",
}
SETUP_SOURCES = ("packaging/Launcher.cs", "packaging/FirstRun.cs", "packaging/SetupBridge.cs")
SETUP_REFERENCES = ("/r:System.Windows.Forms.dll", "/r:System.Drawing.dll",
                    "/r:System.IO.Compression.FileSystem.dll")
SETUP_TERMS = {"ja": "packaging/terms-ja.txt", "en": "packaging/terms-en.txt"}
FILES = (
    *package.PUBLIC_FILES, "desktop.py", "tools/download.py", "src/directml.py",
    "src/face_delta.py", "src/hybrid.py", "src/teacher_response.py", "src/lip_contact.py",
    "src/tracker.py", "src/tongue.py", "src/tongue_lift.py", "src/vmc.py", "src/vmc_ui.py",
    "src/assignments.py", "src/assignment_ui.py",
    "src/i18n.py", "src/english.py", "src/model_sets.py",
    "tools/pack_head.py",
    *SETUP_SOURCES, *SETUP_TERMS.values(), "packaging/setup_runtime.py", "packaging/windows.lock",
    "packaging/runtime.txt", "packaging/models.lock", "GNMTracker.exe",
)
SAMPLES = "gnm/prediction/fitter/sample_data/"
DEMO_CLIPS = {SAMPLES + f"video/set_{i:02d}/clip_01.mp4" for i in range(1, 5)}


def compile_launcher(dest):
    csc = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    icon = ROOT / "tools/app.ico"
    if not icon.exists():
        from src.app import create_app
        from src.widgets import logo
        _app = create_app()  # Keep the QApplication alive until Qt has written the icon.
        if not logo(128).save(str(icon), "ICO"):
            raise RuntimeError("Cannot generate the application icon")
    subprocess.run([
        str(csc), "/nologo", "/target:winexe", "/platform:x64", "/codepage:65001",
        "/main:Launcher", *SETUP_REFERENCES,
        "/win32icon:" + str(icon), "/out:" + str(dest / "GNMTracker.exe"),
        *(str(ROOT / source) for source in SETUP_SOURCES),
    ], check=True)


def tracked_files():
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return set(raw.decode("utf-8").rstrip("\0").split("\0"))


def check_source_inventory(names):
    """Fail before packaging if a tracked private asset could reach the public repository."""
    expected = {bundled_mapper.FILE, bundled_mapper.HYBRID_FILE, bundled_mapper.DELTA_FILE,
                bundled_mapper.EDGE_FILE, bundled_mapper.LIFT_FILE}
    assets = {p for p in names if Path(p).suffix.lower() in {".npz", ".onnx"}}
    if assets != expected:
        raise ValueError(f"Unexpected inference inventory: {sorted(expected ^ assets)}")
    for name in names:
        parts = set(name.lower().split("/"))
        if (parts & {"qa", "recordings", "comparisons", "training", "models", "runtime", "payload"}
                or Path(name).suffix.lower() in {
                    ".npy", ".pkl", ".pt", ".pth", ".zip", ".tflite", ".safetensors", ".json", ".jsonl",
                    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".wav", ".bin", ".dpapi"
                } or (name.lower().endswith(".csv") and name != "parameters.csv")):
            raise ValueError(f"Unexpected private or generated file: {name}")


def app_files():
    names = tracked_files()
    check_source_inventory(names)
    return [name for name in sorted(names) if name.startswith("src/") and
            (name.endswith((".py", ".qss", ".svg")) or name == "src/geometry_channels.txt")]


def vendors(dest):
    # Read only the specified Git objects. Exclude local changes, caches and extra videos.
    for name, commit in VENDORS.items():
        root = ROOT / "vendor" / name
        target = dest / "vendor" / name
        paths = ["LICENSE", "gnm"]
        archive = dest.parent / (name + ".zip")
        subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), commit, *paths],
                       cwd=root, check=True)
        with ZipFile(archive) as z:
            allowed = DEMO_CLIPS | {SAMPLES + "README.md"}
            if not allowed.issubset(z.namelist()):
                raise ValueError("Missing sample clips or attribution")
            for p in z.namelist():
                if not package.runtime_module(p):
                    continue
                if p in allowed or p == "LICENSE" or (p.endswith(".py") and not p.endswith("_test.py")):
                    z.extract(p, target)
        if (target / "LICENSE").read_text(encoding="utf8") != (ROOT / "licenses/GNM.txt").read_text(encoding="utf8"):
            raise ValueError("Review upstream licensing before packaging")


def validate(names):
    names = set(names)
    missing = set(FILES) - names
    if missing:
        raise ValueError(f"Missing package files: {sorted(missing)}")
    approved = offline.manifest()
    sources = set(FILES) | set(app_files())
    for name in names:
        if name in approved:
            continue
        if name.startswith(offline.PREFIX):
            raise ValueError(f"Unapproved runtime file: {name}")
        parts = name.lower().split("/")
        if ("gnm-live" in parts or parts[-1] in {
            "model_ui.py", "streaming.py", "convert_large.py", "finish_conversion.py", "gmr.py",
            "converter.lock", "legacy.lock", "builders.lock", "build_engine.py", "trt_backend.py",
        } or name in ("tools/build.py", "tools/validate_engines.py")):
            raise ValueError(f"Unexpected model component: {name}")
        if name in ("GNMTracker.exe", "native/gnm_area.dll", bundled_mapper.FILE, bundled_mapper.HYBRID_FILE,
                    bundled_mapper.EDGE_FILE, bundled_mapper.LIFT_FILE, bundled_mapper.DELTA_FILE, "docs/tracking.png"):
            continue
        if name.startswith("vendor/google-gnm/") and name.removeprefix("vendor/google-gnm/") in DEMO_CLIPS:
            continue
        if (set(parts) & {"qa", "comparison", "comparisons", "training", "recordings", "runtime", "_internal", "_shared", "nvidia", "pyside6", "shiboken6", "tensorrt",
                          ".venv", "build", "engines", "__pycache__", ".."}
                or parts[0] == "models" or name.lower() == "shared.json"
                or (name.lower().endswith(".csv") and name != "parameters.csv")
                or parts[-1] == "comparison.json" or parts[-1].startswith("settings-v")
                or Path(name).suffix.lower() not in {".py", ".txt", ".qss", ".svg", ".md", ".html",
                    ".csv", ".json", ".cs", ".lock", ".sha256",
                    ".license", ""}):
            raise ValueError(f"Unexpected runtime or file: {name}")
        vendor = name.removeprefix("vendor/google-gnm/")
        if name not in sources and not (
            vendor != name and (vendor in {"LICENSE", SAMPLES + "README.md"} or
                (vendor.startswith("gnm/") and vendor.endswith(".py") and package.runtime_module(vendor)))
        ):
            raise ValueError(f"Unexpected runtime or file: {name}")


def setup_terms(root, language):
    """Both pre-Python interfaces read the same plain text, including original licenses."""
    suffix = {"ja": "", "en": ".en"}[language]
    parts = []
    for name in (f"RUNTIME{suffix}.md", f"THIRD_PARTY{suffix}.md"):
        text = (root / name).read_text(encoding="utf8")
        text = re.sub(r"(?m)^#{1,3} ", "", text.replace("**", "").replace("`", ""))
        text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
        parts.append(text.strip())
    for name in ("NOTICE", "LICENSE", "licenses/GNM.txt", "licenses/YuNet.txt",
                 "licenses/LGPL-3.0.txt", "licenses/GPL-3.0.txt", "licenses/LGPL-2.1.txt",
                 "licenses/DirectML.txt"):
        parts.extend((name, (root / name).read_text(encoding="utf8")))
    return "\n\n".join(parts)


def assemble(dest):
    dest.mkdir()
    for filename in sorted(set(FILES).union(app_files())):
        if filename != "GNMTracker.exe" and filename not in SETUP_TERMS.values():
            package.copy(ROOT / filename, dest / filename)
    for language, name in SETUP_TERMS.items():
        (dest / name).write_text(setup_terms(dest, language), encoding="utf-8-sig")
    bundled_mapper.verify((dest / bundled_mapper.FILE).read_bytes())
    bundled_mapper.verify_hybrid((dest / bundled_mapper.HYBRID_FILE).read_bytes())
    bundled_mapper.verify_edge((dest / bundled_mapper.EDGE_FILE).read_bytes())
    bundled_mapper.verify_lift((dest / bundled_mapper.LIFT_FILE).read_bytes())
    bundled_mapper.verify_delta((dest / bundled_mapper.DELTA_FILE).read_bytes())
    offline.assemble(dest)
    compile_launcher(dest)
    package.copy_area(dest)
    vendors(dest)


def build():
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    target = dist / (NAME + ".zip")
    with tempfile.TemporaryDirectory(dir=dist, prefix="package-") as temp:
        dest = Path(temp) / NAME
        assemble(dest)
        files = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
        validate(files)
        pending = Path(temp) / target.name
        with ZipFile(pending, "w", compression=ZIP_DEFLATED) as z:
            for path in files:
                # Wheels and the Python archive are already compressed.
                stored = path.startswith(offline.PREFIX) and path.endswith((".whl", ".zip", ".exe"))
                z.write(dest / path, NAME + "/" + path, compress_type=0 if stored else ZIP_DEFLATED)
        with ZipFile(pending) as z:
            offline.check_archive(z, NAME + "/")
            if z.testzip() is not None:
                raise ValueError("ZIP integrity check failed")
            validate([entry.removeprefix(NAME + "/") for entry in z.namelist()])
            bundled_mapper.verify(z.read(NAME + "/" + bundled_mapper.FILE))
            bundled_mapper.verify_hybrid(z.read(NAME + "/" + bundled_mapper.HYBRID_FILE))
            bundled_mapper.verify_edge(z.read(NAME + "/" + bundled_mapper.EDGE_FILE))
            bundled_mapper.verify_lift(z.read(NAME + "/" + bundled_mapper.LIFT_FILE))
            bundled_mapper.verify_delta(z.read(NAME + "/" + bundled_mapper.DELTA_FILE))
        pending.replace(target)
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    target.with_suffix(".zip.sha256").write_text(digest + "  " + target.name + "\n", encoding="ascii")
    print(target, len(files), digest, flush=True)


if __name__ == "__main__":
    build()
