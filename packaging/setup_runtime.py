"""Prepare shared per-user dependencies and launch using the pinned embedded Python."""
import hashlib
import importlib
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import traceback
import zipfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model_sets import complete, inventory

STATE = ROOT / "runtime"
RUNTIME = Path(sys.executable).resolve().parents[1]
PAYLOAD = ROOT / "payload"
HEAD_SHA256 = "58444d55e3ebec8acc6cfcbaa104c97cf5a418edd0bdd35d5a4a84cca71c6094"
LOCK = ROOT / "packaging/windows.lock"
MODEL_LOCK = ROOT / "packaging/models.lock"
VERSION = "0.55.0"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pins(path):
    for line in path.read_text(encoding="ascii").splitlines():
        checksum, url = line.split()
        parsed = urlsplit(url)
        local = path == LOCK and re.fullmatch(r"bundle:///[A-Za-z0-9_+.-]+\.whl", url)
        if (
            not local and (parsed.scheme != "https" or parsed.netloc != "files.pythonhosted.org")
            or len(checksum) != 64
            or any(c not in "0123456789abcdef" for c in checksum)
            or not parsed.path.endswith(".whl")
        ):
            raise ValueError("Invalid runtime pin")
        yield checksum, url


def bundled(name, expected):
    path = PAYLOAD / name
    if not path.is_file() or digest(path) != expected:
        raise ValueError("Missing or corrupt bundled file: " + name)
    return path


def copy_model(name, checksum, target):
    if target.is_file() and digest(target) == checksum:
        return
    source = bundled(name, checksum)
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(target.name + ".part")
    shutil.copyfile(source, pending)
    if digest(pending) != checksum:
        raise ValueError("Local model copy failed: " + name)
    pending.replace(target)


def file_io_path(path):
    """Use extended Windows paths for wheel extraction."""
    if os.name != "nt":
        return path
    value = os.path.abspath(path)
    if value.startswith("\\\\?\\"):
        return Path(value)
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


def install(archive, destination):
    # Only the pinned, unpacked Windows wheels are used. Never execute setup.py.
    destination = file_io_path(destination)
    if archive.name.endswith(".whl"):
        with zipfile.ZipFile(archive) as wheel:
            for entry in wheel.infolist():
                parts = entry.filename.split("/", 2)
                if parts[0].endswith(".data") and len(parts) == 3 and parts[1] in ("purelib", "platlib"):
                    # Some pinned wheels install modules under .data/platlib.
                    target = destination / parts[2]
                    if not target.resolve().is_relative_to(destination.resolve()):
                        raise ValueError("Invalid wheel path")
                    if not entry.is_dir():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with wheel.open(entry) as src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                    continue
                wheel.extract(entry, destination)
    else:
        raise ValueError("Unexpected distribution: " + archive.name)


def dependencies(lock, folder, prefix=""):
    entries = list(pins(lock))
    packages = folder / "packages"
    for n, (checksum, url) in enumerate(entries, 1):
        print(f"{prefix}[{n}/{len(entries)}] {url.split('/')[-1]}", flush=True)
        marker = folder / "installed" / checksum
        if marker.is_file() and packages.is_dir():
            continue
        archive = bundled(urlsplit(url).path.split("/")[-1], checksum)
        install(archive, packages)
        marker.parent.mkdir(exist_ok=True)
        marker.touch()


def model_key(runtime_key, lock):
    # The geometry and metadata are independent of the installed GPU.
    h = hashlib.sha256(b"GNM-Hybrid-v4-DML-v1\0" + runtime_key.encode("ascii"))
    h.update(lock.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:24]


def prepare_models(models):
    from tools.download import pinned_models

    entries = pinned_models(MODEL_LOCK, models)
    for n, (label, spec) in enumerate(entries.items(), 1):
        print(f"MODEL [{n}/{len(entries)}] {label}", flush=True)
        if label == "head/gnm_head.npz":
            copy_model("head/tracking_head.npz", HEAD_SHA256, models / "head/tracking_head.npz")
        else:
            copy_model(label, spec[0], spec[2])


def cleanup(models):
    (models / "head/gnm_head.npz").unlink(missing_ok=True)


def test_hybrid():
    print("Testing Hybrid with synthetic video", flush=True)
    env = dict(os.environ, GNM_INSTALL_TEST="1")
    subprocess.run([sys.executable, "desktop.py", "--self-test"], env=env, check=True)


def install_models(models):
    if complete(models):
        print("REUSE models", flush=True)
        test_hybrid()
        return
    prepare_models(models)
    test_hybrid()
    sizes = inventory(models)
    if not all(sizes.values()):
        raise RuntimeError("Empty tracking file")
    pending = models / ".pending"
    pending.write_text(json.dumps(sizes), encoding="ascii")
    pending.replace(models / ".complete")
    try:
        cleanup(models)
    except OSError as exc:
        print("Could not remove temporary checkpoint:", exc, flush=True)


@contextmanager
def setup_lock():
    import msvcrt

    # Launcher.BeginSetup opens this same file with FileShare.None. Serialize
    # independent copies of the desktop app too, including the download phase.
    try:
        lock = (RUNTIME.parent.parent / "setup.lock").open("a+b")
    except OSError as exc:
        if getattr(exc, "winerror", None) in (32, 33):
            print("SETUP_BUSY", flush=True)
        raise
    with lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print("SETUP_BUSY", flush=True)
            raise
        yield


def main():
    os.chdir(ROOT)
    os.environ["PYTHONUTF8"] = "1"
    if RUNTIME.parent.name != "runtime" or RUNTIME.parent.parent.name != "shared":
        raise RuntimeError("Run setup via GNMTracker.exe")
    key = model_key(RUNTIME.name, MODEL_LOCK)
    models = RUNTIME.parent.parent / "models" / key
    os.environ["GNM_TRACKER_MODELS"] = str(models)
    ready = STATE / "ready"
    token = f"{VERSION} {key}"
    args = sys.argv[1:]
    if args:
        if (not ready.is_file() or ready.read_text(encoding="ascii").strip() != token
                or not complete(models) or not (RUNTIME / "packages").is_dir()):
            return 2
        if args not in (["--launch"], ["--self-test"]):
            return 2
        runpy.run_path(str(ROOT / "desktop.py"), run_name="__main__")
        return 0
    ready.unlink(missing_ok=True)
    print("GNM Tracker | Hybrid / DirectML FP16 / Qt for Python (LGPLv3)")
    print("Licenses, sources and replacement instructions: RUNTIME.md", flush=True)
    dependencies(LOCK, RUNTIME)
    importlib.invalidate_caches()
    if str(RUNTIME / "packages") not in sys.path:
        sys.path.append(str(RUNTIME / "packages"))
    install_models(models)
    ready.write_text(token + "\n", encoding="ascii")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        with (STATE / "setup.log").open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        raise
