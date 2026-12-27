"""Prepare shared per-user dependencies and launch using the pinned embedded Python."""
import ctypes
import hashlib
import importlib
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tarfile
import traceback
import zipfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model_sets import (
    BASE, EXTRAS, available, complete, engine_files, installed, inventory, missing,
    required_files,
)

STATE = ROOT / "runtime"
RUNTIME = Path(sys.executable).resolve().parents[1]
LOCK = ROOT / "packaging/windows.lock"
MODEL_LOCK = ROOT / "packaging/models.lock"
CONVERTER_LOCK = ROOT / "packaging/converter.lock"
BUILDER_LOCK = ROOT / "packaging/builders.lock"
VERSION = "0.52.4"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pins(path):
    for line in path.read_text(encoding="ascii").splitlines():
        checksum, url = line.split()
        parsed = urlsplit(url)
        if (
            parsed.scheme != "https"
            or parsed.netloc not in ("files.pythonhosted.org", "pypi.nvidia.com")
            or len(checksum) != 64
            or any(c not in "0123456789abcdef" for c in checksum)
            or not parsed.path.endswith((".whl", ".tar.gz"))
        ):
            raise ValueError("Invalid runtime pin")
        yield checksum, url


def fetch(checksum, url, folder=None):
    name = urlsplit(url).path.split("/")[-1]
    cache = (folder or RUNTIME) / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / name
    if target.is_file() and digest(target) == checksum:
        return target
    part = cache / (name + ".part")
    curl = Path(os.environ["SystemRoot"]) / "System32/curl.exe"
    subprocess.run(
        [curl, "-q", "--proto", "=https", "--proto-redir", "=https", "--retry", "3",
         "--connect-timeout", "30", "-fL", "--progress-bar", url, "-o", str(part)],
        check=True,
    )
    if digest(part) != checksum:
        raise ValueError("SHA-256 mismatch: " + name)
    part.replace(target)
    return target


def file_io_path(path):
    """Use extended Windows paths for wheel extraction and the matching cleanup."""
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
                    # Some pinned wheels (libclang) install modules under .data/platlib.
                    target = destination / parts[2]
                    if not target.resolve().is_relative_to(destination.resolve()):
                        raise ValueError("Invalid wheel path")
                    if not entry.is_dir():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with wheel.open(entry) as src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                    continue
                wheel.extract(entry, destination)
    elif archive.name.startswith("tensorrt_cu13-"):
        with tarfile.open(archive, "r:gz") as source:
            for member in source:
                relative = member.name.partition("/")[2]
                if member.isfile() and (
                    relative.startswith("tensorrt/") or relative in ("LICENSE.txt", "PKG-INFO")
                ):
                    if relative in ("LICENSE.txt", "PKG-INFO"):
                        relative = "tensorrt/" + relative
                    path = destination / relative
                    if not path.resolve().is_relative_to(destination.resolve()):
                        raise ValueError("Invalid path")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with source.extractfile(member) as src, path.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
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
        archive = fetch(checksum, url, folder)
        install(archive, packages)
        marker.parent.mkdir(exist_ok=True)
        marker.touch()
        archive.unlink()


def builder_files(folder, lock):
    for line in lock.read_text(encoding="ascii").splitlines():
        checksum, name = line.split()
        if not re.fullmatch(r"nvinfer_builder_resource_(?:sm\d+|ptx)_10\.dll", name):
            raise ValueError("Invalid TensorRT builder filename")
        yield folder / "packages/tensorrt_libs" / name, checksum


def restore_builders():
    # A new GPU or model revision may require a rebuild after the one-time
    # builder files were removed. Keep the existing runtime modules untouched.
    missing = [p for p, _ in builder_files(RUNTIME, BUILDER_LOCK) if not p.is_file()]
    if not missing:
        return
    print("BUILDERS", flush=True)
    pin = next(pin for pin in pins(LOCK) if "/tensorrt_cu13_libs-" in pin[1])
    archive = fetch(*pin)
    with zipfile.ZipFile(archive) as wheel:
        for path in missing:
            part = path.with_suffix(".part")
            with wheel.open("tensorrt_libs/" + path.name) as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            part.replace(path)
    archive.unlink()


def remove_builders(folder, lock):
    # Only remove the exact setup binaries from the pinned NVIDIA wheel.
    for path, checksum in builder_files(folder, lock):
        if path.is_file() and path.resolve().is_relative_to(folder.resolve()) and digest(path) == checksum:
            path.unlink()


def device():
    driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)
    gpu = ctypes.c_int()
    name = ctypes.create_string_buffer(256)
    if (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(gpu), 0)
            or driver.cuDeviceGetName(name, len(name), gpu)):
        raise RuntimeError("Cannot identify CUDA device 0")
    return name.value


def model_key(gpu, runtime_key, locks):
    # Changes to tracking UI or app version alone never invalidate GPU engines.
    h = hashlib.sha256(b"GNM-v4-TRT-mixed-v1\0" + gpu + b"\0" + runtime_key.encode("ascii"))
    for lock in locks:
        h.update(lock.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:24]


def build_engines(models, converter, keys):
    print("Building TensorRT engines for this GPU. This may take several minutes.", flush=True)
    with (STATE / "setup.log").open("a", encoding="utf-8") as log, subprocess.Popen(
        [sys.executable, "-u", "tools/build.py", *keys],
        env={**os.environ, "GNM_TRACKER_MODELS": str(models),
             "GNM_CONVERTER": str(converter / "packages")},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
    ) as child:
        for line in child.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        if child.wait():
            raise RuntimeError("TensorRT engine build failed")


def prepare_models(models, converter, keys, *, base):
    from tools.download import pinned_models, verified_model
    from tools.pack_head import pack_head

    # Validate the entire lock before selecting this operation's downloads.
    # The streaming engine needs the GMR checkpoint, not a resident GMR engine.
    sources = {"gmr" if key == "gmr_stream" else key for key in keys}
    if base:
        sources.update(("head", "mapper", "detector"))
    entries = {
        label: spec for label, spec in pinned_models(MODEL_LOCK, models).items()
        if label.partition("/")[0] in sources or (base and label == "edge/metadata.json")
    }
    for n, (label, spec) in enumerate(entries.items(), 1):
        print(f"MODEL [{n}/{len(entries)}] {label}", flush=True)
        verified_model(*spec)
    if base:
        pack_head(models / "head/gnm_head.npz", models / "head",
                  [entries["edge/metadata.json"][2].parent])
    if not keys:
        return
    dependencies(CONVERTER_LOCK, converter, "CONVERTER ")
    restore_builders()
    for key in keys:
        # build.py skips existing plans, including a truncated or untested plan.
        (models / engine_files(key)[1]).unlink(missing_ok=True)
    build_engines(models, converter, keys)


def cleanup(models, converter, keys=BASE):
    # Only setup-owned scratch space, after testing the selected engines.
    from tools.download import SPECS
    for key in keys:
        if key == "gmr_stream":
            key = "gmr"
        (models / SPECS[key][-1] / "model.tflite").unlink(missing_ok=True)
    if set(keys) <= set(BASE):
        (models / "head/gnm_head.npz").unlink(missing_ok=True)
    for folder, parent in ((models / "conversion", models), (converter, RUNTIME)):
        if folder.is_dir() and folder.resolve() == parent.resolve() / folder.name:
            shutil.rmtree(file_io_path(folder))
    remove_builders(RUNTIME, BUILDER_LOCK)


def test_modes(modes):
    print("Testing tracking modes: " + ", ".join(sorted(modes)), flush=True)
    env = dict(os.environ, GNM_TEST_PRESETS=",".join(sorted(modes)))
    # The new files are intentionally absent from the public manifest until this passes.
    env.pop("GNM_MANAGED_MODELS", None)
    subprocess.run([sys.executable, "desktop.py", "--self-test"], env=env, check=True)


def install_models(models, converter, group=None):
    if group is None:
        if complete(models):
            print("REUSE models", flush=True)
            test_modes({"edge"})
            return
        existing = installed(models, require_common=False)
        keys = tuple(k for k in BASE if k not in existing)
    else:
        existing = installed(models)
        if not set(BASE) <= existing:
            raise RuntimeError("Open GNM Tracker to repair the base installation first")
        keys = missing(existing, group)
        if not keys:
            return
    prepare_models(models, converter, keys, base=group is None)
    engines = existing.union(keys)
    test_modes({"edge"} if group is None else available(engines) - available(existing))
    sizes = inventory(models, sorted(engines))
    if not all(sizes.values()):
        raise RuntimeError("Empty tracking file")
    pending = models / ".pending"
    pending.write_text(json.dumps(sizes), encoding="ascii")
    pending.replace(models / ".complete")
    try:
        cleanup(models, converter, keys)
    except OSError as exc:
        print("Could not remove temporary conversion files:", exc, flush=True)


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
    key = model_key(device(), RUNTIME.name, (MODEL_LOCK, CONVERTER_LOCK))
    models = RUNTIME.parent.parent / "models" / key
    converter = RUNTIME / "converter"
    os.environ["GNM_TRACKER_MODELS"] = str(models)
    ready = STATE / "ready"
    token = f"{VERSION} {key}"
    args = sys.argv[1:]
    if args:
        if (not ready.is_file() or ready.read_text(encoding="ascii").strip() != token
                or not complete(models) or not (RUNTIME / "packages").is_dir()):
            return 2
        if len(args) == 2 and args[0] == "--add-models" and args[1] in EXTRAS:
            with setup_lock():
                install_models(models, converter, args[1])
            return 0
        if args not in (["--launch"], ["--self-test"]):
            return 2
        os.environ["GNM_MANAGED_MODELS"] = "1"
        if args == ["--self-test"]:
            os.environ["GNM_TEST_PRESETS"] = ",".join(sorted(available(installed(models))))
        runpy.run_path(str(ROOT / "desktop.py"), run_name="__main__")
        return 0
    ready.unlink(missing_ok=True)
    print("GNM Tracker | NVIDIA CUDA / TensorRT / Qt for Python (LGPLv3)")
    print("Licenses, sources and replacement instructions: RUNTIME.md", flush=True)
    dependencies(LOCK, RUNTIME)
    importlib.invalidate_caches()
    if str(RUNTIME / "packages") not in sys.path:
        sys.path.append(str(RUNTIME / "packages"))
    install_models(models, converter)
    ready.write_text(token + "\n", encoding="ascii")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        with (STATE / "setup.log").open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        raise
