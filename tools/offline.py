"""Allow-listed CRT-free inputs for the Windows Hybrid offline package, shared by both builders."""
import hashlib
import io
from zipfile import ZipFile
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from tools.download import pinned_models

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "7d0bd6a6a2d839ff3413225d7e0408f256b1238929d063c25b55727812f2c1fd"
HEAD = "58444d55e3ebec8acc6cfcbaa104c97cf5a418edd0bdd35d5a4a84cca71c6094"
MODELS = ("mapper/metadata.json", "mapper/model.tflite", "edge/metadata.json", "detector/yunet.onnx")
PREFIX = "payload/"


def inputs():
    yield "python.zip", PYTHON, "bundle:///python.zip"
    for line in (ROOT / "packaging/windows.lock").read_text(encoding="ascii").splitlines():
        checksum, url = line.split()
        parsed = urlsplit(url)
        name = parsed.path.rsplit("/", 1)[-1]
        local = url == "bundle:///" + name
        if ((not local and (parsed.scheme != "https" or parsed.netloc != "files.pythonhosted.org"))
                or not re.fullmatch("[a-f0-9]{64}", checksum)
                or not re.fullmatch(r"[A-Za-z0-9_+.-]+\.whl", name)):
            raise ValueError("Unexpected Hybrid package: " + name)
        yield name, checksum, url
    pins = pinned_models(ROOT / "packaging/models.lock", ROOT / "models")
    for name in MODELS:
        digest, url, _ = pins[name]
        yield name, digest, url
    yield "head/tracking_head.npz", HEAD, None


def manifest():
    items = list(inputs())
    result = {PREFIX + name: sha for name, sha, _ in items}
    if len({p.casefold() for p in result}) != len(items):
        raise ValueError("Duplicate offline input")
    return result


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def obtain(cache, checksum, url):
    target = cache / checksum
    if not target.exists():
        # Only the build machine fetches archives. Never execute downloaded packages here.
        with tempfile.TemporaryDirectory(dir=cache) as stage:
            pending = Path(stage) / "download"
            subprocess.run([str(Path(os.environ["SystemRoot"]) / "System32/curl.exe"),
                            "-q", "--proto", "=https", "--proto-redir", "=https",
                            "--retry", "3", "--connect-timeout", "30", "-fsSL", url, "-o", str(pending)],
                           check=True)
            if digest(pending) != checksum:
                raise ValueError("Invalid download: " + url)
            pending.replace(target)
    if digest(target) != checksum:
        raise ValueError("Invalid offline cache entry: " + str(target))
    return target


def assemble(dest):
    from tools.pack_head import pack_head

    launcher = (ROOT / "packaging/Launcher.cs").read_text(encoding="utf8").lower()
    runtime = (ROOT / "packaging/setup_runtime.py").read_text(encoding="utf8")
    if PYTHON not in launcher or HEAD not in runtime:
        raise ValueError("Runtime and build digests differ")
    cache = Path(os.environ.get("GNM_BUILD_CACHE", ROOT / "build/offline-cache"))
    cache.mkdir(parents=True, exist_ok=True)
    payload = dest / PREFIX
    for name, sha, url in inputs():
        target = payload / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if url and url.startswith("bundle:///"):
            local = cache / sha
            if not local.is_file() or digest(local) != sha:
                raise ValueError("Build reviewed local wheels with tools/prepare_runtime.py first: " + name)
            shutil.copyfile(local, target)
        elif url:
            shutil.copyfile(obtain(cache, sha, url), target)
        else:
            source = pinned_models(ROOT / "packaging/models.lock", ROOT / "models")["head/gnm_head.npz"]
            pack_head(obtain(cache, *source[:2]), target.parent, [payload / "edge"])
        if digest(target) != sha:
            raise ValueError("Offline input differs from the reviewed build: " + name)


def check_runtime_members(names):
    """Catch an upstream wheel that starts bundling Microsoft runtime files again."""
    for path in names:
        file = path.replace("\\", "/").split("/")[-1].lower()
        if (re.fullmatch(r"(?:msvcp|msvcr|vcruntime|vcomp|vccorlib|vcamp|concrt|mfc)1\d{2}.*\.dll", file)
                or re.fullmatch(r"vc_?redist.*\.(?:exe|msi)", file)):
            raise ValueError("Unexpected Visual C++ redistributable: " + path)


def check_archive(archive, prefix):
    check_runtime_members(archive.namelist())
    expected = manifest()
    entries = [p[len(prefix):] for p in archive.namelist() if p.startswith(prefix + PREFIX)]
    if len(entries) != len(expected) or set(entries) != set(expected):
        raise ValueError("Incomplete or unexpected offline payload")
    for name, sha in expected.items():
        with archive.open(prefix + name) as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError("Offline input SHA-256 mismatch: " + name)
        if name.endswith((".whl", "python.zip")):
            with ZipFile(io.BytesIO(archive.read(prefix + name))) as nested:
                check_runtime_members(nested.namelist())
