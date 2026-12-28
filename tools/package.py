"""Assemble a local Windows x64 folder for Hybrid with DirectML FP16."""

import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import bundled_mapper
from tools.pack_head import pack_head

VERSION = "0.55.0"
DEST = ROOT / f"dist/GNMTracker-{VERSION}"
ENV = Path(sys.prefix) / "Lib/site-packages"
UPSTREAM = ROOT / "vendor/google-gnm"
PACKAGE_NAMES = [
    "absl", "ai_edge_litert", "av", "av.libs", "backports", "certifi", "charset_normalizer",
    "colorama", "cv2", "cv2_enumerate_cameras", "cv2_enumerate_cameras.libs", "einops",
    "etils", "flatbuffers", "idna", "imageio", "immutabledict", "jaxtyping", "ml_dtypes",
    "ml_dtypes.libs", "numpy", "numpy.libs", "mpmath", "onnxruntime", "opt_einsum", "packaging", "PIL",
    "sympy", "PySide6", "requests", "rtree", "scipy", "scipy.libs", "shiboken6",
    "threadpoolctl.py", "tqdm", "trimesh",
    "typeguard", "typing_extensions.py", "urllib3", "wadler_lindig", "six.py", "websockets",
]


def copy(src, dst):
    if (
        dst.is_file()
        and dst.stat().st_size == src.stat().st_size
        and dst.stat().st_mtime_ns == src.stat().st_mtime_ns
    ):
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def tree_files(src):
    if not src.is_dir():
        raise FileNotFoundError(src)
    for item in src.rglob("*"):
        if not item.is_file() or "__pycache__" in item.parts:
            continue
        yield item


def tree(src, dst):
    for item in tree_files(src):
        copy(item, dst / item.relative_to(src))


PUBLIC_FILES = (
    "LICENSE",
    "NOTICE",
    "RUNTIME.md",
    "RUNTIME.en.md",
    "licenses/LGPL-3.0.txt",
    "licenses/GPL-3.0.txt",
    "THIRD_PARTY.md",
    "THIRD_PARTY.en.md",
    "licenses/Components.txt",
    "licenses/DirectML.txt",
    "licenses/DirectML-Notices.txt",
    "licenses/LGPL-2.1.txt",
    "licenses/Qt-ThirdParty.txt",
    "licenses/libspatialindex.txt",
    "licenses/GNM.txt",
    "licenses/YuNet.txt",
    "README.md",
    "README.en.md",
    "使い方.txt",
    "docs/tracking.png",
    "docs/setup.md",
    "requirements-lock.txt",
    "docs/direct-mapper.md",
    "docs/control.md",
    "tools/check_direct.py",
    "parameters.html",
    "parameters.csv",
    bundled_mapper.FILE,
    bundled_mapper.HYBRID_FILE,
    bundled_mapper.LIFT_FILE,
    bundled_mapper.DELTA_FILE,
    bundled_mapper.EDGE_FILE,
    f"docs/releases/v{VERSION}.md",
)


def copy_public_files(destination):
    for name in PUBLIC_FILES:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(f"Missing required distribution file: {name}")
        copy(ROOT / name, destination / name)
    bundled_mapper.verify((destination / bundled_mapper.FILE).read_bytes())
    bundled_mapper.verify_hybrid((destination / bundled_mapper.HYBRID_FILE).read_bytes())
    bundled_mapper.verify_edge((destination / bundled_mapper.EDGE_FILE).read_bytes())
    bundled_mapper.verify_lift((destination / bundled_mapper.LIFT_FILE).read_bytes())
    bundled_mapper.verify_delta((destination / bundled_mapper.DELTA_FILE).read_bytes())


def copy_area(destination):
    binary = Path("native/gnm_area.dll")
    if (ROOT / binary).is_file():
        copy(ROOT / binary, destination / binary)


def runtime_module(name):
    return not (name.startswith("gnm/prediction/examples/") or Path(name).name == "gmr.py")


def tracking_files():
    # A local models directory may also contain experimental networks and recordings.
    for filename in ("metadata.json", "model.tflite"):
        yield Path("models/mapper") / filename


def copy_tracking_files(destination):
    for name in tracking_files():
        copy(ROOT / name, destination / name)


def runtime_files():
    for name in PACKAGE_NAMES:
        item = ENV / name
        if item.is_dir():
            yield from tree_files(item)
        else:
            yield item
    distributions = {s.lower().replace(".py", "") for s in PACKAGE_NAMES} | {
        "absl_py", "opencv_python", "pillow", "pyside6_essentials", "onnxruntime_directml",
    }
    for meta in ENV.glob("*.dist-info"):
        if meta.name.split("-")[0].lower() in distributions:
            yield from tree_files(meta)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish_assets(dist, kind, files):
    """Publish a complete snapshot before changing any app's reference to it."""
    hashes = {rel.as_posix(): file_hash(src) for rel, src in files.items()}
    manifest = json.dumps(hashes, sort_keys=True).encode("ascii")
    key = hashlib.sha256(manifest).hexdigest()
    parent = dist / "_shared" / kind
    target = parent / key
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        stage = Path(temp) / "assets"
        if target.is_dir():
            # Restore missing or modified files by replacement, never by writing
            # through an existing hard link into another application's files.
            for rel, src in files.items():
                dst = target / rel
                if dst.is_file() and file_hash(dst) == hashes[rel.as_posix()]:
                    continue
                pending = Path(temp) / "repair"
                shutil.copy2(src, pending)
                dst.parent.mkdir(parents=True, exist_ok=True)
                pending.replace(dst)
            marker = target / ".complete"
            if not marker.is_file() or marker.read_bytes() != manifest:
                pending = Path(temp) / ".complete"
                pending.write_bytes(manifest)
                pending.replace(marker)
            print(f"Reusing {kind} {key[:12]}", flush=True)
            return key
        seeds = [path for path in parent.iterdir() if (path / ".complete").is_file()]
        seeds.append(dist / "GNMTracker-0.38" / kind)
        for rel, src in files.items():
            dst = stage / rel
            dst.parent.mkdir(exist_ok=True, parents=True)
            # Seed the first shared build from matching 0.38 binaries on NTFS.
            # Do not link to mutable source files or the development virtualenv.
            if src.stat().st_size >= 1_000_000:
                for seed in seeds:
                    legacy = seed / rel
                    if (legacy.is_file() and not legacy.is_symlink()
                            and file_hash(legacy) == hashes[rel.as_posix()]):
                        try:
                            os.link(legacy, dst)
                            break
                        except OSError:
                            pass
            if not dst.exists():
                shutil.copy2(src, dst)
        (stage / ".complete").write_bytes(manifest)
        stage.rename(target)
    print(f"Shared {kind} {key[:12]}", flush=True)
    return key


def shared_assets(destination):
    runtime = publish_assets(destination.parent, "runtime", {
        path.relative_to(ENV): path for path in runtime_files()
    })
    models = ROOT / "models"
    files = {p.relative_to("models"): ROOT / p for p in tracking_files()}
    for name in ("yunet.onnx", "yunet.LICENSE", "v4_0/landmarks/head/edge_xxs/metadata.json"):
        files[Path(name)] = models / name
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        pack_head(models / "head/gnm_head.npz", Path(temp),
                  [models / "v4_0/landmarks/head/edge_xxs"])
        files[Path("head/tracking_head.npz")] = Path(temp) / "tracking_head.npz"
        model_id = publish_assets(destination.parent, "models", files)
    pending = destination / "shared.json.tmp"
    pending.write_text(json.dumps({"runtime": runtime, "models": model_id}, indent=2), encoding="ascii")
    pending.replace(destination / "shared.json")


def package():
    tree(ROOT / "build/host/GNMTracker", DEST)
    copy(Path(sys.base_prefix) / "python3.dll", DEST / "_internal/python3.dll")
    copy(Path(sys.base_prefix) / "LICENSE.txt", DEST / "_internal/LICENSE.txt")
    std = Path(sys.base_prefix) / "Lib"
    for module in [
        "ctypes",
        "xml",
        "unittest",
        "asyncio",
        "multiprocessing",
        "email",
        "concurrent",
        "logging",
        "importlib",
        "urllib",
        "http",
        "html",
        "json",
        "encodings",
    ]:
        for path in (std / module).rglob("*.py"):
            if "test" not in path.relative_to(std).parts:
                copy(path, DEST / "_internal" / path.relative_to(std))
    shared_assets(DEST)
    for path in (ROOT / "src").iterdir():
        if path.suffix in {".py", ".svg", ".qss"} or path.name == "geometry_channels.txt":
            copy(path, DEST / "src" / path.name)
    copy_area(DEST)
    copy(UPSTREAM / "LICENSE", DEST / "vendor/google-gnm/LICENSE")
    copy_public_files(DEST)
    for path in (UPSTREAM / "gnm").rglob("*.py"):
        if runtime_module(path.relative_to(UPSTREAM).as_posix()) and not path.name.endswith("_test.py"):
            copy(path, DEST / path.relative_to(ROOT))
    samples = UPSTREAM / "gnm/prediction/fitter/sample_data"
    for index in range(1, 5):
        clip = samples / "video" / f"set_{index:02d}" / "clip_01.mp4"
        copy(clip, DEST / clip.relative_to(ROOT))
    copy(samples / "README.md", DEST / samples.relative_to(ROOT) / "README.md")
    print("Built", DEST, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Create the public Windows ZIP by default.")
    parser.add_argument("--local-only", action="store_true",
                        help="Use dist/_shared for local testing only. Never publish this folder.")
    if parser.parse_args().local_only:
        package()
        (DEST / "LOCAL-ONLY.txt").write_text(
            "Local test build. Keep the sibling _shared folder. Do not redistribute.\n",
            encoding="utf8",
        )
    else:
        from package_windows import build
        build()
