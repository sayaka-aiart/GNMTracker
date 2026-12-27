"""Source and packaging checks that can run without the GPU or downloaded models."""

import hashlib
import json
import os
import re
import runpy
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

from src.paths import local_assets
from tools import download, package, package_windows
from tools.vts_profile import _source_name


def local_links(doc):
    for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf8")):
        if not link.startswith(("https://", "#")):
            yield (doc.parent / link.split("#")[0]).resolve()


def test_documentation_links():
    root = Path(__file__).resolve().parents[1]
    for doc in [root / "RUNTIME.md", *root.glob("README*.md"), root / "THIRD_PARTY.md", *root.glob("docs/*.md")]:
        if doc.name.endswith(".local.md"):
            continue
        for target in local_links(doc):
            assert target.is_relative_to(root) and target.is_file(), (doc, target)


def test_bundle_includes_license_texts(tmp_path):
    package.copy_public_files(tmp_path)
    for name in ["LICENSE", "NOTICE", "THIRD_PARTY.md", "licenses/GNM.txt", "licenses/YuNet.txt",
                 "RUNTIME.md", "licenses/LGPL-3.0.txt", "licenses/GPL-3.0.txt"]:
        assert (tmp_path / name).read_bytes() == (package.ROOT / name).read_bytes()


def test_public_readme_links_are_in_the_package():
    files = set(package_windows.FILES)
    for name in ("README.md", "README.en.md", "docs/tracking.png"):
        assert name in files
    for name in files:
        if not name.endswith(".md"):
            continue
        for target in local_links(package.ROOT / name):
            assert target.relative_to(package.ROOT).as_posix() in files, (name, target)


def test_release_names_and_launcher_version_match_the_windows_build():
    from tools import build_installer

    version = package.VERSION
    setup = runpy.run_path(str(package.ROOT / "packaging/setup_runtime.py"))
    assert setup["VERSION"] == version
    launcher = (package.ROOT / "packaging/Launcher.cs").read_text(encoding="utf8")
    windows_version = ".".join((version.split(".") + ["0"] * 4)[:4])
    assert f'AssemblyVersion("{windows_version}")' in launcher
    assert f'Title = "GNM Tracker {version}"' in launcher
    for name in ("README.md", "README.en.md", "使い方.txt", "docs/setup.md", "THIRD_PARTY.md"):
        doc = (package.ROOT / name).read_text(encoding="utf8")
        assert build_installer.OUTPUT in doc, name
        assert package_windows.NAME + ".zip" in doc, name


@pytest.mark.parametrize("filename", [
    "src/model_ui.py", "tools/convert_large.py", "tools/finish_conversion.py",
    "vendor/google-gnm/gnm/prediction/predictors/gmr.py",
])
def test_public_release_rejects_obsolete_components(filename):
    with pytest.raises(ValueError, match="Unexpected model component"):
        package_windows.validate([*package_windows.FILES, filename])


def test_public_release_requires_tongue_tracker():
    with pytest.raises(ValueError, match="src/tongue.py"):
        package_windows.validate(set(package_windows.FILES) - {"src/tongue.py"})


def test_bundle_requires_notice(tmp_path, monkeypatch):
    monkeypatch.setattr(package, "ROOT", tmp_path)
    (tmp_path / "LICENSE").write_text("test")
    with pytest.raises(FileNotFoundError, match="NOTICE"):
        package.copy_public_files(tmp_path / "output")


def test_bundle_ignores_unrelated_models(tmp_path, monkeypatch):
    monkeypatch.setattr(package, "ROOT", tmp_path)
    for key in ("edge", "large", "gmr", "gmr_stream"):
        folder = tmp_path / "models/engines" / key
        folder.mkdir(parents=True)
        (folder / "metadata.json").touch()
        name = "inference_with_camera_to_image" if key.startswith("gmr") else "serving_default"
        (folder / (name + ".engine")).touch()
        (folder / "experiment.engine").touch()
    mapper = tmp_path / "models/mapper"
    mapper.mkdir()
    for name in ("metadata.json", "model.tflite", "checksums.sha256", "settings.json"):
        (mapper / name).touch()
    out = tmp_path / "output"
    package.copy_tracking_files(out)
    assert [p.relative_to(out).as_posix() for p in out.rglob("*.engine")] == ["models/engines/edge/serving_default.engine"]
    assert not list(out.rglob("experiment.engine"))
    assert not list(out.rglob("settings.json"))


def test_profile_source_is_one_folder_name():
    assert _source_name("My Model") == "My Model"
    for name in ("", "..", "X:/Model", "A/B", r"A\B"):
        with pytest.raises(ValueError):
            _source_name(name)


@pytest.mark.parametrize("file", [
    "runtime/PySide6/__init__.py", "nvinfer_10.dll", "tensorrt/plugin/mod.py",
    "QtCore.pyd", "nvonnxparser_10.dll", "qt.whl", "models/engines/gmr/model.engine",
    "Designer.exe", "_internal/python312.zip", "nvidia/cu13/include/cuda.h",
    "models/mapper/metadata.json", "models/yunet.onnx", "model.tflite", "MODEL.ONNX",
    "tracking_head.npz", "_shared/runtime/anything.py", "shared.json",
    "src/hybrid_v4_copy.npz", "src/head-0.npz", "src/landmark383.npz",
    "src/mapper_training.npz", "startup-mapper.npz", "src/bundled_mapper_copy.npz",
    "webcam.csv", "iphone.csv", "test/aligned.csv", "summary.csv", "settings-v048.json",
    "nested/comparison.json", "docs/capture.png", "private.mp4",
    "vendor/google-gnm/gnm/prediction/fitter/sample_data/video/set_05/clip_01.mp4",
])
def test_public_release_rejects_development_runtime(file):
    with pytest.raises(ValueError, match="Unexpected runtime"):
        package_windows.validate([*package_windows.FILES, file])


def test_public_release_requires_lgpl():
    with pytest.raises(ValueError, match="LGPL"):
        package_windows.validate(set(package_windows.FILES) - {"licenses/LGPL-3.0.txt"})


def test_runtime_pins_match_versions_and_sources(tmp_path):
    folder = package.ROOT / "packaging"
    setup = runpy.run_path(str(folder / "setup_runtime.py"))
    lines = (folder / "runtime.txt").read_text(encoding="ascii").splitlines()
    source_pins = (package.ROOT / "requirements-lock.txt").read_text().splitlines()
    for req, (_, url) in zip(lines, setup["pins"](folder / "windows.lock"), strict=True):
        assert req in source_pins
        name, version = req.split("==")
        assert url.rsplit("/", 1)[1].lower().startswith(name.replace("-", "_") + "-" + version)
    for url in ("http://files.pythonhosted.org/test.whl", "https://example.org/test.whl"):
        lock = tmp_path / "windows.lock"
        lock.write_text("a" * 64 + " " + url)
        with pytest.raises(ValueError):
            list(setup["pins"](lock))


def test_modified_download_is_not_installed(tmp_path, monkeypatch):
    setup = runpy.run_path(str(package.ROOT / "packaging/setup_runtime.py"))
    fetch = setup["fetch"]
    monkeypatch.setitem(fetch.__globals__, "RUNTIME", tmp_path)
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    def substitute(command, check):
        Path(command[-1]).write_bytes(b"unexpected contents")
    monkeypatch.setattr(setup["subprocess"], "run", substitute)
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(hashlib.sha256(b"wanted").hexdigest(), "https://files.pythonhosted.org/test.whl")
    assert not (tmp_path / "downloads/test.whl").exists()


def test_local_versions_share_and_repair_snapshots(tmp_path):
    source = tmp_path / "input"
    source.write_bytes(b"initial")
    dist = tmp_path / "配布"
    library = {Path("module.py"): source}
    runtime = package.publish_assets(dist, "runtime", library)
    models = package.publish_assets(dist, "models", {Path("data"): source})
    versions = [dist / name for name in ("A", "B")]
    for root in versions:
        root.mkdir()
        (root / "shared.json").write_text(json.dumps({"runtime": runtime, "models": models}))
    folder, model_folder = local_assets(versions[0])
    assert local_assets(versions[1]) == (folder, model_folder)
    assert not (versions[0] / "models").exists()
    original = folder / "module.py"
    stamp = original.stat().st_mtime_ns
    assert package.publish_assets(dist, "runtime", library) == runtime
    assert original.stat().st_mtime_ns == stamp
    original.write_bytes(b"altered")
    assert package.publish_assets(dist, "runtime", library) == runtime
    assert original.read_bytes() == b"initial"
    source.write_bytes(b"updated")
    assert package.publish_assets(dist, "runtime", library) != runtime
    assert original.read_bytes() == (model_folder / "data").read_bytes() == b"initial"
    (versions[1] / "shared.json").write_text(json.dumps({"runtime": "../data"}))
    with pytest.raises(ValueError, match="asset ID"):
        local_assets(versions[1])
    (folder / ".complete").unlink()
    with pytest.raises(FileNotFoundError):
        local_assets(versions[0])


def test_installer_only_resolves_the_pinned_models(tmp_path):
    lock = package.ROOT / "packaging/models.lock"
    entries = download.pinned_models(lock, tmp_path)
    assert len(entries) == 6
    for checksum, url, path in entries.values():
        assert len(checksum) == 64
        assert url.startswith(("https://huggingface.co/google/", "https://media.githubusercontent.com/media/opencv/"))
        assert path.resolve().is_relative_to(tmp_path)
    modified = tmp_path / "bad.lock"
    for value in ("", "f" * 64 + " ../foo", lock.read_text() * 2):
        modified.write_text(value)
        with pytest.raises(ValueError):
            download.pinned_models(modified, tmp_path)


def test_model_verification_is_atomic_and_skips_valid_downloads(tmp_path, monkeypatch):
    checksum = hashlib.sha256(b"correct").hexdigest()
    target = tmp_path / "日本語" / "model.tflite"
    target.parent.mkdir()
    target.write_bytes(b"old")
    calls = []

    def fetch(command, check):
        assert check
        calls.append(command)
        Path(command[-1]).write_bytes(b"bad" if len(calls) == 1 else b"correct")

    monkeypatch.setenv("SystemRoot", str(tmp_path))
    monkeypatch.setattr(download.subprocess, "run", fetch)
    with pytest.raises(ValueError, match="SHA-256"):
        download.verified_model(checksum, "https://example.org/model", target)
    assert target.read_bytes() == b"old"
    assert not target.with_suffix(".tflite.part").exists()
    for _ in range(2):
        download.verified_model(checksum, "https://example.org/model", target)
    assert len(calls) == 2
    assert target.read_bytes() == b"correct"


def test_public_cache_requires_compatible_gpu_and_complete_models(tmp_path):
    setup = runpy.run_path(str(package.ROOT / "packaging/setup_runtime.py"))
    lock = tmp_path / "models.lock"
    lock.write_bytes(b"first\r\n")
    key = setup["model_key"]
    version = key(b"test GPU", "runtime-a", [lock])
    lock.write_bytes(b"first\n")
    assert version == key(b"test GPU", "runtime-a", [lock])
    assert version != key(b"other GPU", "runtime-a", [lock])
    assert version != key(b"test GPU", "runtime-b", [lock])
    lock.write_bytes(b"updated")
    assert version != key(b"test GPU", "runtime-a", [lock])
    from src.model_sets import REQUIRED
    for name in REQUIRED:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"payload")
    assert not setup["complete"](tmp_path)
    (tmp_path / ".complete").write_text(json.dumps(setup["inventory"](tmp_path)))
    assert setup["complete"](tmp_path)
    path.write_bytes(b"short")
    assert not setup["complete"](tmp_path)
    path.unlink()
    assert not setup["complete"](tmp_path)


def test_converter_is_separate_from_the_tracking_runtime():
    folder = package.ROOT / "packaging"
    setup = runpy.run_path(str(folder / "setup_runtime.py"))
    entries = list(setup["pins"](folder / "converter.lock"))
    runtime = (folder / "runtime.txt").read_text().splitlines()
    locked = (package.ROOT / "requirements-lock.txt").read_text().splitlines()
    for _, url in entries:
        filename = url.split("/")[-1].lower()
        req = next(v for v in locked if filename.startswith(v.replace("-", "_").replace("==", "-") + "-"))
        assert req not in runtime
    assert any("/tensorflow-" in url for _, url in entries)


def test_setup_extracts_and_removes_long_converter_paths(tmp_path, monkeypatch):
    setup = runpy.run_path(str(package.ROOT / "packaging/setup_runtime.py"))
    io_path = setup["file_io_path"]
    runtime = tmp_path / "shared/runtime/test"
    converter = runtime / "converter"
    models = tmp_path / "shared/models/test"
    header = "tensorflow/include/" + "external/very_long_directory/" * 10 + "header.h"
    wheel = tmp_path / "converter.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr(header, b"header")
        archive.writestr("tool.data/platlib/" + header + ".txt", b"platlib")
    target = converter / "packages"
    assert len(str(target / header)) > 260
    setup["install"](wheel, target)
    assert (io_path(target) / header).read_bytes() == b"header"
    assert (io_path(target) / (header + ".txt")).read_bytes() == b"platlib"
    assert io_path(io_path(target)) == io_path(target)
    (runtime / "keep").touch()
    cleanup = setup["cleanup"]
    monkeypatch.setitem(cleanup.__globals__, "RUNTIME", runtime)
    cleanup(models, converter)
    assert not converter.exists()
    assert (runtime / "keep").is_file()


@pytest.mark.skipif(os.name != "nt", reason="Windows extended path syntax")
def test_extended_paths_support_local_and_unc_destinations():
    setup = runpy.run_path(str(package.ROOT / "packaging/setup_runtime.py"))
    io_path = setup["file_io_path"]
    assert io_path(Path(r"C:\temp\test\..\app")) == Path(r"\\?\C:\temp\app")
    assert io_path(Path(r"\\server\share\app")) == Path(r"\\?\UNC\server\share\app")
    assert io_path(Path(r"\\?\UNC\server\share\app")) == Path(r"\\?\UNC\server\share\app")


@pytest.mark.skipif(os.name != "nt", reason="Windows .NET launcher")
def test_visual_cpp_check_requires_all_x64_dlls(tmp_path):
    # Exercise only the file check in a scratch directory, without network or elevation.
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    if not compiler.is_file():
        pytest.skip("The Windows launcher compiler is unavailable")
    probe = tmp_path / "Probe.cs"
    probe.write_text("""
using System.IO;
class Probe {
    static int Main() {
        string[] names = { "msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll",
                           "vcruntime140_1.dll", "vcruntime140_threads.dll" };
        if (Launcher.HasVisualCpp(".")) return 1;
        foreach (var name in names) File.WriteAllText(name, "");
        if (!Launcher.HasVisualCpp(".")) return 2;
        foreach (var name in names) {
            File.Delete(name);
            if (Launcher.HasVisualCpp(".")) return 3;
            File.WriteAllText(name, "");
        }
        return 0;
    }
}
""", encoding="ascii")
    subprocess.run([
        str(compiler), "/nologo", "/platform:x64", "/codepage:65001", "/main:Probe",
        *package_windows.SETUP_REFERENCES, "/out:Probe.exe", str(probe),
        *(str(package.ROOT / source) for source in package_windows.SETUP_SOURCES),
    ], cwd=tmp_path, check=True)
    subprocess.run([str(tmp_path / "Probe.exe")], cwd=tmp_path, check=True)


def test_builder_cleanup_and_rebuild_do_not_touch_runtime_or_user_files(tmp_path, monkeypatch):
    setup = runpy.run_path(str(package.ROOT / "packaging/setup_runtime.py"))
    lock = tmp_path / "test.lock"
    files = tmp_path / "packages/tensorrt_libs"
    files.mkdir(parents=True)
    expected = files / "nvinfer_builder_resource_sm89_10.dll"
    modified = files / "nvinfer_builder_resource_ptx_10.dll"
    inference = files / "nvinfer_10.dll"
    expected.write_bytes(b"original")
    modified.write_bytes(b"custom")
    inference.write_bytes(b"keep")
    lock.write_text("".join(f"{setup['digest'](expected)} {p.name}\n" for p in (expected, modified)))
    setup["remove_builders"](tmp_path, lock)
    assert not expected.exists() and modified.exists() and inference.exists()
    wheel = tmp_path / "pinned.whl"
    with ZipFile(wheel, "w") as archive:
        for path in (expected, modified, inference):
            archive.writestr("tensorrt_libs/" + path.name, b"original")
    restore = setup["restore_builders"]
    monkeypatch.setitem(restore.__globals__, "RUNTIME", tmp_path)
    monkeypatch.setitem(restore.__globals__, "BUILDER_LOCK", lock)
    monkeypatch.setitem(restore.__globals__, "fetch", lambda *_: wheel)
    restore()
    assert expected.read_bytes() == b"original"
    assert modified.read_bytes() == b"custom" and inference.read_bytes() == b"keep"
    assert not wheel.exists()
    restore()  # All present, no second download.
    lock.write_text("a" * 64 + " ../nvinfer_10.dll")
    with pytest.raises(ValueError, match="builder filename"):
        setup["remove_builders"](tmp_path, lock)
