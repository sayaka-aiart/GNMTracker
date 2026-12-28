"""Guard the Hybrid installer/ZIP boundary without installing anything."""
import hashlib
import runpy
from pathlib import Path
from zipfile import ZipFile

import pytest

from tools import offline, package_windows


@pytest.fixture
def setup(tmp_path, monkeypatch):
    ns = runpy.run_path(str(offline.ROOT / "packaging/setup_runtime.py"))
    env = ns["dependencies"].__globals__
    monkeypatch.setitem(env, "PAYLOAD", tmp_path)
    monkeypatch.setattr(env["subprocess"], "run", lambda *a, **kw: pytest.fail("unexpected subprocess"))
    return env


def test_archive_requires_exact_payload(tmp_path, monkeypatch):
    manifest = {"payload/a.whl": hashlib.sha256(b'a').hexdigest()}
    monkeypatch.setattr(offline, "manifest", lambda: manifest)
    for name, value, message in [
        ("payload/dummy.whl", b'a', "Incomplete"), ("payload/a.whl", b'b', "SHA-256")
    ]:
        with ZipFile(tmp_path / "offline.zip", "w") as z:
            z.writestr("root/" + name, value)
        with ZipFile(tmp_path / "offline.zip") as z, pytest.raises(ValueError, match=message):
            offline.check_archive(z, "root/")


def test_offline_inventory():
    names = set(offline.manifest())
    assert len(names) == 45
    assert sum(n.endswith(".whl") for n in names) == 39
    assert "payload/head/tracking_head.npz" in names
    assert not any("nvidia" in n.lower() or "tensorrt" in n.lower() for n in names)
    package_windows.validate(set(package_windows.FILES) | names)
    with pytest.raises(ValueError):
        package_windows.validate(set(package_windows.FILES) | names | {"payload/debug.whl"})


def test_wheels_are_checked_reusable_and_never_fetched(setup, tmp_path, monkeypatch):
    lock = tmp_path / "windows.lock"
    monkeypatch.setitem(setup, "LOCK", lock)
    wheel = tmp_path / "sample.whl"
    with ZipFile(wheel, "w") as f:
        f.writestr("sample.py", b"sample")
    sha = setup["digest"](wheel)
    lock.write_text(sha + " https://files.pythonhosted.org/sample.whl\n", encoding="ascii")
    for profile in ("one", "two"):
        setup["dependencies"](lock, tmp_path / profile)
        assert (tmp_path / profile / "packages/sample.py").read_bytes() == b"sample"
        assert wheel.is_file()
    wheel.write_bytes(b"changed")
    with pytest.raises(ValueError, match="corrupt"):
        setup["dependencies"](lock, tmp_path / "three")
    assert not (tmp_path / "three/installed" / sha).exists()


def test_model_copy_fails_closed_and_preserves_existing_data(setup, tmp_path):
    src = tmp_path / "test"
    target = tmp_path / "cache/test"
    sha = hashlib.sha256(b"valid").hexdigest()
    for data in (None, b"unexpected", b"valid"):
        if data is not None:
            src.write_bytes(data)
        if data == b"valid":
            setup["copy_model"]("test", sha, target)
            assert target.read_bytes() == b"valid"
        else:
            with pytest.raises(ValueError, match="corrupt"):
                setup["copy_model"]("test", sha, target)
            assert not target.exists()
    target.write_bytes(b"old")
    src.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        setup["copy_model"]("test", sha, target)
    assert target.read_bytes() == b"old"


def test_local_wheels_are_only_allowed_in_standard_setup(setup, tmp_path, monkeypatch):
    lock = tmp_path / "windows.lock"
    monkeypatch.setitem(setup, "LOCK", lock)
    for bad in ["bundle:///../other.whl", "bundle://host/a.whl", "bundle:///A.whl?redirect"]:
        lock.write_text("a" * 64 + " " + bad)
        with pytest.raises(ValueError):
            list(setup["pins"](lock))
    lock.write_text("a" * 64 + " bundle:///runtime.whl")
    assert list(setup["pins"](lock)) == [("a" * 64, "bundle:///runtime.whl")]
    other = tmp_path / "legacy.lock"
    other.write_bytes(lock.read_bytes())
    with pytest.raises(ValueError):
        list(setup["pins"](other))


def test_distribution_excludes_unwanted_binaries():
    from tools.prepare_runtime import keep
    packages = [name for name, _, url in offline.inputs() if name.endswith(".whl") and url and url.startswith("bundle:")]
    assert len(packages) == 7 and all("-1gnm-" in name for name in packages)
    for name in ("Qt6Lottie.dll", "Qt6QuickTimeline.dll", "qml/QtQuick/Timeline/a.dll",
                 "designer.exe", "plugins/imageformats/qpdf.dll", "vccorlib140.dll"):
        assert not keep("pyside6_essentials", "PySide6/" + name)
    assert not keep("opencv_python", "cv2/opencv_videoio_ffmpeg510_64.dll")
    assert keep("pyside6_essentials", "PySide6/plugins/platforms/qwindows.dll")
    assert keep("opencv_python", "cv2/cv2.pyd")
    assert not keep("shiboken6", "shiboken6/vccorlib140.dll")


def test_both_setup_languages_explain_runtime_and_source():
    for language in ("ja", "en"):
        terms = package_windows.setup_terms(offline.ROOT, language)
        for text in ("ThirdParty-Sources.zip", "ACCEPTGNMTERMS", "licenses/DirectML.txt",
                     "licenses/LGPL-2.1.txt", "FFmpeg 9.1"):
            assert text in terms


@pytest.mark.parametrize("path", [
    "payload/crt/vcruntime140_1.dll", "NumPy.libs/msvcp140-0123456789abcdef.dll",
    "PySide6/MSVCP140_2.DLL", "shiboken6/vcomp140.dll", "VC_redist.x64.exe",
    "python/vcruntime140.dll", "msvcp140_atomic_wait.dll",
])
def test_runtime_guard_rejects_redistribution(path):
    with pytest.raises(ValueError, match="Unexpected Visual C"):
        offline.check_runtime_members([path])
    offline.check_runtime_members(["onnxruntime/capi/DirectML.dll", "libopenblas.dll"])


def test_filtered_python_and_package_pins():
    local = {name for name, _, link in offline.inputs() if link and link.startswith("bundle:///")}
    assert len(local) == 8 and "python.zip" in local
    for prefix in ("numpy-", "cv2_enumerate_cameras-", "ml_dtypes-"):
        assert any(item.startswith(prefix) for item in local)
    assert not any(key.startswith("payload/crt/") for key in offline.manifest())
