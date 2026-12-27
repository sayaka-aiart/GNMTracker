"""Installer input validation and native-model path regressions."""
import importlib.util
import os
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from desktop import check_prior_reuse
from src import bundled_mapper
from tools import build_installer, package_windows


def archive(tmp_path, extra=(), mapper=None):
    path = tmp_path / "source.zip"
    with ZipFile(path, "w") as z:
        for name in (*package_windows.FILES, *extra):
            data = name
            if name == bundled_mapper.FILE:
                data = bundled_mapper.PATH.read_bytes() if mapper is None else mapper
            z.writestr(package_windows.NAME + "/" + name, data)
    path.with_suffix(".zip.sha256").write_text(build_installer.sha256(path))
    return path


def test_installer_payload(tmp_path):
    target = tmp_path / "配布 テスト"
    files = build_installer.extract(archive(tmp_path), target)
    assert (target / "GNMTracker.exe").is_file()
    assert "licenses/LGPL-3.0.txt" in files
    assert not (target / "runtime").exists()


@pytest.mark.parametrize("language, suffix", [("ja", ""), ("en", ".en")])
def test_localized_terms_include_original_notices(language, suffix):
    root = build_installer.ROOT
    terms = package_windows.setup_terms(root, language)
    assert package_windows.SETUP_TERMS[language] in package_windows.FILES
    for doc in (f"RUNTIME{suffix}.md", f"THIRD_PARTY{suffix}.md"):
        assert doc in package_windows.FILES
        assert (root / doc).read_text(encoding="utf8").splitlines()[0].lstrip("# ") in terms
    assert "https://www.qt.io/" in terms
    for name in ("NOTICE", "LICENSE",
                 "licenses/GNM.txt", "licenses/YuNet.txt", "licenses/LGPL-3.0.txt", "licenses/GPL-3.0.txt"):
        assert name in package_windows.FILES
        assert (root / name).read_text(encoding="utf8") in terms
    if language == "en":
        assert "Start setup" in terms and "View terms" in terms
        assert not re.search("[ぁ-んァ-ヶ一-龠]", terms)
    else:
        assert "セットアップ開始" in terms and "利用条件を読む" in terms


def test_wizard_has_both_translations_for_every_message():
    script = (build_installer.ROOT / "packaging/windows.iss").read_text(encoding="utf-8-sig")
    assert "ShowLanguageDialog=yes" in script
    # Language-specific font settings are not message keys.
    messages = script.split("[Messages]", 1)[1].split("[Tasks]", 1)[0]
    ja = dict(re.findall(r"^japanese\.(\w+)=(.+)$", messages, re.M))
    en = dict(re.findall(r"^english\.(\w+)=(.+)$", messages, re.M))
    assert ja.keys() == en.keys()
    used = set(re.findall(r"CustomMessage\('(\w+)'\)|\{cm:(\w+)\}", script))
    assert {a or b for a, b in used} == en.keys() - {
        "WelcomeLabel1", "WelcomeLabel2", "LicenseLabel3", "FinishedLabel", "FinishedLabelNoIcons"}
    for key, text in en.items():
        assert not re.search("[ぁ-んァ-ヶ一-龠]", text)
        assert sorted(re.findall(r"%\d", text)) == sorted(re.findall(r"%\d", ja[key]))


@pytest.mark.skipif(os.name != "nt", reason="Windows Forms launcher")
def test_zip_prompt_changes_language_before_any_download(tmp_path):
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    if not compiler.is_file():
        pytest.skip("The Windows launcher compiler is unavailable")
    probe = tmp_path / "CheckSetup.cs"
    probe.write_text(r"""
using System;
using System.IO;
using System.Linq;
using System.Windows.Forms;
class CheckSetup {
    [STAThread] static void Main() {
        using (var form = new FirstRun(Launcher.Title)) {
            var selector = (ComboBox)form.Controls["language"];
            foreach (var english in new[] {true, false, true}) {
                selector.SelectedIndex = english ? 1 : 0;
                var labels = form.Controls.OfType<Button>().Select(c => c.Text).ToArray();
                var expected = english ? new[] {"View terms", "Start setup", "Cancel"}
                                       : new[] {"利用条件を読む", "セットアップ開始", "キャンセル"};
                if (!labels.SequenceEqual(expected) || Launcher.English != english)
                    throw new Exception("Untranslated setup action");
                foreach (var stage in new[] {"VCRUNTIME", "PYTHON", "PKG [2/41] example.whl",
                    "TRANSFER 54", "MODEL [2/10] head", "CONVERTER [1/3] test", "GPU 1",
                    "REUSE models", "TEST", "DONE"}) {
                    string status = FirstRun.Stage(stage);
                    if (String.IsNullOrEmpty(status) || status.Any(c => c > 127) == english)
                        throw new Exception("Incorrect stage translation " + stage);
                }
            }
            if (form.CancelButton == null || form.AcceptButton != null || Directory.Exists("runtime"))
                throw new Exception("Language change must not start setup");
        }
    }
}
""", encoding="utf8")
    subprocess.run([
        str(compiler), "/nologo", "/platform:x64", "/codepage:65001", "/main:CheckSetup",
        *package_windows.SETUP_REFERENCES, "/out:CheckSetup.exe", str(probe),
        *(str(build_installer.ROOT / name) for name in package_windows.SETUP_SOURCES),
    ], cwd=tmp_path, check=True)
    subprocess.run([str(tmp_path / "CheckSetup.exe")], cwd=tmp_path, check=True, timeout=30)


def test_installer_rejects_other_data_in_place_of_bundled_mapper(tmp_path):
    target = tmp_path / "target"
    with pytest.raises(ValueError, match="同梱Mapper"):
        build_installer.extract(archive(tmp_path, mapper=b"private data"), target)
    assert not target.exists()


@pytest.mark.parametrize("bad", [
    "../escape", "/absolute", "dir/./file", "file:stream", "launcher.dll",
    "runtime/cuda.py", "gnmtracker.EXE", "nvinfer_10.dll", "models/engines/test.engine",
])
def test_installer_rejects_unexpected_file_before_extracting(tmp_path, bad):
    target = tmp_path / "target"
    with pytest.raises(ValueError):
        build_installer.extract(archive(tmp_path, [bad]), target)
    assert not target.exists()


def test_installer_checksum_required(tmp_path):
    path = archive(tmp_path)
    with path.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        build_installer.extract(path, tmp_path / "target")


def test_onnx_builder_passes_relative_path(tmp_path, monkeypatch):
    root = tmp_path / "日本語のユーザー GNM"
    monkeypatch.syspath_prepend(str(build_installer.ROOT / "tools"))
    spec = importlib.util.spec_from_file_location("installer_build", build_installer.ROOT / "tools/build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    monkeypatch.setattr(build, "PROJECT", root)
    monkeypatch.setattr(build, "ROOT", root / "models")
    monkeypatch.setattr(build, "WORK", root / "models/conversion")
    build.WORK.mkdir(parents=True)
    (build.WORK / "edge-fp16.onnx").touch()
    src = build.ROOT / build.SPECS["edge"][-1]
    src.mkdir(parents=True)
    (src / "metadata.json").write_text("{}")

    def fake_run(tool, model, output, *args):
        assert tool == "build_engine"
        assert not model.is_absolute() and str(model).isascii()
        assert (root / model).exists()
        output.write_bytes(b"engine")

    monkeypatch.setattr(build, "run", fake_run)
    build.compile_model("edge", False)
    assert (build.ROOT / "engines/edge/serving_default.engine").read_bytes() == b"engine"


def test_tracker_uses_models_from_japanese_folder(tmp_path, monkeypatch):
    from src import tracker

    dest = tmp_path / "確認用 GNM"
    for filename in ["mapper/model.tflite", "mapper/metadata.json", "yunet.onnx"]:
        path = dest / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tracker.MODELS / filename, path)
    monkeypatch.setattr(tracker, "MODELS", dest)
    assert tracker.Mapper().net is not None
    assert tracker.load_detector() is not None


@pytest.mark.parametrize("mode,refreshes,expected", [
    ("edge", "1100100", True),
    ("compact", "1001001", True),
    ("fast", "1110100", True),
    ("full", "1111111", False),
    ("large", "1111111", False),
    ("edge", "1111111", None),
    ("compact", "1000100", None),
    ("large", "1011111", None),
    ("fast", "0111111", None),
])
def test_install_smoke_checks_reuse_over_a_sequence(mode, refreshes, expected):
    frames = iter(refreshes)
    tracker = SimpleNamespace(reset=lambda: None,
                              process=lambda image, stamp: SimpleNamespace(refreshed=next(frames) == "1"))
    if expected is None:
        with pytest.raises(RuntimeError):
            check_prior_reuse(tracker, None, mode)
    else:
        assert check_prior_reuse(tracker, None, mode) is expected
