"""Build the seven local Windows wheels. Other pins stay byte-for-byte upstream."""
import base64
import csv
from hashlib import sha256
import io
import os
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
QT = {"QtCore.pyd", "QtGui.pyd", "QtSvg.pyd", "QtWidgets.pyd",
      "Qt6Core.dll", "Qt6Gui.dll", "Qt6Svg.dll", "Qt6Widgets.dll", "pyside6.abi3.dll",
      "__init__.py", "_config.py", "_git_pyside_version.py",
      "plugins/platforms/qwindows.dll", "plugins/platforms/qoffscreen.dll",
      "plugins/iconengines/qsvgicon.dll", "plugins/imageformats/qsvg.dll",
      "plugins/imageformats/qico.dll", "plugins/imageformats/qjpeg.dll",
      "plugins/styles/qmodernwindowsstyle.dll"}
FF = {"avcodec-63.dll", "avdevice-63.dll", "avfilter-12.dll", "avformat-63.dll",
      "avutil-61.dll", "swresample-7.dll", "swscale-10.dll"}


PYTHON_UPSTREAM = "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"
PRIVATE_CRT = "msvcp140-a4c2229bdc2a2a630acdc095b4d86008.dll"
SYSTEM_CRT = {
    "cv2_enumerate_cameras": {"cv2_enumerate_cameras/_windows_backend.pyd"},
    "ml_dtypes": {"ml_dtypes/_ml_dtypes_ext.cp312-win_amd64.pyd"},
    "numpy": {"numpy/fft/_pocketfft_umath.cp312-win_amd64.pyd",
              "numpy/_core/_multiarray_umath.cp312-win_amd64.pyd"},
}


def system_import(data):
    """Restore the standard VC import in the unsigned PyPI extension, never a Microsoft file."""
    import pefile

    old = PRIVATE_CRT.encode() + b"\0"
    with pefile.PE(data=data, fast_load=True) as pe:
        if pe.OPTIONAL_HEADER.DATA_DIRECTORY[4].Size or pe.FILE_HEADER.Machine != 0x8664:
            raise ValueError("Unexpected signed or non-x64 extension")
        pe.parse_data_directories(directories=[1])
        matches = [d for d in pe.DIRECTORY_ENTRY_IMPORT if d.dll == old[:-1]]
        if len(matches) != 1 or data.count(old) != 1:
            raise ValueError("Unexpected MSVC import")
        off = pe.get_offset_from_rva(matches[0].struct.Name)
        if data[off:off + len(old)] != old:
            raise ValueError("Incorrect import location")
        return data[:off] + b"msvcp140.dll".ljust(len(old), b"\0") + data[off + len(old):]


def python_bundle(cache):
    from tools.offline import obtain

    source = obtain(cache, PYTHON_UPSTREAM,
                    "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip")
    target = io.BytesIO()
    with ZipFile(source) as z, ZipFile(target, "w") as out:
        omit = {"vcruntime140.dll", "vcruntime140_1.dll"}
        if not omit.issubset(z.namelist()):
            raise ValueError("Unexpected embedded Python layout")
        for name in z.namelist():
            if name not in omit:
                out.writestr(ZipInfo(name), z.read(name), compress_type=ZIP_DEFLATED)
    data = target.getvalue()
    pin = sha256(data).hexdigest()
    (cache / pin).write_bytes(data)
    return pin


def keep(package, path):
    if path.endswith(("/", "/RECORD", "/RECORD.jws", "/RECORD.p7s")):
        return False
    if ".dist-info/" in path:
        return not path.endswith("entry_points.txt") or package == "av"
    if package == "pyside6_essentials":
        return path.startswith("PySide6/") and (path[8:] in QT or (
            path.startswith("PySide6/support/") and path.endswith(".py")))
    if package == "shiboken6":
        return path.startswith("shiboken6/") and (
            path.endswith(".py") or path in {"shiboken6/Shiboken.pyd", "shiboken6/shiboken6.abi3.dll"})
    if package == "opencv_python":
        return "opencv_videoio_ffmpeg" not in path.lower()
    return True


def bake(package, source, build):
    with ZipFile(source) as archive:
        contents = {n: archive.read(n) for n in archive.namelist() if keep(package, n)}
    if package in SYSTEM_CRT:
        contents.pop(package + ".libs/" + PRIVATE_CRT)
        for n in SYSTEM_CRT[package]:
            contents[n] = system_import(contents[n])
        if any(PRIVATE_CRT.encode() in v for v in contents.values()):
            raise ValueError("Stale private VC import: " + package)
    if package == "av":
        if any(n.endswith(".dll") for n in contents):
            raise ValueError("Use a clean local PyAV wheel without vendor DLLs")
        config = (build / "ffmpeg-9.1/config.h").read_text()
        for option in ("GPL", "NONFREE", "VERSION3", "LIBX264", "LIBX265"):
            if f"#define CONFIG_{option} 0\n" not in config:
                raise ValueError("Unexpected FFmpeg build flag: " + option)
        for name in FF:
            contents["av/" + name] = (build / "sdk/bin" / name).read_bytes()
    if package == "pyside6_essentials" and not all("PySide6/" + n in contents for n in QT):
        raise ValueError("Required Qt modules missing")
    record = next(n[:-len("WHEEL")] + "RECORD" for n in contents if n.endswith(".dist-info/WHEEL"))
    contents[record[:-6] + "GNM-CHANGES.txt"] = (
        b"GNM Tracker Windows build 1gnm. VC wheels now import system msvcp140.dll. "
        b"See THIRD_PARTY.en.md and RUNTIME.en.md. "
        b"Qt/Shiboken subset, OpenCV without its FFmpeg plugin, PyAV built against local FFmpeg.\n")
    rows = io.StringIO(newline="")
    writer = csv.writer(rows)
    for n, data in sorted(contents.items()):
        digest = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
        writer.writerow([n, "sha256=" + digest, len(data)])
    writer.writerow([record, "", ""])
    contents[record] = rows.getvalue().encode()
    output = io.BytesIO()
    with ZipFile(output, "w") as wheel:
        for path, data in sorted(contents.items()):
            wheel.writestr(ZipInfo(path), data, compress_type=ZIP_DEFLATED)
    return output.getvalue()


def main(build):
    from tools.offline import obtain
    cache = Path(os.environ.get("GNM_BUILD_CACHE", ROOT / "build/offline-cache"))
    cache.mkdir(parents=True, exist_ok=True)
    print("Embedded Python without VC runtime:", python_bundle(cache))
    lines = []
    for line in (ROOT / "packaging/upstream.lock").read_text(encoding="ascii").splitlines():
        digest, url = line.split()
        name = url.rsplit("/", 1)[1]
        package = name.split("-")[0].lower()
        if package in SYSTEM_CRT or package in {"av", "opencv_python", "pyside6_essentials", "shiboken6"}:
            source = (build / "av-19.1.0/dist" / name if package == "av"
                      else obtain(cache, digest, url))
            data = bake(package, source, build)
            pin = sha256(data).hexdigest()
            (cache / pin).write_bytes(data)
            parts = name.split("-")
            parts.insert(2, "1gnm")
            line = pin + " bundle:///" + "-".join(parts)
            print(line, len(data))
        lines.append(line)
    (ROOT / "packaging/windows.lock").write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main(Path(sys.argv[1]).resolve())
