"""Produce source companion for the standard Windows build from reviewed archives."""
import hashlib
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
import tempfile
from tools import package

ROOT = Path(__file__).resolve().parents[1]
NAME = f"GNMTracker-{package.VERSION}-ThirdParty-Sources.zip"


def build(src):
    files = {p.name: p for p in (ROOT / "packaging/source").iterdir()
             if p.name in {"README.md", "build.cmd", "build.sh", "bind.cmd", "install.sh"}}
    for path in ("LICENSE", "NOTICE", "THIRD_PARTY.md", "THIRD_PARTY.en.md", "RUNTIME.md", "RUNTIME.en.md",
                 "tools/prepare_runtime.py", "tools/offline.py", "tools/download.py", "packaging/upstream.lock"):
        files[path] = ROOT / path
    files["RELEASE-WINDOWS.lock"] = ROOT / "packaging/windows.lock"
    for name in ("Components", "GPL-3.0", "LGPL-3.0", "LGPL-2.1", "Qt-ThirdParty", "DirectML",
                 "DirectML-Notices", "libspatialindex", "GNM", "YuNet"):
        files["licenses/" + name + ".txt"] = ROOT / "licenses" / (name + ".txt")
    for line in (ROOT / "packaging/sources.lock").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        if Path(name).name != name or not name.endswith((".tar.gz", ".tar.xz")):
            raise ValueError(name)
        file = src / name
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError("Source changed: " + name)
        files["src/" + name] = file
    if sum(n.startswith("src/") for n in files) != 8:
        raise ValueError("Incomplete sources")
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dist) as temp:
        output = Path(temp) / NAME
        hashes = []
        with ZipFile(output, "w") as z:
            for name, path in sorted(files.items()):
                data = path.read_bytes()
                hashes.append(hashlib.sha256(data).hexdigest() + "  " + name)
                z.writestr(name, data, compress_type=ZIP_STORED if name.startswith("src/") else ZIP_DEFLATED)
            z.writestr("SHA256SUMS", "\n".join(hashes) + "\n")
        with ZipFile(output) as z:
            if z.testzip() is not None:
                raise ValueError("Broken source archive")
        output.replace(dist / NAME)
    digest = hashlib.sha256((dist / NAME).read_bytes()).hexdigest()
    (dist / (NAME + ".sha256")).write_text(digest + "  " + NAME + "\n", encoding="ascii")
    print(NAME, len(files), digest)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
