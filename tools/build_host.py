"""Build a windowed Python host, without freezing editable source or third party modules."""

import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.app import create_app
from src.widgets import logo

if __name__ == "__main__":
    app = create_app()
    ico = root / "tools/app.ico"
    assert logo(128).save(str(ico), "ICO")
    args = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onedir",
        "--windowed",
        "--name",
        "GNMTracker",
        "--distpath",
        "build/host",
        "--workpath",
        "build/work",
        "--specpath",
        "build",
        "--icon",
        str(ico),
        "--version-file",
        str(root / "tools/windows-version.txt"),
        "--noupx",
        "--log-level",
        "WARN",
    ]
    for name in sorted(sys.stdlib_module_names):
        if name.startswith("_") or name in (
            "nis",
            "ossaudiodev",
            "spwd",
            "syslog",
            "this",
            "antigravity",
            "idlelib",
            "turtle",
            "turtledemo",
            "tkinter",
            "ensurepip",
            "venv",
            "test",
            "lib2to3",
            "distutils",
            "site",
            "pydoc_data",
        ):
            continue
        args += ["--hidden-import", name]
    args += [
        "--hidden-import",
        "_ctypes",
        "--hidden-import",
        "_socket",
        "--hidden-import",
        "_ssl",
        "--hidden-import",
        "_decimal",
        "--hidden-import",
        "_overlapped",
        "--hidden-import",
        "_queue",
        "--hidden-import",
        "_multiprocessing",
        "--hidden-import",
        "_lzma",
        "--hidden-import",
        "_uuid",
        "--hidden-import",
        "_asyncio",
        "--hidden-import",
        "_bz2",
        "--hidden-import",
        "_elementtree",
        "--hidden-import",
        "_hashlib",
        "--hidden-import",
        "_winapi",
        "--hidden-import",
        "_sqlite3",
        "--hidden-import",
        "_wmi",
        "--exclude-module",
        "tensorflow",
        "--exclude-module",
        "IPython",
        "--exclude-module",
        "numpy",
        "--exclude-module",
        "setuptools",
        "--exclude-module",
        "pytest",
        str(root / "desktop.py"),
    ]
    subprocess.run(args, cwd=root, check=True)
