"""Build the optional x64 CPU resizer from a Visual Studio developer prompt."""

import ctypes
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    compiler = shutil.which("cl.exe")
    if not compiler:
        raise RuntimeError(
            "Run from the x64 Native Tools Command Prompt for Visual Studio."
        )
    dest = ROOT / "build/area"
    dest.mkdir(parents=True, exist_ok=True)
    dll = dest / "gnm_area.dll"
    subprocess.run(
        [
            compiler,
            "/nologo",
            "/O2",
            "/fp:precise",
            "/EHsc",
            "/MT",
            "/LD",
            "/std:c++17",
            str(ROOT / "native/area.cpp"),
            "/link",
            "/MACHINE:X64",
            "/OUT:gnm_area.dll",
        ],
        check=True,
        cwd=dest,
    )
    if not getattr(ctypes.CDLL(str(dll)), "gnm_resize_bgr_v1", None):
        raise RuntimeError("Missing x64 resize entry point")
    shutil.copy2(dll, ROOT / "native/gnm_area.dll")


if __name__ == "__main__":
    build()
