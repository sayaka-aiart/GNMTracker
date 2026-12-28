# GNM Tracker 0.54.3 Windows x64 – corresponding source

このZIPは任意の開発用資料です。通常の利用にはインストーラーまたはWindows版ZIPだけが必要です。ソース一式は実行ファイルと同じ配布ページに無償で掲載し、バイナリ提供中は常に取得できる状態を維持してください。ライブラリの変更・交換は RUNTIME.md を参照してください。

This archive accompanies both Windows downloads. It is not required for installation. Make this archive available at no additional cost alongside the exact binaries. Retain each component’s own license and attribution. The included Apache-2.0 license applies to GNM-specific scripts. The source tarballs retain their upstream terms. SHA256SUMS covers the files in this kit.

## FFmpeg and PyAV

- Upstream [FFmpeg 9.1](https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz) and [PyAV 19.1.0](https://pypi.org/project/av/19.1.0/#files) sources are unmodified. The configuration, build commands and wheel assembly are included. No FFmpeg source patch is used. FFmpeg uses LGPL-2.1-or-later, PyAV BSD-3-Clause. The FFmpeg DLLs remain dynamically replaceable in packages/av alongside _bundle.pyd. No x264, x265, GPL or nonfree flags are enabled. The minimal build supports dshow and local video decoding. It does not provide the full codec or encoding set of a general-purpose FFmpeg distribution.
- On Windows x64 use a short writable directory without spaces, Git for Windows (bash), MSVC x64 14.52 with Windows SDK 10.0.26100, CPython 3.12.10, GNU Make 4.4.1 for MSYS2 in usr/bin, and NASM 2.16.03 in nasm-2.16.03. Adjust the vcvars64 path or shell path if installed elsewhere. The build tools themselves are not part of this kit.
- Run each command from this folder and check the exit status before continuing. Use a fresh directory when changing flags. Example for PowerShell on Windows

```powershell
tar.exe -xf src/ffmpeg-9.1.tar.xz
tar.exe -xf src/av-19.1.0.tar.gz
py -3.12 -m venv avbuild
./avbuild/Scripts/python.exe -m pip install Cython==3.3.2 setuptools==84.2.1 wheel==0.48.0 packaging==26.4 pefile==2024.8.26
./build.cmd
./bind.cmd
./avbuild/Scripts/python.exe tools/prepare_runtime.py .
```

The last step obtains the six original Qt, Shiboken, OpenCV, NumPy, ml_dtypes and cv2_enumerate_cameras Windows wheels using the HTTPS URLs and hashes in packaging/upstream.lock, rebuilds their file lists, and combines the locally compiled PyAV wheel and seven FFmpeg DLLs. It regenerates packaging/windows.lock for the **new** builds. Compilers and timestamps can change the hashes. See RELEASE-WINDOWS.lock for the exact distributed pins. The embedded Python 3.12.10 archive is also obtained from python.org and repacked without its two vcruntime DLLs. For the three wheels using a private msvcp140 copy, the builder removes those DLLs, resets four unsigned extensions to import msvcp140.dll by its standard name, and rebuilds the RECORD metadata. The system runtime is a separate prerequisite from Microsoft. The resulting wheels are cached under build/offline-cache by SHA-256 or in GNM_BUILD_CACHE if set. To replace FFmpeg in an installed copy, close GNM Tracker, back up packages/av, and copy compatible sdk/bin DLLs using the existing filenames. No signing key is required to replace the libraries.

## Qt, PySide6 and Shiboken6

Qt 6.12.1 qtbase and qtsvg, and Qt for Python 6.12.1 including PySide6 and Shiboken6, are provided as upstream source archives with their build systems. The binary subset comes from the original upstream Windows amd64 wheels. No Qt library code was changed. The selection of modules, plugins and Python files and the repackaging changes are in tools/prepare_runtime.py. These are dynamically loaded shared libraries. You may rebuild and replace them with compatible versions in packages/PySide6 and packages/shiboken6, including their plugins. Keep a backup. See RUNTIME.en.md for the runtime location.

- [Qt source modules](https://download.qt.io/official_releases/qt/6.12/6.12.1/submodules/) and [Qt for Python source](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.12.1-src/). Extract the three tarballs in src. Use an x64 MSVC developer prompt with CMake and Ninja. Build qtbase in a separate directory with configure.bat -release -shared -opensource -confirm-license -nomake examples -nomake tests -prefix C:\QtLocal, then cmake --build . and cmake --install . . From a fresh build directory use C:\QtLocal\bin\qt-configure-module.bat pointing to the extracted qtsvg source and repeat build/install. Follow the included Qt for Python source instructions with the matching Qt installation, Python and libclang. See [Qt Windows source builds](https://doc.qt.io/qt-6/windows-building.html) and [Qt for Python build instructions](https://doc.qt.io/qtforpython-6/building_from_source/index.html).
- The PyPI source distributions for certifi and tqdm contain the MPL-covered files. Rtree is included for reference. Its libspatialindex attribution is in licenses. See licenses/Components.txt and THIRD_PARTY.en.md for the inventory and the Microsoft terms for separate components. Do not apply Microsoft restrictions to the open-source libraries.
