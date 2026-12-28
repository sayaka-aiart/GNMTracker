# GNM Tracker 0.54.4 setup and terms

With Visual C++ x64 14.52.37025 or later installed, standard Hybrid requires no additional downloads. Only if missing or outdated, setup downloads about 19 MB from Microsoft, verifies SHA-256 and runs the installer. Administrator approval or a restart may be required. Keep payload for repair.

## Microsoft components

The [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) is a separate system prerequisite. Its installer and runtime DLLs are not part of this distribution. By proceeding you authorize the check and, if required, the official Microsoft download and installation under Microsoft's terms. Windows will not be restarted automatically. For offline use, install the supported runtime beforehand. Silent installation of the app requires prior acceptance and /ACCEPTGNMTERMS=1.

The included Microsoft DirectML component is subject to the Microsoft terms reproduced below and [third-party notices](licenses/DirectML-Notices.txt). These Microsoft terms do not limit rights granted under open-source licenses.

## Video and corresponding source

This application uses FFmpeg 9.1 under [LGPL 2.1 or later](licenses/LGPL-2.1.txt) for camera and video input. See the [FFmpeg license guidance](https://ffmpeg.org/legal.html). At distribution, obtain GNMTracker-0.54.4-ThirdParty-Sources.zip free of charge alongside the binaries on the same release page for Qt, PySide6, Shiboken6, FFmpeg, PyAV, certifi, tqdm and build instructions. The source download is optional.

After closing the app, back up packages/av in the runtime directory described below and replace the DLLs with ABI-compatible builds using the same filenames. You may inspect, modify and relink FFmpeg and Qt and reverse engineer to debug modifications. Restore your backup if necessary. Changes also affect other app versions sharing this runtime.

Use Windows 11 x64 with a DirectX 12 GPU. Allow 2 GB of free space. Setup tests Hybrid (DirectML FP16) on synthetic video. Camera and network output start manually.

## Getting started

- **Installer** — Open `GNMTracker-0.54.4-Setup-x64.exe`, choose a language, read the terms and install in a dedicated folder.
- **ZIP** — Extract `GNMTracker-0.54.4-Windows-x64.zip` to a new folder you can write to. Open `GNMTracker.exe`, choose **English**, read **View terms**, then click **Agree and start**. **Cancel** closes the window without downloading anything.
- **Display language** — The app starts in the setup language unless you already saved a language in GNM Tracker. Use the button at the top right of the main window to switch languages.
- **Visual C++ x64** Setup interrupted? Open GNM Tracker again after resolving any network or elevation issue. See runtime/vc-runtime.log.
- **Interrupted setup** — Check the bundled files, free space and GPU driver. Reopen GNM Tracker to resume. Setup reuses installed packages and compatible engines. Diagnostics are in `runtime/installer.log`, `runtime/setup.log` and `%LOCALAPPDATA%\GNMTracker\startup-v052.log`.
- **Shared files** — Compatible versions reuse models and runtime files under `%LOCALAPPDATA%\GNMTracker\shared`. Upgrading from 0.54.2 or earlier changes the cache IDs and extracts bundled files while keeping the old ones. [Upgrade notes](docs/releases/v0.54.4.md#english)
- **Removal** — Remove the installed app from Windows Settings → Apps → Installed apps. Shared files, preferences and calibration remain available to other versions. To reclaim disk space when no version needs those files, close all copies of GNM Tracker and setup, then delete only `%LOCALAPPDATA%\GNMTracker\shared`. Keep its parent folder, which contains preferences and credentials. Run setup again if you need those files later.
- **Redistribution** — Share only the original installer or ZIP. A directory used for setup may contain downloaded software and files specific to that PC.

## Downloads and file locations

Hybrid, Mapper and the [modified GLR model](THIRD_PARTY.en.md) are included. The app checks the ONNX digest before tracking.

- The [Google GNM and OpenCV YuNet files](THIRD_PARTY.en.md) for Hybrid are included. See [models.lock](packaging/models.lock) for original file hashes and packaging/setup_runtime.py for the 729-point head hash.
- Setup verifies Python 3.12.10 and [runtime packages](packaging/windows.lock). ONNX Runtime DirectML 1.24.4 prefers a high-performance GPU.
- In the sections below, `<runtime>` means `%LOCALAPPDATA%\GNMTracker\shared\runtime\<ID>`. Replacements affect all versions using that runtime.

## Qt for Python 6.12.1 (LGPLv3)

The app uses Qt, PySide6 Essentials and Shiboken6 for its interface. Copyright The Qt Company Ltd. and other contributors. This build uses the LGPLv3 option. The distribution includes [GNU LGPL v3](licenses/LGPL-3.0.txt) and [GNU GPL v3](licenses/GPL-3.0.txt).

The Qt project's Windows packages are included. GNM Tracker loads the shared libraries dynamically. You may inspect and modify the Qt libraries, replace them with compatible versions and run the application with your modifications. GNM Tracker does not restrict reverse engineering to debug those modifications.

1. Close GNM Tracker and back up `<runtime>/packages/PySide6` and `<runtime>/packages/shiboken6`.
2. Replace those directories with versions compatible with Windows x64, Python 3.12 and the ABI of each module. Include the matching Qt DLLs and plugins.
3. Keep `runtime/ready` in place and start `GNMTracker.exe`. Normal startup does not download the libraries again or reject replacements based on signatures or pinned hashes. Restore your backups if necessary.

[Qt LGPL information](https://www.qt.io/development/open-source-lgpl-obligations) · [Qt for Python licenses](https://doc.qt.io/qtforpython-6/licenses.html) · [Qt 6.12.1 source](https://download.qt.io/official_releases/qt/6.12/6.12.1/single/) · [Module sources](https://download.qt.io/official_releases/qt/6.12/6.12.1/submodules/) · [PySide6 and Shiboken6 source](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.12.1-src/)

## Other software

The app uses the official Windows embedded build of [Python](https://www.python.org/downloads/release/python-31210/). See `<runtime>/python/LICENSE.txt`. For OpenCV, PyAV and other packages, check their `*.dist-info` directories and publisher pages. GNM Tracker's original code uses the [Apache License 2.0](LICENSE). See [third-party notices](THIRD_PARTY.en.md) for model and sample credits.
