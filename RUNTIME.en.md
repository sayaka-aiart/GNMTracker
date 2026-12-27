# GNM Tracker 0.54.2 setup and terms

Use Windows 11 x64 with a DirectX 12 GPU. Initial setup needs internet access and about 2 GB of free space. Hybrid uses the bundled DirectML FP16 model. Setup tests tracking with a synthetic video. Start the camera and external output manually.

## Getting started

- **Installer** — Open `GNMTracker-0.54.2-Setup-x64.exe` and select a language. Review the DirectX check and terms, choose a dedicated folder and select **Install**. Wait for the Hybrid test to finish.
- **ZIP** — Extract `GNMTracker-0.54.2-Windows-x64.zip` to a new folder you can write to. Open `GNMTracker.exe`, choose **English**, read **View terms**, then click **Start setup**. **Cancel** closes the window without downloading anything.
- **Display language** — The app starts in the setup language unless you already saved a language in GNM Tracker. Use the button at the top right of the main window to switch languages.
- **Visual C++ x64** — If any required DLLs are missing, setup downloads the [Microsoft redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170), verifies its SHA-256 hash and requests administrator approval to install it. Restart Windows if prompted, then reopen GNM Tracker. See `runtime/vc-runtime.log` for details. This shared Windows component remains installed when you remove GNM Tracker.
- **Interrupted setup** — Check your internet connection, free space and GPU driver. Reopen GNM Tracker to resume. Setup reuses installed packages. Diagnostics are in `runtime/installer.log`, `runtime/setup.log` and `%LOCALAPPDATA%\GNMTracker\startup-v053.log`.
- **Updates** — Compatible versions reuse `runtime\<ID>` and `models\<ID>` under `%LOCALAPPDATA%\GNMTracker\shared`. Updating from 0.53 or earlier downloads new files and leaves the old data in place, which may take up roughly 2 GB. See the [upgrade notes](docs/releases/v0.54.2.md#english).
- **Removal** — Remove the installed app from Windows Settings → Apps → Installed apps. Shared files, preferences and calibration remain available to other versions. To reclaim disk space when no version needs those files, close all copies of GNM Tracker and setup, then delete only `%LOCALAPPDATA%\GNMTracker\shared`. Keep its parent folder, which contains preferences and credentials. A future setup will download the files again.
- **Redistribution** — Share only the original installer or ZIP. A directory used for setup may contain downloaded software and files specific to that PC.

## Downloads and file locations

The app includes Hybrid CPU weights and the bundled mapper. It excludes training recordings and user settings.

- Setup downloads the [Google GNM and OpenCV YuNet models](THIRD_PARTY.en.md) from Hugging Face and GitHub. It verifies models and metadata against [models.lock](packaging/models.lock).
- Setup downloads Python 3.12.10 and [runtime packages](packaging/windows.lock) from their publishers and verifies SHA-256 checksums. No model conversion is needed.
- In the sections below, `<runtime>` means `%LOCALAPPDATA%\GNMTracker\shared\runtime\<ID>`. Replacements affect all versions using that runtime.

## ONNX Runtime DirectML 1.24.4

Hybrid uses the [runtime package](https://pypi.org/project/onnxruntime-directml/1.24.4/) to detect 729 facial landmarks. See `LICENSE` and `ThirdPartyNotices.txt` under `<runtime>/packages/onnxruntime/` for the license and third-party notices.

## Qt for Python 6.12.1 (LGPLv3)

The app uses Qt, PySide6 Essentials and Shiboken6 for its interface. Copyright The Qt Company Ltd. and other contributors. This build uses the LGPLv3 option. The distribution includes [GNU LGPL v3](licenses/LGPL-3.0.txt) and [GNU GPL v3](licenses/GPL-3.0.txt).

Setup downloads the Qt project's Windows packages from PyPI. GNM Tracker loads the shared libraries dynamically. You may inspect and modify the Qt libraries, replace them with compatible versions and run the application with your modifications. GNM Tracker does not restrict reverse engineering to debug those modifications.

1. Close GNM Tracker and back up `<runtime>/packages/PySide6` and `<runtime>/packages/shiboken6`.
2. Replace those directories with versions compatible with Windows x64, Python 3.12 and the ABI of each module. Include the matching Qt DLLs and plugins.
3. Keep `runtime/ready` in place and start `GNMTracker.exe`. Normal startup does not download the libraries again or reject replacements based on signatures or pinned hashes. Restore your backups if necessary.

[Qt LGPL information](https://www.qt.io/development/open-source-lgpl-obligations) · [Qt for Python licenses](https://doc.qt.io/qtforpython-6/licenses.html) · [Qt 6.12.1 source](https://download.qt.io/official_releases/qt/6.12/6.12.1/single/) · [Module sources](https://download.qt.io/official_releases/qt/6.12/6.12.1/submodules/) · [PySide6 and Shiboken6 source](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.12.1-src/)

## Other software

The app uses the official Windows embedded build of [Python](https://www.python.org/downloads/release/python-31210/). See `<runtime>/python/LICENSE.txt`. For OpenCV, PyAV and other packages, check their `*.dist-info` directories and publisher pages. GNM Tracker's original code uses the [Apache License 2.0](LICENSE). See [third-party notices](THIRD_PARTY.en.md) for model and sample credits.
