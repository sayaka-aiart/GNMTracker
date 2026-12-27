# GNM Tracker 0.52.4 setup and terms

GNM Tracker runs on Windows 11 x64 with an NVIDIA GPU. A fresh installation downloads about 5 GB for Light · Edge only. We recommend 20 GB of free space on your system drive. Building GPU engines may take several minutes. Setup uses synthetic video to test tracking. Your camera and external tracking output stay off.

## Getting started

- **Installer** — Open `GNMTracker-0.52.4-Setup-x64.exe` and choose **English**. Check the GPU result, review the terms, choose a dedicated installation folder and select **Install**. Wait for the GPU build and the Light · Edge tracking test to finish.
- **ZIP** — Extract `GNMTracker-0.52.4-Windows-x64.zip` to a new folder you can write to. Open `GNMTracker.exe`, choose **English**, read **View terms**, then click **Start setup**. **Cancel** closes the window without downloading anything.
- **Display language** — The app starts in the setup language unless you already saved a language in GNM Tracker. Use the button at the top right of the main window to switch languages.
- **Visual C++ x64** — If any required DLLs are missing, setup downloads the [Microsoft redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170), verifies its SHA-256 hash and requests administrator approval to install it. Restart Windows if prompted, then reopen GNM Tracker. See `runtime/vc-runtime.log` for details. This shared Windows component remains installed when you remove GNM Tracker.
- **Interrupted setup** — Check your internet connection, free space and GPU driver. Reopen GNM Tracker to resume. Setup reuses installed packages and compatible engines. Diagnostics are in `runtime/installer.log`, `runtime/setup.log` and `%LOCALAPPDATA%\GNMTracker\startup-v052.log`.
- **Shared files** — Compatible versions use `%LOCALAPPDATA%\GNMTracker\shared` for this Windows account. Python and libraries are in `runtime\<ID>`. Models and GPU engines are in `models\<ID>`. Matching GPUs, dependencies and models can use the same engines. Versions up to 0.38 used separate folders.
- **Removal** — Remove the installed app from Windows Settings → Apps → Installed apps. Shared files, preferences and calibration remain available to other versions. To reclaim disk space when no version needs those files, close all copies of GNM Tracker and setup, then delete only `%LOCALAPPDATA%\GNMTracker\shared`. Keep its parent folder, which contains preferences and credentials. A future setup will download the files again.
- **Redistribution** — Share only the original installer or ZIP. A directory used for setup may contain downloaded software and files specific to that PC.

## Choosing and adding models

Stop tracking, then open **Video input → Models**. Close the dialog to choose a mode in the model list.

- Check **Show Minimum VRAM · Edge** to save GPU memory at the cost of latency. It uses the same files as Light and needs no download.
- **Speed and Every frame · Edge** requires about 1.9 GB. **High accuracy · ViT-L** requires about 3.5 GB including shared files, or about 1.6 GB if Speed is installed. Setup may also download about 2.4 GB of temporary conversion tools.
- Leave the dialog open until the GPU build and synthetic video test finish. If setup fails, Light stays available. Check your connection and free space, then retry.

## Downloads and file locations

The app includes inference weights for the optional bundled mapper. It does not contain training recordings or user settings.

- Setup downloads the [Google GNM and OpenCV YuNet models](THIRD_PARTY.en.md) from Hugging Face and GitHub. It verifies models and metadata against [models.lock](packaging/models.lock).
- Setup also verifies Python 3.12.10, [runtime packages](packaging/windows.lock) and [conversion packages](packaging/converter.lock) from the publishers. After testing the selected modes, it removes the temporary TensorFlow, tf2onnx and ONNX environment, large source models, intermediate ONNX files and [builder-only DLLs](packaging/builders.lock). A rebuild, for example after changing GPUs, may require another download.
- In the sections below, `<runtime>` means `%LOCALAPPDATA%\GNMTracker\shared\runtime\<ID>`. Replacements affect all versions using that runtime.

## NVIDIA CUDA Runtime 13.5.76 and TensorRT 10.16.1.11

GNM Tracker uses these components for inference and to build GPU engines. Install a compatible GPU driver separately. The installer and ZIP exclude NVIDIA SDKs, DLLs, Python bindings, parsers, builders and generated engines. Setup obtains the packages directly from PyPI and NVIDIA. The publishers' terms apply.

- [TensorRT packages](https://pypi.org/project/tensorrt-cu13/10.16.1.11/) and [license information](https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html). The installed license texts are in `<runtime>/packages/tensorrt/LICENSE.txt` and `<runtime>/packages/tensorrt_cu13_libs-10.16.1.11.dist-info/LICENSE.txt`.
- [CUDA license](https://docs.nvidia.com/cuda/eula/index.html). See `<runtime>/packages/nvidia_cuda_runtime-13.5.76.dist-info/licenses/LICENSE`.

## Qt for Python 6.12.1 (LGPLv3)

The app uses Qt, PySide6 Essentials and Shiboken6 for its interface. Copyright The Qt Company Ltd. and other contributors. This build uses the LGPLv3 option. The distribution includes [GNU LGPL v3](licenses/LGPL-3.0.txt) and [GNU GPL v3](licenses/GPL-3.0.txt).

Setup downloads the Qt project's Windows packages from PyPI. GNM Tracker loads the shared libraries dynamically. You may inspect and modify the Qt libraries, replace them with compatible versions and run the application with your modifications. GNM Tracker does not restrict reverse engineering to debug those modifications. This statement grants no rights to NVIDIA libraries.

1. Close GNM Tracker and back up `<runtime>/packages/PySide6` and `<runtime>/packages/shiboken6`.
2. Replace those directories with versions compatible with Windows x64, Python 3.12 and the ABI of each module. Include the matching Qt DLLs and plugins.
3. Keep `runtime/ready` in place and start `GNMTracker.exe`. Normal startup does not download the libraries again or reject replacements based on signatures or pinned hashes. Restore your backups if necessary.

[Qt LGPL information](https://www.qt.io/development/open-source-lgpl-obligations) · [Qt for Python licenses](https://doc.qt.io/qtforpython-6/licenses.html) · [Qt 6.12.1 source](https://download.qt.io/official_releases/qt/6.12/6.12.1/single/) · [Module sources](https://download.qt.io/official_releases/qt/6.12/6.12.1/submodules/) · [PySide6 and Shiboken6 source](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.12.1-src/)

## Other software

The app uses the official Windows embedded build of [Python](https://www.python.org/downloads/release/python-31210/). See `<runtime>/python/LICENSE.txt`. For OpenCV, PyAV and other packages, check their `*.dist-info` directories and publisher pages. GNM Tracker's original code uses the [Apache License 2.0](LICENSE). See [third-party notices](THIRD_PARTY.en.md) for model and sample credits.
