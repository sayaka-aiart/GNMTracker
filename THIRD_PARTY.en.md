# Third-party software, models and distribution

GNM Tracker's original code uses the [Apache License 2.0](LICENSE). [NOTICE](NOTICE) lists credits and changes. Each third-party component remains subject to its publisher's terms.

## Code and credits

- `src/streaming.py` adapts the [GNM Live TensorRT backend](https://github.com/obraia/gnm-live/blob/60e15f7dd43aa30675a88060b123829c7febedc4/gnm_live/trt_backend.py) under Apache-2.0. Changes cover input buffers, memory allocation and CUDA Graph capture and replay.
- The parameter list uses Google GNM output names. The screenshot in the README shows landmarks estimated from [synthetic samples by Google LLC (GNM Team)](https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/gnm/prediction/fitter/sample_data/README.md). The source repository excludes the videos.
- [GNM and GNM Live notices](licenses/GNM.txt) include Apache-2.0 and Salvador Medina's MIT notice for the tongue mesh. [YuNet's MIT license](licenses/YuNet.txt) is also included.

## Sources and uses

- [Google GNM](https://github.com/google/GNM/tree/69a73d4e70c0daacdb2af9e71cc8e52260868781) provides inference, OpenXR conversion and synthetic demo videos credited to Google LLC (GNM Team).
- [GNM Live](https://github.com/obraia/gnm-live/tree/60e15f7dd43aa30675a88060b123829c7febedc4) provides conversion tools and the TensorRT backend. Both projects use Apache-2.0 and the additional notice above.
- [GNM Head](https://huggingface.co/google/gnm-v4), [GLR](https://huggingface.co/google/glr-v4) and [Expression Mapper](https://huggingface.co/google/gnm-expression-mapper-v4) are Google's version 4 models. Setup obtains the `v4_0` files, extracts head geometry for 729 landmarks and converts GLR into a mixed-precision TensorRT engine. See the model cards for the Apache-2.0 terms and check the pinned hashes.
- [YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) detects and reacquires faces using an ONNX model. [MIT license](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE), Copyright (c) 2020 Shiqi Yu.
- Users provide VTube Studio, VBridger, iFacialMocap and avatars separately.

## Windows packages

Both editions include CPU inference weights (`src/hybrid_v4.npz`) trained on synthetic data from GNM Head and four public demo clips, plus correction coefficients fitted against MediaPipe outputs. Both exclude the MediaPipe runtime, teacher model and training records.

`GNMTracker-0.53.0-Windows-x64.zip` contains the launcher and its source, the Python app, required GNM and GNM Live code, four synthetic clips, download locations, SHA-256 checksums and original license texts. The optional bundled mapper contains original inference weights and settings. The package excludes training recordings, Google models, YuNet and converted ONNX files. Setup downloads models from their publishers and processes them locally.

`GNMTracker-0.53.0-Setup-x64.exe` packages the same files with a GPU check and progress helper using [Inno Setup](https://jrsoftware.org/inno-setup), copyright Jordan Russell, Martijn Laan and contributors.

NVIDIA binaries, Python, Qt, PyAV, FFmpeg, other Python dependencies and generated TensorRT engines are excluded from both downloads. See the [setup and replacement guide](RUNTIME.en.md), [runtime packages](packaging/runtime.txt), [conversion packages](packaging/converter.lock) and [model hashes](packaging/models.lock).

- **TensorRT 10.16.1.11** — See section 12.1 of `LICENSE.txt` in the [distribution](https://pypi.org/project/tensorrt-cu13/10.16.1.11/). Setup downloads the components from the publisher, including Python bindings, the ONNX parser and builder.
- **CUDA Runtime 13.5.76** — See Attachment A of the [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html). Setup obtains CUDA from its publisher.
- **Qt for Python 6.12.1** — See [Qt guidance](https://www.qt.io/development/open-source-lgpl-obligations) and [LGPLv3 section 4](licenses/LGPL-3.0.txt). The package includes notices, GPLv3 and LGPLv3 texts, source links and instructions for replacing dynamically loaded libraries.

Keep `--local-only` builds and installed folders private. When updating dependencies, review the terms for those versions and update download locations, hashes and ZIP checks.
