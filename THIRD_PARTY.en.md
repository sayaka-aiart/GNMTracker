# Third-party software, models and distribution

GNM Tracker's original code uses the [Apache License 2.0](LICENSE). [NOTICE](NOTICE) lists credits and changes. Each third-party component remains subject to its publisher's terms.

## Code and credits

- `src/edge-fp16.onnx` is a modified version of Google LLC’s [Google GLR-Small v4.0 (ViT Edge XXS)](https://huggingface.co/google/glr-v4) under [Apache-2.0](LICENSE). We converted LiteRT to ONNX, renamed inputs and outputs and applied mixed FP16 precision and removed the local source path from the graph description. The original SHA-256 is `3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174` and the bundled SHA-256 is `452d1c9dfd65ab9df6f4da28cd720be815578648e1d6a02b74b89388b335227e`.
- The parameter list uses Google GNM output names. The screenshot in the README shows landmarks estimated from [synthetic samples by Google LLC (GNM Team)](https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/gnm/prediction/fitter/sample_data/README.md). The source repository excludes the videos.
- The [Google GNM license](licenses/GNM.txt) includes Apache-2.0 and Salvador Medina’s MIT notice for the tongue mesh. The [YuNet MIT license](licenses/YuNet.txt) is included as well.

## Sources and uses

- [Google GNM](https://github.com/google/GNM/tree/69a73d4e70c0daacdb2af9e71cc8e52260868781) provides inference, OpenXR conversion and synthetic demo videos credited to Google LLC (GNM Team).
- [GNM Head](https://huggingface.co/google/gnm-v4), [GLR](https://huggingface.co/google/glr-v4) and [Expression Mapper](https://huggingface.co/google/gnm-expression-mapper-v4) are Google v4 models. Setup extracts geometry for 729 landmarks from GNM Head and downloads GLR metadata for the bundled ONNX model. See the model cards for the Apache-2.0 terms and [models.lock](packaging/models.lock) for download hashes.
- [YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) detects and reacquires faces using an ONNX model. [MIT license](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE), Copyright (c) 2020 Shiqi Yu.
- Users provide VTube Studio, VBridger, iFacialMocap and avatars separately.

## Windows packages

Both editions include CPU inference weights (`src/hybrid_v4.npz`) trained on synthetic data from GNM Head and four public demo clips, plus correction coefficients fitted against MediaPipe outputs. Both exclude the MediaPipe runtime, teacher model and training records.

The GNM Tracker contributors provide the CPU tongue lift model (`src/tongue-lift.onnx`) under Apache-2.0. It was trained using mouth regions from eight training clips and three Google GNM demos, using GMR predictions as reference values. The weight file contains no video frames. SHA-256 `b110e4096067ddf9ffc093773ed14701f42b4e2745fe35fbecc4c4498b9f5a94`.

`GNMTracker-0.54.2-Windows-x64.zip` includes the launcher and its source, the app, modified GLR, Hybrid and Mapper weights, selected Google GNM code, four synthetic demos, download locations, checksums and license texts.

`GNMTracker-0.54.2-Setup-x64.exe` packages the same files with a GPU check and progress helper using [Inno Setup](https://jrsoftware.org/inno-setup), copyright Jordan Russell, Martijn Laan and contributors.

Setup downloads Python, Qt, PyAV, FFmpeg, [ONNX Runtime DirectML](https://pypi.org/project/onnxruntime-directml/1.24.4/) and other runtime dependencies from the publishers. See [RUNTIME.en.md](RUNTIME.en.md) for licenses and third-party notices.

- **Qt for Python 6.12.1** — See [Qt guidance](https://www.qt.io/development/open-source-lgpl-obligations) and [LGPLv3 section 4](licenses/LGPL-3.0.txt). The package includes notices, GPLv3 and LGPLv3 texts, source links and instructions for replacing dynamically loaded libraries.

Keep `--local-only` builds and installed folders private. When updating dependencies, review the terms for those versions and update download locations, hashes and ZIP checks.
