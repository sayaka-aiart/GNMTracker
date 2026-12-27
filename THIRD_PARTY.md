# 第三者のコード・モデルと配布条件

GNM Trackerの独自コードには[Apache License 2.0](LICENSE)を適用します。[NOTICE](NOTICE)には出典と主な変更点を記載しています。以下の各コンポーネントには提供元の条件が適用されます。

## ソースに含むもの

- `src/edge-fp16.onnx` は Google LLC の [Google GLR-Small v4.0 (ViT Edge XXS)](https://huggingface.co/google/glr-v4)（[Apache-2.0](LICENSE)）の改変版です。LiteRTからONNXに変換し、入出力名を変更して混合精度FP16を適用し、グラフの説明から変換元のローカルパスを削除しました。原本のSHA-256は `3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174`、同梱版は `452d1c9dfd65ab9df6f4da28cd720be815578648e1d6a02b74b89388b335227e` です。
- パラメーター一覧にはGoogle GNMの出力名などを使っています。READMEの画面は[Google LLC（GNM Team）の合成サンプル](https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/gnm/prediction/fitter/sample_data/README.md)から推定した特徴点を表示しています。元の動画は含みません。
- [Google GNMのライセンス原文](licenses/GNM.txt)にはApache-2.0の本文と舌のメッシュに由来するSalvador MedinaのMIT表記があります。[YuNetのMIT原文](licenses/YuNet.txt)も同梱しています。

## 使用するコードとモデル

| 配布元 | 用途・変更 | 表記 |
| --- | --- | --- |
| [Google GNM](https://github.com/google/GNM/tree/69a73d4e70c0daacdb2af9e71cc8e52260868781) | 推論処理、OpenXR変換、合成デモ動画 | Apache-2.0、上記の追加表記。動画の帰属先はGoogle LLC（GNM Team） |
| [GNM Head](https://huggingface.co/google/gnm-v4)・[GLR](https://huggingface.co/google/glr-v4)・[Expression Mapper](https://huggingface.co/google/gnm-expression-mapper-v4) | Google v4モデル。Headから729点用の形状を抽出。初回はGLRのメタデータを取得し、同梱のONNXで特徴点を検出 | 各モデルカードのApache-2.0表記を参照 |
| [YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | 顔の初回検出と再検出にONNXモデルを使用 | [MIT](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE)、Copyright (c) 2020 Shiqi Yu |

取得するファイルの照合値は [models.lock](packaging/models.lock) にあります。

## Windows版の配布範囲

両版には、GNM Headから生成したデータと公開デモ4本を使って学習した独自のCPU推論用重み（`src/hybrid_v4.npz`）と、MediaPipeの出力に合わせて調整した補正係数も含まれます。MediaPipe本体、教師モデル、学習時の記録は含みません。

GNM Tracker独自の舌上げ用CPUモデル（`src/tongue-lift.onnx`）はApache-2.0で配布します。学習用動画8本とGoogle GNMのデモ3本の口元を使い、GMRの推定値を教師として学習しました。重みファイルに映像は含まれません。SHA-256 は `b110e4096067ddf9ffc093773ed14701f42b4e2745fe35fbecc4c4498b9f5a94` です。

`GNMTracker-0.54.2-Windows-x64.zip` には、ランチャーとソース、アプリ、改変版GLR、HybridとMapperの重み、Google GNMの必要なコードと合成デモ4本、取得先・SHA-256、ライセンス原文を収録しています。

Microsoft Visual C++ Redistributable x64 は同梱しません。DLL不足時は、[Microsoftの配布元](https://learn.microsoft.com/ja-jp/cpp/windows/latest-supported-vc-redist?view=msvc-170) からバージョン14.52.37025.0を取得し、同社のインストーラーで導入します。取得先とSHA-256は `packaging/Launcher.cs` にあります。

専用インストーラー `GNMTracker-0.54.2-Setup-x64.exe` は、このZIPの内容とGPUの確認・進捗表示用の補助プログラムを [Inno Setup](https://jrsoftware.org/inno-setup) でまとめたものです。Inno Setup は Jordan Russell と Martijn Laan らの著作物です。

Python、Qt、PyAV、FFmpeg、[ONNX Runtime DirectML](https://pypi.org/project/onnxruntime-directml/1.24.4/) などの実行ライブラリは初回に各配布元から取得します。ライセンスと第三者表記の保存先は [RUNTIME.md](RUNTIME.md) を参照してください。

- **Qt for Python 6.12.1**　[Qtの案内](https://www.qt.io/development/open-source-lgpl-obligations)と[LGPLv3第4条](licenses/LGPL-3.0.txt)に沿い、利用表示、GPLv3・LGPLv3原文、動的リンク、差し替え方法、ソース入手先を用意しています。Qtのバイナリを同梱する形に変更する場合は、対応するソースの提供や各モジュールの条件を改めて確認してください。

`--local-only` で作る開発用フォルダーとインストール後のフォルダーは公開対象外です。依存ファイルの追加や更新時は、対象版の利用条件、ダウンロード元、ハッシュとZIPの検査を更新してください。
