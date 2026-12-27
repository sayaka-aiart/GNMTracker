# 第三者のコード・モデルと配布条件

GNM Trackerの独自コードには[Apache License 2.0](LICENSE)を適用します。[NOTICE](NOTICE)には出典と主な変更点を記載しています。以下の各コンポーネントには提供元の条件が適用されます。

## ソースに含むもの

- `src/streaming.py` は [GNM LiveのTensorRTバックエンド](https://github.com/obraia/gnm-live/blob/60e15f7dd43aa30675a88060b123829c7febedc4/gnm_live/trt_backend.py)を基に、入力バッファー、メモリ割り当て、CUDA Graphの記録と再実行を変更したものです。Apache-2.0です。
- パラメーター一覧にはGoogle GNMの出力名などを使っています。READMEの画面は[Google LLC（GNM Team）の合成サンプル](https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/gnm/prediction/fitter/sample_data/README.md)から推定した特徴点を表示しています。元の動画は含みません。
- [GNMのライセンス原文](licenses/GNM.txt)は下記の固定バージョンのGoogle GNMとGNM Liveで共通です。Apache-2.0の本文と、舌のメッシュに由来するSalvador MedinaのMIT表記を収録しています。[YuNetのMIT原文](licenses/YuNet.txt)も参照用に収録しています。

## セットアップ時に取得するもの

| 配布元 | 用途・変更 | 表記 |
| --- | --- | --- |
| [Google GNM](https://github.com/google/GNM/tree/69a73d4e70c0daacdb2af9e71cc8e52260868781) | 推論処理、OpenXR変換、合成デモ動画 | Apache-2.0、上記の追加表記。動画の帰属先はGoogle LLC（GNM Team） |
| [GNM Live](https://github.com/obraia/gnm-live/tree/60e15f7dd43aa30675a88060b123829c7febedc4) | 変換ツールとTensorRTバックエンド | Apache-2.0、上記の追加表記 |
| [GNM Head](https://huggingface.co/google/gnm-v4)・[GLR](https://huggingface.co/google/glr-v4)・[Expression Mapper](https://huggingface.co/google/gnm-expression-mapper-v4) | Google v4モデル。GLRを混合精度のTensorRTエンジンに変換。Headから729頂点用のデータを抽出 | 各モデルカードのApache-2.0表記を参照 |
| [YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | 顔の初回検出と再検出にONNXモデルを使用 | [MIT](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE)、Copyright (c) 2020 Shiqi Yu |

Googleのモデルは `v4_0` 配下から取得します。取得時点のチェックサムとモデルカードを確認してください。VTube Studio、VBridger、iFacialMocap、アバターは各利用者が別途用意します。

## Windows版の配布範囲

両版には、GNM Headから生成したデータと公開デモ4本を使って学習した独自のCPU推論用重み（`src/hybrid_v4.npz`）と、MediaPipeの出力に合わせて調整した補正係数も含まれます。MediaPipe本体、教師モデル、学習時の記録は含みません。

公開用の `GNMTracker-0.53.0-Windows-x64.zip` は独自ランチャーとソース、Pythonアプリ、GNM・GNM Liveの必要なコード、合成デモ動画4本、取得先を特定する情報・検証用のSHA-256、ライセンス原文を含みます。配布する独自Mapperは自作の表情推定用の重みと推論設定です。学習用の収録データ、GoogleのGNM Head、Expression Mapper、GLR、OpenCVのYuNetの各モデルや変換済みONNXは含みません。初回セットアップ中に各提供元からモデルを取得し、利用者のPCでHeadの抽出と混合精度への変換を行います。

Microsoft Visual C++ Redistributable x64 は同梱しません。DLL不足時は、[Microsoftの配布元](https://learn.microsoft.com/ja-jp/cpp/windows/latest-supported-vc-redist?view=msvc-170) からバージョン14.52.37025.0を取得し、同社のインストーラーで導入します。取得先とSHA-256は `packaging/Launcher.cs` にあります。

専用インストーラー `GNMTracker-0.53.0-Setup-x64.exe` は、このZIPの内容とGPUの確認・進捗表示用の補助プログラムを [Inno Setup](https://jrsoftware.org/inno-setup) でまとめたものです。Inno Setup は Jordan Russell と Martijn Laan らの著作物です。

**NVIDIA製バイナリ、Qt、Python、PyAV・FFmpeg、その他のPython依存パッケージ、生成済みTensorRTエンジンはインストーラーと公開ZIPには含みません。** ライブラリは利用者の操作で配布元から取得します。エンジンはローカルで生成します。[利用条件と差し替え手順](RUNTIME.md)、[実行用パッケージ](packaging/runtime.txt)、[変換用パッケージ](packaging/converter.lock)、[モデル照合値](packaging/models.lock)を参照してください。

- **TensorRT 10.16.1.11**　[配布版](https://pypi.org/project/tensorrt-cu13/10.16.1.11/)の `LICENSE.txt` 第12.1節 では、通常のアプリへのバイナリ組み込み対象として libnvinfer と libnvinfer_plugin が挙げられています。Pythonバインディング、ONNXパーサー、ビルダーまで一括して再配布できるとは判断せず、すべて提供元から直接取得します。専用機器向けの例外は使用しません。
- **CUDA Runtime 13.5.76**　[CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html)のAttachment Aにはバージョン付きのcudart DLLが含まれます。配布する場合はアプリ専用の使用、契約条件の整合などの要件があります。本パッケージではCUDAも直接取得します。
- **Qt for Python 6.12.1**　[Qtの案内](https://www.qt.io/development/open-source-lgpl-obligations)と[LGPLv3第4条](licenses/LGPL-3.0.txt)に沿い、利用表示、GPLv3・LGPLv3原文、動的リンク、差し替え方法、ソース入手先を用意しています。Qtのバイナリを同梱する形に変更する場合は、対応するソースの提供や各モジュールの条件を改めて確認してください。

`--local-only` で作る開発用フォルダーとインストール後のフォルダーは公開対象外です。依存ファイルの追加や更新時は、対象版の利用条件、ダウンロード元、ハッシュとZIPの検査を更新してください。
