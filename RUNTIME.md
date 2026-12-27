# GNM Tracker 0.52.4 の初回セットアップと利用条件

Windows 11 x64・NVIDIA GPU向けです。新規セットアップでは「軽量 · Edge」のみを準備します。初回の通信量は約5 GBです。システムドライブに20 GB以上の空きを推奨します。モデルの変換とエンジンの作成には数分以上かかります。構築後の確認には合成デモ動画を使います。カメラと外部への送信は手動で開始します。

- **インストーラー版**　`GNMTracker-0.52.4-Setup-x64.exe` を起動し、言語を選びます。GPUと利用条件を確認し、アプリ専用のフォルダーとショートカットを選んで「インストール」を押します。GPU用エンジンの作成後に動作確認が完了するまでお待ちください。
- **ZIP版**　新しい書き込み可能な場所にすべて展開し、`GNMTracker.exe` を起動します。右上で言語を選び、「利用条件を読む」で内容を確認して「セットアップ開始」を押します。「キャンセル」でダウンロードせずに終了できます。
- **表示言語**　初回はセットアップで選んだ言語で開きます。すでにアプリで保存した言語がある場合はそちらを優先します。起動後は右上のボタンで切り替えられます。
- **Visual C++ x64**　両版とも必要なDLLが足りない場合に限り、[Microsoft の再頒布可能パッケージ](https://learn.microsoft.com/ja-jp/cpp/windows/latest-supported-vc-redist?view=msvc-170) を取得し、SHA-256を照合してから導入します。管理者の承認が必要です。再起動の案内が出たらWindowsを再起動してアプリを開きます。エラー時は `runtime/vc-runtime.log` を確認してください。Visual C++ はWindowsの共通コンポーネントとしてアンインストール後も残ります。
- **中断時**　インターネット接続と空き容量を確認し、アプリを起動してください。導入済みのパッケージと生成済みのエンジンを再利用します。ログは `runtime/installer.log`、`runtime/setup.log` と `%LOCALAPPDATA%\GNMTracker\startup-v052.log` にあります。
- **共通データ**　同じWindowsユーザーの対応版は `%LOCALAPPDATA%\GNMTracker\shared` を利用します。`runtime\<ID>` にPythonとライブラリ、`models\<ID>` にモデルとエンジンを保存します。GPU名と依存関係・モデルの組み合わせが同じ場合は再変換を省きます。0.38以前の個別フォルダーとは別の保存場所です。
- **アンインストール**　Windowsの「設定」→「アプリ」→「インストールされているアプリ」から削除します。ほかの版でも使うため、共有データとユーザー設定は残ります。すべての版で不要になった場合は、アプリとセットアップを終了し、`%LOCALAPPDATA%\GNMTracker\shared` だけを削除すると容量を戻せます。次回は再取得が必要です。親フォルダーには設定と認証情報があるため残してください。
- **共有**　配布には元のセットアップEXEまたは元のZIPを使用してください。セットアップ後のフォルダーには利用者が取得したソフトウェアや端末向けのデータが含まれます。

## モデルの選択と追加

追跡を停止して「映像入力」→「モデル管理」を開きます。閉じると「推論モデル」で選択できます。

- 「最小VRAM · Edge」はチェックを入れるだけで一覧に表示できます。軽量と同じファイルを使い、VRAM使用量を抑える代わりに遅延が増えます。
- 「速度優先・毎フレーム · Edge」は約1.9 GB、「高精度 · ViT-L」は共通部分を含めて約3.5 GBです。速度優先が導入済みなら高精度の追加は約1.6 GBです。別途、変換ツールを約2.4 GB取得する場合があります。
- 追加時はダウンロード後にGPU用に変換し、合成動画でテストします。完了まで画面を開いたままお待ちください。失敗した場合も軽量を使えます。接続と空き容量を確認して再試行してください。

## 取得元と保存場所

- アプリには任意で選べる独自Mapperの推論用ファイルを含みます。学習時の比較記録や利用者の設定は含みません。

- [GoogleのGNMモデルとOpenCVのYuNet](THIRD_PARTY.md)をHugging FaceとGitHubから取得します。モデルとメタデータは [models.lock](packaging/models.lock) のSHA-256と照合します。
- Python 3.12.10、[実行ライブラリ](packaging/windows.lock)、[初回変換用パッケージ](packaging/converter.lock)を公式配布元から取得して照合します。TensorFlow、tf2onnx、ONNXなどの変換用環境、元の大型モデル、変換途中のONNX、[エンジン作成専用のDLL](packaging/builders.lock)は導入対象の動作確認後に削除します。GPUの変更などで再構築が必要になった場合、作成用のファイルも再取得します。
- 以下の `<実行環境>` は `%LOCALAPPDATA%\GNMTracker\shared\runtime\<ID>` を指します。差し替えはこの環境を共有するすべての版に反映されます。

## NVIDIA CUDA Runtime 13.5.76 と TensorRT 10.16.1.11

ニューラルネットワークの推論とGPU向けエンジンの作成に使います。ドライバーは別途ご用意ください。NVIDIA製のSDK・DLL、Pythonバインディング、変換用パーサー、ビルダー、生成済みエンジンは配布ZIPに含めていません。初回にPyPIとNVIDIAの配布サーバーから利用者のPCへ直接導入します。NVIDIA製品には提供元の利用条件が適用されます。

- [TensorRTの配布パッケージ](https://pypi.org/project/tensorrt-cu13/10.16.1.11/)と[ライセンス案内](https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html)。導入版の原文は `<実行環境>/packages/tensorrt/LICENSE.txt` および `<実行環境>/packages/tensorrt_cu13_libs-10.16.1.11.dist-info/LICENSE.txt` 内にあります。
- [CUDAライセンス](https://docs.nvidia.com/cuda/eula/index.html)。導入版の原文は `<実行環境>/packages/nvidia_cuda_runtime-13.5.76.dist-info/licenses/LICENSE` にあります。

## Qt for Python 6.12.1（LGPLv3）

このアプリはQt、PySide6 Essentials、Shiboken6を画面表示に使用します。Copyright The Qt Company Ltd. and other contributors. 本構成ではLGPLv3の選択肢を利用します。ライセンス本文は [GNU LGPL v3](licenses/LGPL-3.0.txt) と [GNU GPL v3](licenses/GPL-3.0.txt) です。

初回にQtプロジェクトが公開したWindows用パッケージをPyPIから取得します。アプリは共有ライブラリを動的に読み込みます。利用者はQtライブラリを調査・改変し、互換性のある版へ差し替え、改変版でアプリを実行できます。改変のデバッグに必要なリバースエンジニアリングを妨げる制限は設けません。この説明はNVIDIAのライブラリへの権利を付与するものではありません。

1. アプリを終了し、`<実行環境>/packages/PySide6` と `<実行環境>/packages/shiboken6` を退避します。
2. 同じ場所にWindows x64・Python 3.12および各モジュールのABIと互換性がある版を配置します。QtのDLLと `plugins` 以下の対応プラグインも揃えてください。
3. `runtime/ready` を残して `GNMTracker.exe` を起動します。通常起動時はライブラリの再取得、署名や固定ハッシュによる差し替えの拒否を行いません。動作しない場合は退避したフォルダーを戻せます。

[QtのLGPL案内](https://www.qt.io/development/open-source-lgpl-obligations) · [Qt for Pythonのライセンス](https://doc.qt.io/qtforpython-6/licenses.html) · [Qt 6.12.1のソース一式](https://download.qt.io/official_releases/qt/6.12/6.12.1/single/) · [サブモジュール別ソース](https://download.qt.io/official_releases/qt/6.12/6.12.1/submodules/) · [PySide6とShiboken6のソース](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.12.1-src/)

## その他のソフトウェア

[Python](https://www.python.org/downloads/release/python-31210/) は公式のWindows埋め込み版を使用します。導入した原文は `<実行環境>/python/LICENSE.txt` にあります。OpenCV、PyAVなどのライセンスは各パッケージの `*.dist-info` とその配布元を参照してください。GNM Trackerの独自コードは [Apache-2.0](LICENSE) です。モデルとサンプルの出典は [THIRD_PARTY.md](THIRD_PARTY.md) にあります。
