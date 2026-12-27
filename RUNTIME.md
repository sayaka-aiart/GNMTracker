# GNM Tracker 0.54.1 の初回セットアップと利用条件

Windows 11 x64 と DirectX 12 対応GPUが必要です。初回はインターネットに接続し、システムドライブに2 GB以上の空きを用意してください。Hybridの特徴点検出に同梱のDirectML FP16モデルを使います。動作確認には合成動画を使い、カメラと外部送信は手動で開始します。

- **インストーラー版**　`GNMTracker-0.54.1-Setup-x64.exe` で言語を選び、DirectXの確認結果と利用条件を確認します。専用フォルダーを選び「インストール」を押して、合成動画のテストが終わるまでお待ちください。
- **ZIP版**　新しい書き込み可能な場所にすべて展開し、`GNMTracker.exe` を起動します。右上で言語を選び、「利用条件を読む」で内容を確認して「セットアップ開始」を押します。「キャンセル」でダウンロードせずに終了できます。
- **表示言語**　初回はセットアップで選んだ言語で開きます。すでにアプリで保存した言語がある場合はそちらを優先します。起動後は右上のボタンで切り替えられます。
- **Visual C++ x64**　両版とも必要なDLLが足りない場合に限り、[Microsoft の再頒布可能パッケージ](https://learn.microsoft.com/ja-jp/cpp/windows/latest-supported-vc-redist?view=msvc-170) を取得し、SHA-256を照合してから導入します。管理者の承認が必要です。再起動の案内が出たらWindowsを再起動してアプリを開きます。エラー時は `runtime/vc-runtime.log` を確認してください。Visual C++ はWindowsの共通コンポーネントとしてアンインストール後も残ります。
- **中断時**　インターネット接続と空き容量を確認し、アプリを起動してください。導入済みのパッケージを再利用します。ログは `runtime/installer.log`、`runtime/setup.log` と `%LOCALAPPDATA%\GNMTracker\startup-v053.log` にあります。
- **更新**　対応する版では `%LOCALAPPDATA%\GNMTracker\shared` 内の `runtime\<ID>` と `models\<ID>` を再利用します。0.53以前のデータは引き継がれず、旧版のファイルが約2 GB残る場合があります。詳しくは[リリースノート](docs/releases/v0.54.1.md)をご覧ください。
- **アンインストール**　Windowsの「設定」→「アプリ」→「インストールされているアプリ」から削除します。ほかの版でも使うため、共有データとユーザー設定は残ります。すべての版で不要になった場合は、アプリとセットアップを終了し、`%LOCALAPPDATA%\GNMTracker\shared` だけを削除すると容量を戻せます。次回は再取得が必要です。親フォルダーには設定と認証情報があるため残してください。
- **共有**　配布には元のセットアップEXEまたは元のZIPを使用してください。セットアップ後のフォルダーには利用者が取得したソフトウェアや端末向けのデータが含まれます。

## 取得元と保存場所

- アプリにはHybridのCPU推論用重みと同梱Mapperが含まれます。学習時の記録や利用者の設定は含みません。

- [GoogleのGNMモデルとOpenCVのYuNet](THIRD_PARTY.md)をHugging FaceとGitHubから取得します。モデルとメタデータは [models.lock](packaging/models.lock) のSHA-256と照合します。
- Python 3.12.10と[実行ライブラリ](packaging/windows.lock)を配布元から取得し、SHA-256を照合します。モデル変換はありません。
- 以下の `<実行環境>` は `%LOCALAPPDATA%\GNMTracker\shared\runtime\<ID>` を指します。差し替えはこの環境を共有するすべての版に反映されます。

## ONNX Runtime DirectML 1.24.4

[配布パッケージ](https://pypi.org/project/onnxruntime-directml/1.24.4/)で顔の729点を検出します。ライセンスと第三者表記は `<実行環境>/packages/onnxruntime/` の `LICENSE` と `ThirdPartyNotices.txt` で確認できます。

## Qt for Python 6.12.1（LGPLv3）

このアプリはQt、PySide6 Essentials、Shiboken6を画面表示に使用します。Copyright The Qt Company Ltd. and other contributors. 本構成ではLGPLv3の選択肢を利用します。ライセンス本文は [GNU LGPL v3](licenses/LGPL-3.0.txt) と [GNU GPL v3](licenses/GPL-3.0.txt) です。

初回にQtプロジェクトが公開したWindows用パッケージをPyPIから取得します。アプリは共有ライブラリを動的に読み込みます。利用者はQtライブラリを調査・改変し、互換性のある版へ差し替え、改変版でアプリを実行できます。改変のデバッグに必要なリバースエンジニアリングを妨げる制限は設けません。

1. アプリを終了し、`<実行環境>/packages/PySide6` と `<実行環境>/packages/shiboken6` を退避します。
2. 同じ場所にWindows x64・Python 3.12および各モジュールのABIと互換性がある版を配置します。QtのDLLと `plugins` 以下の対応プラグインも揃えてください。
3. `runtime/ready` を残して `GNMTracker.exe` を起動します。通常起動時はライブラリの再取得、署名や固定ハッシュによる差し替えの拒否を行いません。動作しない場合は退避したフォルダーを戻せます。

[QtのLGPL案内](https://www.qt.io/development/open-source-lgpl-obligations) · [Qt for Pythonのライセンス](https://doc.qt.io/qtforpython-6/licenses.html) · [Qt 6.12.1のソース一式](https://download.qt.io/official_releases/qt/6.12/6.12.1/single/) · [サブモジュール別ソース](https://download.qt.io/official_releases/qt/6.12/6.12.1/submodules/) · [PySide6とShiboken6のソース](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.12.1-src/)

## その他のソフトウェア

[Python](https://www.python.org/downloads/release/python-31210/) は公式のWindows埋め込み版を使用します。導入した原文は `<実行環境>/python/LICENSE.txt` にあります。OpenCV、PyAVなどのライセンスは各パッケージの `*.dist-info` とその配布元を参照してください。GNM Trackerの独自コードは [Apache-2.0](LICENSE) です。モデルとサンプルの出典は [THIRD_PARTY.md](THIRD_PARTY.md) にあります。
