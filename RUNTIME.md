# GNM Tracker 0.54.3 の初回セットアップと利用条件

Visual C++ x64（14.52.37025以上）が揃っていれば、標準のHybridは追加ダウンロードなしで導入できます。不足時だけMicrosoftから約19 MBを取得し、SHA-256照合後にインストールします。管理者の承認や再起動を求められることがあります。修復用に payload を残してください。

## Microsoft製コンポーネント

[Microsoft Visual C++ x64 ランタイム](https://learn.microsoft.com/ja-jp/cpp/windows/latest-supported-vc-redist) は別途必要なシステム部品です。インストーラーやランタイムDLLは同梱していません。セットアップに進むと、不足時のMicrosoft公式からの取得とMicrosoftの条件による導入を許可します。自動再起動は行いません。オフラインで使う場合は事前に導入してください。無人インストールでは同意済みの場合に限り /ACCEPTGNMTERMS=1 を指定してください。

同梱のDirectMLには末尾のMicrosoftの条件と[第三者通知](licenses/DirectML-Notices.txt)が適用されます。オープンソースライセンスで認められた権利をこれらの条件で制限しません。

## 映像処理と対応ソース

カメラと動画にFFmpeg 9.1（LGPL 2.1以降）を使います。[原文](licenses/LGPL-2.1.txt)と[FFmpegの案内](https://ffmpeg.org/legal.html)を参照してください。公開時は本体と同じリリースの GNMTracker-0.54.3-ThirdParty-Sources.zip からQt、PySide6、Shiboken6、FFmpeg、PyAV、certifi、tqdmのソースとビルド手順を追加費用なしで入手できます。アプリの導入にこのZIPは不要です。

アプリ終了後、下記の実行環境の packages/av を退避し、同じABIとDLL名の互換ビルドへ置き換えてください。FFmpegやQtの調査、改変、再リンク、変更のデバッグに必要なリバースエンジニアリングを認めます。再起動時に失敗したら退避したフォルダーへ戻してください。関連部品を共有する他の版にも影響します。

Windows 11 x64 と DirectX 12 対応GPUを使います。初回は Hybrid（DirectML FP16）で合成動画をテストします。空き容量の目安は 2 GB です。カメラと外部送信は手動で開始します。

- **インストーラー版**　`GNMTracker-0.54.3-Setup-x64.exe` を開き、言語と利用条件を確認し、専用フォルダーにインストールします。
- **ZIP版**　新しい書き込み可能な場所にすべて展開し、`GNMTracker.exe` を起動します。右上で言語を選び、「利用条件を読む」で内容を確認して「同意して開始」を押します。「キャンセル」でダウンロードせずに終了できます。
- **表示言語**　初回はセットアップで選んだ言語で開きます。すでにアプリで保存した言語がある場合はそちらを優先します。起動後は右上のボタンで切り替えられます。
- **Visual C++ x64** 導入を中断した場合は通信と管理者の承認を確認して再起動してください。記録は runtime/vc-runtime.log にあります。
- **中断時**　同梱ファイルと空き容量を確認し、アプリを起動してください。導入済みのパッケージと生成済みのエンジンを再利用します。ログは `runtime/installer.log`、`runtime/setup.log` と `%LOCALAPPDATA%\GNMTracker\startup-v052.log` にあります。
- **共通データ**　同じWindowsユーザーの対応版は `%LOCALAPPDATA%\GNMTracker\shared` 以下の実行環境とモデルを再利用します。0.54.2以前からの更新では保存先のIDが変わり、旧ファイルを残したまま同梱データを展開します。[更新時の注意](docs/releases/v0.54.3.md)
- **アンインストール**　Windowsの「設定」→「アプリ」→「インストールされているアプリ」から削除します。ほかの版でも使うため、共有データとユーザー設定は残ります。すべての版で不要になった場合は、アプリとセットアップを終了し、`%LOCALAPPDATA%\GNMTracker\shared` だけを削除すると容量を戻せます。次回は再セットアップが必要です。親フォルダーには設定と認証情報があるため残してください。
- **共有**　配布には元のセットアップEXEまたは元のZIPを使用してください。セットアップ後のフォルダーには利用者が取得したソフトウェアや端末向けのデータが含まれます。

## 取得元と保存場所

- Hybrid・Mapperの重みと [GLRの改変版](THIRD_PARTY.md) を同梱しています。追跡の開始前にONNXのSHA-256を確認します。

- [GoogleのGNMモデルとOpenCVのYuNet](THIRD_PARTY.md)の標準構成は同梱済みです。原本の照合には [models.lock](packaging/models.lock) を使います。729点版の照合値は packaging/setup_runtime.py にあります。
- 標準は Python 3.12.10 と [実行ライブラリ](packaging/windows.lock) を同梱しています。`onnxruntime-directml` 1.24.4 が高性能GPUを優先して選びます。
- 以下の `<実行環境>` は `%LOCALAPPDATA%\GNMTracker\shared\runtime\<ID>` を指します。差し替えはこの環境を共有するすべての版に反映されます。

## Qt for Python 6.12.1（LGPLv3）

このアプリはQt、PySide6 Essentials、Shiboken6を画面表示に使用します。Copyright The Qt Company Ltd. and other contributors. 本構成ではLGPLv3の選択肢を利用します。ライセンス本文は [GNU LGPL v3](licenses/LGPL-3.0.txt) と [GNU GPL v3](licenses/GPL-3.0.txt) です。

QtプロジェクトのWindows用パッケージを同梱しています。アプリは共有ライブラリを動的に読み込みます。利用者はQtライブラリを調査・改変し、互換性のある版へ差し替え、改変版でアプリを実行できます。改変のデバッグに必要なリバースエンジニアリングを妨げる制限は設けません。

1. アプリを終了し、`<実行環境>/packages/PySide6` と `<実行環境>/packages/shiboken6` を退避します。
2. 同じ場所にWindows x64・Python 3.12および各モジュールのABIと互換性がある版を配置します。QtのDLLと `plugins` 以下の対応プラグインも揃えてください。
3. `runtime/ready` を残して `GNMTracker.exe` を起動します。通常起動時はライブラリの再取得、署名や固定ハッシュによる差し替えの拒否を行いません。動作しない場合は退避したフォルダーを戻せます。

[QtのLGPL案内](https://www.qt.io/development/open-source-lgpl-obligations) · [Qt for Pythonのライセンス](https://doc.qt.io/qtforpython-6/licenses.html) · [Qt 6.12.1のソース一式](https://download.qt.io/official_releases/qt/6.12/6.12.1/single/) · [サブモジュール別ソース](https://download.qt.io/official_releases/qt/6.12/6.12.1/submodules/) · [PySide6とShiboken6のソース](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.12.1-src/)

## その他のソフトウェア

[Python](https://www.python.org/downloads/release/python-31210/) は公式のWindows埋め込み版を使用します。導入した原文は `<実行環境>/python/LICENSE.txt` にあります。OpenCV、PyAVなどのライセンスは各パッケージの `*.dist-info` とその配布元を参照してください。GNM Trackerの独自コードは [Apache-2.0](LICENSE) です。モデルとサンプルの出典は [THIRD_PARTY.md](THIRD_PARTY.md) にあります。
