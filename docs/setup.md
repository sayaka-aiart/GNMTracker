# 環境構築と検証 / Setup

[日本語](../README.md) · [English](../README.en.md) · [依存コンポーネント](../THIRD_PARTY.md)

Windows 11 x64、Python 3.12 x64、Git、uv、curl.exe、TensorRT 10.16（CUDA 13）を使えるNVIDIA GPUとドライバーが必要です。確認環境はPython 3.12.10とGeForce RTX 4070です。CPUのみの起動やほかのGPUでの動作は未検証です。

Run the following PowerShell commands from the extracted project root. Use Windows 11 x64, Python 3.12 x64, Git, uv, curl.exe and an NVIDIA GPU with a driver compatible with TensorRT 10.16 and CUDA 13. Allow space for the downloaded models, intermediate ONNX files and locally compiled engines.

## 1. 依存関係 / Dependencies

新規フォルダーで実行します。既存のチェックアウトに変更がある場合は、そのまま上書きせず別の作業場所を使ってください。

```powershell
git clone https://github.com/google/GNM.git vendor/google-gnm
git -C vendor/google-gnm checkout --detach 69a73d4e70c0daacdb2af9e71cc8e52260868781
git clone https://github.com/obraia/gnm-live.git vendor/gnm-live
git -C vendor/gnm-live checkout --detach 60e15f7dd43aa30675a88060b123829c7febedc4

uv venv --python 3.12 .venv
uv pip install --system-certs --python .venv/Scripts/python.exe -r requirements-lock.txt
```

[固定した依存関係](../requirements-lock.txt)の `ai-edge-litert==2.5.0` は `backports-strenum` を無条件で要求します。後者の対応Python表記が3.11未満のため、Python 3.12で `uv pip check` は互換性の警告を1件報告します。確認環境ではuvでの導入とLiteRTの読み込みができました。別の依存エラーがある場合はビルド前に確認してください。

Known metadata issue: LiteRT requires `backports-strenum` even on Python 3.12. Its declared Python range causes one `uv pip check` warning.

## 2. モデルと起動 / Models and launch

```powershell
.\.venv\Scripts\python.exe tools/download.py --large
.\.venv\Scripts\python.exe tools/build.py edge gmr gmr_stream large
.\.venv\Scripts\python.exe desktop.py
```

初回はGoogleのモデルとYuNetをダウンロードし、SHA-256を照合します。Googleのモデルは取得時の配布元マニフェスト、YuNet本体はスクリプトに記載したハッシュと照合します。上記で5つの推論モードを準備できます。GPUやTensorRTを変更して読み込めなくなった場合は、ビルドコマンドの末尾に `--force` を付けて再構築します。

The first two commands fetch and verify the models, then build engines on your GPU. Add `--force` to the build command to rebuild existing engines. Choose **デモ 1** and **トラッキング開始** to use a synthetic sample without a webcam.

## 3. 検証 / Verification

公開用の資料とパッケージ処理だけを確認する場合は、モデル取得前でも `.\.venv\Scripts\python.exe -m pytest -q tests/test_distribution.py` を実行できます。

全テストには上記の外部リポジトリ、モデル、エンジンのメタデータが必要です。アプリを閉じて実行します。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe desktop.py --self-test
```

`--self-test` は合成動画とテスト用のローカルAPIを使います。成功時はルートに `self-test.json` を書き出します。起動エラーのログは `%LOCALAPPDATA%\GNMTracker\startup-v052.log` にあります。実カメラ、実際のVTSモデルやVBridgerとの連携は別途確認してください。

Additional checks after the full setup:

| コマンド引数（Pythonに渡すパス） | 処理 |
| --- | --- |
| `tools/validate_engines.py` | LiteRTとTensorRTの出力差を `qa/engine-error.json` に記録 |
| `tools/ui_check.py` | 合成動画で操作を検証し `qa/` に画面を保存 |
| `tools/parameter_catalog.py` | パラメーター一覧のHTMLとCSVを再生成 |

## 4. Windows版の作成 / Public Windows ZIP

高解像度の顔画像を縮小するCPU用DLLは任意です。Visual Studio の x64 Native Tools Command Prompt から
`.\.venv\Scripts\python.exe tools\build_area.py` を実行すると `native/area.cpp` をコンパイルできます。
作成した `native/gnm_area.dll` はローカル版、公開版の両方に同梱されます。未作成の場合は従来のOpenCV処理で動作します。

ステップ1の準備を終えたGit作業ツリーで実行します。Windowsの.NET Framework 4.xに含まれる64ビットのC#コンパイラーを使います。公開ZIPとインストーラーの作成にはステップ2のモデル取得・変換は不要です。

```powershell
.\.venv\Scripts\python.exe tools/package.py
```

`dist/GNMTracker-0.52.4-Windows-x64.zip` と `.zip.sha256` が出力されます。既存のインストール済みフォルダーは参照しません。新しいフォルダーへ展開して起動し、初回セットアップと `GNMTracker.exe --self-test` の終了コード0を確認します。[ランタイムの取得とライセンス](../RUNTIME.md)を参照してください。

### インストーラーのビルド / Windows installer

[Inno Setup 6](https://jrsoftware.org/inno-setup)（確認版 6.7.3、英語と日本語の言語ファイルを含む）を用意し、上記の公開ZIPとSHA-256ファイルを作成した後に実行します。

```powershell
.\.venv\Scripts\python.exe tools/build_installer.py
```

`dist/GNMTracker-0.52.4-Setup-x64.exe` と `.exe.sha256` が出力されます。ビルドはZIPのハッシュと内容を検査し、専用の一時フォルダーに展開します。実行済みのアプリフォルダーは取り込みません。実行ファイルはコード署名していません。

通常起動では最初に言語を選びます。インストーラーの `/LANG=english` と `/LANG=japanese` で言語を指定できます。ZIP版の初回画面でも両方を試し、利用条件・進捗・初回起動の言語が一致することを確認します。セットアップはアプリの `runtime/setup-language` に `en` または `ja` を保存します。本体で選択済みの言語は更新時にも保持します。

- [TensorRT 10系の対応表](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/support-matrix.html)と[CUDA互換性](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)を参照し、CUDAデバイス0のCompute Capability 7.5以上とドライバーのCUDA 13以上の対応を確認します。個別のGPU・ドライバーの組み合わせはエンジン作成と動作確認で判定します。
- EXE版・ZIP版ともに、Pythonの準備前にVisual C++ x64のDLLを確認します。不足時のみMicrosoft配布のパッケージをSHA-256で検証し、管理者の承認を求めます。記録は `runtime/vc-runtime.log` に残ります。長いパスを含む変換用ライブラリの展開と削除にはWindowsの拡張パスを使います。
- インストール中は外部ランタイムの準備、モデルの取得と検証、ローカル変換、軽量用エンジン2種類（`edge` と `gmr_stream`）の作成、合成動画による軽量モードのテストを順に実施します。インストール先の `runtime/installer.log` と `runtime/setup.log` に記録されます。途中で失敗した場合は、接続・空き容量・ドライバーを確認してアプリを起動し、セットアップを再開します。
- 新規導入後、停止中に「モデル管理」で最小VRAMの表示を切り替え、追加の通信がないことを確認します。速度優先・毎フレームは `gmr`、高精度は `gmr` と `large` のうち未導入分を追加します。各追加後に `GNMTracker.exe --self-test` で利用可能な全モードを確認できます。従来の4エンジンを含む共有データも再利用します。
- 0.39以降はインストーラーとZIPで `%LOCALAPPDATA%\GNMTracker\shared` を共有します。実行ライブラリはPythonと依存パッケージの固定情報、モデルはGPU名・実行環境・モデルと変換ツールの照合情報で区別します。変換処理の互換性を変更する場合は `packaging/setup_runtime.py` の `model_key` の世代も更新します。アプリのアンインストールでは共通データとユーザー設定を保持します。

For distribution use only the original setup EXE or untouched Windows ZIP. Never repackage a folder after first launch.

### 開発機だけで使う共有ビルド

```powershell
.\.venv\Scripts\python.exe tools/build_host.py
.\.venv\Scripts\python.exe tools/package.py --local-only
.\dist\GNMTracker-0.52.4\GNMTracker.exe --self-test
```

ステップ2が必要です。ローカル版は `dist/_shared/runtime/` と `dist/_shared/models/` に内容のハッシュごとに1セットずつ保存します。各アプリには `shared.json` で参照先を記録します。別ドライブに移す場合はアプリと同じ階層に `_shared` も移します。開発用フォルダーは第三者に配布しないでください。0.38の旧フォルダーが残っている場合、完全一致する大容量ファイルは可能なときにハードリンクで再利用します。共有ファイルの直接編集は避けてください。

Local builds require step 2. Keep `dist/_shared` alongside the app directories. Public packages include the optional CPU expression Mapper and use a per-user cache for third-party models and runtimes. The first setup verifies the model and package hashes, builds the Edge and streaming GMR engines and tests Light. Enable Minimum VRAM in Models without another download. Models also installs the resident GMR and ViT-L engines on demand. Compatible updates reuse the cache.

## 開発用の補足

- `src/` は本体、`tests/` は自動テスト、`tools/` は取得・構築・検証用です。旧版のベンチマークやレポート用ツールには別途過去の計測データが必要なものがあります。
- `tools/vts_profile.py` は特定のパラメーター構成を前提にした開発用の変換例です。通常の接続には不要です。使う場合はVTSを閉じ、`$env:GNM_VTS_PROFILE_SOURCE = "ExampleModel"` の値を元モデルのフォルダー名に変更します。環境変数が未設定なら、ルートの `vts-profile.local.txt`（任意、UTF-8で元のフォルダー名だけを1行で保存、Git対象外）を参照します。既存の割り当てが一致する場合に限り、別フォルダーを作成します。
- 不具合を共有するときは、バージョン、GPU、ドライバー、選択した推論モード、再現手順を添えてください。実写、認証情報、個人のモデル、端末名、IPアドレスを含むログや設定は共有前に除いてください。
