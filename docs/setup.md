# 環境構築と検証 / Setup

[日本語](../README.md) · [English](../README.en.md) · [依存コンポーネント](../THIRD_PARTY.md)

Windows 11 x64、DirectX 12 対応GPU、Python 3.12 x64、Git、uv、curl.exe を使用します。確認環境はPython 3.12.10です。

Use Windows 11 x64, a DirectX 12 GPU, Python 3.12 x64, Git, uv and curl.exe. Run these PowerShell commands in a fresh checkout. Use a dedicated virtual environment with only the DirectML edition of ONNX Runtime.

## 1. 依存関係 / Dependencies

新規フォルダーで実行します。既存のチェックアウトに変更がある場合は、そのまま上書きせず別の作業場所を使ってください。

```powershell
git clone https://github.com/google/GNM.git vendor/google-gnm
git -C vendor/google-gnm checkout --detach 69a73d4e70c0daacdb2af9e71cc8e52260868781

uv venv --python 3.12 .venv
uv pip install --system-certs --python .venv/Scripts/python.exe --no-deps -r requirements-lock.txt
```

[固定した依存関係](../requirements-lock.txt)の `ai-edge-litert==2.5.0` は `backports-strenum` を無条件で要求します。後者の対応Python表記が3.11未満のため、Python 3.12で `uv pip check` は互換性の警告を1件報告します。確認環境ではuvでの導入とLiteRTの読み込みができました。別の依存エラーがある場合はビルド前に確認してください。

LiteRT requests `backports-strenum` on Python 3.12 even though the package declares support for earlier versions. The commands install the pinned dependencies explicitly.

## 2. モデルと起動 / Models and launch

```powershell
.\.venv\Scripts\python.exe tools/download.py
.\.venv\Scripts\python.exe desktop.py
```

初回は `packaging/models.lock` に固定した5ファイルを取得してSHA-256を照合します。特徴点の検出には同梱の `src/edge-fp16.onnx` を使います。GPU向けの変換作業は不要です。普段の設定を分けるには、起動前にテスト用PowerShellで `$env:LOCALAPPDATA = Join-Path $PWD "qa\profile"` を設定します。

Download the five verified files and start the app. The bundled FP16 model runs directly on DirectML. To isolate preferences, set `$env:LOCALAPPDATA = Join-Path $PWD "qa\profile"` in a separate PowerShell session before launching.

## 3. 検証 / Verification

公開用の資料とパッケージ処理だけを確認する場合は、モデル取得前でも `.\.venv\Scripts\python.exe -m pytest -q tests/test_distribution.py` を実行できます。

全テストにはGoogle GNMのソースと、上で取得したモデルとメタデータが必要です。アプリを閉じて実行します。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe desktop.py --self-test
```

`--self-test` は合成動画とテスト用のローカルAPIを使います。成功時はルートに `self-test.json` を書き出します。起動エラーのログは `%LOCALAPPDATA%\GNMTracker\startup-v053.log` にあります。実カメラ、実際のVTSモデルやVBridgerとの連携は別途確認してください。

Additional checks after the full setup:

| コマンド引数（Pythonに渡すパス） | 処理 |
| --- | --- |
| `tools/benchmark_hybrid.py --fps 60` | 合成動画を720p・60 fpsで再生し、3秒間の準備後に30秒間の実追跡と遅延を測定 |
| `tools/check_cheeks.py` | 無表情の基準で左右の動きを確認。笑顔から始まるデモ1は別に登録結果を記録 |
| `tools/ui_check.py` | 合成動画で操作を検証し `qa/` に画面を保存 |
| `tools/parameter_catalog.py` | パラメーター一覧のHTMLとCSVを再生成 |

## 4. Windows版の作成 / Public Windows ZIP

高解像度の顔画像を縮小するCPU用DLLは任意です。Visual Studio の x64 Native Tools Command Prompt から
`.\.venv\Scripts\python.exe tools\build_area.py` を実行すると `native/area.cpp` をコンパイルできます。
作成した `native/gnm_area.dll` はローカル版、公開版の両方に同梱されます。未作成の場合は従来のOpenCV処理で動作します。

クリーンな公開版のGit作業ツリーと .NET Framework 4.x の64ビットC#コンパイラーを使います。配布用依存ファイルを用意し、`GNM_BUILD_CACHE` に検証済みキャッシュの場所を指定してください。手順は `docs/offline-build.md` にあります。公開版のMapperは `src/bundled_hybrid.npz` だけです。学習データ、個人用Mapper、セットアップ後のファイルは同梱しません。

```powershell
.\.venv\Scripts\python.exe tools/package.py
```

`dist/GNMTracker-0.55.0-Windows-x64.zip` と `.zip.sha256` が出力されます。既存のインストール済みフォルダーは参照しません。新しいフォルダーへ展開して起動し、初回セットアップと `GNMTracker.exe --self-test` の終了コード0を確認します。[ランタイムの取得とライセンス](../RUNTIME.md)を参照してください。

### インストーラーのビルド / Windows installer

[Inno Setup 6](https://jrsoftware.org/inno-setup)（確認版 6.7.3、英語と日本語の言語ファイルを含む）を用意し、上記の公開ZIPとSHA-256ファイルを作成した後に実行します。

```powershell
.\.venv\Scripts\python.exe tools/build_installer.py
```

`dist/GNMTracker-0.55.0-Setup-x64.exe` と `.exe.sha256` が出力されます。ビルドはZIPのハッシュと内容を検査し、専用の一時フォルダーに展開します。実行済みのアプリフォルダーは取り込みません。実行ファイルはコード署名していません。

通常起動では最初に言語を選びます。インストーラーの `/LANG=english` と `/LANG=japanese` で言語を指定できます。ZIP版の初回画面でも両方を試し、利用条件・進捗・初回起動の言語が一致することを確認します。セットアップはアプリの `runtime/setup-language` に `en` または `ja` を保存します。本体で選択済みの言語は更新時にも保持します。

- セットアップでDirectX 12とDXCoreを確認します。実際の推論は高性能GPUを優先し、合成動画で確認します。動作の確認と60 fpsで追跡できるかの測定は別に行います。
- EXE版・ZIP版ともにVisual C++ x64のDLLを確認し、不足時だけMicrosoftから取得してSHA-256を照合します。ログは `runtime/vc-runtime.log` です。
- Windows Sandboxの新規環境でインストーラーの終了コード、初回テスト、インストール後の自己テストを確認します。`self-test.json` の `hybrid.provider` が `DmlExecutionProvider`、特徴点数が729であることを確認します。
- `GNMTracker.exe --self-test` で合成動画を追跡します。通常起動し、Hybridの表示、モデル選択欄がないこと、デモの開始・停止を確認します。
- インストーラーとZIPは `%LOCALAPPDATA%\GNMTracker\shared` を共用します。キャッシュIDはPython、依存パッケージとモデルの固定情報から決まります。[更新時の注意](releases/v0.55.0.md)をご確認ください。

Use the original installer or untouched ZIP for distribution. Also publish the corresponding third-party source archive built with `python -m tools.package_sources <source-archives>`. Never redistribute a directory after setup.

### 開発機だけで使う共有ビルド

```powershell
.\.venv\Scripts\python.exe tools/build_host.py
.\.venv\Scripts\python.exe tools/package.py --local-only
.\dist\GNMTracker-0.55.0\GNMTracker.exe --self-test
```

ステップ2が必要です。ローカル版は `dist/_shared/runtime/` と `dist/_shared/models/` に内容のハッシュごとに1セットずつ保存します。各アプリには `shared.json` で参照先を記録します。別ドライブに移す場合はアプリと同じ階層に `_shared` も移します。開発用フォルダーは第三者に配布しないでください。0.38の旧フォルダーが残っている場合、完全一致する大容量ファイルは可能なときにハードリンクで再利用します。共有ファイルの直接編集は避けてください。

Local builds require step 2. Keep `dist/_shared` alongside the app directories. Each app uses `shared.json` to locate its runtime and Hybrid files. These developer builds are for local use only.

## 開発用の補足

- `src/` は本体、`tests/` は自動テスト、`tools/` は取得・構築・検証用です。
- `tools/vts_profile.py` は特定のパラメーター構成を前提にした開発用の変換例です。通常の接続には不要です。使う場合はVTSを閉じ、`$env:GNM_VTS_PROFILE_SOURCE = "ExampleModel"` の値を元モデルのフォルダー名に変更します。環境変数が未設定なら、ルートの `vts-profile.local.txt`（任意、UTF-8で元のフォルダー名だけを1行で保存、Git対象外）を参照します。既存の割り当てが一致する場合に限り、別フォルダーを作成します。
- 不具合の報告にはバージョン、GPU、ドライバー、再現手順を添えてください。実写、認証情報、個人のモデル、端末名、IPアドレスを含むログや設定は共有前に除いてください。
