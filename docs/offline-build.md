# Windows 0.55.0 Visual C++ 自動確認版のビルド

標準 Hybrid を対象にする。ビルドには専用の作業ツリーを使う。GitHubの配布ファイルは上書きしない。

## 再配布対応版での準備

同梱のFFmpeg、PyAV、Qt、Shiboken、OpenCVの構成は [第三者ソースの手順](../packaging/source/README.md) を参照。新たに組み直す場合は、ソースZIPで指定したディレクトリから2本のビルドスクリプトを実行し、アプリのリポジトリに戻って python tools/prepare_runtime.py <そのディレクトリ> で7個の1gnm wheelを作る。ローカルビルドのピンは bundle:/// で始まる。既存の検証済みキャッシュを使う場合は再生成不要。ビルド内容を変更したら licenses/Components.txt のハッシュ、ソース一覧と通知も更新する。ソースZIPは packaging/sources.lock で入力を照合し、配布バイナリと同じリリースに掲載する。ソースの別添を初回起動で自動ダウンロードしない。

## ビルド環境

- Windows x64、Git、Python 3.12 と開発用依存パッケージ（NumPy、テストには pytest）、.NET Framework の C# コンパイラ、Inno Setup 6 を用意する。
- `vendor/google-gnm` に `tools/package_windows.py` の VENDORS で指定した Git オブジェクトが必要。変換済みの ONNX と Mapper のハッシュもビルド時に検証する。

```powershell
# 検証時は GNM_TRACKER_MODELS を開発用モデルのある場所に指定する。
python -m pytest -q tests/test_distribution.py tests/test_installer.py tests/test_model_sets.py tests/test_offline.py
python tools/package_windows.py
python tools/build_installer.py
python -m tools.package_sources <ソースアーカイブのディレクトリ>
```

各コマンドの終了コードが 0 であることを確認してから次に進む。インストーラーは同じ dist にある ZIP の payload 全45ファイルを再照合する。配布候補の SHA-256 はそれぞれの .sha256 に出力する。

## 確認項目

- 別々の Windows Sandbox で、Visual C++ 未導入時の公式取得と、導入済みでネットワークを切断した状態での追加取得なしの両方を試す。
- インストーラーはユーザー単位の登録、初回セットアップ、通常起動、再起動を確認。ZIP は日本語と空白を含む場所に全展開し、初回案内の日本語・英語、キャンセル、再実行、再起動を確認する。
- GNMTracker.exe --self-test の session、DmlExecutionProvider、729点、52項目を確認する。個人用Mapperと比較記録を持ち込まず、同梱MapperのSHA-256も確認する。
- 外部公開前に [Microsoft の再配布条件](https://learn.microsoft.com/en-us/visualstudio/releases/2026/redistribution)、[Qt](https://www.qt.io/development/open-source-lgpl-obligations)、[FFmpeg](https://www.ffmpeg.org/legal.html) を含む同梱物の表示、ライセンス原文、対応ソースの提供方法を確認する。Visual C++ の固定URL、バージョン、SHA-256を変更する場合は署名を確認し、6種類の必要なDLLと対応することを検証する。
