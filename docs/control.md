# GNM Tracker のローカルAPIとMCP

起動中の GNM Tracker を同じ Windows ユーザーのアプリから操作します。HTTP と MCP は同じ画面と設定を共有します。

1. 画面上部の **外部操作** で **ローカルAPI を有効にする** にチェックを入れます。初期状態はオフです。次回も設定を引き継ぎます。
2. MCP を使う場合は **MCP 設定をコピー** を押します。設定ダイアログを閉じます。
3. 接続後は `gnm_status` と `gnm_sources` で状態と入力を確認します。カメラを使わずに試すには、一覧から「デモ」の ID を選びます。

**権限とデータ**　接続先は `127.0.0.1:17852` 固定です。トークンを読めるプロセスは、カメラの起動、設定の変更、基準の解除、表情データの取得、画面で設定済みの宛先への送信を実行できます。MCP クライアントがツールの結果を外部サービスに渡す場合があります。信頼できるクライアントだけを登録し、必要に応じて操作ごとの承認を設定してください。API は映像、音声、認証情報を返しません。任意のファイルパスや新しい送信先は指定できません。

**停止**　チェックを外すと待ち受けを終了し、現在のトークンを無効にします。進行中の送信や追跡も止めるときは、画面で「トラッキング停止」を押してください。複数のウィンドウで同じポートは使えません。

## MCP クライアント

コピーした JSON の `mcpServers` 内の `gnm-tracker` を既存の設定に追加します。既存のサーバーを上書きしないでください。クライアントによっては再起動が必要です。インストール先やバージョンが変わった場合は再度コピーします。

Codex でソース版を登録する例です。リポジトリ直下の PowerShell から実行します。

```powershell
codex mcp add gnm-tracker -- (Resolve-Path .\.venv\Scripts\python.exe).Path -I (Resolve-Path .\src\gnm_mcp.py).Path
```

MCP は標準入出力（stdio）で動きます。クライアントがブリッジを起動し、操作ごとにローカルAPIに接続します。アプリを終了してもツール一覧は取得できます。操作にはアプリの起動と API の有効化が必要です。公開インストーラー版ではセットアップ済みの Python を使います。開発用の凍結ビルドでは PATH 上に Python 3.10 以上が必要です。

## HTTP API

例として PowerShell から状態を読み取ります。API の起動ごとにトークンが変わります。値をログやコマンドライン、MCP 設定に貼り付けないでください。

```powershell
$base = 'http://127.0.0.1:17852/v1'
$token = Get-Content -Raw -LiteralPath "$env:LOCALAPPDATA\GNMTracker\local-api.token"
$headers = @{ Authorization = "Bearer $token" }
Invoke-RestMethod "$base/status" -Headers $headers
Invoke-RestMethod "$base/sources" -Headers $headers
```

滑らかさを変更する例です。カメラの設定は画面操作と同様に保存されます。デモ・動画の表情補正は一時的です。

```powershell
Invoke-RestMethod "$base/set_tuning" -Method Post -Headers $headers -ContentType 'application/json' -Body '{"smooth":35}'
```

## 操作一覧 / Operations

各行の HTTP パスは `/v1/` に続けます。POST の JSON 本文と MCP ツールの引数は共通です。読み取りに引数はありません。

| MCP | HTTP | 内容・引数 |
| --- | --- | --- |
| `gnm_status` | GET `status` | 追跡状態、顔の有無、送信、基準、Mapper、fps、解析時間、VRAM |
| `gnm_sources` | GET `sources` | 画面で選択可能な入力と ID、推論プリセット、出力モード、追跡上限 |
| `gnm_parameters` | GET `parameters` | 現在の滑らかさ、強さ、調整可能な全項目の名前と感度（%） |
| `gnm_expressions` | GET `expressions` | 最新の顔姿勢と表情値を1フレーム取得 |
| `gnm_set_input` | POST `set_input` | 停止中のみ。例 `{"source":2,"fps":60}`。1項目から指定可能。ID は一覧から選択 |
| `gnm_set_tracking` | POST `set_tracking` | `{"enabled":true}` で入力開始、`false` で送信も含め停止 |
| `gnm_set_output` | POST `set_output` | 送信停止中のみ。例 `{"mode":"vts"}` |
| `gnm_set_sending` | POST `set_sending` | `{"enabled":true}` で送信開始、`false` で送信停止 |
| `gnm_calibrate` | POST `calibrate` | `{"kind":"neutral"}` 正面、`eyes` 閉眼、`cheeks` 両頬、`clear` 基準解除 |
| `gnm_set_tuning` | POST `set_tuning` | 例 `{"smooth":38,"strength":110,"gains":{"jawOpen":120}}`。整数で順に 0～100、10～250、0～300。1項目から指定可能 |
| `gnm_set_mapper` | POST `set_mapper` | `{"mode":"bundled","hybrid_correction":true}` 同梱（補正指定は任意）、`standard` 標準、`personal` 読み込み済みまたは保存済みの個人用の採用項目。起動時の選択は維持 |

- `set_mapper` の `hybrid_correction` を指定できるのは `bundled` と `personal` のときです。`personal` では頬・口角・口の左右の7項目だけを補正します。省略時はそれぞれの保存設定に従います。`status` の `hybrid_correction` はHybridでの補正有効状態、`lip_contact_enabled` は同梱Mapperの補正が有効で正面登録も済んでいることを示します。いずれもその瞬間に口を閉じたかどうかの判定には使えません。
- Hybrid補正を有効にすると、頬の膨らみ、左右の口角の上げ下げ、口の左右移動も補正します。画面とAPI・MCPの `expressions.arkit` および各送信先で同じ補正値を使います。`native_openxr` は元の計測値です。
- 追跡方式はHybrid固定です。`set_input` には映像入力と追跡上限（60 / 30 / 20 fps）を指定できます。カメラの一覧更新後はIDを再確認してください。
- 出力は `vbridger`（表情強調）、`ifacial`、`vbridger_standard`、`vts`（直接）、`combined`（併用）、`vmc`。送信先や VTS の初回認証は画面で設定してください。
- 開始・停止・基準登録は非同期です。`tracking` は `stopped`、`waiting`、`running`、`stopping`、`error`。送信開始は `can_send`、基準登録は `face` が true になってから行います。`sending` は送信スイッチの状態です。受信側での反映も確認してください。閉眼と両頬は正面登録後に実行し、`calibration.pending` と各登録フラグを確認します。
- `latency_ms` は入力取得から解析完了までの時間です。`vram_mib` は Windows が報告するアプリの専用 GPU メモリ合計です。約1秒間キャッシュし、取得できない場合は null です。
- `expressions` は画面の最新値です。`sequence` は入力フレーム番号、`pose` は顔の回転 XYZ（度）、位置 XYZ（m）、右目と左目の回転 XYZ（度）の順です。`arkit` は52、`native_openxr` は計測値68、`openxr` は調整後の差分22、`gnm` は独自83項目です。取得できないグループは null です。計測値と調整後の値には重複があります。連続配信用には既存の外部出力を使用してください。
- Hybridでは送信停止中も、画面とAPI・MCPの `expressions.arkit.tongueOut` に送信先共通の舌出し補正が反映されます。`native_openxr.tongue_out` は元の計測値です。iPhone比較はこの補正をかける前の値を記録します。
- POST は `application/json`、最大 16 KiB。HTTP 400 は引数不正、401 は認証失敗、403 は接続元不正、409 は操作できない状態や未知の項目、503 は停止中や画面の応答待ちです。設定ダイアログや比較記録を閉じてから変更します。タイムアウト時は再試行前に状態を確認してください。

## English quick start

Enable **外部操作 → ローカルAPI**, copy the MCP configuration with **MCP 設定をコピー**, then close the dialog. Merge the `gnm-tracker` entry into your client's `mcpServers` map. For HTTP, use the PowerShell example above. Read `gnm_sources` before selecting an input. Wait for `gnm_status` to report `can_send` before starting transmission. Use `gnm_set_tracking` with `enabled` set to false to stop capture and transmission. Disabling the API alone leaves current tracking and output running. The token changes each time the API starts. Only grant access to trusted clients. They can start camera capture, read numeric facial motion, change settings and enable transmission to configured destinations.
