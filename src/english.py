"""English desktop translations, keyed by the Japanese UI source string."""

ENGLISH = {
    "既存近似": "Related control",
    "出力の左右": "Orientation",
    "反対方向": "opposite",
    "{0}（{1}）": "{0} ({1})",
    "{0}・{1}": "{1} {0}",
    "{0}を反転": "Invert {0}",
    "表示言語を切り替え": "Switch language",
    "・": ", ",
    "、": ", ",
    # Tracking and output
    "MP学習＋唇の接触補正": "MP and lip contact correction",
    "頬の膨らみ、左右の口角の上下、口の左右移動を補正します。\n唇を閉じて頬を膨らませている間の反応の落ち込みを抑えます。\n正面登録後は唇3か所の間隔から閉じ残りも補正します。\n目は実測で閉じたときだけ閉眼値を補います。追跡中にMediaPipeは動作しません。": (
        "Corrects cheek puff, mouth corner movement and sideways mouth motion.\nKeeps the response steady when you hold a cheek puff with your lips closed.\nAfter neutral calibration, checks three lip gaps for contact.\nStrengthens blinks only when the measured eyelids close. MediaPipe is not run during tracking."
    ),
    "映像取得から表情の計算までの時間です。補間出力の待ち時間は含みません。": (
        "Time from frame capture to expression estimates. Excludes the wait for interpolated output."
    ),
    "直近5秒の実追跡  {0}枚　平均 {1} ms　最大 {2} ms": "Last 5 s   {0} tracked frames   average {1} ms   peak {2} ms",
    "95%のフレームが {0} ms以内": "95% of frames within {0} ms",
    "　99%が {0} ms以内": "   99% within {0} ms",
    "起動用の独自Mapperを読み込めないため、標準方式で開始しました。": "Could not load the saved mapper. Using the default mapper.",
    "スタンバイ": "Ready",
    "iPhone 比較": "Compare iPhone",
    "独自Mapper": "Mapper",
    "外部操作": "API",
    "ローカルAPI と MCP の設定": "Local API and MCP settings",
    "接続ガイド": "Connection guide",
    "一覧を更新": "Refresh devices",
    "動画を開く": "Open video",
    "映像入力": "Video input",
    "自動": "Auto",
    "互換モード": "Compatibility",
    "カメラを開けない場合、OpenCV経由で接続します。": "Try OpenCV if the camera fails to open.",
    "動画の解像度・フレームレートを使用": "Use video resolution and frame rate",
    "露出を変更しない": "Keep camera exposure",
    "固定露出 1/64 秒（60 fps）": "Fixed 1/64 s (60 fps)",
    "固定露出 1/128 秒": "Fixed 1/128 s",
    "固定露出 1/256 秒": "Fixed 1/256 s",
    "60 fps のカメラ入力時だけ固定し、停止時に元の露出モードに戻します。暗いときは照明を増やすか「露出を変更しない」を選んでください。非対応機種では元の設定で続行します。": (
        "Locks exposure for 60 fps cameras only. Stopping restores the previous mode. If the image is dark, add light or select Keep camera exposure. Unsupported cameras keep their current settings."
    ),
    "推論モデル": "Model",
    "実追跡の上限です。60 fps 入力では追跡上限「60 fps」を推奨します。": (
        "Maximum tracking rate. For 60 fps input, use a 60 fps limit."
    ),
    "追跡上限": "FPS limit",
    "登録を解除": "Clear calibration",
    "基準の登録": "Calibration",
    "正面・無表情": "Neutral",
    "正面・無表情を登録": "Calibrate with a neutral face, looking straight ahead",
    "閉眼": "Eyes shut",
    "正面の登録後に押して、両目を約1.6秒閉じます。": "Calibrate Neutral first, then click here and close both eyes for about 1.6 seconds.",
    "両頬": "Cheeks",
    "「正面・無表情」の後に、笑わず唇を閉じて両頬を約1.8秒膨らませます。小さな膨らみの感度も左右別に合わせます。": (
        "After Neutral, close your lips and puff both cheeks for about 1.8 seconds without smiling. This sets sensitivity for each cheek separately."
    ),
    "トラッキング調整": "Tracking",
    "同梱・個人用Mapperでは、閉眼・目細め・見開きの小さな揺れも左右別に抑えます。\n素早いまばたきはそのまま反映します。0でスムージングをオフにします。": (
        "With bundled and personal mappers, smoothing also reduces small eyelid, squint and wide-eye fluctuations on each side.\nFast blinks still pass through. Set to 0 to disable smoothing."
    ),
    "表情の強さ": "Strength",
    "滑らかさ": "Smoothing",
    "表情ごとの調整": "Expression settings",
    "左右反転": "Mirror",
    "特徴点": "Mesh",
    "映像を隠す": "Hide video",
    "プレビューを左右反転します。VTS 直接接続と VMC の「プレビューに合わせる」では、送信の左右も連動します。": (
        "Mirror the preview. With Match preview, VTS Direct and VMC output follow this setting."
    ),
    "カメラの入力は続け、特徴点と線だけを表示します。": "Keep capturing video and show only landmarks and lines.",
    "プレビュー": "Preview",
    "実追跡": "Tracking",
    "顔を検出し、表情を計算できた入力の枚数です。補間は含みません。": "Frames with a detected face and computed expressions. Excludes interpolated frames.",
    "解析": "Latency",
    "入力": "Input",
    "投影誤差": "Error",
    "3Dモデルの投影と検出した2D特徴点の距離の中央値。表情の正解率ではありません。": (
        "Median distance between projected 3D landmarks and detected 2D landmarks. This measures alignment, not expression accuracy."
    ),
    "表情モニター": "Expressions",
    "視線・頭の角度": "Gaze and head pose",
    "上下": "Pitch",
    "左右": "Yaw",
    "傾き": "Roll",
    "トラッキング開始": "Start tracking",
    "送信先を編集": "Edit destination",
    "VBridger  ·  表情強調": "VBridger  ·  Enhanced",
    "VBridger  ·  標準": "VBridger  ·  Standard",
    "VTube Studio  ·  直接接続": "VTube Studio  ·  Direct",
    "VBridger ＋ VTS · 併用": "VBridger + VTS  ·  Hybrid",
    "VMC  ·  VRM アプリ": "VMC  ·  VRM apps",
    "併用時は VBridger の表情強調と、VTS API の眉・口角・口XY・頬・顎XYを同時に送ります。\n直接接続は同じPCの VTube Studio API に送ります。初回は接続許可が必要です。\n表情強調は送信時に頬・口すぼめ・視線の反応を強めます。\n標準は従来の出力です。どちらもこのPCの UDP 49983 に送ります。\nVMC は VRM モデルを使うアプリに、表情・頭の向き・視線を VMC Protocol で送ります。": (
        "Hybrid sends enhanced expressions to VBridger and brow, mouth corner, mouth XY, cheek and jaw XY data to the VTS API.\nDirect uses the VTube Studio API on this PC. Allow access on the first connection.\nEnhanced increases cheek, pucker and gaze response. Standard keeps the original response.\nBoth use local UDP port 49983. VMC sends expressions, head pose and gaze to VRM apps."
    ),
    "目元": "Eyes",
    "VTS 入力名": "VTS inputs",
    "モデル設定で使う入力名を検索・コピーします。": "Find and copy input names for the model settings.",
    "送信を開始": "Start output",
    "60 fps 補間": "60 fps interpolation",
    "30 fps カメラ向け。表情と姿勢を補間し、解析時間に合わせて送信の遅延を自動調整します。\n60 fps カメラや低遅延を優先する場合はオフにしてください。": (
        "For 30 fps cameras. Interpolates pose and expressions, automatically adjusting output delay to processing time.\nLeave off for 60 fps cameras or when low latency matters most."
    ),
    "「表情ごとの調整」→「GNM 独自」で送信項目を選択します。\nVTS の同じ接続で最大65項目を追加。初回は正面・無表情を登録してください。\nVMC では同じ名前の表情として送ります。": (
        "Choose channels under Expression settings → GNM custom.\nAdds up to 65 inputs to the same VTS connection. Calibrate Neutral first.\nVMC uses the same expression names."
    ),
    "OpenXR 差分": "OpenXR extras",
    "VTS に独立した22項目を追加送信します。初回は GNMXR で始まる入力を作成します。\n「表情ごとの調整」で各項目の動きと感度を確認できます。UDP は従来のままです。\nVMC では同じ名前の表情として送ります。VPOYO の舌4方向は常時変換し、ここでは残り18項目を追加します。": (
        "Adds 22 independent inputs to VTS. The first connection creates inputs beginning with GNMXR.\nInspect each channel and adjust sensitivity in Expression settings. UDP is unchanged.\nVMC uses the same expression names. VPOYO always converts four tongue directions, so this adds the other 18."
    ),
    "外部出力": "Output",
    "入力を選んでトラッキングを開始してください。": "Choose an input and start tracking.",
    "UDP   オフ": "UDP   Off",
    "比較の記録が終了してから独自Mapperを変更できます。": "Wait until comparison recording ends before changing the mapper.",
    " · 試験": " · Trial",
    " · 同梱": " · Bundled",
    " · 個人": " · Personal",
    "VTube Studio に直接送る場合\n\nVBridger の送信を止め、VTube Studio の API を有効にします（8001）。\n「VTube Studio · 直接接続」を選んでトラッキングを開始し、\n「送信を開始」を押します。初回は「GNM Tracker Direct」を許可してください。\n「左右設定」の初期値は「プレビューに合わせる」です。上部の「左右反転」で鏡像と元映像を切り替えます。\n横視線と顔の傾き Z は自動で VTS に合わせます。通常は個別の反転は不要です。\n「目元」で EyeOpen の入力範囲と、まばたき・目細め・見開きの強さを選べます。\n「VTS 入力名」で名前を確認し、VTS のモデル設定で出力に割り当てます。\n左右の頬や口角はモデル設定で MTDirect の入力を割り当てます。\n\n直接接続と VBridger ＋ VTS では「OpenXR 差分」をオンにすると、\nGNMXR で始まる22項目を VTS の入力に追加できます。\n左右の眉は GNMBrowY（上下）・Tilt（角度）・In（鼻側）に L / R を付けた入力です。\n「GNM 独自」は眉6項目を含め最大65項目です。超える場合は手動選択を優先します。\n\nVBridger と同じPCで使う場合\n\n1. VBridger 左下で「iFacialMocap」を選択。\n2. IP に 127.0.0.1 を入力し「iPhoneへ接続」。\n3. こちらで入力を選んでトラッキングを開始。\n4. 正面・無表情を登録し「送信を開始」。\n頬・口すぼめ・視線を強く出すには「表情強調」、従来の反応には「標準」を選択します。\n\n「VBridger ＋ VTS · 併用」はVTSのAPIを有効にし、\nモデル設定で口角・口・顎・頬の入力を割り当てます。\n初回は「GNM Tracker Corners」の接続を許可してください。\n\n60 fps カメラは追跡上限「60 fps」で補間オフ。30 fps カメラは送信前に「60 fps 補間」をオンにします。遅延の目標値は右下の送信表示にマウスを合わせると確認できます。\n\nその他の受信アプリには「iFacialMocap · UDP」を選び、受信側と同じIP・ポート・形式を設定します。基本は v1、UDP 49983 です。\n\n複数の宛先への同時送信は1回と数えます。受信の成否は相手側で確認してください。 送信先の変更は送信停止後にできます。\n\nQt / PySide6 / Shiboken6（LGPLv3）を使用しています。\nライセンスと差し替え方法は RUNTIME.md をご覧ください。": (
        "VTube Studio Direct\n\nStop output from VBridger and enable the VTube Studio API on port 8001.\nSelect VTube Studio · Direct, start tracking, then click Start output.\nOn first connection, allow GNM Tracker Direct in VTS.\nOrientation defaults to Match preview. Click Mirror to flip the preview and output together.\nHorizontal gaze and roll already follow VTS conventions. Individual flips are rarely needed.\nOpen Eyes to match the EyeOpen range and adjust blinks, squints and wide eyes.\nUse VTS inputs to find names, then assign them to outputs in VTS model settings.\nUse MTDirect inputs for individual cheeks and mouth corners.\n\nIn Direct or Hybrid, OpenXR extras adds 22 GNMXR inputs to VTS.\nEach brow has GNMBrowY (height), Tilt (angle) and In (toward the nose), with L/R suffixes.\nGNM custom supports up to 65 inputs including six for brows. Manual selections take priority.\n\nVBridger on this PC\n\n1. Select iFacialMocap in the lower left of VBridger.\n2. Enter 127.0.0.1 and click Connect to iPhone.\n3. Choose an input here and start tracking.\n4. Calibrate Neutral and click Start output.\nChoose Enhanced for stronger cheek, pucker and gaze response, or Standard for the original response.\n\nFor VBridger + VTS · Hybrid, enable the VTS API and assign the mouth corner, mouth, jaw and cheek inputs.\nAllow GNM Tracker Corners on the first connection.\n\nFor a 60 fps camera, set the limit to 60 fps and leave interpolation off. For 30 fps, turn on 60 fps interpolation before starting output. Hover over the output status for the target delay.\n\nFor other apps, select iFacialMocap · UDP. Match the receiver IP, port and format. The default is v1 on UDP 49983.\n\nSending to multiple destinations counts as one update. Check reception in the receiving app. Stop output before editing destinations.\n\nUses Qt, PySide6 and Shiboken6 (LGPLv3). See RUNTIME.md for licenses and replacement instructions."
    ),
    "デモ {0}   /   GNM サンプル": "Demo {0}   /   GNM sample",
    "動画を選択": "Select video",
    "動画 (*.mp4 *.mkv *.avi *.mov *.webm *.m4v)": "Videos (*.mp4 *.mkv *.avi *.mov *.webm *.m4v)",
    "正面": "Neutral",
    "を登録済み": " calibrated",
    "。頬の調整には正面を再登録してください。": ". Repeat Neutral before calibrating cheeks.",
    "「正面・無表情」を押して約1.2秒静止します。": "Click Neutral and hold still for 1.2 s.",
    "正面を向き、口を閉じて約1.2秒お待ちください。": "Face forward and keep your mouth closed for about 1.2 seconds.",
    "両目を約1.6秒閉じてください。閉じ幅を左右別々に測ります。": "Close both eyes for about 1.6 seconds to measure each eyelid separately.",
    "正面で唇を閉じ、笑わずに両頬を約1.8秒膨らませてください。": (
        "Face forward, close your lips and puff both cheeks for about 1.8 seconds without smiling."
    ),
    "正面・無表情の登録を解除しました。": "Neutral calibration cleared.",
    "設定を保存できません。{0}": "Could not save settings. {0}",
    "GNM 独自 {0}": "GNM custom {0}",
    "VTS カスタム入力　{0} / 100": "VTS custom inputs   {0} / 100",
    "（眉は手動選択）": " (select brows manually)",
    "眉・口角・口XY・頬・顎XY  /  16項目": "Brows, corners, mouth XY, cheeks and jaw XY  /  16",
    "基本 16 ＋ OpenXR 22項目": "16 base inputs + 22 OpenXR",
    "VTS 接続中": "Connecting to VTS",
    "VTS   オフ": "VTS   Off",
    "眉6項目を含む  /  VTS API を有効に": "Includes 6 brow inputs  /  Enable the VTS API",
    "VPOYO 視線＋舌": "VPOYO gaze + tongue",
    "VPOYO 舌4方向": "VPOYO tongue (4 directions)",
    "{0}   /   UDP {1}   /   {2}\n表情 {3} 項目": "{0}   /   UDP {1}   /   {2}\n{3} expressions",
    "  ＋  頭": "  +  head",
    "  ＋  目": "  +  eyes",
    "127.0.0.1   /   UDP 49983   /   iFacialMocap v1\nVBridger 側で「iPhoneへ接続」を選択": (
        "127.0.0.1   /   UDP 49983   /   iFacialMocap v1\nSelect Connect to iPhone in VBridger"
    ),
    "   /   左頬": "   /   Left cheek",
    "   /   右頬": "   /   Right cheek",
    "追跡": "Tracking",
    "連動": "Linked",
    "元映像": "Original",
    "鏡像": "Mirrored",
    "左右設定 · ": "Flip · ",
    "個別": "Custom",
    "個別反転　": "Extra flips   ",
    "個別反転なし": "No extra flips",
    "まばたき・目細め・見開きの調整\n": "Blink, squint and wide-eye response\n",
    "送信を停止": "Stop output",
    "VTS   接続中": "VTS   Connecting",
    "VTube Studio に接続しています。": "Connecting to VTube Studio.",
    "UDP   送信準備中": "UDP   Starting",
    "表情と姿勢の数値を送信中です。受信アプリで動きを確認してください。": "Sending expressions and pose. Check the receiving app for movement.",
    "送信を停止しました。": "Output stopped.",
    "トラッキング停止": "Stop tracking",
    "トラッキングを開始すると、ここに映像が表示されます": "Start tracking to see the preview",
    "停止中": "Stopping",
    "準備中": "Starting",
    "GNM Head を読み込んでいます…": "Loading GNM Head…",
    "初回はモデルの読み込みに数秒かかります。": "Loading the models for the first time may take a few seconds.",
    "VTube Studio が表情と姿勢のデータを受理しました。": "VTube Studio accepted expression and pose data.",
    "入力待ち": "Waiting",
    "VTS   入力待ち": "VTS   Waiting for input",
    "UDP   入力待ち": "UDP   Waiting for input",
    "両頬の張りを測れませんでした。正面で両頬を膨らませたまま再度お試しください。": (
        "Could not measure both cheeks. Face forward and try again while holding both cheeks puffed."
    ),
    "両目の閉じ幅が足りません。両目を閉じたまま再度お試しください。": "Eyes did not close far enough. Keep both eyes closed and try again.",
    "左右それぞれの頬の膨らみを登録しました。": "Calibrated each cheek separately.",
    "両まぶたの閉じ幅を登録しました。": "Calibrated both eyelids.",
    "正面・無表情を登録しました。": "Neutral pose calibrated.",
    "正面を登録しました。頬の基準は唇を閉じて再登録してください。": "Neutral pose calibrated. Repeat with lips closed to calibrate your cheeks.",
    "動画の補正は一時的な設定です。": " Video calibration lasts for this session only.",
    "トラッキングが止まりました。": "Tracking stopped. ",
    "開始できませんでした。": "Could not start tracking. ",
    "トラッキングと外部出力を停止しました。": "Tracking and output stopped.",
    "正面を向いて無表情を登録すると、顔の向きと表情の基準を調整できます。": "Face forward and calibrate Neutral to set your baseline pose and expression.",
    "顔を探索中": "Searching",
    "登録中": "Calibrating",
    "トラッキング中": "Tracking",
    "入力  {0} fps": "Input  {0} fps",
    "実入力  {0} fps": "Capture  {0} fps",
    "映像の入力サイズと読み取り速度": "Input resolution and capture rate",
    "口 {:+.2f} / {:+.2f}   顎 {:+.2f} / {:+.2f}": "Mouth {:+.2f} / {:+.2f}   Jaw {:+.2f} / {:+.2f}",
    "UDP   送信エラー・再試行中": "UDP   Send failed · Retrying",
    "追跡は続けています。送信先を確認してください。\n": "Tracking continues. Check the destination.\n",
    "VTS   再接続中": "VTS   Reconnecting",
    "追跡は続けています。VTube Studio が応答すると送信を再開します。": "Tracking continues. Output will resume when VTube Studio responds.",
    "うち補間 {0} 回": "{0} interpolated",
    "追跡に同期": "Tracking sync",
    "VTS   応答待ち": "VTS   Waiting for response",
    "{0}  {1} fps    {2} 回  /  {3}": "{0}  {1} fps    {2} updates  /  {3}",
    "VTube Studio が受理した回数 {0} 回。": "VTube Studio accepted {0} updates.",
    "送信 {0} パケット。複数の宛先への同時送信は1回と数えます。": "Sent {0} packets. Sending to multiple destinations counts as one update.",
    "\n映像取得から送信までの目標 {0} ms（自動調整）": "\nTarget capture-to-output delay   {0} ms (adaptive)",
    # Preview and meters
    "顔を探しています": "Looking for a face",
    "正面で無表情を保ってください   {0}%": "Face forward and stay neutral   {0}%",
    "両目を閉じてください   {0}%": "Close both eyes   {0}%",
    "唇を閉じて両頬を膨らませてください   {0}%": "Close your lips and puff both cheeks   {0}%",
    "左まぶた": "L eyelid",
    "右まぶた": "R eyelid",
    "口の開き": "Jaw open",
    "唇の閉じ": "Lip seal",
    "口すぼめ": "Pucker",
    "唇の突出": "Funnel",
    "左口角": "L corner",
    "右口角": "R corner",
    "左頬の張り": "L puff",
    "右頬の張り": "R puff",
    "眉上げ": "Brow up",
    "舌出し": "Tongue out",
    "左右は本人基準です。頬の張りは左右別に推定し、標準では強い側を送ります。": (
        "Left and right are from your perspective. Cheek puff is estimated separately for each side. By default the stronger value is sent."
    ),
    "本人から見た視線の方向。水色の輪が左目、紫の点が右目です。": (
        "Gaze from your perspective. The cyan ring is your left eye and the purple dot is your right eye."
    ),
    # Destinations and expression settings
    "送信先の設定": "Output settings",
    "iFacialMocap 互換  /  UDP": "iFacialMocap compatible  /  UDP",
    "もう1つの受信アプリにも送る": "Send to a second app",
    "メインの送信先": "Primary destination",
    "v1   ハイフン": "v1   Hyphen",
    "v2   アンパサンド": "v2   Ampersand",
    "強い側（標準）": "Stronger side (default)",
    "左頬のみ": "Left cheek only",
    "右頬のみ": "Right cheek only",
    "cheekPuff に送る値（本人基準）": "cheekPuff value (your left/right)",
    "同じPCでは 127.0.0.1 を使用します。複数のアプリで受ける場合は、\n受信側もそれぞれ別のポートに設定してください。\n\nUDPで送るのは顔・眼球の向き、頭の位置、表情の数値です。\n別PCに送る場合は信頼できるLAN内の宛先を指定してください。": (
        "Use 127.0.0.1 on this PC. For multiple apps, set a different\nport for each receiver.\n\nUDP sends head pose, gaze, position and expression values.\nFor another PC, use an address on a trusted LAN."
    ),
    "VBridger の初期値": "VBridger defaults",
    "キャンセル": "Cancel",
    "適用": "Apply",
    "IPv4アドレスを確認してください。例  127.0.0.1": "Check the IPv4 address. Example  127.0.0.1",
    "同じ宛先に重複して送信できません。": "Both destinations are the same. Choose a different address or port.",
    "自然  ·  VTS 入力 0.165 ～ 0.565": "Natural  ·  VTS input 0.165 – 0.565",
    "自然  ·  VTS 入力 0 ～ 1": "Natural  ·  VTS input 0 – 1",
    "従来  ·  0.46 の開閉": "Legacy  ·  v0.46 response",
    "通常時の開き": "Resting openness",
    "閉じる感度": "Closing sensitivity",
    "目細めの強さ": "Squint strength",
    "見開きの強さ": "Wide-eye strength",
    "VTube Studio  ·  直接接続の目元": "VTube Studio  ·  Direct eye settings",
    "目の開閉": "Eye response",
    "モデルの EyeOpenLeft / Right の入力範囲に合わせて選びます。\n送信中もすぐに反映されます。VTS 側の設定は変更しません。": (
        "Match the EyeOpenLeft / Right input range on your model.\nChanges take effect immediately, even during output. VTS settings stay unchanged."
    ),
    "自然では左右別々に、まばたき・目細め・見開きを組み合わせます。\n従来ではまばたきだけで開閉し、目細めは個別に送ります。": (
        "Natural combines blinks, squints and widening for each eye.\nLegacy uses only blinks for closure and sends squint separately."
    ),
    "初期値に戻す": "Reset defaults",
    "閉じる": "Close",
    "プレビューに合わせる": "Match preview",
    "元映像に合わせる": "Match source",
    "鏡像にする（元映像の左右をすべて反転）": "Mirror all left/right movements",
    "トラッキング設定に従う": "Follow tracking settings",
    "視線の左右": "Horizontal gaze",
    "顔の傾き Z": "Head roll Z",
    "顔の左右向き X": "Head yaw X",
    "顔の横移動": "Horizontal head position",
    "口の横移動": "Horizontal mouth position",
    "顎の横移動": "Horizontal jaw position",
    "VTube Studio  ·  直接接続の左右設定": "VTube Studio  ·  Direct orientation",
    "「プレビューに合わせる」では、画面上部の「左右反転」で映像とモデルが一緒に切り替わります。": (
        "With Match preview, the Mirror button flips the video and model together."
    ),
    "左右の基準": "Orientation",
    "鏡像では顔の向き・傾き・横移動と視線が反転し、ウインク・眉・口角・頬も左右が替わります。\n横視線と顔の傾き Z は VTS の標準設定に合わせて変換します。通常は下のチェックは不要です。": (
        "Mirroring flips head direction, roll, horizontal motion and gaze, and swaps winks, brows, mouth corners and cheeks.\nHorizontal gaze and roll already follow VTS conventions. You can usually leave the boxes below unchecked."
    ),
    "追加で反転する項目": "Additional flips",
    "未反転の正面映像では本人の右目（R）が画面左、鏡像では画面右に見えます。": (
        "Facing the camera, your right eye (R) appears on the left in the original video and on the right when mirrored."
    ),
    "追加の反転を解除": "Clear extra flips",
    "プレビュー　{0}　　　VTS　{1}": "Preview   {0}       VTS   {1}",
    "VTube Studio  ·  直接接続の入力名": "VTube Studio  ·  Direct inputs",
    "送信する入力": "Active inputs",
    "入力候補": "Available inputs",
    "開いた時点の接続内容": "Connection snapshot when opened",
    "接続後に開くと使用可能な入力だけを表示": "Open after connecting to see active inputs only",
    "VTS の「モデル設定」で下の入力名を選び、モデルの出力に割り当てます。\n横視線の例　EyeRightX  →  ParamEyeBallX　　出力名はモデルにより異なります。": (
        "In VTS model settings, pick an input name below and assign it to a model output.\nFor example, horizontal gaze can use EyeRightX → ParamEyeBallX. Output names depend on the model."
    ),
    "動き・入力名で検索　例　横視線 / 頬 / EyeRightX": "Search by movement or input name, e.g. gaze, cheek or EyeRightX",
    "動き": "Movement",
    "範囲・単位": "Range / unit",
    "入力名はコピーできます。変更は送信停止後に「割り当て」で行います。": "Copy input names here. Stop sending and open Mapping to edit them.",
    "送信する入力がありません。割り当てを確認してください。": "No inputs to send. Check the output mapping.",
    "VTS の送信名を確認してください。登録済みの入力は「VTS から取得」で選べます。": "Check the input names. Use Read from VTS to select registered inputs.",
    "割り当て": "Mapping",
    "割り当て ●": "Mapping ●",
    "割り当て　{0}": "Mapping · {0}",
    "送信を停止して、送信名・範囲・反転・送信の有無を設定します。": "Stop sending to edit names, ranges, inversion and enabled outputs.",
    "送信パラメーターの割り当て": "Output mapping",
    "VTS から取得": "Read from VTS",
    "別の名前で適用すると、元のプリセットを残して保存します。": "Enter a new name to save a copy when you apply.",
    "削除": "Delete",
    "プリセット": "Preset",
    "モデル名・保存名": "Model / preset name",
    "読み込み": "Import",
    "書き出し": "Export",
    "動き・標準名・送信名で検索": "Find motion, source or output",
    "現在の候補": "Current",
    "変更した項目": "Customized",
    "全項目": "All channels",
    "展開": "Expand",
    "折りたたむ": "Collapse",
    "標準名": "Original name",
    "送信名": "Output name",
    "状態": "Status",
    "この項目を送信": "Send this channel",
    "反転": "Invert",
    "出力範囲を指定": "Set output range",
    "最小値": "Minimum",
    "最大値": "Maximum",
    "この項目を戻す": "Reset this channel",
    "対象外": "Inactive",
    "変更済み": "Edited",
    "表示 {0} 項目": "{0} shown",
    "{0} 項目": "{0} channels",
    "VTS 登録済み　{0}": "Registered in VTS   {0}",
    "未登録の名前は送信時に作成します。半角英数字4〜32文字。": "New names are created when sending starts. Use 4–32 ASCII letters or digits.",
    "登録済みの入力を選ぶか、送信名を入力します。": "Choose a registered input or enter a name.",
    "受信側の表情名を入力します。値の範囲は 0〜1 です。": "Enter the receiver’s expression name. Values range from 0 to 1.",
    "現在の送信対象外です。OpenXR・GNM 独自・送信先の設定を確認してください。": "Inactive. Check OpenXR, GNM custom channels or the destination settings.",
    "この項目の値は送りません。受信側の設定は残ります。": "No value is sent for this channel. The receiver keeps its settings.",
    "反転すると、入力の最小値と最大値に対応する出力が入れ替わります。": "Invert swaps the output values for the minimum and maximum inputs.",
    "VTS の送信名は半角英数字4〜32文字です。": "Use 4–32 ASCII letters or digits for a new VTS input.",
    "送信名は80文字以内です。前後の空白と制御文字は使えません。": "Use up to 80 characters without control characters or leading or trailing spaces.",
    "この形式で使えない項目が含まれています。": "This file contains channels outside the selected format.",
    "送信先の種類または VMC の表情形式が異なります。": "Destination type or VMC expression format does not match.",
    "割り当てファイルの形式を確認してください。": "Check the mapping file format.",
    "最小値は最大値より小さくしてください。": "Minimum must be less than maximum.",
    "送信名が重複しています。一方をオフにするか名前を変えてください。": "Duplicate output. Disable one channel or choose a different name.",
    "未使用の保存名を80文字以内で入力してください。": "Choose a unique preset name of up to 80 characters.",
    "変更 {0} 項目　別の保存名で適用すると、プリセットを複製できます。": "{0} edited. Apply with a new name to save a copy.",
    "マイ設定": "My preset",
    "標準設定": "Default",
    "割り当てを読み込む": "Import mapping",
    "割り当てを書き出す": "Export mapping",
    "ファイルを読み込めません。": "Could not read the file.",
    "ファイルを保存できません。": "Could not save the file.",
    "割り当てを書き出しました。": "Mapping exported.",
    "登録済み {0} 件": "{0} registered",
    "その他": "Other",
    "高さ・角度": "Height and angle",
    "まばたき・視線": "Blink and gaze",
    "開閉・口角・唇": "Opening, corners and lips",
    "頬の膨らみ・小鼻": "Puff and nostrils",
    "顎の開き・左右": "Jaw opening and shift",
    "舌出し・上下左右": "Extension and direction",
    "頭の向き・位置": "Head rotation and position",
    "グループから選択": "Choose a group",
    "01   項目を選ぶ": "01   Select a channel",
    "見出しを開いて動きを選びます。検索すると一致するグループだけが開きます。": "Open a group to select a motion. Searching expands matching groups.",
    "02   送信名を合わせる": "02   Match the output name",
    "「VTS から取得」で登録済みの入力を選べます。新しい名前は送信開始時に登録します。": "Use Read from VTS to select a registered input. New names are created when sending starts.",
    "受信側の表情名を入力します。骨の名前や送信先は変更されません。": "Enter the receiver’s expression name. Bone names and destination stay the same.",
    "03   モデル別に保存": "03   Save per model",
    "保存名を入力して「適用」を押します。プリセットは手動で切り替えられます。": "Enter a name and click Apply. Switch presets manually when you change models.",
    "OpenXR 差分   22": "OpenXR extras   22",
    "GNM 独自   83": "GNM custom   83",
    "OpenXR 計測値   68": "OpenXR raw   68",
    "このタブを100%に戻す": "Reset tab to 100%",
    "全部位": "All regions",
    "選択中": "Selected",
    "優先": "Priority",
    "眉": "Brows",
    "目": "Eyes",
    "口": "Mouth",
    "歯・顎": "Teeth / jaw",
    "頬・鼻": "Cheeks / nose",
    "舌": "Tongue",
    "実験": "Experimental",
    "を反転": " reversed",
    "頭の回転": "Head rotation",
    "左右を iPhone に合わせる": "Match iPhone orientation",
    "顔の左右回転・傾き・位置と、両目・口・顎・左右の表情をまとめて反転します。カメラが鏡像の場合や従来のモデルで動きが逆になる場合はオフにしてください。プレビュー映像と OpenXR 計測値は変わりません。": (
        "Flips head yaw, roll and position as well as gaze, mouth, jaw and left/right expressions. Turn off for a mirrored camera or if an older model moves in reverse. Preview and raw OpenXR readings are unaffected."
    ),
    "目・眉・頬・口元を補正": "Refine eyes, brows, cheeks and mouth",
    "正面を登録すると、両頬の小さな変化と唇の形から、頬の膨らみと口すぼめを区別します。両頬を登録済みの場合はその測定範囲を優先します。\n口を閉じて片側へ圧が移る動きから、頬の膨らみ始めを補います。\n上を見たときは直前のまぶたの縮みも使い、目の細め方を左右別に補正します。\n上まつげの揺れを抑え、わずかな見開きが続くと左右別に感度を戻します。\nまばたきとはっきりした見開きにはすぐに反応します。\n眉下げや、唇の閉じ方に応じた口の開きも補正します。\n眉・まぶた・頬の動きを左右別に確認し、笑顔とえくぼ、唇の押し合わせと口の横移動を区別します。\n口と顎の左右の動きや顔の傾きに伴う口角下げを調整します。": (
        "Neutral calibration uses subtle cheek and lip changes to distinguish cheek puff from lip pucker. Cheek calibration takes priority when available.\nPressure shifting to one side with lips closed helps detect the onset of a puff.\nWhen looking up, recent eyelid motion helps estimate squint on each side.\nSmall lash movements are smoothed. Sustained slight widening restores sensitivity independently per eye.\nBlinks and pronounced widening still respond immediately.\nCorrections also cover brow lowering and mouth opening based on lip closure.\nEach side is evaluated separately to distinguish smiling from dimpling and lip pressure from sideways movement.\nMouth and jaw movement and head tilt are taken into account when estimating a frown."
    ),
    "優先 18": "Priority 18",
    "標準 65": "Default 65",
    "VTS 送信候補": "VTS channels",
    "選択解除": "Clear selection",
    "上限は65項目です。VTS登録後に選択を外しても登録済みの入力は残ります。": (
        "Up to 65 channels. Deselecting a channel leaves its registered VTS input in place."
    ),
    "ARKit に該当なし": "No ARKit equivalent",
    "VTS の入力名（選択してコピーできます）": "VTS input name (select to copy)",
    "{0} / {1}　正方向は{2}\n{3}": "{0} / {1}   Positive direction: {2}\n{3}",
    "全項目一覧": "All channels",
    "一覧を開けませんでした。アプリのフォルダー内の parameters.csv を確認してください。": "Could not open the list. Check parameters.csv in the app folder.",
    "動き・VTS 入力名で絞り込み  例  舌 / lip / GNMXR": "Filter by movement or VTS input, e.g. tongue, lip or GNMXR",
    "名前で絞り込み  例  eyeBlink / mouth / jaw": "Filter by name, e.g. eyeBlink, mouth or jaw",
    "右端は VTS の入力名です。直接接続または併用で「OpenXR 差分」をオンにして送信します。": (
        "The last column shows VTS inputs. Enable OpenXR extras in Direct or Hybrid mode to send them."
    ),
    "メーターは出力値、スライダーは感度です。調整は即時反映されます。": "Meters show output. Sliders adjust sensitivity immediately.",
    "独自項目を検索　例　眉頭 / 舌 / LidTop": "Find a custom channel, e.g. inner brow, tongue or LidTop",
    "送信停止中に選択し、外部出力の「GNM 独自」をオンにします。数値は100倍表示。＊は実験項目。": (
        "Stop output to select channels, then enable GNM custom. Values are scaled by 100. * marks experimental channels."
    ),
    "OpenXR名 / ARKit名 / VTS入力名": "OpenXR name / ARKit name / VTS input",
    "左からOpenXR名、補正前の計測値（100倍）、ARKitの変換先、差分のVTS入力名。ここは表示専用です。": (
        "Read only. From left to right: OpenXR name, raw value × 100, ARKit target and extra VTS input."
    ),
    # Local API
    "ローカルAPIを開始できません。ポートと設定フォルダーを確認してください。": "Could not start the local API. Check the port and settings folder.",
    "外部操作 ●": "API ●",
    "ローカルAPI を有効にする（次回もこの設定を使用）": "Enable the local API and remember this setting",
    "ローカルAPI  /  MCP": "Local API  /  MCP",
    "このPCの認証済みアプリから、カメラの開始、表情の取得、設定変更、\n登録済みの送信先への出力ができます。映像は渡しません。\n信頼できるアプリだけを接続してください。": (
        "Authorized apps on this PC can start the camera, read expressions,\nchange settings and send data to saved destinations. Video stays private.\nOnly connect apps you trust."
    ),
    "MCP クライアントには下の設定をコピーしてください。\nトークンは接続時に自動で読み込みます。": (
        "Copy the settings below into your MCP client.\nThe token is loaded automatically when connecting."
    ),
    "MCP 設定をコピー": "Copy MCP settings",
    "起動失敗・ポートと保存先を確認": "Startup failed. Check the port and settings folder",
    "接続受付中": "Listening",
    "コピーしました": "Copied",
    # VMC
    "表情の名前": "Expression names",
    "パーフェクトシンク  ·  BrowDownLeft": "Perfect Sync  ·  BrowDownLeft",
    "ARKit 名のまま  ·  browDownLeft": "ARKit names  ·  browDownLeft",
    "VRM 標準  ·  まばたきと「あいうえお」": "VRM standard  ·  Blinks and vowels",
    "VPOYO  ·  両目共通の視線 ＋ OpenXR 舌4方向": "VPOYO  ·  Shared gaze + 4 OpenXR tongue directions",
    "VPOYO  ·  舌4方向（0.49 口元を使用）": "VPOYO  ·  4 tongue directions (v0.49 mouth)",
    "頭の向き": "Head rotation",
    "首と頭に分ける": "Split between neck and head",
    "頭だけ": "Head only",
    "送らない": "Off",
    "視線": "Gaze",
    "目の骨と表情の両方": "Eye bones and expressions",
    "目の骨だけ": "Eye bones only",
    "表情だけ": "Expressions only",
    "本人と同じ側を動かす": "Match your left/right",
    "鏡のように動かす": "Mirror movements",
    "VMC  ·  送信の設定": "VMC  ·  Output settings",
    "送信先の IPv4": "Destination IPv4",
    "送信先のポート": "Destination port",
    "送信先": "Destination",
    "目の骨の動き": "Eye bone strength",
    "口角・口・頬・顎の追加 14 項目も送る": "Include 14 extra mouth corner, mouth, cheek and jaw channels",
    "モデルに同じ名前の表情（カスタム Expression / BlendShapeClip）が必要です。": "The model needs matching custom expressions or BlendShapeClips.",
    "項目名をコピー": "Copy names",
    "受信アプリで VMC Protocol の受信をオンにし、ポート番号を合わせてください。\n通常は 39539、バーチャルモーションキャプチャーに送る場合は 39540 です。\n首が縮む場合は、受信側で骨の「位置」の適用をオフにしてください（回転だけを使います）。\n目が動きすぎる場合は、視線を「目の骨だけ」か「表情だけ」にします。": (
        "Enable VMC Protocol input in the receiving app and match the ports.\nUse 39539 for most apps, or 39540 for Virtual Motion Capture.\nIf the neck shrinks, disable bone positions on the receiver and use rotation only.\nIf the eyes move too much, choose Eye bones only or Expressions only."
    ),
    "VPOYO で VMC 入力を選び、「表情の割り当てを編集」で次の4項目を設定します。\n": (
        "Select VMC input in VPOYO and edit the four expression assignments below.\n"
    ),
    "\ntongueOut は自動。舌の変換には「OpenXR 差分」のチェックは不要です。\nえくぼと唇の巻き込みは舌専用になります。通常の送信に戻すときは4項目を自動に戻します。": (
        "\ntongueOut stays automatic. Tongue motion works with OpenXR extras off.\nDimple and lip roll channels are used for the tongue. Restore all four to Auto for normal output."
    ),
    "VPOYO 1.1 の「表情の割り当てを編集」で、次の8項目を設定します。\n": "In VPOYO 1.1, edit the eight expression assignments below.\n",
    "\n視線は両目共通です。まばたきは左右別々に動きます。\n舌出し・左右のえくぼ・上下の唇の巻き込みは「自動」に戻してください。\n視線は「表情だけ」を推奨します。「OpenXR 差分」はオフでも舌が動きます。": (
        "\nGaze is shared. Each eye can still blink independently.\nSet tongueOut, both dimples and both lip rolls back to Auto.\nExpressions only is recommended for gaze. Tongue motion works with OpenXR extras off."
    ),
    "表情 {0} 項目": "{0} expressions",
    # iPhone comparison
    "頬の膨らみ": "Cheek puff",
    "唇の突き出し": "Lip funnel",
    "眉の内側": "Inner brow",
    "頭の上下": "Head pitch",
    "頭の左右": "Head yaw",
    "頭の傾き": "Head roll",
    "顎を左へ": "Jaw left",
    "顎を右へ": "Jaw right",
    "顎を前へ": "Jaw forward",
    "口を左へ": "Mouth left",
    "口を右へ": "Mouth right",
    "下唇を上げる": "Raise lower lip",
    "上唇を上げる": "Raise upper lip",
    "下唇を巻く": "Roll lower lip",
    "上唇を巻く": "Roll upper lip",
    "左": "Left",
    "右": "Right",
    "まばたき": "Blink",
    "目を細める": "Squint",
    "目を見開く": "Wide eye",
    "視線・内": "Look in",
    "視線・外": "Look out",
    "視線・上": "Look up",
    "視線・下": "Look down",
    "眉を下げる": "Brow down",
    "眉の外側": "Outer brow",
    "頬を上げる": "Cheek raise",
    "口角を上げる": "Smile",
    "口角を下げる": "Frown",
    "えくぼ": "Dimple",
    "唇を押す": "Lip press",
    "口を横に引く": "Mouth stretch",
    "下唇を下げる": "Lower lip down",
    "鼻にしわ": "Nose sneer",
    "頭の位置": "Head position",
    "右目の角度": "Right eye angle",
    "左目の角度": "Left eye angle",
    "記録を終了した後、グラフをクリックするとその時点の数値を確認できます。": "After recording, click the graph to inspect the values at that time.",
    "接続後に波形を表示します": "Connect to see the waveform",
    "iPhone 比較  •  GNM Tracker": "iPhone comparison  •  GNM Tracker",
    "Webカメラ  停止中": "Webcam  Stopped",
    "iPhone  未接続": "iPhone  Offline",
    "比較の手順": "How to compare",
    "例  192.168.1.25": "e.g. 192.168.1.25",
    "接続": "Connect",
    "同じネットワークで iFacialMocap を開き、iPhone の IP を入力してください。": (
        "Open iFacialMocap on the same network and enter the iPhone IP address."
    ),
    "iPhone の IP": "iPhone IP",
    "全64項目": "All 64 channels",
    "目・視線": "Eyes and gaze",
    "口・顎・舌": "Mouth, jaw, tongue",
    "頬・眉・鼻": "Cheeks, brows, nose",
    "頭・眼球の姿勢": "Head and eye pose",
    "計測値": "Values",
    "項目": "Channel",
    "差": "Diff.",
    "平均絶対差": "MAE",
    "相関 r": "Corr. r",
    "組数": "Pairs",
    "直近 10 秒": "Last 10 s",
    "Webカメラ": "Webcam",
    "記録後にスライダーを動かして、各時点の値を確認できます。": "After recording, move the slider to inspect a point in time.",
    "ライブ": "Live",
    "正の値はWebカメラの解析結果が遅い場合。矢印キーで1 msずつ調整できます。": (
        "Positive means the webcam result arrives later. Use the arrow keys for 1 ms steps."
    ),
    "自動同期": "Auto-sync",
    "0に戻す": "Reset",
    "時差の補正": "Time offset",
    "補正なし  ·  正の値は Web が遅い場合": "No offset  ·  Positive when the webcam lags",
    "頭と眼球を最初の対応フレームでゼロ合わせ": "Zero head and eye pose at the first paired frame",
    "記録終了後に有効。眼球の角度にはこちらを優先します。表情52項目は変わりません。": (
        "Available after recording. Takes priority for eye angles. The 52 expressions stay unchanged."
    ),
    "冒頭3秒で水平視線を補正": "Align horizontal gaze using the first 3 s",
    "比較を始めたら正面の一点を見てください。iPhone側の左右の視線と眼球Yを補正します。\n適用時は冒頭3秒を集計と学習から除きます。元の受信値は iphone.csv に残ります。": (
        "Look straight at a fixed point at the start. Adjusts horizontal gaze and eye Y angles on the iPhone side.\nWhen applied, the first 3 seconds are excluded from statistics and training. Raw values remain in iphone.csv."
    ),
    "正面を見て開始": "Face forward",
    "間隔を変えて、まばたきや口の開閉を数回行ってください。": "Blink and open and close your mouth a few times at irregular intervals.",
    "15 秒": "15 s",
    "30 秒": "30 s",
    "60 秒": "60 s",
    "比較を開始": "Start comparison",
    "ライブに戻る": "Back to live",
    "学習用データも保存": "Include training data",
    "Webカメラの729点・表情383係数・頭部姿勢・両眼の視線を、"
    "iPhoneの52項目・頭部姿勢・視線と同期してNPZに保存します。映像・音声は含みません。": (
        "Save 729 webcam landmarks, 383 expression coefficients, head pose and both eyes' rotations "
        "in an NPZ file synchronized with 52 iPhone channels, head pose and gaze. No video or audio."
    ),
    "CSV を保存": "Save CSV",
    "記録時間": "Duration",
    "記録するのは数値のみです。終了時に自動同期します。映像と音声は保存しません。": (
        "Only values are recorded. The results sync automatically at the end. Video and audio are never saved."
    ),
    "iPhone と比較する手順": "Compare with iPhone",
    "1. WebカメラとiPhoneのレンズを同じ高さに近づけ、顔全体が映るようにします。両方で正面・無表情の基準を合わせてください。\n\n2. メイン画面でトラッキングを開始します。外部送信は不要です。iFacialMocap を開き、表示された iPhone のIPを入力して「接続」を押します。応答がないときや通信が途切れたときは自動で再接続します。UDP 49983 が使用中なら、表示されたアプリの受信を止めてください。iPhoneのIPが変わった場合は「切断」か「中止」を押して入力し直します。\n\n3. 両方のfpsを確認し「比較を開始」。最初の3秒は顔を正面に向け、中央の点を見ます。左右の視線のずれを補正した場合、冒頭3秒を集計と学習から除きます。その後、間隔を変えながらまばたきや口の開閉を数回行い、視線、笑顔、頬も試します。\n\n4. 終了時に自動同期します。波形を選び、必要なら時差を手動で調整してください。正の値はWeb側が遅く、負の値はiPhone側が遅い場合です。同期は比較専用で、外部出力には影響しません。\n\n5. 「学習用データも保存」をオンにした場合は終了後に「CSV ＋ 学習データを保存」を押します。追跡を止めて「独自Mapper」→「個人用Mapper」で記録を追加し、「学習して保存」を押します。\n\n相関 r は動き方の近さ、平均絶対差は値の開きです。未検出や欠けた数値は集計しません。頬はWeb側の強い方で比較し、左右別の数値もwebcam.csvに保存できます。比較の基準には、補間前のWebの解析完了時刻とiPhoneの受信時刻を使います。": (
        "1. Place the webcam and iPhone lenses close together at the same height. Keep your whole face in view and calibrate a neutral pose on both devices.\n\n2. Start tracking in the main window. External output can stay off. Open iFacialMocap, enter the iPhone IP address shown there and click Connect. The app retries automatically after a timeout or interruption. If UDP 49983 is busy, stop the receiver in the app shown. If the IP changes, click Disconnect or Cancel and enter the new address.\n\n3. Check both frame rates and click Start comparison. Face forward and look at the center dot for 3 seconds. If gaze alignment is applied, these 3 seconds are excluded from statistics and training. Then blink and open and close your mouth at irregular intervals. Try moving your eyes, smiling and puffing your cheeks.\n\n4. Results sync automatically when recording ends. Select a waveform and adjust the offset if needed. Positive means the webcam lags. Negative means the iPhone lags. This adjustment only affects the comparison.\n\n5. If you enabled Include training data, click Save CSV + training data. Stop tracking, open Mapper → Personal mapper, add recordings and click Train and save.\n\nCorrelation (r) measures how closely the movements follow each other. Mean absolute error (MAE) measures how far apart the values are. Missing values are excluded. The stronger cheek is used for comparison. Both sides are available in webcam.csv. Timing uses webcam completion before interpolation and iPhone packet arrival."
    ),
    "同じiPhoneへの外部送信を停止してから接続してください。": "Stop output to this iPhone before connecting.",
    "受信を停止しました。再開するには「接続」を押してください。": "Reception stopped. Click Connect to resume.",
    "{0} が使用中": "in use by {0}",
    "他のアプリが使用中": "in use by another app",
    "ポート使用中": "Port busy",
    "UDP {0} は{1}です。受信を止めると自動で接続します。": "UDP {0} is {1}. Stop the other receiver to connect automatically.",
    "受信不可": "Cannot receive",
    "UDP {0} を開けません。使用中のアプリや受信権限を確認してください。自動再試行中です。": (
        "Cannot open UDP {0}. Check other receivers and permissions. Retrying automatically."
    ),
    "通信エラー": "Network error",
    "ネットワークを確認してください{0}。自動再試行中です。": "Check the network connection{0}. Retrying automatically.",
    "形式を確認": "Check format",
    "データを読み取れません。iFacialMocap の送信形式を確認してください。自動再試行中です。": (
        "Cannot read the data. Check the iFacialMocap output format. Retrying automatically."
    ),
    "受信待ち": "Waiting",
    "iPhone の送信が止まっています。自動で再接続します。": "The iPhone stopped sending data. Reconnecting automatically.",
    "接続中": "Connecting",
    "再接続中": "Reconnecting",
    "iPhone の応答を待っています。": "Waiting for the iPhone. ",
    "通信が途切れました。": "Connection lost. ",
    "IP と同じ LAN への接続を確認してください。": "Check the IP address and make sure both devices are on the same LAN. ",
    "{0}接続要求を送信（{1} 回目）。自動再試行中です。": "{0}Request sent (attempt {1}). Retrying automatically.",
    "CSV ＋ 学習データを保存": "Save CSV + training data",
    "終了して同期": "Stop and sync",
    "結果を表示中": "Results",
    "記録中": "Recording",
    "記録全体": "Full recording",
    "Web  顔を探索中": "Web  Searching",
    "Web  停止中": "Web  Stopped",
    "受信エラー。再接続してください。": "Receive error. Please reconnect. ",
    "数値を記録中    {0} / {1} 秒": "Recording    {0} / {1} s",
    "切断": "Disconnect",
    "中止": "Cancel",
    "iPhone  受信中": "iPhone  Receiving",
    "受信中   PC  {0}   /   UDP 49983": "Receiving   PC  {0}   /   UDP 49983",
    "   ·   メイン画面でトラッキングを開始してください。": "   ·   Start tracking in the main window.",
    "   ·   自動復帰 {0} 回": "   ·   Reconnected {0} times",
    "   ·   読み取り不可 {0} 件": "   ·   Unreadable packets {0}",
    "最初の3秒は正面で静止します。その後、間隔を変えてまばたきや口の開閉を試してください。": (
        "Look straight ahead for 3 seconds. Then blink and move your mouth at irregular intervals."
    ),
    "終了時に自動同期します。時差は後から調整できます。": "Automatic sync runs at the end. You can adjust the offset afterward.",
    "数値を取得できませんでした。接続とトラッキングの状態を確認してください。": "No values received. Check the connection and tracking status.",
    "iPhone の受信が途切れました。欠損区間は比較・学習から除外します。": "iPhone data dropped out. Gaps are excluded from comparison and training. ",
    "グラフをクリックして数値を確認できます。": "Click the graph to inspect values. ",
    "Web {0} 枚   /   iPhone {1} 件　": "Web {0} frames   /   iPhone {1} samples   ",
    "ライブに戻る前に CSV を保存してください。": "Save the CSV before returning to live view.",
    "数値のみを記録します。映像と音声は保存しません。": "Only numerical values are recorded. Video and audio are never saved.",
    "時差の設定を維持しています。比較を終了すると再推定します。": "Current offset retained. It will be estimated again after recording.",
    " 現在の補正値を維持します。": " Keeping the current offset.",
    "自動推定 {0} ms   ·   波形の相関 {1}   ·   {2} 項目": "Auto {0} ms   ·   r {1}   ·   {2} channels",
    "（手動調整中）": " (manual)",
    "同期に使った項目　": "Sync channels   ",
    "{0} が {1} ms 遅い設定": "{0} lags by {1} ms",
    "Web の解析完了": "Webcam analysis",
    "iPhone の受信": "iPhone reception",
    "保存先に比較用フォルダーを新規作成します": "Choose where to create the comparison folder",
    "CSVを保存しました": "CSV saved",
    "CSVと学習用の {0} 組を保存しました": "Saved CSV and {0} training pairs",
    "729点・383係数・頭部姿勢・視線  {0} 組\niPhoneの全軸が揃った頭部姿勢  {1} 組、両眼の視線  {2} 組": (
        "729 landmarks, 383 coefficients, head pose and gaze in {0} pairs\n"
        "Complete iPhone head pose in {1} pairs and both eyes in {2} pairs"
    ),
    "CSVのみ保存しました。同期できる表情係数とiPhone値がありません": "CSV only. No synchronized GNM and iPhone values were available",
    "保存できませんでした。保存先をご確認ください。": "Could not save. Check the destination. ",
    "度": "Degrees",
    "位置": "Position",
    "この点を見てください<br><span style=\"font-size:26px;color:#59e2c8;\">●</span><br>残り {0} 秒": (
        "Look at this dot<br><span style=\"font-size:26px;color:#59e2c8;\">●</span><br>{0} s left"
    ),
    "差は Web − iPhone。冒頭3秒は視線補正に使い、集計と学習から除外します。": "Diff. = Web − iPhone. First 3 s used only for gaze alignment.",
    "差は Web − iPhone。平均絶対差と相関は両方の値がある組だけで計算します。": "Diff. = Web − iPhone. MAE and r use paired values only.",
    "適用　{0}{1} pt": "Applied   {0}{1} pt",
    "冒頭の {0} 組で補正。集計と学習には3秒以降のデータを使います。": "Aligned using the first {0} pairs. Statistics and training start after 3 seconds.",
    "オフ": "Off",
    "測定中": "Measuring",
    "左右設定を確認": "Check orientation",
    "試験出力中・補正なし": "Trial mode · No alignment",
    "記録不足・補正なし": "Too short · No alignment",
    "有効な組が不足": "Too few valid pairs",
    "不安定・補正なし": "Unstable · No alignment",
    "ずれ小・補正なし": "Small offset · Unchanged",
    "「左右を iPhone に合わせる」をオンにしてください。": "Enable Match iPhone orientation.",
    "独自Mapperの試験出力を解除してください。": "Turn off mapper trial output.",
    "表情{0}項目　全体相関 {1}": "{0} channels   r {1}",
    "冒頭3秒を除いた同じ区間で、水平視線の補正前 {0} → 補正後 {1}\n": (
        "Horizontal gaze correction, excluding the first 3 seconds   before {0} → after {1}\n"
    ),
    "全項目がそろった {0} 組の値をまとめた相関です。\n除外項目　": "Pooled correlation across {0} complete pairs.\nExcluded   ",
    "\n表の絞り込みには影響されません。時差を調整すると再計算します。": "\nFiltering the table has no effect. Changing the offset recalculates the result.",
    "{0} 秒": "{0} s",
    # Mapper
    "独自Mapper  •  GNM Tracker": "Mapper  •  GNM Tracker",
    "標準": "Default",
    "頬・口元の補正": "Cheek and mouth correction",
    "採用判定にかかわらず、頬の膨らみ、左右の口角の上下、口の左右移動の7項目に補正後の値を使います。\nほかの項目は個人用Mapperのままです。オフにすると7項目も採用判定に従います。": (
        "Cheek puff, both mouth corners and sideways mouth motion use corrected values, whether or not the mapper accepted those seven channels.\nAll other channels keep your personal mapper. Turn this off to follow the accepted channels for these seven too."
    ),
    "頬・口元の補正を読み込めません。配布版を再展開するか、補正をオフにしてください。": (
        "Could not load the cheek and mouth correction. Extract the app again or turn the correction off."
    ),
    "同梱Mapper": "Bundled mapper",
    "個人用Mapper": "Personal mapper",
    "学習済みファイルを開く": "Open trained mapper",
    "使用中　": "In use   ",
    "（試験）": " (trial)",
    "iPhone比較の記録を追加します。目安は30〜60秒を3本です。": "Add iPhone comparisons. Start with three recordings of 30–60 seconds each.",
    "1件ずつ検証し、全件で再学習する（2件以上）": "Validate each recording, then refit on all (2 or more)",
    "記録が3件以上あれば、表情の連動と非線形の推定も項目ごとに検証します。10件で1分ほどかかります。\n保存した時刻が5分以上離れた記録は別の撮影とみなします。撮影が2回以上あれば、\n非線形の推定を使う項目は、撮影を丸ごと取り分けた検証で選びます。": (
        "With 3 or more recordings, the app tests interactions and nonlinear estimates per channel. Ten recordings take about a minute.\nRecordings saved at least five minutes apart count as different sessions. With multiple sessions, the app selects nonlinear estimates by holding out whole sessions."
    ),
    "学習して保存": "Train and save",
    "記録を追加": "Add recordings",
    "フォルダーから一括追加": "Add folder",
    "選択を外す": "Remove selected",
    "次回起動時も採用項目を使う": "Use accepted channels at startup",
    "同梱版は選択だけを記憶します。個人用はこのPCの設定フォルダーにコピーします。": (
        "The bundled mapper saves only your selection. A personal mapper is copied to the settings folder on this PC."
    ),
    "試験出力（今回のみ）　学習済みの項目を使う": "Trial output for this session  ·  Use trained channels",
    "視線は上下・内外の両方向がそろった軸のみ切り替えます。": "Gaze switches only when both directions on an axis are available.",
    "表情": "Expression",
    "標準 r": "Base r",
    "直接 r": "Direct r",
    "標準 MAE": "Base MAE",
    "直接 MAE": "Direct MAE",
    "採用判定": "Decision",
    "出力元": "Source",
    "個人用Mapperを開くか、比較記録から作成してください。": "Open a personal mapper or train one from comparison recordings.",
    "通常は相関と平均絶対誤差（MAE）が改善した項目を採用します。視線は眼球追跡を優先します。": (
        "Channels normally need better correlation and lower mean absolute error (MAE). Eye tracking takes priority for gaze."
    ),
    "追跡を停止すると学習できます。": "Stop tracking to train a mapper.",
    "1本から作成できます。「学習して保存」を押すと、このPCで学習が始まります。": "One recording is enough to start. Click Train and save to train locally.",
    "個人用Mapperを読み込めませんでした。{0}": "Could not load the personal mapper. {0}",
    "Hybrid向けに、1人のiPhone記録と、ほかの顔の動画35本で学習しました。": (
        "Trained for Hybrid on one person's iPhone recordings and 35 clips of other faces."
    ),
    "同梱Mapperを読み込めません。配布版を再展開するか、標準を選んでください。": "Cannot load the bundled mapper. Extract the app again or select Default.",
    "同梱Mapper　{0} 項目を直接推定　／　視線など残り {1} 項目は標準": "Bundled mapper   {0} direct channels  /  {1} default channels including gaze",
    "iPhoneや学習用データは不要です。「同梱Mapperを適用」で切り替わります。": "No iPhone or training data needed. Click Apply bundled mapper to switch.",
    "標準　52 項目を従来の方式で追跡します。": "Default   Tracks all 52 channels with the standard method.",
    "「同梱Mapper」は学習なしで試せます。「個人用Mapper」では自分の比較記録を使って学習できます。": (
        "Try the bundled mapper without training, or use your own comparisons to train a personal mapper."
    ),
    "現在の設定です。": "This is the current setting.",
    "標準に戻しても保存済みの個人用Mapperは残ります。": "Switching to Default keeps your saved personal mapper.",
    "比較記録の追加": "Add comparison recordings",
    "学習データ (*.npz)": "Training data (*.npz)",
    "比較記録の保存先を選択": "Select the comparison folder",
    "このフォルダーと直下のフォルダーに学習データがありません。": "No training data in this folder or its immediate subfolders.",
    "学習・検証": "Train / validate",
    "検証": "Validate",
    "学習": "Train",
    "独自Mapperの保存先": "Save mapper",
    "学習データや同梱Mapperとは別のファイル名にしてください。": "Choose a different file from the training data or bundled mapper.",
    "学習結果と項目ごとの検証値を保存しました　{0}": "Saved the model and per-channel validation results   {0}",
    "学習できませんでした。{0}": "Training failed. {0}",
    "独自Mapperを選択": "Choose a mapper",
    "読み込み済み　{0}　「適用」で出力を切り替えます。": "Loaded   {0}   Click Apply to switch output.",
    "読み込めませんでした。{0}": "Could not load the file. {0}",
    "配布用のモデルです。「同梱Mapper」から選んでください。": "This model ships with the app. Select Bundled mapper instead.",
    "試験用データ（iPhone実測なし）": "Test data (no iPhone measurements)",
    "{0}件": "{0} recordings",
    "（撮影{0}回）": " ({0} sessions)",
    "を交差検証し、全{0}組で再学習": " cross-validated, refit on all {0} pairs",
    "学習 {0} 組　検証 {1} 組": "Training {0} pairs   Validation {1} pairs",
    "{0}　{1}　学習済み {2} / 52　採用 {3} 項目\n選定用の49項目相関（{4} 組）　標準 {5}    採用後 {6}": (
        "{0}   {1}   Trained {2} / 52   Accepted {3}\n49-channel selection r ({4} pairs)   Default {5}    Selected {6}"
    ),
    "    別の撮影での目安 {0}": "    Held-out session {0}",
    "採用（連動）": "Accepted (joint)",
    "採用（非線形）": "Accepted (nonlinear)",
    "採用": "Accepted",
    "未学習": "Untrained",
    "全体を優先": "Overall score",
    "眼球追跡": "Eye tracking",
    "標準に戻す": "Restore default",
    "標準を使用中": "Using default",
    "同梱Mapperを適用": "Apply bundled mapper",
    "試験出力を適用": "Apply trial output",
    "採用項目を適用": "Apply accepted channels",
    "起動用のMapperを保存できませんでした。{0}": "Could not save the startup mapper. {0}",
    # VTS and OpenXR
    "左頬の膨らみ": "Left cheek puff",
    "右頬の膨らみ": "Right cheek puff",
    "左口角を上げる": "Left smile",
    "右口角を上げる": "Right smile",
    "左口角を下げる": "Left frown",
    "右口角を下げる": "Right frown",
    "口をすぼめる": "Lip pucker",
    "VTS の入力を確認中": "Checking VTS inputs",
    "VTS の標準入力を確認できません。": "Could not verify the standard VTS inputs.",
    "（正方向は": " (positive toward ",
    "GNM Tracker Direct / 本人の": "GNM Tracker Direct / ",
    "VTS に接続中": "Connecting to VTS",
    "VTS 接続済み・入力待ち": "VTS connected · Waiting for input",
    "VTS 直接接続・送信中": "VTS Direct · Sending",
    "VTS 再接続中": "Reconnecting to VTS",
    "。VBridger などの送信を止めて再開してください。": ". Stop output from VBridger or other apps and restart output.",
    "VTS と通信できません。起動・API 有効・ポート 8001 を確認して再開してください。": (
        "Cannot reach VTS. Check that VTS is running with the API enabled on port 8001, then restart output."
    ),
    "左頬の吸い込み": "Left cheek suck",
    "右頬の吸い込み": "Right cheek suck",
    "唇を締める・左": "Lip tighten · Left",
    "唇を締める・右": "Lip tighten · Right",
    "舌を左へ": "Tongue left",
    "舌を右へ": "Tongue right",
    "舌を上へ": "Tongue up",
    "舌を下へ": "Tongue down",
    "左の眉頭を上げる": "Left inner brow up",
    "右の眉頭を上げる": "Right inner brow up",
    "口すぼめ・左": "Pucker · Left",
    "口すぼめ・右": "Pucker · Right",
    "唇を突き出す・左上": "Upper lip funnel · Left",
    "唇を突き出す・右上": "Upper lip funnel · Right",
    "唇を突き出す・左下": "Lower lip funnel · Left",
    "唇を突き出す・右下": "Lower lip funnel · Right",
    "上唇の巻き込み・左": "Upper lip roll · Left",
    "上唇の巻き込み・右": "Upper lip roll · Right",
    "下唇の巻き込み・左": "Lower lip roll · Left",
    "下唇の巻き込み・右": "Lower lip roll · Right",
    "・左": " · Left",
    "・右": " · Right",
    # Device and connection messages
    "選択したカメラがありません。カメラ一覧を更新してください。": "Camera unavailable. Refresh the device list.",
    "カメラを開けません。解像度を「自動」にするか、互換モードをお試しください。": "Cannot open the camera. Try Auto resolution or Compatibility mode.",
    "映像を開けません。カメラが他のアプリで使用中か、動画形式が未対応です。": "Cannot open input. The camera may be busy or the video format may be unsupported.",
    "固定露出を使えません。元の設定で続行します。 ": "Could not lock exposure. Keeping the previous setting. ",
    "固定露出 1/{0} 秒　停止時に元に戻します。": "Fixed exposure 1/{0} s. Stopping restores the previous setting.",
    "カメラとの接続が切れました。接続を確認し、もう一度開始してください。": "Camera disconnected. Check the connection and start again.",
    "露出が元に戻っていない場合はカメラ側で戻してください。": "If exposure was not restored, reset it on the camera.",
    "フレームを取得できません。入力機器や解像度をご確認ください。": "Cannot read a frame. Check the input device and resolution.",
    "映像を待っています": "Waiting for video",
    "カメラに再接続しています": "Reconnecting to camera",
    "映像の入力待ち": "Waiting for input",
    "映像入力が停止しました。入力を確認し、再開してください。": "Video stopped. Check the input and restart tracking.",
    "USB カメラの設定に対応していません": "USB camera controls are unsupported",
    "カメラの応答が不完全です": "Incomplete response from camera",
    "カメラが指定値を受け付けませんでした": "The camera rejected the setting",
    "固定露出を利用できません": "Fixed exposure unavailable",
    "現在のちらつき防止設定を取得できません": "Cannot read the anti-flicker setting",
    "カメラの設定を元に戻せませんでした　": "Could not restore camera settings. ",
    "両方のデータが必要です。接続と顔の検出を確認してください。": "Both data streams are required. Check connection and face detection.",
    "両方で同時に3秒以上、まばたきや口の開閉を試してください。": "Blink or open and close your mouth for at least 3 seconds with both devices tracking.",
    "同期の手掛かりが不足しています。間隔を変えてまばたき・口の開閉を数回行ってください。": (
        "Too little motion for sync. Blink and move your mouth at irregular intervals."
    ),
    "ずれを一つに絞れません。動きの間隔を変えるか、手動で合わせてください。": "Ambiguous offset. Vary the timing of movements or align manually.",
    "iFacialMocap に表示された iPhone の IPv4 アドレスを入力してください。": "Enter the iPhone IPv4 address shown in iFacialMocap.",
    "iPhone 1台の IPv4 アドレスを指定してください。": "Enter the IPv4 address of a single iPhone.",
    "このPCのIPです。iPhone側のIPを入力してください。": "This is your PC's IP address. Enter the iPhone IP address.",
    "送信先の IPv4 とポート番号を確認してください。": "Check the destination IPv4 address and port.",
    "同一の宛先が重複しています。": "Duplicate destination.",
    "口全体の左右（左が正）": "Mouth horizontal (left positive)",
    "口全体の上下（上が正）": "Mouth vertical (up positive)",
    "顎と頬の左右（左が正）": "Jaw and cheeks (left positive)",
    "左頬のふくらみ": "Left cheek puff",
    "右頬のふくらみ": "Right cheek puff",
    "口を閉じた時の顎の上下（上が正）": "Jaw height with mouth closed (up positive)",
    "VTSの登録枠が不足しています。既存入力を残すため追加登録を中止しました。": "Too few free VTS input slots. Registration stopped to preserve existing inputs.",
    " の登録元または値の範囲が一致しません。": " has a different owner or range.",
    "VTS の接続許可を確認してください。": "Check VTS connection permissions.",
    "VTS {0} エラー {1}": "VTS {0} error {1}",
    "VTS の接続許可が必要です。送信を再開してください。": "VTS permission required. Restart output.",
    "VTS で「{0}」を許可してください": "Allow “{0}” in VTS",
    "VTS の許可待ちが終了しました。送信を再開してください。": "VTS authorization timed out. Restart output.",
    "VTS の認証を確認してください。": "Check VTS authentication.",
    "GNM Tracker / 本人の": "GNM Tracker / ",
    "VTS 口角待機": "VTS corners ready",
    "VTS 口角・口XY・両頬・顎XY 接続中": "VTS corners, mouth XY, cheeks and jaw XY connected",
    "VTS 未接続 · API 8001 を確認（再試行中）": "VTS offline · Check API port 8001 (retrying)",
    "口全体を左へ": "Mouth left",
    "口全体を右へ": "Mouth right",
    "口全体を上へ": "Mouth up",
    "口全体を下へ": "Mouth down",
    "顎と頬を左へ": "Jaw and cheeks left",
    "顎と頬を右へ": "Jaw and cheeks right",
    "口を閉じたまま顎を上へ": "Jaw up with mouth closed",
    "口を閉じたまま顎を下へ": "Jaw down with mouth closed",
    "左目のまばたき": "Left blink",
    "右目のまばたき": "Right blink",
    "口の形「{0}」": "Vowel {0}",
    "あいうえお": "A I U E O",
    "視線を上へ": "Gaze up",
    "視線を下へ": "Gaze down",
    "視線を左へ": "Gaze left",
    "視線を右へ": "Gaze right",
    "（反対方向）": " (opposite)",
    "{0} ほか{1}件": "{0} and {1} more",
    # Training and model errors
    "ファイルが大きすぎます。": "File too large.",
    "数値ファイルの形式が異なります。": "Unexpected numeric file format.",
    "配列の形式が異なります。": "Unexpected array format.",
    "配列のサイズまたは型が不正です。": "Invalid array size or type.",
    "NPZファイルを読み込めません。": "Could not read the NPZ file.",
    "学習データとは別のファイル名を指定してください。": "Choose a different name from the training file.",
    "Mapper の {0} の形式が異なります。": "Invalid mapper format for {0}.",
    "Mapper の {0} に異常値があります。": "Invalid mapper values for {0}.",
    "この版に対応した独自Mapperを選択してください。": "Select a mapper compatible with this version.",
    "Mapper の組み合わせ推定の係数が不足しています。": "Interaction coefficients are missing.",
    "Mapper の非線形推定の係数が不足しています。": "Nonlinear mapper coefficients are missing.",
    "Mapper の出力設定が不正です。": "Invalid mapper output settings.",
    "採用できる項目がありません。標準のままか、試験出力を選べます。": "No channels qualified. Keep the default or use trial output.",
    "比較画面から保存した mapper_training.npz を選んでください。": "Choose mapper_training.npz saved from the comparison window.",
    "学習データの時刻、係数または有効範囲を確認してください。": "Check training timestamps, coefficients and valid ranges.",
    "同じ記録が複数回選択されています。時差を決めて1つだけ選んでください。": "Duplicate recording. Choose one time offset and keep one copy.",
    "変化のある学習ペアが不足しています。表情を変えてもう一度記録してください。": "Too few varied training pairs. Record again with more expression changes.",
    "記録ごとの交差検証には2件以上の記録が必要です。": "Cross-validation requires at least two recordings.",
    "学習に150組、検証に60組以上必要です。15秒以上の比較を保存してください。": (
        "At least 150 training and 60 validation pairs are required. Save a comparison of 15 seconds or longer."
    ),
    "1〜32件の比較データを選んでください。": "Select 1 to 32 comparison recordings.",
    "一度に学習できるのは60,000組までです。": "Training supports up to 60,000 pairs at a time.",
    "同梱Mapperが配布時のファイルと一致しません。": "The bundled mapper does not match the distributed file.",
    # GNM geometry and VTS input descriptions
    "上": "up",
    "眉頭の上下": "Inner brow height",
    "眉頭付近の3点の高さ。無表情を0にして下げも保持する。片眉だけの困り顔、怒り眉に。上げはOpenXRにもある。": (
        "Height at three inner brow points relative to neutral. Includes lowering and asymmetric frowns. OpenXR also measures raising."
    ),
    "眉中央の上下": "Mid-brow height",
    "眉中央3点の高さ。両端を動かさずに中央を膨らませる変形に使う。眉毛そのものの輪郭検出ではない。": (
        "Height at three middle brow points. Use for a raised center with stationary ends. This is an estimate of the brow shape."
    ),
    "眉尻の上下": "Outer brow height",
    "眉尻付近の3点の高さ。上げと下げを同じ軸にする。外側の上げはOpenXRと重なる。": (
        "Height at three outer brow points. Raising and lowering share one axis. Raising overlaps OpenXR."
    ),
    "鼻側": "toward the nose",
    "眉頭の寄せ・開き": "Inner brow spread",
    "鼻筋を基準に左右別の眉頭の横移動を測定。左右とも鼻側が正。モデルの眉Xの向きに合わせて反転する。": (
        "Horizontal motion relative to the nose bridge, per side. Both sides are positive inward. Invert if your brow X axis runs the other way."
    ),
    "眉全体の上下": "Brow height",
    "眉頭・中央・眉尻の平均。Live2Dの眉Y用。まばたきの瞬間はその側だけ直前の値を保持。": (
        "Average height of the inner, middle and outer brow for Live2D Y. During a blink the previous value on that side is held."
    ),
    "眉尻上がり": "outer end higher",
    "眉の傾き": "Brow tilt",
    "眉尻と眉頭の高低差を左右別に測定。両端が一緒に上下するときは傾けない。": (
        "Outer minus inner brow height on each side. Moving both ends together keeps the tilt unchanged."
    ),
    "中央が高い": "center higher",
    "眉のアーチ": "Brow arch",
    "眉中央の高さ変化から両端の平均変化を引く。山形と平坦な眉を分ける。眉全体の上下と併用する。": (
        "Mid-brow displacement minus the average at both ends. Combine with brow height to distinguish arched and flat brows."
    ),
    "広い": "wider",
    "眉の横幅": "Brow width",
    "眉頭と外側の横距離。眉を縮める変形候補。眉間寄せ・顔の向きと干渉しやすい。": (
        "Horizontal distance between inner and outer brow. Inward motion and head angle may affect this estimate."
    ),
    "上まぶたの高さ": "Upper lid height",
    "目頭と目尻の平均高を引いた上まぶた中央3点の高さ。眠そうな目に。視線の上下を別に補正する。": (
        "Height at three central points relative to the eye corners. Useful for sleepy eyes. Compensate for vertical gaze separately."
    ),
    "下まぶたの高さ": "Lower lid height",
    "目頭と目尻の平均高を引いた下まぶた中央3点の高さ。目を細めた笑いに。OpenXRのlid_tightenerと重なる。": (
        "Height at three central points relative to the eye corners. Useful for smiling squints. Overlaps OpenXR lid_tightener."
    ),
    "まぶたの開口中心": "Lid opening center",
    "上下まぶたの中点と両端の高さの差。同じ目の開きでも上から閉じる動きと下から持ち上げる動きを分ける。": (
        "Midpoint of the eyelids relative to eye corners. Helps tell upper lid closure from lower lid lift at the same opening."
    ),
    "目尻側が開く": "outer side opens",
    "目頭側と目尻側の開きの差": "Outer vs. inner opening",
    "外側の上下間隔から内側の上下間隔を引く。半目や目尻だけが細くなる笑顔に。まばたき時は抑える。": (
        "Outer minus inner lid separation. Useful for half-closed eyes or an outer squint. Suppressed during blinks."
    ),
    "上まぶたの丸み": "Upper lid curve",
    "上まぶた中央と内外2点の平均の高さの差。丸い目と直線的な目に。閉眼と連動しやすい。": (
        "Midpoint height relative to the inner and outer lid. Separates round from flat lids. Can follow eye closure."
    ),
    "目尻上がり": "outer corner higher",
    "目尻の高さ": "Outer eye height",
    "目尻と目頭の高さの差。たれ目・つり目の補助。ロール誤差の影響に注意。": (
        "Outer minus inner eye corner height. Useful for eye slant. Sensitive to roll errors."
    ),
    "目の横幅": "Eye width",
    "目尻と目頭の横距離。目元が縮む変形。強く閉じたときと斜め向きは要検証。": (
        "Horizontal distance between eye corners. Check against tight closure and angled views."
    ),
    "上まぶたが重なる": "more coverage",
    "上まぶたと眼球の重なり": "Upper lid coverage",
    "眼球リング上端と上まぶたの高さ差。ハイライトの遮蔽用。眼球モデル上の近似で、実際の虹彩面積や瞳孔径は測れない。": (
        "Height difference between the top of the eye ring and the upper lid. Approximation for hiding highlights. Cannot measure iris area or pupil size."
    ),
    "目の下の持ち上がり": "Under-eye lift",
    "眼窩下3点の上下変位。涙袋・下まぶたの陰影に。頬上げ、細目と重なりやすい。": (
        "Vertical movement at three points under the eye for lower lid shading. May overlap cheek raise and squint."
    ),
    "右眼Y角 − 左眼Y角が増加": "right eye Y minus left eye Y increases",
    "両眼の寄り": "Eye convergence",
    "左右眼の水平回転角の差。寄り目用。視線8項目と関連があり、注視距離は確定できない。": (
        "Difference in horizontal eye rotation. Related to the eight gaze channels. Does not establish fixation distance."
    ),
    "右眼X角 − 左眼X角が増加": "right eye X minus left eye X increases",
    "上下視線の左右差": "Vertical gaze mismatch",
    "左右眼の垂直回転角の差。表情出力よりも片眼の推定破綻の検出に使う。片目閉じで無効にする。": (
        "Difference in vertical eye rotation. Useful for spotting one-sided tracking errors. Ignore when one eye is closed."
    ),
    "口全体の横幅": "Mouth width",
    "左右口角の横距離。イとウの変形に。内部の片側幅を活用できる。OpenXRのstretchやpuckerと重なる。": (
        "Horizontal distance between mouth corners for wide and rounded vowels. Overlaps OpenXR stretch and pucker."
    ),
    "開く": "opening",
    "口の左右別の開き": "Side lip opening",
    "中央から少し外側の上下唇の距離を片側3組ずつ平均。片側だけ開く口や非対称な発音に。左右差の小ささに注意。": (
        "Average gap at three pairs of lip points on each side. Useful for asymmetric speech. Differences can be small."
    ),
    "唇の接触率": "Lip contact",
    "片側5組の唇の距離を0.5〜2 mmの間で滑らかに接触率に換算。": (
        "Estimates contact from the distances between five pairs of lip points per side, with a smooth transition over 0.5–2 mm."
    ),
    "外側": "outward",
    "口角の横引き": "Corner stretch",
    "口の中央から片側口角までの横幅。現行の頬補正で近い値を計測。個別に出せば片笑い用に使える。": (
        "Horizontal distance from mouth center to one corner. Useful for a one-sided smile. Related to the cheek correction."
    ),
    "上下唇の中央の開き": "Center lip gap",
    "現行の中央5組の補正済み間隔。既に顎開きと口閉じの補正に使用中。直接公開すれば顎と分離できる。": (
        "Corrected gap across five central lip pairs. Also used to refine jaw opening and lip closure. Can be mapped separately from the jaw."
    ),
    "口の開口面積": "Mouth opening area",
    "上下唇の隙間を左右12区間の台形で近似。口内の影や歯・舌レイヤーの表示量に。輪郭の端は含まない。": (
        "Approximates the gap with 12 trapezoids, excluding the corners. Useful for shadows, teeth and tongue layers."
    ),
    "縦長": "taller",
    "口の縦横比": "Mouth aspect ratio",
    "中央の開きを口幅で割る。アとオの口形の補助。音素の識別には別途検証が必要。": (
        "Central opening divided by width. Helps with A and O shapes. Phoneme recognition needs separate validation."
    ),
    "上唇が本人の左": "upper lip to your left",
    "上下唇の左右ずれ": "Lip shear",
    "上唇中央と下唇中央の横位置の差。口全体の左右移動と別に、口をねじる・片側に噛み寄せる表現に。": (
        "Horizontal difference between lip centers. Use for twisted or one-sided biting motions separate from mouth translation."
    ),
    "左側が開く": "left opens",
    "左右の開きの差": "Lip opening asymmetry",
    "左の開きから右を引く。今回の差は小さめ。単独で過度に増幅しない。": (
        "Left gap minus right gap. The difference is usually small. Avoid excessive gain."
    ),
    "中央が開く": "center opens",
    "中央だけの開き": "Center opening bias",
    "中央の開きから左右の開きの平均を引く。口角付近を閉じたまま中央だけ丸く開く変形用。": (
        "Central gap minus the average side gap. Useful for a rounded opening with the corners closed."
    ),
    "左口角が高い": "left corner higher",
    "口角の高低差": "Corner height difference",
    "両口角の高さの差。既存の左右口角の上げ下げから近い表現を作れる。": (
        "Height difference between the two mouth corners. Similar motion can be derived from independent corner controls."
    ),
    "中間点が高い": "midpoint higher",
    "上唇の曲がり": "Upper lip curve",
    "上唇の片側中間点と中央・外側の平均の高さ差。左右別の山や波打つ口の補助。": (
        "Midpoint height of each half relative to the center and corner. Useful for asymmetric peaks or a wavy upper lip."
    ),
    "下唇の曲がり": "Lower lip curve",
    "下唇の片側中間点と中央・外側の平均の高さ差。下唇をゆがめた表情やへの字口に。": (
        "Midpoint height of each half relative to the center and corner. Useful for distorted lips and frowns."
    ),
    "厚い": "thicker",
    "上唇の見かけの厚み": "Upper lip thickness",
    "上の外縁と内縁の縦幅。巻き込みや潰れに。唇の色領域の厚さを測った値ではない。": (
        "Distance between upper inner and outer edges. Useful for lip rolls and compression. This measures model geometry rather than lip color."
    ),
    "下唇の見かけの厚み": "Lower lip thickness",
    "下の内縁と外縁の縦幅。噛み込みなど。発話・すぼめと連動する。": (
        "Distance between lower inner and outer edges. Useful for lip biting. Also varies with speech and puckering."
    ),
    "上唇が前": "upper lip forward",
    "上下唇の前後差": "Relative lip depth",
    "上唇中央と下唇中央のモデル上の奥行き差。受け口や下唇だけを突き出す表現に。顎開きが強く混ざる。": (
        "Estimated depth difference between the upper and lower lip centers. Useful for lower lip protrusion. Strongly affected by jaw opening."
    ),
    "口角が前": "corner forward",
    "口角の奥行き": "Corner depth",
    "口角の前後変位から唇中央の前後変位を引く。えくぼやすぼめの奥行き用。正面の単眼映像では奥行きが曖昧。": (
        "Forward motion of a corner relative to lip center. Useful for dimples and puckering. Depth is uncertain in frontal monocular video."
    ),
    "伸びる": "longer",
    "鼻下から上唇までの長さ": "Philtrum length",
    "鼻下と上唇外縁中央の縦距離。鼻下を伸ばす・縮める動きに。鼻と口の移動も混ざる。": (
        "Vertical distance between nose base and upper lip outer edge. Also affected by nose and mouth motion."
    ),
    "下唇から顎までの長さ": "Lip-to-chin distance",
    "下唇外縁中央と顎側2点の縦距離。顎先の縮みや梅干し顎の補助。しわ自体は測れない。": (
        "Vertical distance from lower lip to two chin points. Helps with chin compression. Wrinkles cannot be measured directly."
    ),
    "露出増": "more visible",
    "上の歯の見え幅": "Upper teeth visible",
    "上唇の内縁と上の前歯の先端の高さ差を口の開きで制限。笑いの歯レイヤー用。歯の実際の露出は映像確認が必要。": (
        "Upper incisor height relative to the inner lip, limited by mouth opening. Check tooth visibility against the video."
    ),
    "下の歯の見え幅": "Lower teeth visible",
    "下の前歯の先端と下唇の内縁の高さ差を口の開きで制限。イや食いしばりの表現用。閉口時に無効化。": (
        "Lower incisor height relative to the inner lip, limited by mouth opening. Useful for clenched teeth. Disabled when the mouth is closed."
    ),
    "上下前歯の隙間": "Incisor gap",
    "上下前歯の中央3点ずつの平均高の差。顎開きと強く連動。歯が見えない場合は推定値になる。": (
        "Average height difference at three points on the upper and lower incisors. Follows jaw opening. Estimated when teeth are hidden."
    ),
    "歯の開き優位": "teeth open more",
    "歯と唇の開きの差": "Jaw vs. lip opening",
    "前歯の隙間から唇の開きを引く。口を閉じたままの顎下げと歯を見せた笑いを区別する補助。現行の咀嚼補正と用途が重なる。": (
        "Incisor gap minus lip opening. Helps separate a lowered jaw with closed lips from a toothy smile. Overlaps chewing correction."
    ),
    "下の歯が相対的に左": "lower teeth relatively left",
    "下顎と唇の横ずれ": "Jaw vs. lip shift",
    "下の歯と上の歯の横位置差から上下唇の横位置差を除く。下顎の横移動と唇だけの動きの分離に。": (
        "Horizontal offset of the teeth after subtracting relative lip movement. Separates lower jaw movement from lip movement."
    ),
    "下の歯が前": "lower teeth forward",
    "前歯の前後差": "Relative jaw depth",
    "下の歯と上の歯の前後差。顎を引く側も符号付きで扱う案。顎関節を直接追跡しているわけではない。": (
        "Forward offset of the lower teeth relative to the upper teeth. Signed estimate, including retraction. The jaw joint is not directly tracked."
    ),
    "小鼻の横の広がり": "Nostril flare",
    "小鼻側3点の外向き変位。左右別の鼻の変形に。呼吸量の測定には使えない。": (
        "Outward motion at three points on each side of the nose. Cannot measure airflow."
    ),
    "小鼻の上下": "Nostril lift",
    "小鼻側3点の高さ変化。鼻周辺のしわの補助。上唇上げと強く連動しやすい。": (
        "Height change at three points on each side of the nose. Useful for nose wrinkles. May follow upper lip raising."
    ),
    "前": "forward",
    "頬中央の前後": "Cheek depth",
    "頬パッチ3点の前後変位。頬の立体感・陰影に。既存の左右頬の張りと比較し、横向きの誤差に注意。": (
        "Depth displacement at three cheek points. Useful for shading. Compare with left and right cheek puff, especially at an angle."
    ),
    "舌先近くの幅": "Tongue width",
    "舌の前部の左右距離。細い舌と平たい舌を分ける案。舌が見えるときだけ候補。": (
        "Width near the front of the tongue. Use only while the tongue is visible."
    ),
    "舌先が高い": "tip higher",
    "舌先の反り": "Tongue tip curl",
    "舌先と少し奥の舌面の高さの差。舌先だけを曲げる候補。顎開きとの分離が必要。": (
        "Tip height relative to the surface just behind it. Account for jaw opening separately."
    ),
    "左が高い": "left higher",
    "舌先の左右の傾き": "Tongue roll",
    "舌の前部の左右の高さの差。舌を横にひねる変形案。今回の変化は小さい。": (
        "Height difference across the front of the tongue. Useful for twisting. Changes may be small."
    ),
    "舌の中央のくぼみ": "Tongue cupping",
    "舌中央の高さと左右の平均高の差。舌を丸める変形案。口内で隠れる面は事前形状の影響が大きい。": (
        "Center height relative to both sides. The assumed shape strongly affects estimates of hidden surfaces."
    ),
    "舌先が前": "tip forward",
    "下唇に対する舌先の突出": "Tongue reach",
    "舌先の前後位置から下唇中央の前後位置を引く。tongue_outと重なる。正面からの距離は不確か。": (
        "Forward motion relative to the lower lip. Overlaps tongue_out. Distance is uncertain in frontal views."
    ),
    "舌先と上の前歯の高低差": "Tongue tip vs. teeth",
    "舌先と上の前歯中央の縦位置の差。前後関係や実際の接触は判定できない。": (
        "Tip height relative to upper incisors. Cannot establish depth or actual contact."
    ),
    "派生": "Derived",
    "頭の左右角": "Head yaw",
    "頭の上下角（上が正）": "Head pitch (up positive)",
    "頭の横位置": "Horizontal head position",
    "頭の高さ": "Head height",
    "頭の前後位置": "Head depth",
    "左右の頬の大きい側": "Stronger cheek puff",
    "顎の開きから唇の閉じを引く": "Jaw opening minus lip closure",
    "左右口角の平均的な上げ下げ": "Mean mouth corner height",
    "口すぼめの符号反転": "Inverted pucker",
    "顎開き": "Jaw opening",
    "唇閉じの符号反転": "Inverted lip closure",
    "上唇を押し上げる": "Upper lip raise",
    "眉頭上げ": "Inner brow raise",
    "左右の眉Yの平均": "Mean brow height",
    "0〜1": "0–1",
    "−1〜0": "−1–0",
    "−1〜1": "−1–1",
    " ＊": " *",
    "左眼の開き": "Left eye openness",
    "左眼の横視線": "Left horizontal gaze",
    "左眼の縦視線": "Left vertical gaze",
    "左眼の細め": "Left squint",
    "左眉の高さ": "Left brow height",
    "右眼の開き": "Right eye openness",
    "右眼の横視線": "Right horizontal gaze",
    "右眼の縦視線": "Right vertical gaze",
    "右眼の細め": "Right squint",
    "右眉の高さ": "Right brow height",
    "口の形「あ」": "Vowel A",
    "口の形「い」": "Vowel I",
    "口の形「う」": "Vowel U",
    "口の形「え」": "Vowel E",
    "口の形「お」": "Vowel O",
}
