"""Generate the offline parameter reference and Excel-compatible CSV from the app."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import geometry as g, openxr, vts, vts_direct
from src.outputs import NAMES, MAPPING, WIRE, Motion
from src.paths import MODELS

ARK = """眉の外側を下げる・左|眉の外側を下げる・右|両眉の眉頭を上げる|眉尻を上げる・左|眉尻を上げる・右|頬の膨らみ|頬を上げる・左|頬を上げる・右|閉眼・左|閉眼・右|下を見る・左眼|下を見る・右眼|内側を見る・左眼|内側を見る・右眼|外側を見る・左眼|外側を見る・右眼|上を見る・左眼|上を見る・右眼|目を細める・左|目を細める・右|目を見開く・左|目を見開く・右|下顎を前へ|下顎を左へ|下顎を下げる|下顎を右へ|唇を閉じる|えくぼ・左|えくぼ・右|口角を下げる・左|口角を下げる・右|唇を突き出す|口を左へ|下唇を下げる・左|下唇を下げる・右|唇を押し合わせる・左|唇を押し合わせる・右|口すぼめ|口を右へ|下唇の巻き込み|上唇の巻き込み|下唇を押し上げる|上唇を押し上げる|口角を上げる・左|口角を上げる・右|唇を横に引く・左|唇を横に引く・右|上唇を上げる・左|上唇を上げる・右|鼻にしわを寄せる・左|鼻にしわを寄せる・右|舌を出す""".split(
    "|"
)
labels = dict(zip(NAMES, ARK, strict=True))
wire = dict(zip(NAMES, WIRE, strict=True))
xrmap = {part: n for n in NAMES for part in MAPPING[n]}
diff = {n: (p, j) for n, p, j in openxr.CHANNELS}
meta = json.loads((MODELS / "mapper/metadata.json").read_text(encoding="utf8"))
rows = []


def put(group, key, label, limits, route, link, detail, pack=""):
    rows.append([group, key, label, limits, route, link, detail, pack])


for name in NAMES:
    parts = MAPPING[name]
    put(
        "ARKit",
        name,
        labels[name],
        "0〜1",
        "UDP 0〜100",
        wire[name],
        "OpenXR　"
        + " / ".join(parts)
        + (" の平均" if len(parts) > 1 else "")
        + "。目・口・頬などには追加補正あり。",
    )
for i, n in enumerate(meta["output_expression_names"]):
    target = xrmap.get(n)
    v, j = diff[n] if n in diff else ("", labels[target])
    put(
        "OpenXR",
        n,
        j,
        "0〜1",
        "VTS 差分" if v else "変換元",
        v or target,
        f"GNM 出力 [{i}]　"
        + ("ARKit　" + target if target else "ARKitに対応なし")
        + ("。視線は眼球回転から補完。" if n.startswith("eyes_look") else ""),
        "差分22" if v else "",
    )
for i, c in enumerate(g.CHANNELS):
    pack = (
        "優先18・標準65"
        if i in g.PRIMARY
        else "標準65"
        if i in g.STANDARD
        else "個別選択"
    )
    unit = (
        "°"
        if c.key in ("Vergence", "EyeMismatch")
        else "mm²"
        if c.key == "ApertureArea"
        else "比"
        if c.key.startswith(("SideSeal", "MouthRound"))
        else "mm相当"
    )
    put(
        "GNM 独自",
        c.param,
        c.label,
        "−1〜1" if c.low else "0〜1",
        "VTS 選択",
        c.region + " ／ " + c.tag,
        "正方向は"
        + c.positive
        + "。"
        + c.note
        + f" 基準幅 {c.span:g}、不感帯 {c.dead:g}（{unit}）。"
        + (
            "舌の形は推定値。閉口時や舌出し反応が弱いときは抑制。"
            if c.region == "舌"
            else ""
        ),
        pack,
    )
for i, n in enumerate(
    [
        "頭の上下",
        "頭の左右",
        "頭の傾き",
        "頭の横位置",
        "頭の縦位置",
        "頭の前後位置",
        "右眼 上下",
        "右眼 左右",
        "右眼 回転Z",
        "左眼 上下",
        "左眼 左右",
        "左眼 回転Z",
    ]
):
    name = "=head" if i < 6 else "rightEye" if i < 9 else "leftEye"
    dst = [
        "FaceAngleY",
        "FaceAngleX",
        "FaceAngleZ",
        "FacePositionX",
        "FacePositionY",
        "FacePositionZ",
        "EyeRightY",
        "EyeRightX",
        "—",
        "EyeLeftY",
        "EyeLeftX",
        "—",
    ][i]
    put(
        "姿勢",
        name + "[" + str(i if i < 6 else i % 3) + "]",
        n,
        "m" if 3 <= i < 6 else "°",
        "UDP",
        dst,
        "VTS直接接続では左右の基準を適用し、頭の上下・傾きと横視線をVTSの向きに変換。位置はcm、眼球ZはUDPのみ。",
    )
controls = {
    "FaceAngleX": "頭の左右角",
    "FaceAngleY": "頭の上下角（上が正）",
    "FaceAngleZ": "頭の傾き",
    "FacePositionX": "頭の横位置",
    "FacePositionY": "頭の高さ",
    "FacePositionZ": "頭の前後位置",
    "CheekPuff": "左右の頬の大きい側",
    "MouthOpen": "顎の開きから唇の閉じを引く",
    "MouthX": "口全体の左右（左が正）",
    "MouthSmile": "左右口角の平均的な上げ下げ",
    "TongueOut": "舌出し",
    "MouthPucker": "口すぼめの符号反転",
    "MouthFunnel": "唇の突出",
    "JawOpen": "顎開き",
    "MouthPressLipOpen": "唇閉じの符号反転",
    "MouthShrug": "上唇を押し上げる",
    "BrowInnerUp": "眉頭上げ",
    "Brows": "左右の眉Yの平均",
}
for side, ja in [("Left", "左"), ("Right", "右")]:
    controls.update(
        {
            "EyeOpen" + side: ja + "眼の開き",
            "Eye" + side + "X": ja + "眼の横視線",
            "Eye" + side + "Y": ja + "眼の縦視線",
            "EyeSquint" + side[0]: ja + "眼の細め",
            "Brow" + side + "Y": ja + "眉の高さ",
        }
    )
both = set(vts.POSITION_PARAMS + vts.CHEW_PARAMS)
custom = dict(vts_direct.CUSTOM)
custom.update(
    zip(
        vts.PARAMS,
        ["左口角を上げる", "右口角を上げる", "左口角を下げる", "右口角を下げる"],
        strict=True,
    )
)
for k in vts_direct.values(Motion.rest()):
    if k in custom:
        pack = "直接・併用" if k in both else "併用" if k in vts.PARAMS else "直接"
        put(
            "VTS 既存",
            k,
            custom[k],
            "−1〜1" if k in vts.SIGNED else "0〜1",
            pack,
            "カスタム",
            "直接13項目、併用10項目のうち6項目を共有。"
            + ("直接では既存入力がある場合のみ。" if k in vts.PARAMS else ""),
            pack,
        )
    else:
        unit = (
            "°"
            if k.startswith("FaceAngle")
            else "cm"
            if k.startswith("FacePosition")
            else "−1〜0"
            if k in ("MouthPucker", "MouthPressLipOpen")
            else "−1〜1"
            if k == "MouthX" or k.startswith("Eye") and k[-1] in "XY"
            else "0〜1"
        )
        put(
            "VTS 連携",
            k,
            controls[k],
            unit,
            "直接",
            "登録済みのみ",
            "VTSが返す標準入力または対応プラグインの既存入力に限り、設定された範囲内で送信。新規登録なし。",
        )
for i, key in enumerate(meta["input_expression_names"]):
    group = {
        "left_eye_region": "左眼周辺",
        "right_eye_region": "右眼周辺",
        "tongue": "舌",
        "lower_face_region": "下顔面",
        "pupils": "瞳孔領域",
    }[key.rsplit("_", 1)[0]]
    put(
        "内部係数",
        key,
        group + "の表情係数",
        "実数",
        "内部のみ",
        f"入力 [{i}]",
        "GNM v4 の表情ベクトル。一つの係数と特定の動作は一対一には対応しない。"
        + ("瞳孔径の実測値ではない。" if key == "pupils_000" else ""),
    )
assert len(set((r[0], r[1]) for r in rows)) == len(rows) == 52 + 68 + 83 + 12 + 45 + 383
with (ROOT / "parameters.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "分類",
            "パラメーターID",
            "日本語名",
            "範囲・単位",
            "出力",
            "対応名・部位",
            "内容",
            "プリセット",
        ]
    )
    # Escape the literal UDP "=head" marker in spreadsheet cells.
    writer.writerows(
        [("'" + s if s.startswith("=") else s) for s in row] for row in rows
    )
template = (ROOT / "tools/parameters.template.html").read_text(encoding="utf8")
(ROOT / "parameters.html").write_text(
    template.replace(
        "/*ROWS*/", json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    ),
    encoding="utf8",
)
print(len(rows), "catalog rows")
