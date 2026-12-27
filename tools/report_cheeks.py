"""Plot the packaged builds' actual numeric QA results with Windows Japanese fonts."""

import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

QA = Path(__file__).resolve().parents[1] / "qa"
OUT = QA / "v05"
FONT = Path(os.environ["WINDIR"]) / "Fonts"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    pair = [read(QA / v / "cheeks-edge.json") for v in ("v04", "v05")]
    controls = [read(OUT / f"subtle-{v}.json") for v in ("v04", "v05")]
    vram = [read(OUT / f"vram-{m}-720p.json") for m in ("edge", "compact")]
    assert all(p["packaged"] and len(p["portraits"]) == 4 for p in pair)
    for name in ["registered", "default", "portraits", "clips"]:
        assert pair[1][name] == read(OUT / "cheeks-compact.json")[name]
    rows = []
    for n in range(4):
        for side, desc in enumerate(("left_small", "right_small")):
            scores = [p["portraits"][n]["registered"][desc][side] for p in pair]
            rows.append((f"デモ {n + 1}   " + ("左頬", "右頬")[side], *scores))
    rows.append(
        ("笑顔の最大値", *[p["clips"]["registered"]["visual_smiles"]["peak"] for p in pair])
    )
    series = [[max(a, b) for p in r["cases"] for a, b in p["transitions"]] for r in controls]
    assert len(series[0]) == len(series[1]) == 555
    for i, s in enumerate(series):
        assert max(s) == controls[i]["summary"]["transitions"]["max"]
    old, new = "#ffb57f", "#54e5ce"
    white, dim, rule = "#f3f7ff", "#b6c7db", "#2b3e56"
    pic = Image.new("RGB", (2400, 1940), "#0d1521")
    d = ImageDraw.Draw(pic)
    fonts = {}

    def label(x, y, word, size=16, color=white, bold=False, anchor="lm"):
        if (size, bold) not in fonts:
            fonts[size, bold] = ImageFont.truetype(
                str(FONT / ("meiryob.ttc" if bold else "meiryo.ttc")), 2 * size
            )
        d.text((x * 2, y * 2), str(word), font=fonts[size, bold], fill=color, anchor=anchor)

    def line(x1, y1, x2, y2, col=rule, w=1):
        d.line((2 * x1, 2 * y1, 2 * x2, 2 * y2), fill=col, width=int(w * 2))

    def dot(x, y, r, col, inside=None):
        d.ellipse(
            ((x - r) * 2, (y - r) * 2, (x + r) * 2, (y + r) * 2),
            fill=inside or col,
            outline=col,
            width=4,
        )

    for top, bottom in [(118, 588), (610, 888)]:
        d.rounded_rectangle(
            (80, 2 * top, 2320, 2 * bottom), radius=32, fill="#142133", outline=rule, width=2
        )
    label(48, 35, "MIMIC TRACK     /     GNM HEAD     ·     合成テスト", 15, new, True)
    label(48, 77, "笑顔と小さな頬の膨らみ", 30, white, True)
    dot(934, 69, 7, old, "#0d1521")
    label(952, 69, "0.4", 20, old, True)
    dot(1050, 69, 7, new)
    label(1068, 69, "0.5", 20, new, True)
    label(70, 154, "片頬を少し膨らませたときの出力", 22, white, True)
    label(
        70,
        184,
        "4人分の合成顔で、各動作の最後の5枚の中央値を比較。最下段は目視で選んだ笑顔37枚の最大値です。",
        15,
        dim,
    )
    label(1124, 154, "両頬の登録後  /  0〜100", 15, dim, False, "rm")

    def xof(v):
        return 262 + v * 13.4

    for val in range(0, 51, 10):
        x = xof(val)
        label(x, 220, val, 15, dim, False, "mm")
        line(x, 239, x, 558)
    label(1010, 220, "0.4", 16, old, True, "mm")
    label(1100, 220, "0.5", 16, new, True, "mm")
    for i, (title, a, b) in enumerate(rows):
        y = 254 + i * 34 + (14 if i == 8 else 0)
        if i in (2, 4, 6, 8):
            line(70, y - (24 if i == 8 else 17), 1128, y - (24 if i == 8 else 17))
        label(72, y, title, 17, white, i == 8)
        line(xof(a), y, xof(b), y, "#7490ac", 2)
        dot(xof(a), y, 6.5, old, "#142133")
        dot(xof(b), y, 6.5, new)
        label(1010, y, a, 18, old, False, "mm")
        label(1100, y, b, 18, new, True, "mm")
    label(70, 646, "笑顔を切り替えたときの頬の出力", 22, white, True)
    label(
        70,
        677,
        "笑顔37枚を順に15フレームずつ保持。傾き、明るさ、位置を変えながら左右の大きい値を記録しました。",
        15,
        dim,
    )
    label(1124, 646, f"最大値    {max(series[0])}  →  {max(series[1])}", 19, new, True, "rm")

    def pos(i, v):
        return 127 + 994 * i / 554, 838 - v * 2.05

    for v in [0, 20, 40, 60]:
        x, y = pos(0, v)
        line(x, y, 1121, y)
        label(102, y, v, 14, dim, False, "rm")
    start = 0
    for i, entry in enumerate(controls[1]["cases"]):
        end = start + len(entry["transitions"])
        if start:
            x, _ = pos(start, 0)
            line(x, 710, x, 839, "#48617a")
        label(pos((end + start - 1) / 2, 0)[0], 859, f"デモ {i + 1}", 14, dim, False, "mm")
        start = end
    for color, row in zip([old, new], series, strict=True):
        d.line(
            [(2 * x, 2 * y) for x, y in [pos(i, v) for i, v in enumerate(row)]],
            fill=color,
            width=5,
            joint="curve",
        )
        dot(*pos(row.index(max(row)), max(row)), 4, color)
    amounts = [round(r["phases"]["running"]["process"][1] * 2**20 / 1e6) for r in vram]
    label(
        50,
        919,
        f"0.5    専用VRAM     軽量 {amounts[0]} MB    /    最小VRAM {amounts[1]} MB",
        16,
        white,
        True,
    )
    label(1150, 919, "RTX 4070    /    720p    /    30 fps 入力", 15, dim, False, "rm")
    label(
        50,
        948,
        "頬のテストは合成動画と模擬変形を使用。数値は表情の出力強度で、実写での正解率は未測定です。",
        14,
        dim,
    )
    pic.resize((1200, 970), Image.Resampling.LANCZOS).save(OUT / "comparison.png")


if __name__ == "__main__":
    main()
