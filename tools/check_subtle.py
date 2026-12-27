"""Separate validation of weak cheek signals with shifted, compact deformations."""

import argparse
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
build = parser.add_mutually_exclusive_group()
build.add_argument("--v011", action="store_true", help="Run the 0.11 package")
build.add_argument("--v010", action="store_true", help="Run the 0.10 package")
build.add_argument("--v09", action="store_true", help="Run the 0.9 package")
build.add_argument("--v07", action="store_true", help="Run the 0.7 package")
build.add_argument("--v04", action="store_true", help="Run the previous Windows package")
build.add_argument("--v06", action="store_true", help="Run the 0.6 package")
build.add_argument("--source", action="store_true")
args = parser.parse_args()
version = (
    "011"
    if args.v011
    else "010"
    if args.v010
    else "09"
    if args.v09
    else "07"
    if args.v07
    else "06"
    if args.v06
    else "04"
    if args.v04
    else "05"
)
label = "source" if args.source else f"v{version}"
location = BASE / ("qa/v05" if args.v04 else f"qa/v{version}")
location.mkdir(exist_ok=True, parents=True)
root = BASE if args.source else BASE / "dist" / f"MimicTrack-0.{version[1:]}"
sys.path[:0] = [str(root), str(root / "runtime"), str(BASE)]
sys.dont_write_bytecode = True

from src.calibration import Calibrator, Profile
from src.paths import ROOT, SAMPLES
from src.tracker import Tracker, cv2, np
from tools.cheek_fixture import VISUAL_SMILES, deformation

assert root == ROOT and len(SAMPLES) == 4


def shifted_warp(p, image):
    # Raised cosine has finite support. Cheek centre and vertical motion both differ
    # from the bilateral calibration mask. Strength denotes test input, not real mm.
    unit = float(np.linalg.norm(p[175] - p[546])) / 90.0
    y, x = np.mgrid[: image.shape[0], : image.shape[1]].astype("f")
    fields = []
    for q, sign in [(87, 1), (470, -1)]:
        x0, y0 = p[q]
        cx = x0 - sign * unit * 2
        cy = y0 + unit * 5
        r = np.hypot((x - cx) / (unit * 41), (y - cy) / (unit * 34))
        fields.append(unit * (0.5 + 0.5 * np.cos(np.minimum(1.0, r) * np.pi)))

    def transform(left, right):
        a = left * fields[0]
        b = right * fields[1]
        return cv2.remap(
            image, x - a + b, y - 0.12 * (a + b), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )

    return transform


def movement(frame, i):
    size = frame.shape[1::-1]
    m = cv2.getRotationMatrix2D(
        (size[0] * 0.5, size[1] * 0.5), 1.65 * np.sin(0.19 * i), 1 + 0.014 * np.cos(0.23 * i)
    )
    m[:, 2] += [1.4 * np.sin(0.72 * i), 1.7 * np.cos(0.58 * i)]
    view = cv2.warpAffine(frame, m, size, borderMode=cv2.BORDER_REFLECT)
    return cv2.convertScaleAbs(view, alpha=1 + 0.045 * np.cos(0.34 * i), beta=2 * np.sin(0.25 * i))


def bind(tracker, base):
    tracker.reset()
    warp = deformation(tracker.process(base, 0).points, base.shape)
    c = Calibrator(Profile())
    c.start()
    for i in range(1, 98):
        if i == 40:
            c.start(puff=True)
        strength = 7 * min(1, max(0, (i - 39) / 3))
        frame = warp(base, strength, strength, i)
        d = tracker.process(frame, i / 30)
        c.step(d.motion, i / 30)
    assert c.profile.cheek_full
    return c.profile


def evaluation(t, path, smile_indices, smile_sequence):
    clip = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, img = clip.read()
        if not ok:
            break
        frames.append(img)
    clip.release()
    profile = bind(t, frames[0])
    t.reset()
    # Use a different frame for evaluation. Allow the identity fit to restart.
    base = frames[2]
    warp = shifted_warp(t.process(base, 0).points, base)
    c = Calibrator(profile)
    n = 0

    def hold(img, count):
        nonlocal n
        values = []
        for _ in range(count):
            n += 1
            d = t.process(movement(img, n), n / 30)
            assert d, (path, n)
            values.append(c.step(d.motion, n / 30)[0].cheeks)
        return np.rint(100 * np.array(values)).astype(int)

    rest = [hold(base, 20)[-8:]]
    cases = {}
    for size in [2, 3, 4]:
        for side, (left, right) in enumerate([(size, 0), (0, size), (size, size)]):
            test = hold(warp(left, right), 15)
            cases[f"{size}-{side}"] = np.median(test[-5:], axis=0).astype(int).tolist()
            rest.append(hold(base, 10)[-3:])
    smiles = []
    for idx in smile_indices:
        smiles.append(hold(frames[idx], 12)[-5:])
    # Keep the tracker running across open and closed smiles and measure
    # every transition frame, including the period when the lips close.
    t.reset()
    c = Calibrator(profile)
    n = -1
    hold(frames[0], 12)
    sequence = np.vstack([hold(frames[idx], 15) for idx in smile_sequence])
    return {
        "motions": cases,
        "neutral": np.vstack(rest).tolist(),
        "smiles": np.vstack(smiles).tolist(),
        "smile_frames": smile_indices,
        "smile_sequence": smile_sequence,
        "transitions": sequence.tolist(),
    }


def main():
    t = Tracker("edge")
    # Two visibly smiling frame indices per clip, distinct from the v0.4 37-frame set.
    portraits = []
    for path, indices, sequence in zip(
        SAMPLES, [[58, 78], [71, 89], [43, 92], [68, 83]], VISUAL_SMILES, strict=True
    ):
        portraits.append(evaluation(t, path, indices, sequence))
        print("Complete", len(portraits), flush=True)
    if args.v07 or args.v09 or args.v010 or args.v011 or args.source:
        t.close()
    summary = {}
    for size in [2, 3, 4]:
        each = [p["motions"][f"{size}-{s}"][s] for p in portraits for s in [0, 1]]
        other = [p["motions"][f"{size}-{s}"][1 - s] for p in portraits for s in [0, 1]]
        both = [v for p in portraits for v in p["motions"][f"{size}-2"]]
        summary[str(size)] = {
            "active": each,
            "inactive": other,
            "both": both,
            "correct_side": sum(a > b for a, b in zip(each, other, strict=True)),
            "correct_side_ge_10": sum(a >= 10 and b < 10 for a, b in zip(each, other, strict=True)),
        }
    for tag in ["neutral", "smiles", "transitions"]:
        vals = np.vstack([p[tag] for p in portraits]).max(axis=1)
        summary[tag] = {
            "frames": len(vals),
            "max": int(vals.max()),
            "median": float(np.median(vals)),
            "ge_10": int((vals >= 10).sum()),
        }
    print(summary, flush=True)
    report = {
        "build": label,
        "mode": "edge",
        "description": (
            "4 bundled synthetic identities. Calibrate on frame 0. Move a raised-cosine patch on frame 2, "
            "shifted centre and 12% vertical component. Each position held for 15 frames with 1.65 degrees roll, "
            "scale, exposure and translation jitter, median over final 5. Movements labelled strength-side "
            "(0 left, 1 right, 2 both). Strength is a synthetic input level. Controls include eight separate "
            "smiles with motion and all 37 visually selected smiles held for 15 frames in sequence. No camera or UDP."
        ),
        "summary": summary,
        "cases": portraits,
    }
    (location / f"subtle-{label}.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    if not args.v04:
        for tag in ["neutral", "smiles", "transitions"]:
            assert summary[tag]["max"] < 10
        for size in ["2", "3", "4"]:
            assert summary[size]["correct_side"] == 8
            assert max(summary[size]["inactive"]) < 5


if __name__ == "__main__":
    main()
