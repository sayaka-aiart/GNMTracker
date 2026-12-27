"""Cheek tracking regression on bundled synthetic videos, with no camera or UDP."""

import argparse
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["edge", "compact"], default="edge", nargs="?")
parser.add_argument("--packaged", action="store_true")
args = parser.parse_args()
root = BASE / "dist/MimicTrack-0.5" if args.packaged else BASE
sys.path[:0] = [str(root), str(root / "runtime"), str(BASE)]
sys.dont_write_bytecode = True

from src.calibration import Calibrator, Profile
from src.cheeks import PUFF, SMILE
from src.paths import ROOT, SAMPLES
from src.tracker import Tracker, cv2, np
from tools.cheek_fixture import VISUAL_SMILES, deformation

assert ROOT == root and len(SAMPLES) == 4
outdir = BASE / "qa/v05"
outdir.mkdir(exist_ok=True, parents=True)


def read_clip(path):
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, im = cap.read()
            if not ok:
                break
            yield im
    finally:
        cap.release()


def rounds(sides):
    return np.rint(100 * np.median(np.array(sides)[-5:], axis=0)).astype(int).tolist()


def check_portrait(t, im):
    t.reset()
    d = t.process(im, 0)
    warp = deformation(d.points, im.shape)
    auto = Calibrator(Profile())
    user = Calibrator(Profile())
    measured = {"default": {}, "registered": {}}
    user.start()
    i = 0
    for label, n, l, r in [
        ("neutral", 39, 0, 0),
        ("register", 58, 7, 7),
        ("relax_1", 12, 0, 0),
        ("left", 15, 7, 0),
        ("relax_2", 12, 0, 0),
        ("right", 15, 0, 7),
        ("relax_3", 12, 0, 0),
        ("both", 15, 7, 7),
        ("relax_4", 12, 0, 0),
        ("left_small", 15, 4, 0),
        ("relax_5", 12, 0, 0),
        ("right_small", 15, 0, 4),
        ("relax_6", 12, 0, 0),
    ]:
        if label == "register":
            user.start(puff=True)
        a, b = [], []
        for j in range(n):
            i += 1
            # Change shape over the first three frames of a hold.
            mult = min(1.0, (j + 1) / 3.0)
            f = warp(im, mult * l, mult * r, i)
            d = t.process(f, i / 30)
            assert d, (i, label)
            a.append(auto.step(d.motion, i / 30)[0].cheeks)
            b.append(user.step(d.motion, i / 30)[0].cheeks)
        if label != "register":
            measured["default"][label] = rounds(a)
            measured["registered"][label] = rounds(b)
    measured["span"] = user.profile.cheek_full
    measured["frames"] = i
    return measured, user.profile


def check_clips(t, profiles):
    visual = VISUAL_SMILES
    selected = []
    track = []
    for k, path in enumerate(SAMPLES):
        t.reset()
        c = Calibrator(Profile())
        calibrated = Calibrator(profiles[k])
        for i, im in enumerate(read_clip(path)):
            d = t.process(im, i / 30)
            assert d, (k, i)
            m = c.step(d.motion, i / 30)[0]
            z = calibrated.step(d.motion, i / 30)[0]
            assert np.isclose(m.blend[PUFF], max(m.cheeks))
            selected.append(i in visual[k])
            track.append((m.blend, m.pose, d.motion.blend[SMILE].max(), z.blend[PUFF], d.refreshed))
    assert len(track) == 400
    blend, pose, smile, personal, refresh = map(np.asarray, zip(*track))
    baseline = BASE / f"qa/v03/{args.mode}.npz"
    result = {
        "frames": len(track),
        "gmr_calls": int(refresh.sum()),
        "visual_smiles_by_clip": visual,
    }
    if baseline.exists():
        old = np.load(baseline)
        prev = old["blend"]
        mask = np.arange(52) != PUFF
        rounded = np.rint(blend[:, mask] * 100)
        before = np.rint(prev[:, mask] * 100)
        result.update(
            other_channels_checked=rounded.size,
            other_channels_different=int(np.count_nonzero(rounded != before)),
            max_pose_diff=float(np.abs(pose - old["signal"]).max()),
            max_other_channels_diff=float(np.abs(blend[:, mask] - prev[:, mask]).max()),
            previous_peak=int(np.rint(prev[:, PUFF].max() * 100)),
        )
    for tag, scores in [("default", blend[:, PUFF]), ("registered", personal)]:
        wire = np.rint(scores * 100)
        result[tag] = {}
        for name, mask in [
            ("all", smile >= 0),
            ("smile_proxy", smile >= 0.45),
            ("visual_smiles", np.asarray(selected)),
        ]:
            result[tag][name] = {
                "frames": int(mask.sum()),
                "peak": int(wire[mask].max()),
                "count_ge_20": int((wire[mask] >= 20).sum()),
                "median": float(np.median(wire[mask])),
                "nonzero": int(np.count_nonzero(wire[mask])),
            }
    return result


def main():
    t = Tracker(args.mode)
    report = {
        "mode": args.mode,
        "packaged": args.packaged,
        "method": "4 synthetic first frames. Gaussian lateral displacement at left or right cheek before tracking. Nominal amplitude 7 for full holds, 4 for smaller holds, units scaled by image landmarks. Vary position and brightness. Median of last 5 frames, 0-100, performer left then right. Separate bilateral hold to calibrate. 400 unmodified clip frames at 30 Hz tracker timestamps. Smile proxy is raw max mouthSmile >= 0.45. No labeled camera data.",
        "portraits": [],
    }
    profiles = []
    for path in SAMPLES:
        row, profile = check_portrait(t, next(read_clip(path)))
        report["portraits"].append(row)
        profiles.append(profile)
        print("portrait", len(profiles), row, flush=True)
    report["clips"] = check_clips(t, profiles)
    for tag in ["default", "registered"]:
        rows = [p[tag] for p in report["portraits"]]
        active = [r[name][side] for r in rows for side, name in enumerate(("left", "right"))]
        inactive = [r[name][1 - side] for r in rows for side, name in enumerate(("left", "right"))]
        same = [v for r in rows for v in r["both"]]
        weak = [
            r[name][side] for r in rows for side, name in enumerate(("left_small", "right_small"))
        ]
        weak_other = [
            r[name][1 - side]
            for r in rows
            for side, name in enumerate(("left_small", "right_small"))
        ]
        resting = [v for r in rows for k, pair in r.items() if k.startswith("relax") for v in pair]
        report[tag] = {
            "correct_side": sum(a > b for a, b in zip(active, inactive)),
            "trials": len(active),
            "target_ge_20": sum(v >= 20 for v in active),
            "target_range": [min(active), max(active)],
            "other_peak": max(inactive),
            "both_range": [min(same), max(same)],
            "released_peak": max(resting),
            "weak_target_range": [min(weak), max(weak)],
            "weak_correct_side": sum(x > y for x, y in zip(weak, weak_other)),
            "weak_other_peak": max(weak_other),
        }
    print(report["clips"], report["default"], report["registered"], flush=True)
    (outdir / f"cheeks-{args.mode}.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    assert all(x.cheek_full is not None for x in profiles)
    for tag in ["default", "registered"]:
        assert report[tag]["correct_side"] == 8
        assert report[tag]["other_peak"] < 10
        assert report[tag]["released_peak"] < 10
        assert report[tag]["target_ge_20"] == 8
        assert report[tag]["both_range"][0] >= 20
        assert report["clips"][tag]["smile_proxy"]["peak"] < 10
        assert report["clips"][tag]["visual_smiles"]["peak"] < 10
    assert report["registered"]["weak_correct_side"] == 8
    assert report["registered"]["weak_target_range"][0] >= 10
    assert report["registered"]["weak_other_peak"] < 5
    assert report["default"]["weak_correct_side"] == 8
    assert report["clips"]["registered"]["visual_smiles"]["peak"] < 5
    if "other_channels_different" in report["clips"]:
        assert report["clips"]["other_channels_different"] == 0


if __name__ == "__main__":
    main()
