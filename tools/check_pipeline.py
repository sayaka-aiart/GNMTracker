"""Replay identical, ordered samples through two consecutive Windows bundles."""

import argparse
import json
import sys
import tempfile
import threading
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--baseline", action="store_true", help="Generate the previous version reference first"
)
parser.add_argument("--mode", choices=("edge", "compact"), default="edge")
parser.add_argument("--clip", type=Path, help="Compare a short user clip at its native frame rate")
versions = parser.add_mutually_exclusive_group()
versions.add_argument("--v010", action="store_true", help="Compare 0.9 with 0.10")
versions.add_argument("--v09", action="store_true", help="Compare 0.8 with 0.9")
versions.add_argument("--v07", action="store_true", help="Compare 0.6 with 0.7")
parser.add_argument("--stress", action="store_true", help="Use a 60 Hz 720p accelerated sample")
parser.add_argument(
    "--sample", type=int, choices=(1, 2, 3, 4), default=2, help="Synthetic sample to accelerate"
)
args = parser.parse_args()
modern = args.v07 or args.v09 or args.v010
if args.sample != 2 and not args.stress:
    parser.error("--sample requires --stress")
if args.stress and (args.clip or not modern):
    parser.error("--stress requires --v07, --v09 or --v010 and excludes --clip")
previous, current = (
    ("0.9", "0.10")
    if args.v010
    else ("0.8", "0.9")
    if args.v09
    else ("0.6", "0.7")
    if args.v07
    else ("0.5", "0.6")
)
version = previous if args.baseline else current
bundle = root / "dist" / f"MimicTrack-{version}"
sys.path[:0] = [str(bundle), str(bundle / "runtime")]
sys.dont_write_bytecode = True
from src.calibration import Calibrator, Profile
from src.outputs import INDEX
from src.paths import ROOT, SAMPLES
from src.tracker import Tracker, cv2, np

assert ROOT == bundle and len(SAMPLES) == 4
out = root / (
    "qa/v010" if args.v010 else "qa/v09" if args.v09 else "qa/v07" if args.v07 else "qa/v06"
)
out.mkdir(exist_ok=True, parents=True)
sample_id = args.mode
if args.clip:
    assert args.clip.is_file()
    sample_id += "-" + args.clip.stem
if args.stress:
    sample_id += "-stress"
    if args.sample != 2:
        sample_id += f"-set{args.sample:02d}"
reference = out / f"reference{previous.replace('.', '')}-{sample_id}.npz"


def run(paths):
    tracker = Tracker(args.mode)
    data = {
        k: [] for k in ("points", "blend", "pose", "cheeks", "raw_cheeks", "refresh", "residual")
    }
    pipe = None
    for lap, path in enumerate(paths):
        tracker.reset()
        calibrate = Calibrator(Profile())
        cap = cv2.VideoCapture(str(path))
        assert cap.isOpened()
        fps = cap.get(cv2.CAP_PROP_FPS) if args.clip else 60
        assert 0 < fps <= 60
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert count > 0 and (args.clip or count == 100)
        frames = {}
        if not args.baseline:
            from src.pipeline import Pipeline

            pipe = Pipeline(tracker, threading.Event())
            pipe.start()

        def feed(index):
            if index < count:
                ok, im = cap.read()
                assert ok
                frames[index] = im
                if pipe:
                    pipe.frames.put((im, index / fps, index, lap), timeout=2)

        try:
            # Two in flight so even the most difficult frames are retained.
            feed(0)
            feed(1)
            for i in range(count):
                im = frames.pop(i)
                ts = i / fps
                if pipe:
                    frame, stamp, seq, loop, obs = pipe.ready.get(timeout=5)
                    assert (seq, stamp, loop) == (i, ts, lap) and im is frame
                    found = tracker.resolve(im, ts, obs)
                else:
                    found = tracker.process(im, ts)
                assert found is not None, (lap, i)
                m = calibrate.step(found.motion, ts)[0]
                data["points"].append(found.points)
                data["blend"].append(m.blend)
                data["pose"].append(m.pose)
                data["cheeks"].append(m.cheeks)
                data["raw_cheeks"].append(found.motion.cheek_sample)
                data["refresh"].append(int(found.refreshed))
                data["residual"].append(found.after)
                feed(i + 2)
        finally:
            cap.release()
            if pipe:
                pipe.close()
    runners = getattr(tracker.glr.backend, "runners", {})
    direct_input = bool(getattr(runners.get("serving_default"), "mapped_image", False))
    if version in ("0.7", "0.8", "0.9", "0.10"):
        tracker.close()
    return {k: np.stack(v) for k, v in data.items()}, fps, direct_input


with tempfile.TemporaryDirectory() as tmp:
    paths = [args.clip] if args.clip else SAMPLES
    if args.stress:
        from demo_file import make_demo

        paths = [Path(tmp) / "stress.avi"]
        make_demo(str(paths[0]), SAMPLES[args.sample - 1], 60)
    values, fps, direct_input = run(paths)
if args.baseline:
    np.savez_compressed(reference, **values)
    print(reference, values["points"].shape)
else:
    report = dict(
        preset=args.mode,
        clips=len(paths),
        accelerated_sample=args.sample if args.stress else None,
        versions=[previous, current],
        mapped_landmark_input=direct_input,
        frames=len(values["points"]),
        gmr_frames=int(values["refresh"].sum()),
        fps_timestamps=fps,
        maximum_difference={},
    )
    with np.load(reference) as old:
        for name, val in values.items():
            assert val.shape == old[name].shape
            assert np.array_equal(np.isnan(val), np.isnan(old[name]))
            diff = np.abs(old[name] - val)
            if args.clip and not modern and name == "cheeks":
                continue
            if args.clip and not modern and name == "blend":
                diff = np.delete(diff, INDEX["cheekPuff"], axis=1)
                name = "other_51_blends"
            report["maximum_difference"][name] = float(np.nanmax(diff))
        if args.clip and not modern:
            v = values["blend"]
            rows = np.column_stack(
                [
                    old["blend"][:, INDEX["cheekPuff"]],
                    v[:, INDEX["cheekPuff"]],
                    values["cheeks"],
                    v[
                        :,
                        [
                            INDEX[k]
                            for k in (
                                "mouthSmileLeft",
                                "mouthSmileRight",
                                "mouthPucker",
                                "jawOpen",
                                "eyeBlinkLeft",
                                "eyeBlinkRight",
                            )
                        ],
                    ],
                ]
            )
            report["peak_puff_05_06"] = (100 * rows[:, :2].max(axis=0)).round(2).tolist()
            report["median_residual_px"] = round(float(np.median(values["residual"])), 3)
            result = dict(
                file=args.clip.name,
                fps=fps,
                fields=[
                    "old",
                    "puff",
                    "left",
                    "right",
                    "smileLeft",
                    "smileRight",
                    "pucker",
                    "jaw",
                    "blinkLeft",
                    "blinkRight",
                ],
                samples=np.rint(100 * rows).astype(int).tolist(),
            )
            (out / f"expressions-{sample_id}.json").write_text(
                json.dumps(result, ensure_ascii=False), encoding="utf8"
            )
    print(json.dumps(report))
    (out / f"agreement-{sample_id}.json").write_text(json.dumps(report, indent=2))
    assert all(v <= 1e-5 for v in report["maximum_difference"].values())
