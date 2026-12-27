"""Time the tracking engine alone on exactly the same 100-frame sequence per lap."""

import argparse
import gc
import json
import sys
import tempfile
import threading
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--build", choices=["0.8", "0.9", "0.10", "0.11", "source"], default="0.11")
p.add_argument("--laps", type=int, default=4)
p.add_argument("--mode", choices=["edge", "compact"], default="edge")
p.add_argument("--label", default="")
args = p.parse_args()
assert args.laps > 0
bundle = root if args.build == "source" else root / "dist" / f"MimicTrack-{args.build}"
sys.path[:0] = [str(bundle), str(bundle / "runtime")]
sys.dont_write_bytecode = True
from src.paths import ROOT, SAMPLES, modules

modules()
from demo_file import make_demo

from src.calibration import Calibrator, Profile
from src.pipeline import Pipeline
from src.tracker import LandmarkFit, Tracker, cv2, np

assert ROOT == bundle
now = time.perf_counter


def inputs():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "stress.avi")
        make_demo(path, SAMPLES[1], 60)
        cap = cv2.VideoCapture(path)
        frames = [cap.read()[1] for _ in range(100)]
        assert all(frame.shape == (720, 1280, 3) for frame in frames)
        cap.release()
    return frames


def fit_start(tracker):
    # Isolate host allocations made while reading the head model after imports.
    ids = tracker.glr.decoder.metadata.landmark_indices
    path = ROOT / "models/head/gnm_head.npz"
    if not path.is_file():
        from src.head import head_path

        path = head_path(path.parent)
    times = []
    peak = []
    for _ in range(3):
        gc.collect()
        tracemalloc.start()
        start = now()
        instance = LandmarkFit(path, ids)
        times.append((now() - start) * 1000)
        peak.append(tracemalloc.get_traced_memory()[1] / 1e6)
        tracemalloc.stop()
        del instance
    return dict(median_ms=round(float(np.median(times)), 3), peak_traced_mb=round(max(peak), 3))


def run(tracker, frames):
    timings = defaultdict(list)

    def time_stage(owner, name):
        function = getattr(owner, name)

        def wrapper(*a, **kw):
            start = now()
            result = function(*a, **kw)
            key = ("fit_reuse" if kw.get("reused") else "fit_fresh") if name == "run" else name
            timings[key].append(1000 * (now() - start))
            return result

        setattr(owner, name, wrapper)

    for stage in ("extract", "prepare_crop", "predict", "resolve"):
        time_stage(tracker, stage)
    time_stage(tracker.fit, "run")
    calibrator = Calibrator(Profile())
    for i in range(12):
        tracker.process(frames[i], i / 60)
    tracker.reset()
    timings.clear()
    gc.collect()
    pipeline = Pipeline(tracker, threading.Event())
    pipeline.start()
    count = len(frames) * args.laps

    def submit(i):
        if i < count:
            pipeline.frames.put((frames[i % 100], i / 60, i, i // 100), timeout=3)

    try:
        cpu = time.process_time()
        start = now()
        for i in range(3):
            submit(i)
        refresh = 0
        for i in range(count):
            image, stamp, seq, lap, obs = pipeline.ready.get(timeout=5)
            assert seq == i and stamp == i / 60
            if i % 100 == 0:
                tracker.reset_fit()
                calibrator.clear()
            submit(i + 3)
            detection = tracker.resolve(image, stamp, obs)
            assert detection is not None
            refresh += detection.refreshed
            calibrator.step(detection.motion, stamp)
        elapsed = now() - start
        cpu = time.process_time() - cpu
    finally:
        pipeline.close()
    assert not pipeline.error
    return dict(
        frames=count,
        refresh=int(refresh),
        seconds=round(elapsed, 4),
        uncapped_fps=round(count / elapsed, 3),
        cpu_ms_per_frame=round(cpu * 1000 / count, 3),
        stages_ms={
            k: dict(
                count=len(x),
                mean=round(float(np.mean(x)), 3),
                median=round(float(np.median(x)), 3),
                p95=round(float(np.percentile(x, 95)), 3),
            )
            for k, x in timings.items()
        },
    )


if __name__ == "__main__":
    frames = inputs()
    start = now()
    tracker = Tracker(args.mode)
    try:
        report = dict(
            build=args.build,
            preset=args.mode,
            tracker_init_ms=round(1000 * (now() - start), 2),
            fit_load=fit_start(tracker),
            **run(tracker, frames),
        )
    finally:
        tracker.close()
    print(json.dumps(report))
    path = root / ("qa/v011" if args.build in ("0.11", "source") else "qa/v010") / f"engine-{args.build}-{args.mode}{args.label}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf8")
