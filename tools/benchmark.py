"""Benchmark a tracking preset on the synthetic GNM videos (no camera/network)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import ROOT, SAMPLES, modules

modules()
import argparse
import json
import time

import cv2
import numpy as np

from src.outputs import NAMES
from src.tracker import Tracker


def benchmark(preset, limit):
    start = time.perf_counter()
    tracker = Tracker(preset)
    print("Ready", preset, round(time.perf_counter() - start, 3), flush=True)
    metrics = []
    for path in SAMPLES:
        v = cv2.VideoCapture(str(path))
        tracker.reset()
        results = []
        frames = 0
        while frames < limit:
            ok, bgr = v.read()
            if not ok:
                break
            frames += 1
            r = tracker.process(bgr, stamp=(frames - 1) / 30)
            if r is not None:
                results.append(r)
        v.release()
        if not results:
            raise RuntimeError(f"No detections in {path}")
        times = np.array([r.times for r in results[2:] or results])
        total = times.sum(axis=1)
        blend = np.array([r.motion.blend for r in results])
        pose = np.array([r.motion.pose for r in results])
        record = dict(
            clip=path.parent.name,
            frames=frames,
            tracked=len(results),
            gmr_calls=sum(r.refreshed for r in results),
            median_ms=float(np.median(total)),
            p95_ms=float(np.percentile(total, 95)),
            mean_ms=float(np.mean(total)),
            throughput_fps=float(1000 / np.mean(total)),
            median_stage_ms=dict(
                zip(["glr", "gmr", "fit", "output"], np.median(times, axis=0).tolist())
            ),
            reprojection_px=np.median([[r.before, r.after] for r in results], axis=0).tolist(),
            median_sigma=float(np.median([r.sigma for r in results])),
            extreme_angles=np.array([pose.min(0), pose.max(0)]).round(3).tolist(),
            range_by_channel={
                name: [round(float(a), 4), round(float(b), 4)]
                for name, a, b in zip(NAMES, blend.min(0), blend.max(0))
            },
        )
        metrics.append(record)
        print(
            {k: v for k, v in record.items() if k not in ("range_by_channel", "extreme_angles")},
            flush=True,
        )
        print(
            "pose mean",
            pose.mean(0).round(2),
            "max",
            [
                (n, record["range_by_channel"][n][1])
                for n in ["eyeBlinkLeft", "jawOpen", "mouthSmileRight", "mouthPucker", "tongueOut"]
            ],
            flush=True,
        )
    for i in range(6):
        hit = tracker.process(np.zeros_like(bgr))
        if hit is not None:
            raise RuntimeError(f"Blank frame {i} returned a face")
    v = cv2.VideoCapture(str(SAMPLES[0]))
    assert tracker.process(v.read()[1]).refreshed
    v.release()
    (ROOT / "qa/v05").mkdir(parents=True, exist_ok=True)
    (ROOT / "qa/v05" / f"benchmark-{preset}-{limit}.json").write_text(json.dumps(metrics, indent=2))
    print("Blank frame rejection & reacquisition PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=["edge", "full", "large", "fast", "compact"], default="edge")
    p.add_argument("--frames", type=int, default=100)
    args = p.parse_args()
    benchmark(args.preset, args.frames)
