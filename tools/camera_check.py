"""Explicitly requested, bounded camera diagnostic. No display, images, or sockets."""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import ROOT, modules

modules()
import numpy as np

from src.runtime import Reader, cameras
from src.tracker import Tracker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", required=True)
    name = parser.parse_args().camera
    (src,) = [s for s in cameras() if s.name == name]
    tracker = Tracker("edge")
    cancel = threading.Event()
    reader = Reader(src, cancel, max_seconds=10)
    times = []
    tracked = 0
    last = 0
    resolution = None
    reader.start()
    try:
        while not cancel.is_set():
            if not reader.ready.wait(0.2):
                continue
            reader.ready.clear()
            if not reader.latest or cancel.is_set():
                break
            img, stamp, i, _ = reader.latest
            if i == last:
                continue
            last = i
            resolution = list(img.shape[:2][::-1])
            t = time.monotonic()
            det = tracker.process(img)
            times.append(1000 * (time.monotonic() - t))
            tracked += int(det is not None)
    finally:
        cancel.set()
        reader.join(timeout=2)
    if reader.error or reader.released is None or not times:
        raise RuntimeError(reader.error or "No frames or release timeout")
    seconds = reader.released - reader.started
    streaming = max(reader.last - reader.first, 0.001)
    stats = dict(
        camera=name,
        seconds=round(seconds, 3),
        resolution=resolution,
        startup_s=round(reader.first - reader.started, 3),
        streaming_capture_fps=round((reader.count - 1) / streaming, 2),
        streaming_processed_fps=round((len(times) - 1) / streaming, 2),
        captured=reader.count,
        processed=len(times),
        tracked=tracked,
        capture_fps=round(reader.count / seconds, 2),
        processed_fps=round(len(times) / seconds, 2),
        median_ms=round(float(np.median(times)), 2),
        p95_ms=round(float(np.percentile(times, 95)), 2),
        released=True,
    )
    print(stats)
    (ROOT / "qa").mkdir(exist_ok=True)
    (ROOT / "qa/camera-directshow.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
