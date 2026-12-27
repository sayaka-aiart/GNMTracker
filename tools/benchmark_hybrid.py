"""Run a calibrated Hybrid session on the README's paced 720p60 replay."""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import SAMPLES, modules

modules()
import cv2
import numpy as np

from src import bundled_mapper
from src.app import camera_profile
from src.direct_mapper import MapperOverride
from src.local_api import process_vram
from src.runtime import Session, Source

WARMUP, SECONDS, INPUT_FPS = 3, 30, 60


def replay(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), INPUT_FPS, (1280, 720))
    if not writer.isOpened():
        raise RuntimeError("Cannot create the temporary MJPEG replay")
    try:
        for index in (1, 2, 0):
            video = cv2.VideoCapture(str(SAMPLES[index]))
            try:
                images = [video.read()[1] for _ in range(100)]
            finally:
                video.release()
            if any(frame is None for frame in images):
                raise RuntimeError(f"Cannot read demo {index + 1}")
            for i in range(12 * INPUT_FPS):
                image = cv2.resize(images[99 - abs(i % 198 - 99)], (576, 720))
                writer.write(cv2.copyMakeBorder(
                    image, 0, 0, 352, 352, cv2.BORDER_CONSTANT, value=(16, 16, 16)
                ))
    finally:
        writer.release()


def measure(path, fps):
    session = Session(Source("720p60", str(path)), camera_profile(), routes=(),
                      limit=fps, interpolate=False)
    session.mapper_override = MapperOverride(bundled_mapper.load(), bundled=True)
    session.commands.put(("reference", False))
    rows, memory = [], []

    class Observer:
        def web(self, now, stamp, num, motion, valid, **kwargs):
            if num > (WARMUP + SECONDS) * INPUT_FPS:
                session.stop.set()
            elif num > WARMUP * INPUT_FPS:
                rows.append((now, stamp, valid))

    session.comparison = Observer()
    session.start()
    deadline = time.perf_counter() + SECONDS + 60
    try:
        while session.is_alive():
            session.join(0.25)
            if time.perf_counter() > deadline:
                raise TimeoutError("Replay did not finish")
            if rows and not session.stop.is_set():
                value = process_vram()
                if value is not None:
                    memory.append(value)
    finally:
        session.stop.set()
        session.join(5)
    registered = False
    while not session.events.empty():
        key, data = session.events.get()
        if key == "error":
            raise RuntimeError(data)
        if key == "reference" and data[-1] is not None:
            registered = True
    delays = [(now - stamp) * 1000 for now, stamp, valid in rows if valid]
    if not registered or len(delays) < 2 or rows[-1][0] - rows[0][0] < SECONDS - 1:
        raise RuntimeError("Incomplete session or neutral calibration")
    return {
        "fps_limit": fps, "tracked": len(delays), "target": SECONDS * fps,
        "tracking_fps": (len(delays) - 1) / (rows[-1][0] - rows[0][0]),
        "median_ms": float(np.median(delays)), "p95_ms": float(np.percentile(delays, 95)),
        "peak_dedicated_mib": max(memory, default=None),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=int, choices=(20, 30, 60), default=60)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "replay.avi"
        replay(path)
        print(json.dumps(measure(path, args.fps), indent=2))
