"""Compare tracking on the bundled synthetic clips. No camera or external output."""

import argparse
import ctypes as ct
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "version", choices=["baseline", "edge", "full", "large", "compact", "fast", "v02"]
)
parser.add_argument(
    "--archive",
    action="store_true",
    help="Use the archived v0.2 engines for the v0.1 vs v0.2 report",
)
parser.add_argument("--frames", type=int, default=100)
parser.add_argument("--static", action="store_true")
parser.add_argument(
    "--v03", action="store_true", help="Use the archived 0.3 build and output folder"
)
args = parser.parse_args()
old = args.version == "baseline"
prior = args.version == "v02" or args.archive
OUT = ROOT / ("qa/v02" if args.archive or old else "qa/v03" if args.v03 or prior else "qa/v05")
OUT.mkdir(parents=True, exist_ok=True)
sys.dont_write_bytecode = True
sys.path.insert(
    0,
    str(
        ROOT / "dist/MimicTrack"
        if old
        else ROOT / "dist/MimicTrack-0.2"
        if prior
        else ROOT / "dist/MimicTrack-0.3"
        if args.v03
        else ROOT
    ),
)
from src.paths import SAMPLES, modules

modules()
import cv2
import numpy as np
from gnm_live import trt_backend

from src.calibration import Calibrator, Profile
from src.tracker import Tracker


# Time only TensorRT inference enqueues, on the stream of each engine.
class GpuTimer:
    def __init__(self):
        self.api = ct.WinDLL(str(Path(os.environ["CUDA_PATH"]) / "cudart64_13.dll"))
        self.start, self.stop = ct.c_void_p(), ct.c_void_p()
        self.call("cudaEventCreate", ct.byref(self.start))
        self.call("cudaEventCreate", ct.byref(self.stop))
        self.ms = 0.0
        self.calls = 0

    def call(self, name, *args):
        status = getattr(self.api, name)(*args)
        if status:
            raise RuntimeError((name, status))

    def close(self):
        for e in (self.start, self.stop):
            self.call("cudaEventDestroy", e)

    def execute_async_v3(self, stream):
        self.call("cudaEventRecord", self.start, ct.c_void_p(stream))
        ok = self.original.execute_async_v3(stream)
        self.call("cudaEventRecord", self.stop, ct.c_void_p(stream))
        return ok

    def wrap(self):
        forward = trt_backend._Engine.__call__

        def measure(engine, inputs):
            self.original = engine.context
            engine.context = self
            try:
                result = forward(engine, inputs)  # includes stream sync
            finally:
                engine.context = self.original
                del self.original
            elapsed = ct.c_float()
            self.call("cudaEventElapsedTime", ct.byref(elapsed), self.start, self.stop)
            self.ms += elapsed.value
            self.calls += 1
            return result

        trt_backend._Engine.__call__ = measure


# Independently reproject the fitted mesh for both revisions.
def geometry(fitter, fit, g, K, target, rotations):
    exp, face, center = fit[:3]
    pose = np.array([cv2.Rodrigues(v)[0] for v in rotations], dtype="f")
    local = fitter.neutral + (exp @ fitter.expr).reshape(-1, 3)
    if fitter.correction is not None:
        local += ((pose - np.eye(3, dtype="f")).ravel() @ fitter.correction).reshape(-1, 3)
    origin = fitter.pivots
    world = origin.copy()
    world[0] += g.translation[0]
    world[1] = center
    pose[1] = face
    for i in [2, 3]:
        world[i] = center + face @ (origin[i] - origin[1])
        pose[i] = face @ pose[i]
    R = (fitter.weights @ pose.reshape(4, 9)).reshape(-1, 3, 3)
    xyz = (R @ local[:, :, None])[:, :, 0] + fitter.weights @ (
        world - (pose @ origin[:, :, None])[:, :, 0]
    )
    return (xyz[:, :2] / xyz[:, 2:] * K[0, 0] + K[:2, 2]) - target


def main():
    tracker = Tracker("edge" if old or args.version == "v02" else args.version)
    timer = GpuTimer()
    timer.wrap()
    fit_run = tracker.fit.run

    def capture(*a, **kwargs):
        result = fit_run(*a, **kwargs)
        tracker.captured = a, result
        return result

    tracker.fit.run = capture
    data = []
    # Both engines warm, discard state and exclude these frames from all metrics.
    v = cv2.VideoCapture(str(SAMPLES[0]))
    _, im = v.read()
    v.release()
    for _ in range(6):
        tracker.process(im)
    cases = [
        (n, path, start)
        for n, path in enumerate(SAMPLES)
        for start in ([0, 35, 55, 85] if args.static else [0])
    ]
    for n, path, start in cases:
        v = cv2.VideoCapture(str(path))
        if start:
            v.set(cv2.CAP_PROP_POS_FRAMES, start)
        tracker.reset()
        cal = Calibrator(Profile())
        for i in range(args.frames):
            if not args.static or not i:
                ok, base = v.read()
                if not ok:
                    break
            im = base
            if args.static:
                # Known fixed expression with subpixel movement and brightness variation.
                x, y = np.cos(i * 2.36), np.sin(i * 1.99)
                im = cv2.warpAffine(
                    base,
                    np.float32([[1, 0, 0.7 * x], [0, 1, 0.7 * y]]),
                    base.shape[1::-1],
                    borderMode=cv2.BORDER_REFLECT,
                )
                im = cv2.convertScaleAbs(im, alpha=1 + 0.012 * np.sin(i * 1.6))
            timer.ms = timer.calls = 0
            r = tracker.process(im) if old else tracker.process(im, stamp=i / 30)
            if r is None:
                raise RuntimeError(f"missed {n}:{i}")
            out = cal.step(r.motion, i / 30)[0]
            params, fit = tracker.captured
            g, pts, sig, valid, K = params[:5]
            rot = g.rotations[0] if old else tracker.fit.rotations
            diff = geometry(tracker.fit, fit, g, K, pts, rot)
            data.append(
                dict(
                    clip=n,
                    start=start,
                    frame=i,
                    raw=r.motion.blend,
                    pose=r.motion.pose,
                    blend=out.blend,
                    signal=out.pose,
                    sigma=sig,
                    pts=pts,
                    diff=diff,
                    valid=valid,
                    gpu=timer.ms,
                    calls=timer.calls,
                    ms=sum(r.times),
                    error=r.after,
                )
            )
        v.release()
    timer.close()
    arr = {k: np.asarray([r[k] for r in data]) for k in data[0]}
    name = args.version + ("-static" if args.static else "")
    np.savez_compressed(OUT / (name + ".npz"), **arr)
    print(
        name,
        len(data),
        "GMR",
        sum(arr["calls"] - 1),
        "GPU ms",
        arr["gpu"].mean(),
        "total",
        arr["ms"].mean(),
        "err",
        np.median(arr["error"]),
    )


if __name__ == "__main__":
    main()
