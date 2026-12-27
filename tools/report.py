"""Summarize the compare.py runs and build the offline Japanese comparison viewer."""

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detail import BLINK, EYE_RIMS, IRIS, LIP_RIMS
from src.outputs import INDEX, NAMES
from src.paths import SAMPLES

OUT = ROOT / "qa/v02"
CHANNELS = [
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "jawOpen",
    "mouthClose",
    "mouthPucker",
    "mouthFunnel",
    "mouthSmileLeft",
    "mouthSmileRight",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeLookDownLeft",
]
MOUTH = [i for i, name in enumerate(NAMES) if name.startswith(("mouth", "jaw"))]


def measured(arr):
    valid = arr["valid"]
    length = len(valid)
    assert length == 400 and np.array_equal(arr["frame"], np.tile(np.arange(100), 4))
    assert np.isin(arr["calls"], [1, 2]).all()
    distance = np.linalg.norm(arr["diff"], axis=-1)

    def regional(ids):
        return round(float(np.median(distance[:, ids][valid[:, ids]])), 4)

    return dict(
        frames=length,
        landmark_calls=length,
        mesh_calls=int(arr["calls"].sum() - length),
        mean_gpu_ms=round(float(arr["gpu"].mean()), 4),
        mean_processing_ms=round(float(arr["ms"].mean()), 4),
        p95_processing_ms=round(float(np.percentile(arr["ms"], 95)), 4),
        median_projection_px=dict(
            eyelids=regional(EYE_RIMS), irises=regional(IRIS.ravel()), inner_lips=regional(LIP_RIMS)
        ),
        clip_mesh_calls=[int((arr["calls"][arr["clip"] == k] - 1).sum()) for k in range(4)],
    )


def jitter(arr):
    assert np.array_equal(arr["frame"], np.tile(np.arange(30), 16))

    def metric(data):
        # Equal weight per channel and still, exclude eight settling frames.
        stills = data.reshape(16, 30, -1)[:, 8:]
        return round(float(stills.std(axis=1).mean()), 5)

    return dict(
        frames=len(arr["frame"]),
        settling_frames_per_still=8,
        gaze_degrees=metric(arr["signal"][:, [6, 7, 9, 10]]),
        eyelids_100=metric(arr["blend"][:, BLINK] * 100),
        mouth_and_jaw_100=metric(arr["blend"][:, MOUTH] * 100),
        jaw_and_seal_100=metric(arr["blend"][:, [INDEX["jawOpen"], INDEX["mouthClose"]]] * 100),
    )


def report():
    results = {"video": {}, "stills": {}}
    records = {}
    base_points = None
    for version in ["baseline", "edge", "full", "large"]:
        with np.load(OUT / f"{version}.npz") as arr:
            results["video"][version] = measured(arr)
            if version == "baseline":
                base_points = arr["pts"]
            if version in ("edge", "full"):
                # Both Edge trackers ingest the very same GLR measurements.
                assert np.allclose(arr["pts"], base_points, atol=0.001)
            records[version] = (
                np.rint(arr["blend"][:, [INDEX[n] for n in CHANNELS]] * 100).astype(int).T.tolist()
            )
        if version in ("baseline", "edge"):
            with np.load(OUT / f"{version}-static.npz") as stills:
                results["stills"][version] = jitter(stills)
    results["conditions"] = {
        "gpu": "RTX 4070",
        "clips": "GNM synthetic set_01 to set_04, 100 frames each at 10 fps, 384x480",
        "time": "30 Hz timestamps for cache and filters. Unpaced inference, six warmup frames, no camera or display.",
        "gpu_timer": "CUDA events around TensorRT execution on each GLR/GMR stream, summed per frame.",
        "stills": "Frames 0/35/55/85 of each clip, each 30 iterations with ±0.7 px translations and ±1.2% brightness.",
        "calibration": "Default profile, no neutral or closed-eye registration.",
        "jitter": "Mean population standard deviation over channels and stills, frames 8 to 29, before UDP rounding.",
        "projection": "Pixel distances to GLR, median over valid points and frames. This is a consistency check.",
    }
    for group in ("video", "stills"):
        print(group, json.dumps(results[group], indent=2))
    (OUT / "comparison.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf8"
    )
    payload = dict(
        metrics=results,
        channels=CHANNELS,
        signals=records,
        clips=[Path(os.path.relpath(path, OUT)).as_posix() for path in SAMPLES],
    )
    template = (ROOT / "tools/report.html").read_text(encoding="utf8")
    (OUT / "comparison.html").write_text(
        template.replace("__RECORDS__", json.dumps(payload, separators=(",", ":"))), encoding="utf8"
    )


if __name__ == "__main__":
    report()
