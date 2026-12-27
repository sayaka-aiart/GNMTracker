"""Compare v0.2, Edge and Compact on matching frames. Purely offline analysis."""

import json
from pathlib import Path

import numpy as np
from report import jitter, measured

from src.outputs import INDEX, NAMES

OUT = Path(__file__).resolve().parents[1] / "qa/v03"
VERSIONS = ("v02", "edge", "compact")
GROUPS = {
    "eyelids": ["eyeBlinkLeft", "eyeBlinkRight"],
    "gaze": [n for n in NAMES if n.startswith("eyeLook")],
    "mouth": [n for n in NAMES if n.startswith(("jaw", "mouth"))],
    "all": NAMES,
}


def delta(reference, candidate):
    """Compare directions before rounding and all 52 expressions as sent via UDP."""
    for name in ("clip", "start", "frame", "pts", "valid", "calls"):
        if not np.array_equal(reference[name], candidate[name]):
            raise ValueError(f"Inputs or mesh execution schedule changed: {name}")
    report = {}
    for key, channel_names in GROUPS.items():
        cols = [INDEX[name] for name in channel_names]
        before = reference["blend"][:, cols] * 100
        after = candidate["blend"][:, cols] * 100
        change = np.abs(np.rint(before) - np.rint(after))
        report[key] = dict(
            values=int(change.size),
            same=int((change == 0).sum()),
            same_percent=round(100 * float((change == 0).mean()), 3),
            largest_wire_difference=int(change.max()),
            mean_absolute_difference_unrounded=round(float(np.abs(before - after).mean()), 6),
        )
    for key, cols in (
        ("gaze_xyz_degrees", slice(6, 12)),
        ("head_degrees", slice(0, 3)),
        ("position_mm", slice(3, 6)),
    ):
        values = np.abs(candidate["signal"][:, cols] - reference["signal"][:, cols])
        if key == "position_mm":
            values *= 1000
        report[key] = {"mean": round(float(values.mean()), 6), "max": round(float(values.max()), 6)}
    return report


def main():
    result = {
        "conditions": {
            "gpu": "RTX 4070",
            "units": "MiB for memory, milliseconds for elapsed time",
            "video": "4 original GNM synthetic clips at 384x480, 400 frames, simulated 30 Hz timestamps, no input pacing. Includes six warmups excluded from timing.",
            "static": "16 stills with subpixel movement and brightness perturbation, 30 frames each, excluding the first 8 for jitter only",
            "live_file": "9-second measurements with 1280x720 padded synthetic set_02 MJPG replayed at 30 fps in the packaged UI, no camera, no output routes. No model warm-up included in the fps sample.",
            "meaning": "Signal agreement with v0.2, not absolute accuracy. GPU stream times include transfer waits. VRAM from Windows dedicated GPU process counters sampled approximately every 85 ms.",
        }
    }
    for test, suffix, metrics in [("video", "", measured), ("static", "-static", jitter)]:
        arrays = {name: dict(np.load(OUT / f"{name}{suffix}.npz")) for name in VERSIONS}
        section = result[test] = {}
        for name, data in arrays.items():
            row = section[name] = metrics(data)
            if name != "v02":
                row["difference_from_v02"] = delta(arrays["v02"], data)
                print(
                    test,
                    name,
                    "vs v02",
                    row["difference_from_v02"]["all"],
                    "eye angles",
                    row["difference_from_v02"]["gaze_xyz_degrees"],
                )
        for key in ("blend", "signal"):
            if not np.array_equal(arrays["edge"][key], arrays["compact"][key]):
                raise AssertionError(f"{key} differs between the streamed presets")
        section["edge_and_compact_signals_identical"] = True
    streams = result["live_file"] = {}
    for version in (*VERSIONS, "fast"):
        log = json.loads((OUT / f"vram-{version}-720p.json").read_text(encoding="utf8"))
        phases = log["phases"]
        streams[version] = dict(
            **log["active"],
            dedicated_mib=phases["running"]["process"][1],
            sampled_peak_mib=max(p["process"][2] for p in phases.values()),
            stopped_mib=phases["stopped"]["process"][1],
            private_commit_mib=phases["running"]["private_commit"][1],
        )
        print(version, streams[version])
    (OUT / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    for name in ("edge", "compact"):
        for test in ("video", "static"):
            diff = result[test][name]["difference_from_v02"]
            assert diff["all"]["largest_wire_difference"] <= 1
            assert max(diff[k]["max"] for k in ("gaze_xyz_degrees", "head_degrees")) < 0.1
        assert 500e6 <= streams[name]["dedicated_mib"] * 2**20 <= 800e6
        assert streams[name]["sampled_peak_mib"] * 2**20 <= 800e6


if __name__ == "__main__":
    main()
