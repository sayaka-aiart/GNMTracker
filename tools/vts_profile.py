"""Create a separate VTube Studio profile for a compatible rig.

Set GNM_VTS_PROFILE_SOURCE to the original folder name, without profile suffixes.

Run with VTube Studio closed. The input model and its original mappings are
read-only. Only a new sibling directory can be created, never overwritten.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path


def _source_name(name: str) -> str:
    if not name.strip(" .") or any(c in name for c in "/\\:"):
        raise ValueError("GNM_VTS_PROFILE_SOURCE must be a single folder name")
    return name


def _profile_source():
    override = os.environ.get("GNM_VTS_PROFILE_SOURCE")
    if override is not None:
        return _source_name(override)
    local = Path(__file__).resolve().parents[1] / "vts-profile.local.txt"
    if local.is_file():
        return _source_name(local.read_text(encoding="utf-8-sig").strip())
    return "ExampleModel"


SOURCE = _profile_source()
NAME = SOURCE + "_MT"
CORNERS_NAME = NAME + "_Corners"
INDEPENDENT_NAME = NAME + "_Independent"
XY_NAME = NAME + "_XY"
CHEW_NAME = NAME + "_Chew"
PUFF_NAME = NAME + "_Puff"
CHEW_LABELS = {
    "ParamCheekPuffLeft": "左頬のふくらみ",
    "ParamCheekPuffRight": "右頬のふくらみ",
    "ParamJawY": "閉じた口の顎の上下",
}
XY_LABELS = {
    "ParamMouthX": "口全体の左右",
    "ParamMouthY": "口全体の上下",
    "ParamJawX": "頬から顎の左右",
}


def brow_profile(source):
    """Retarget only the brow inputs on the existing puff profile, without cloning a rig."""
    if (
        source["Name"] != PUFF_NAME
        or source["FileReferences"]["Model"] != PUFF_NAME + ".model3.json"
    ):
        raise ValueError("Expected the existing puff profile")
    expected = {"ParamARKitBrowInnerUp": "BrowInnerUp"}
    for side, label in (("L", "Left"), ("R", "Right")):
        expected["ParamBrow" + side + "Y"] = "Brow" + label + "Y"
        expected["ParamBrow" + side + "Form"] = "Brows"
        for part in ("Down", "OuterUp"):
            expected["ParamARKitBrow" + part + label] = "S64Brow" + part + label
    new = copy.deepcopy(source)
    settings = new["ParameterSettings"]
    outputs = {r["OutputLive2D"]: r for r in settings if "Brow" in r["OutputLive2D"]}
    if (
        sum("Brow" in r["OutputLive2D"] for r in settings) != len(expected)
        or {k: v["Input"] for k, v in outputs.items()} != expected
    ):
        raise ValueError("Check custom or duplicate eyebrow bindings before remapping")
    # Leave Form and ARKit aliases at their defaults. Otherwise shared Brows
    # or a second driver can reintroduce blink transients on top of the new axes.
    new["ParameterSettings"] = [r for r in settings if r["OutputLive2D"] not in outputs]
    for side, label in (("L", "左"), ("R", "右")):
        for suffix, key, title, sign, smooth in (
            ("Y", "Y", "上下", 1, 3),
            ("Angle", "Tilt", "角度", 1, 4),
            # Positive X moves both meshes to screen right. L is on screen right.
            ("X", "In", "寄せ・開き", -1 if side == "L" else 1, 4),
        ):
            item = dict(outputs["ParamBrow" + side + "Y"])
            item.update(
                Name=label + "眉の" + title,
                Input="GNMBrow" + key + side,
                OutputLive2D="ParamBrow" + side + suffix,
                InputRangeLower=-1, InputRangeUpper=1,
                OutputRangeLower=-sign, OutputRangeUpper=sign,
                ClampInput=True, ClampOutput=True, Smoothing=smooth,
                UseBlinking=False, UseBreathing=False,
            )
            new["ParameterSettings"].append(item)
    return new


def chew_profile(source):
    """Map the two cheeks once each. A mono puff must not drive either contour."""
    if source["Name"] != XY_NAME or source["FileReferences"]["Model"] != XY_NAME + ".model3.json":
        raise ValueError("Expected the XY model")
    new = copy.deepcopy(source)
    settings = new["ParameterSettings"]
    mono = [s for s in settings if s["Input"] == "CheekPuff"]
    expected = {k for k, spec in PROFILE.items() if spec[1] == "CheekPuff"}
    if (
        len(mono) != len(expected)
        or {s["OutputLive2D"] for s in mono} != expected
        or any(s["OutputLive2D"] in CHEW_LABELS for s in settings)
    ):
        raise ValueError("Check the XY model's cheek bindings")
    new["ParameterSettings"] = [s for s in settings if s not in mono]
    template = next(s for s in mono if s["OutputLive2D"] == "ParamARKitCheekPuff")
    for output, label in CHEW_LABELS.items():
        low = -1 if output == "ParamJawY" else 0
        item = dict(template)
        item.update(
            Name=label,
            Input=output.replace("Param", "MT", 1),
            OutputLive2D=output,
            InputRangeLower=low,
            InputRangeUpper=1,
            OutputRangeLower=low,
            OutputRangeUpper=1,
            ClampInput=True,
            ClampOutput=True,
            Smoothing=2,
        )
        new["ParameterSettings"].append(item)
    new["Name"] = CHEW_NAME
    new["ModelID"] = uuid.uuid4().hex
    new["FileReferences"]["Model"] = CHEW_NAME + ".model3.json"
    return new


def xy_profile(source):
    """Assign signed inputs on the XY rig. Retain all four independent corner mappings."""
    if (
        source["Name"] != INDEPENDENT_NAME
        or source["FileReferences"]["Model"] != INDEPENDENT_NAME + ".model3.json"
    ):
        raise ValueError("Expected the independent corner model")
    new = copy.deepcopy(source)
    settings = new["ParameterSettings"]
    old = [
        s
        for s in settings
        if s["OutputLive2D"] in ("ParamARKitMouthLeft", "ParamARKitMouthRight")
    ]
    if (
        len(old) != 2
        or {s["Input"] for s in old} != {"MouthX"}
        or any(s["OutputLive2D"] in XY_LABELS for s in settings)
    ):
        raise ValueError("Check the current mouth position bindings")
    # MouthLeft and MouthRight already move the chin in this model. Using both
    # paths would count lip motion twice and add an artificial jaw shift.
    new["ParameterSettings"] = [s for s in settings if s not in old]
    for output, name in XY_LABELS.items():
        item = dict(old[0])
        item.update(
            Name=name,
            Input=output.replace("Param", "MT", 1),
            OutputLive2D=output,
            InputRangeLower=-1,
            InputRangeUpper=1,
            OutputRangeLower=-1,
            OutputRangeUpper=1,
            ClampInput=True,
            ClampOutput=True,
            Smoothing=2,
        )
        new["ParameterSettings"].append(item)
    new["Name"] = XY_NAME
    new["ModelID"] = uuid.uuid4().hex
    new["FileReferences"]["Model"] = XY_NAME + ".model3.json"
    return new


# (original input, VBridger input, input range, Live2D range, smoothing)
# Jointly drive the cheeks and the nearby supporting meshes, leaving the
# independent red blush and blink parameters attached to their original inputs.
PROFILE = {
    "ParamEyeBallX": ("EyeRightX", "EyeRightX", -0.78, 0.78, 1, -1, 6),
    "ParamEyeBallY": ("EyeRightY", "EyeRightY", -0.79, 0.79, -1, 1, 6),
    "ParamARKitMouthPucker": ("MouthPucker", "MouthPucker", -0.97, -0.28, 0.78, 0, 3),
    "ParamARKitCheekPuff": ("CheekPuff", "CheekPuff", 0.075, 0.90, 0, 1, 3),
    "ParamARKitJawForward": ("S64JawForward", "CheekPuff", 0.18, 0.97, 0, 0.72, 4),
}
for side in ("Left", "Right"):
    PROFILE["ParamARKitCheekSquint" + side] = (
        "S64CheekSquint" + side,
        "CheekPuff",
        0.18,
        0.97,
        0,
        0.7,
        4,
    )
    PROFILE["ParamARKitMouthDimple" + side] = (
        "S64MouthDimple" + side,
        "CheekPuff",
        0.22,
        0.98,
        0,
        0.56,
        4,
    )


# VBridger sends a single smile channel. Use its signed mouth X as a
# proxy for unilateral corner motion on this rig, retaining the global form.
CORNERS = {
    "ParamMouthForm": ("MouthSmile", "MouthSmile", 0.394, 0.824, -1.0, 1.0, 3),
    "ParamARKitMouthSmileLeft": ("MouthSmile", "MouthX", 0.102, 0.305, 0, 1, 3),
    "ParamARKitMouthSmileRight": ("MouthSmile", "MouthX", -0.305, -0.102, 1, 0, 3),
    "ParamARKitMouthFrownLeft": (
        "S64MouthFrownLeft",
        "MouthX",
        -0.31,
        -0.11,
        0.64,
        0,
        4,
    ),
    "ParamARKitMouthFrownRight": (
        "S64MouthFrownRight",
        "MouthX",
        0.11,
        0.31,
        0,
        0.64,
        4,
    ),
    "ParamARKitMouthLeft": ("MouthX", "MouthX", 0.075, 0.77, 0, 0.48, 4),
    "ParamARKitMouthRight": ("MouthX", "MouthX", -0.77, -0.075, 0.48, 0, 4),
}


# The rig has a built-in upward curve with Form at zero. A constant offset
# levels the closed lips. Only the four dedicated channels change tip heights.
INDEPENDENT = {
    "ParamMouthForm": ("MouthSmile", "MouthSmile", 0, 1, -0.48, -0.48, 2),
    **{
        "ParamARKitMouth" + action + side: (
            "MouthX",
            "MTMouth" + action + side,
            0,
            1,
            0,
            1 if action == "Smile" else 0.80,
            2,
        )
        for action in ("Smile", "Frown")
        for side in ("Left", "Right")
    },
}


def _spec(corners, independent):
    if corners and independent:
        raise ValueError("Select one VTS profile")
    if independent:
        return CORNERS_NAME, INDEPENDENT_NAME, INDEPENDENT
    return (NAME, CORNERS_NAME, CORNERS) if corners else (SOURCE, NAME, PROFILE)


def make_profile(source, *, corners=False, independent=False):
    origin, target, mapping = _spec(corners, independent)
    if (
        source["Name"] != origin
        or source["FileReferences"]["Model"] != origin + ".model3.json"
    ):
        raise ValueError("Unexpected model or model3 reference")
    new = copy.deepcopy(source)
    new["Name"] = target
    new["ModelID"] = uuid.uuid4().hex
    new["FileReferences"]["Model"] = target + ".model3.json"
    for output, (expected, inp, lo, hi, low, high, smooth) in mapping.items():
        params = [p for p in new["ParameterSettings"] if p["OutputLive2D"] == output]
        if len(params) != 1 or params[0]["Input"] != expected:
            raise ValueError(
                f"Check the current binding of {output} before adapting this profile"
            )
        params[0].update(
            Input=inp,
            InputRangeLower=lo,
            InputRangeUpper=hi,
            OutputRangeLower=low,
            OutputRangeUpper=high,
            ClampInput=True,
            ClampOutput=True,
            Smoothing=smooth,
        )
    return new


def install(directory: Path, *, corners=False, independent=False) -> Path:
    source = directory.resolve(strict=True)
    origin, name_out, _ = _spec(corners, independent)
    if source.name != origin:
        raise ValueError(f"Select the installed {origin} model directory")
    target = source.with_name(name_out)
    if target.exists():
        raise FileExistsError(target)
    profile = make_profile(
        json.loads((source / (origin + ".vtube.json")).read_bytes()),
        corners=corners,
        independent=independent,
    )
    model = source / (origin + ".model3.json")
    files = json.loads(model.read_bytes())["FileReferences"]
    names = [files["Moc"], *files["Textures"], profile["FileReferences"]["Icon"]]
    for key in ("Physics", "DisplayInfo", "Pose", "UserData"):
        if files.get(key):
            names.append(files[key])
    names.extend(e["File"] for e in files.get("Expressions", []))
    for group in files.get("Motions", {}).values():
        for entry in group:
            names.extend(entry[k] for k in ("File", "Sound") if entry.get(k))
    with tempfile.TemporaryDirectory(dir=source.parent, prefix="_MT_build_") as tmp:
        build = Path(tmp) / name_out
        build.mkdir()
        for name in set(names):
            rel = Path(name)
            src = (source / rel).resolve(strict=True)
            if (
                rel.is_absolute()
                or ".." in rel.parts
                or not src.is_relative_to(source)
                or not src.is_file()
            ):
                raise ValueError(f"Invalid asset path {name}")
            dst = build / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        shutil.copy2(model, build / (name_out + ".model3.json"))
        (build / (name_out + ".vtube.json")).write_text(
            json.dumps(profile, ensure_ascii=False, indent=4), encoding="utf8"
        )
        build.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", type=Path, help="Path to the installed original model folder"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--independent",
        action="store_true",
        help="Create an independent VTS profile from the _MT_Corners folder",
    )
    group.add_argument(
        "--corners",
        action="store_true",
        help="Create the corner variant from the _MT profile",
    )
    args = parser.parse_args()
    print(install(args.model, corners=args.corners, independent=args.independent))
