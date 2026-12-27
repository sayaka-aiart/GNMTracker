"""Mimic Track's generic UDP route must remain independent of the VBridger preset."""

import copy
import json
import socket
from contextlib import ExitStack

import numpy as np
import pytest

from src.outputs import INDEX, LOOK, SMILES, Motion, Route, Sender, vbridger_values
from tools.vts_profile import (
    CORNERS,
    CORNERS_NAME,
    NAME,
    PROFILE,
    SOURCE,
    install,
    make_profile,
)


def test_expressive_only_on_requested_socket():
    motion = Motion.rest()
    motion.pose[:] = np.linspace(-12, 12, 12)
    motion.cheeks = np.array([0.125, 0.5])
    motion.blend[INDEX["eyeLookInLeft"]] = 0.5
    motion.blend[INDEX["mouthPucker"]] = 0.59
    motion.blend[INDEX["mouthSmileLeft"]] = 0.24
    raw = motion.blend.copy()
    ordinary = motion.packet()
    with ExitStack() as stack:
        receivers = [
            stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) for _ in range(2)
        ]
        for r in receivers:
            r.bind(("127.0.0.1", 0))
            r.settimeout(1)
        sender = Sender()
        stack.callback(sender.close)
        sender.set_routes(
            [Route(port=r.getsockname()[1], expressive=(i == 0)) for i, r in enumerate(receivers)]
        )
        sender.send(motion)
        boosted, standard = [r.recv(2048) for r in receivers]
        assert boosted == motion.packet(expressive=True)
        assert standard == ordinary == motion.packet()
        assert b"cheekPuff-65|" in boosted and b"cheekPuff-50|" in standard
        assert b"eyeLookIn_L-73|" in boosted and b"eyeLookIn_L-50|" in standard
        assert boosted.split(b"=head#")[1] == ordinary.split(b"=head#")[1]
        assert b"cheekPuff&19|" in motion.packet(True, "left", True)
        sender.set_routes(())
        assert all(r.recv(2048) == Motion.rest().packet() for r in receivers)
    np.testing.assert_array_equal(motion.blend, raw)
    np.testing.assert_array_equal(motion.cheeks, [0.125, 0.5])


def test_expressive_retains_neutral_speech_and_smile():
    m = Motion.rest()
    assert m.packet() == m.packet(expressive=True)
    m.blend[SMILES] = [0.78, 0.63]
    m.blend[INDEX["mouthClose"]] = 0.25
    assert m.packet() == m.packet(expressive=True)
    m.blend[INDEX["mouthPucker"]] = 0.56
    m.blend[INDEX["jawOpen"]] = 0.64
    assert m.packet() == m.packet(expressive=True)
    m.blend[INDEX["jawOpen"]] = 0.27
    boosted = vbridger_values(m.blend)
    assert 0.80 < boosted[INDEX["mouthPucker"]] < 1.0
    assert np.all(boosted[SMILES] < m.blend[SMILES])
    keep = np.ones(52, dtype=bool)
    keep[SMILES + [INDEX["mouthPucker"]]] = False
    np.testing.assert_array_equal(boosted[keep], m.blend[keep])


def test_directional_gaze_puff_and_pucker_are_monotonic():
    x = np.linspace(0.0, 1.0, 101)
    slots = LOOK + [INDEX["mouthPucker"], INDEX["cheekPuff"]]
    frames = np.zeros((len(x), 52))
    frames[:, slots] = x[:, None]
    out = np.stack([vbridger_values(b) for b in frames])
    np.testing.assert_array_equal(out[[0, -1]], frames[[0, -1]])
    assert np.all(np.diff(out[:, slots], axis=0) > 0.0)
    assert np.all(out[50, slots] > frames[50, slots])
    assert (out[:, LOOK] == out[:, LOOK[:1]]).all()


def test_standard_uses_original_side_precision():
    m = Motion.rest()
    m.blend = m.blend.astype(np.float32)
    m.cheeks = np.array([0.14500000001, 0.559999999])
    assert b"cheekPuff-15|" in m.packet(puff="left")
    assert b"cheekPuff-56|" in m.packet(puff="right")
    m.cheeks[0] = np.nan
    with pytest.raises(ValueError):
        m.packet(expressive=True)


def original():
    return {
        "Name": SOURCE,
        "ModelID": "original",
        "FileReferences": {"Model": SOURCE + ".model3.json", "Icon": "icon.png"},
        "ParameterSettings": [{"Input": v[0], "OutputLive2D": k} for k, v in PROFILE.items()]
        + [{"Input": "MouthSmile", "OutputLive2D": "ParamCheek"}],
    }


def test_profile_keeps_user_rig_and_rejects_other_bindings(tmp_path):
    config = original()
    before = copy.deepcopy(config)
    mapped = make_profile(config)
    assert config == before and mapped["ModelID"] != config["ModelID"]
    params = {p["OutputLive2D"]: p for p in mapped["ParameterSettings"]}
    assert params["ParamCheek"] == before["ParameterSettings"][-1]
    assert params["ParamARKitMouthPucker"]["OutputRangeLower"] == 0.78
    assert params["ParamARKitCheekPuff"]["Input"] == "CheekPuff"
    assert params["ParamEyeBallX"]["OutputRangeLower"] == 1
    for key, vals in PROFILE.items():
        assert params[key]["Input"] == vals[1]
    config["ParameterSettings"][0]["Input"] = "custom"
    with pytest.raises(ValueError):
        make_profile(config)


def test_install_new_sibling_only(tmp_path):
    src = tmp_path / SOURCE
    src.mkdir()
    source_profile = src / (SOURCE + ".vtube.json")
    source_profile.write_text(json.dumps(original()))
    model = src / (SOURCE + ".model3.json")
    files = {"Moc": "rig.moc3", "Textures": ["image.png"]}
    for p in ("rig.moc3", "icon.png", "image.png"):
        (src / p).write_bytes(b"asset")

    def refs():
        model.write_text(json.dumps({"FileReferences": files}))

    (tmp_path / "outside").write_bytes(b"outside")
    files["Textures"].append("../outside")
    refs()
    with pytest.raises(ValueError):
        install(src)
    assert not (tmp_path / NAME).exists()
    files["Textures"].pop()
    refs()
    target = install(src)
    assert target == tmp_path / NAME
    assert (target / (NAME + ".model3.json")).read_bytes() == model.read_bytes()
    assert json.loads(source_profile.read_bytes()) == original()
    with pytest.raises(FileExistsError):
        install(src)


def mt_config():
    config = make_profile(original())
    config["ParameterSettings"].extend(
        {"Input": item[0], "OutputLive2D": key} for key, item in CORNERS.items()
    )
    return config


def test_corner_variant_keeps_base_settings_and_rejects_unexpected_input():
    source = mt_config()
    before = copy.deepcopy(source)
    new = make_profile(source, corners=True)
    assert source == before
    assert new["Name"] == CORNERS_NAME and new["ModelID"] != source["ModelID"]
    assert new["FileReferences"]["Model"] == CORNERS_NAME + ".model3.json"
    for prev, now in zip(before["ParameterSettings"], new["ParameterSettings"], strict=True):
        if prev["OutputLive2D"] not in CORNERS:
            assert now == prev
    source["ParameterSettings"][-1]["Input"] = "MyChannel"
    with pytest.raises(ValueError, match="binding"):
        make_profile(source, corners=True)
    with pytest.raises(ValueError, match="Unexpected model"):
        make_profile(original(), corners=True)


def test_corner_variant_sign_center_and_limits():
    new = make_profile(mt_config(), corners=True)
    params = {p["OutputLive2D"]: p for p in new["ParameterSettings"]}
    form = params["ParamMouthForm"]
    assert form["Input"] == "MouthSmile"
    assert (form["OutputRangeLower"], form["OutputRangeUpper"]) == (-1.0, 1.0)

    def response(key, x):
        p = params["ParamARKitMouth" + key]
        assert p["Input"] == "MouthX" and p["ClampInput"] and p["ClampOutput"]
        return np.interp(
            x,
            [p["InputRangeLower"], p["InputRangeUpper"]],
            [p["OutputRangeLower"], p["OutputRangeUpper"]],
        )

    for v in [0, 0.05, 0.1, 0.11, 0.2, 0.31, 0.9]:
        for action in ("Smile", "Frown", ""):
            assert response(action + "Right", v) == pytest.approx(response(action + "Left", -v))
            assert response(action + "Left", v) == pytest.approx(response(action + "Right", -v))
        assert response("SmileRight", v) == response("FrownLeft", v) == 0
        if v <= 0.10:
            assert response("SmileLeft", v) == response("FrownRight", v) == 0
    assert response("SmileLeft", 0.2) > response("FrownRight", 0.2) > 0
    assert response("SmileLeft", 1) == 1 and response("FrownRight", 1) == 0.64
    assert response("Left", 1) == 0.48


def test_corner_install_is_separate_and_never_overwrites(tmp_path):
    source = tmp_path / NAME
    source.mkdir()
    base = source / (NAME + ".vtube.json")
    raw = json.dumps(mt_config())
    base.write_text(raw)
    refs = {"Moc": "rig.moc3", "Textures": ["rig/image.png"]}
    (source / "rig").mkdir()
    (source / (NAME + ".model3.json")).write_text(json.dumps({"FileReferences": refs}))
    for name in ("rig.moc3", "icon.png", "rig/image.png"):
        (source / name).write_bytes(b"model")
    target = install(source, corners=True)
    assert target == tmp_path / CORNERS_NAME
    assert (target / "rig/image.png").read_bytes() == b"model"
    assert base.read_text() == raw
    with pytest.raises(FileExistsError):
        install(source, corners=True)
