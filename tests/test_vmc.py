"""Every packet is decoded by python-osc, an implementation independent of the sender."""

import json
import socket
import time
from contextlib import closing
from dataclasses import asdict, replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src import geometry, openxr, response, vmc
from src.outputs import INDEX, NAMES, Motion, Route
from src.resample import Output, between
from src.tongue import TongueInput
from src.vmc import Settings, Stream

osc_bundle = pytest.importorskip("pythonosc.osc_bundle")
VAL, APPLY, BONE = "/VMC/Ext/Blend/Val", "/VMC/Ext/Blend/Apply", "/VMC/Ext/Bone/Pos"


def decode(packets):
    out = []
    for data in packets:
        assert len(data) <= vmc.LIMIT and len(data) % 4 == 0
        assert osc_bundle.OscBundle.dgram_is_bundle(data)
        out += [(m.address, *m.params) for m in osc_bundle.OscBundle(data)]
    return out


def face(packets):
    return {m[1]: m[2] for m in decode(packets) if m[0] == VAL}


def bones(packets):
    return {m[1]: (m[2:5], Rotation.from_quat(m[5:])) for m in decode(packets) if m[0] == BONE}


def expression(pose=None, **weights):
    m = Motion.rest()
    for name, value in weights.items():
        m.blend[INDEX[name]] = value
    if pose:
        for i, value in pose.items():
            m.pose[i] = value
    return m


def test_frame_follows_the_protocol_order_and_types():
    motion = expression(jawOpen=.6, eyeBlinkLeft=1.4, browDownRight=.25)
    messages = decode(Stream(Settings()).packets(motion))
    assert messages[0] == ("/VMC/Ext/OK", 1, 3, 0, 1)
    assert messages[1][0] == "/VMC/Ext/T" and isinstance(messages[1][1], float)
    assert messages[-1] == (APPLY,)
    assert [m[0] for m in messages].count(APPLY) == 1
    # A receiver applies a frame with bones and all 52 expressions at once.
    assert {m[1] for m in messages if m[0] == BONE} == {"Neck", "Head", "LeftEye", "RightEye"}
    values = {m[1]: m[2] for m in messages if m[0] == VAL}
    assert len(values) == 52 and {n[0].lower() + n[1:] for n in values} == set(NAMES)
    assert values["JawOpen"] == pytest.approx(.6)
    assert values["EyeBlinkLeft"] == 1 and values["BrowDownRight"] == .25
    lost = decode(Stream(Settings()).packets(motion, False))
    assert lost[0] == ("/VMC/Ext/OK", 1, 3, 0, 0)


@pytest.mark.parametrize("axis,vector,expected", [
    # Unity: X right, Y up, Z forward, all seen from the avatar.
    (0, (0, 0, 1), (0, -1, 0)),  # positive pitch looks down
    (1, (0, 0, 1), (-1, 0, 0)),  # positive yaw looks to the performer's left
    (2, (0, 1, 0), (1, 0, 0)),  # positive roll leans towards the performer's right
])
@pytest.mark.parametrize("mode", ["split", "head"])
def test_head_turns_the_same_way_as_the_performer(axis, vector, expected, mode):
    stream = Stream(Settings(head=mode))
    parts = bones(stream.packets(expression({axis: 20})))
    total = parts["Head"][1]
    if mode == "split":
        total = parts["Neck"][1] * total
        assert np.degrees(parts["Neck"][1].magnitude()) == pytest.approx(8, abs=1e-4)
    else:
        assert "Neck" not in parts
    start = np.array(vector, float)
    np.testing.assert_allclose(
        total.apply(start), start * np.cos(np.radians(20)) + np.array(expected) * np.sin(np.radians(20)),
        atol=1e-6,
    )
    assert all(position == (0, 0, 0) for position, _ in parts.values())


def test_combined_head_rotation_is_the_reflected_measurement():
    stream = Stream(Settings())
    parts = bones(stream.packets(expression({0: 12, 1: -25, 2: 9})))
    flip = np.diag([-1, 1, 1])
    measured = Rotation.from_euler("xyz", (12, -25, 9), degrees=True).as_matrix()
    np.testing.assert_allclose(
        (parts["Neck"][1] * parts["Head"][1]).as_matrix(), flip @ measured @ flip, atol=1e-6
    )


def test_eyes_are_separate_scaled_and_agree_with_the_expressions():
    from src.calibration import GAZE, gaze_channels

    # Motion stores the right eye first. The left eye looks out, the right one down.
    motion = expression({6: 10, 10: 20})
    motion.blend[GAZE] = np.minimum(1, gaze_channels(motion.pose[6:].reshape(2, 3)[::-1]))
    packets = Stream(Settings(eye_scale=50)).packets(motion)
    values, parts = face(packets), bones(packets)
    assert values["EyeLookOutLeft"] > .5 and values["EyeLookDownRight"] > .3
    left, right = (parts[s + "Eye"][1].apply((0, 0, 1)) for s in ("Left", "Right"))
    assert left[0] == pytest.approx(-np.sin(np.radians(10))) and left[1] == pytest.approx(0)
    assert right[1] == pytest.approx(-np.sin(np.radians(5))) and right[0] == pytest.approx(0)


def test_eye_and_head_choices_leave_out_only_their_part():
    motion = expression({1: 10, 7: 10, 10: 10}, eyeLookOutLeft=.4, eyeLookInRight=.4)
    packets = Stream(Settings(eyes="bones", head="off")).packets(motion)
    assert len(face(packets)) == 44 and not any("Look" in n for n in face(packets))
    assert set(bones(packets)) == {"LeftEye", "RightEye"}
    packets = Stream(Settings(eyes="blend", head="head")).packets(motion)
    assert len(face(packets)) == 52 and set(bones(packets)) == {"Head"}
    packets = Stream(Settings(eyes="off", head="off")).packets(motion)
    assert len(face(packets)) == 44 and not bones(packets)


def test_mirror_swaps_sides_and_horizontal_turns():
    motion = expression({0: 5, 1: 20, 2: 8}, eyeBlinkLeft=1, mouthLeft=.7)
    stream = Stream(Settings(names="arkit", head="head"))
    plain = stream.packets(motion)
    stream.mirror = True
    mirrored = stream.packets(motion)
    assert face(plain)["eyeBlinkLeft"] == 1 and face(plain)["eyeBlinkRight"] == 0
    assert face(mirrored)["eyeBlinkRight"] == 1 and face(mirrored)["eyeBlinkLeft"] == 0
    assert face(mirrored)["mouthRight"] == pytest.approx(.7) and face(mirrored)["mouthLeft"] == 0
    a, b = (bones(p)["Head"][1].as_quat() for p in (plain, mirrored))
    np.testing.assert_allclose(b, a * (1, -1, -1, 1), atol=1e-6)
    assert motion.blend[INDEX["eyeBlinkLeft"]] == 1


def test_standard_names_reduce_the_lips_to_vowels():
    stream = Stream(Settings(names="standard"))

    def shape(**weights):
        values = face(stream.packets(expression(**weights)))
        assert set(values) == {"Blink_L", "Blink_R", *vmc.VOWELS,
                               "LookUp", "LookDown", "LookLeft", "LookRight"}
        mouth = {v: values[v] for v in vmc.VOWELS}
        assert min(mouth.values()) >= 0 and sum(mouth.values()) <= 1 + 1e-6
        return max(mouth, key=mouth.get) if max(mouth.values()) > .2 else "", values

    wide = dict(mouthSmileLeft=.6, mouthSmileRight=.6)
    assert shape()[0] == ""
    assert not any(shape(**wide)[1][v] for v in vmc.VOWELS)  # a closed smile stays closed
    assert not any(shape(jawOpen=.5, mouthClose=.5)[1][v] for v in vmc.VOWELS)
    assert shape(jawOpen=.7)[0] == "A"
    assert shape(**wide, jawOpen=.12, mouthLowerDownLeft=.3, mouthLowerDownRight=.3)[0] == "I"
    assert shape(mouthPucker=.8, jawOpen=.08)[0] == "U"
    assert shape(**wide, jawOpen=.5)[0] == "E"
    assert shape(mouthFunnel=.7, jawOpen=.5)[0] == "O"
    blink = shape(eyeBlinkLeft=1, eyeBlinkRight=.2, eyeLookOutLeft=.8, eyeLookInRight=.6)[1]
    assert blink["Blink_L"] == 1 and blink["Blink_R"] == pytest.approx(.2)
    assert blink["LookLeft"] == pytest.approx(.7) and blink["LookRight"] == 0


def test_vowels_stay_bounded_for_any_measurement():
    rng = np.random.default_rng(3)
    for b in rng.random((500, 52)) ** 2:
        v = vmc.vowels(b)
        assert v.min() >= 0 and v.sum() <= 1 + 1e-9


def test_extra_controls_split_signed_values():
    motion = replace(
        expression(), cheeks=np.array([.2, .8]), corners=np.array([.5, -.4]),
        mouth_position=np.array([-.3, .6, .1]), chewing=np.array([.25, .75, -.5]),
        xr=np.linspace(0, 1, len(openxr.PARAMS)),
        geometry=np.zeros(geometry.COUNT),
    )
    keys = ("BrowYL", "SideGapR")
    motion.geometry[[geometry.INDEX[k] for k in keys]] = -.6, .4
    stream = Stream(Settings(extras=True), openxr=True, geometry_keys=keys)
    packets = stream.packets(motion)
    values = face(packets)
    assert len(packets) > 2 and len(values) == len(stream.names) == 52 + 14 + 22 + 3
    expected = {
        "MTMouthSmileLeft": .5, "MTMouthFrownLeft": 0, "MTMouthFrownRight": .4,
        "MTCheekPuffLeft": .25, "MTCheekPuffRight": .75,
        "MTMouthLeft": 0, "MTMouthRight": .3, "MTMouthUp": .6, "MTMouthDown": 0,
        "MTJawLeft": .1, "MTJawRight": 0, "MTJawUp": 0, "MTJawDown": .5,
        "GNMXRCheekSuckLeft": 0, openxr.PARAMS[-1]: 1,
        "GNMBrowYL": 0, "GNMBrowYLNeg": .6, "GNMSideGapR": .4,
    }
    assert {k: values[k] for k in expected} == pytest.approx(expected)
    # A positive mouth X is the performer's left, also after mirroring.
    stream.mirror = True
    mirrored = face(stream.packets(motion))
    assert mirrored["MTMouthLeft"] == pytest.approx(.3) and mirrored["MTCheekPuffLeft"] == .75


def test_every_selectable_control_fits_and_has_a_unique_name():
    stream = Stream(Settings(extras=True), openxr=True, geometry_keys=geometry.KEYS[:65])
    assert len(set(stream.names)) == len(stream.names)
    assert len(face(stream.packets(Motion.rest()))) == len(stream.names)
    assert decode(stream.packets(Motion.rest()))[-1] == (APPLY,)


def tongue(out=1., **directions):
    m = expression(tongueOut=out, mouthDimpleLeft=.35, mouthRollLower=.25, jawOpen=.3)
    m.xr = np.zeros(len(openxr.CHANNELS))
    for side, weight in directions.items():
        m.xr[openxr.NAMES.index("tongue_" + side)] = weight
    return m


@pytest.mark.parametrize("preset", ["vpoyo", "vpoyo_shared"])
def test_vpoyo_closed_smile_keeps_corners_independent_and_releases_immediately(preset):
    stream = Stream(Settings(names=preset))
    m = expression(mouthSmileLeft=.79, mouthSmileRight=.67, mouthShrugLower=.40,
                   mouthShrugUpper=.30, cheekPuff=.03, jawOpen=.04)
    original = m.blend.copy()
    adjusted = face(stream.packets(m))
    assert adjusted["mouthShrugUpper"] == pytest.approx(.30 * .28)
    assert adjusted["mouthShrugLower"] == pytest.approx(.40 * .28)
    for key in NAMES:
        if key not in ("mouthShrugLower", "mouthShrugUpper"):
            assert adjusted[key] == pytest.approx(original[INDEX[key]])
    stream.mirror = True
    mirrored = face(stream.packets(m))
    assert mirrored["mouthSmileRight"] == pytest.approx(.79)
    assert mirrored["mouthSmileLeft"] == pytest.approx(.67)
    assert mirrored["mouthShrugLower"] == adjusted["mouthShrugLower"]
    assert not any(face(stream.packets(Motion.rest())).values())
    plain = face(Stream(Settings(names="arkit")).packets(m))
    assert plain["mouthShrugLower"] == pytest.approx(.40)
    assert plain["mouthShrugUpper"] == pytest.approx(.30)
    np.testing.assert_array_equal(m.blend, original)


@pytest.mark.parametrize("other", [
    {"cheekPuff": .5}, {"mouthPucker": .45}, {"mouthFunnel": .4}, {"jawOpen": .35},
    {"mouthFrownRight": .4}, {"tongueOut": 1.}, {"mouthShrugUpper": 0.},
    {"mouthSmileLeft": .2, "mouthSmileRight": .2},
])
def test_vpoyo_preserves_lips_outside_closed_smile(other):
    weights = dict(mouthSmileLeft=.8, mouthSmileRight=.7, mouthShrugLower=.4, mouthShrugUpper=.3)
    weights.update(other)
    result = face(Stream(Settings(names="vpoyo_shared")).packets(expression(**weights)))
    for key in weights:
        assert result[key] == pytest.approx(weights[key])


def test_vpoyo_smile_fades_in_on_interpolated_asymmetric_input():
    stream = Stream(Settings(names="vpoyo_shared"))
    start = expression(mouthShrugLower=.4, mouthShrugUpper=.3)
    end = expression(mouthShrugLower=.4, mouthShrugUpper=.3, mouthSmileLeft=.8)
    samples = [face(stream.packets(between(start, end, t))) for t in np.linspace(0, 1, 61)]
    lower = [s["mouthShrugLower"] for s in samples]
    assert lower[0] == pytest.approx(.4) and 0 < lower[-1] < .3
    assert all(-.02 < step <= 0 for step in np.diff(lower))
    assert all(s["mouthSmileRight"] == 0 for s in samples)


@pytest.mark.parametrize("direction,carrier", [
    ("left", "mouthDimpleLeft"), ("right", "mouthDimpleRight"),
    ("up", "mouthRollUpper"), ("down", "mouthRollLower"),
])
def test_vpoyo_uses_calibrated_tongue_without_optional_xr_packets(direction, carrier):
    m = tongue(**{direction: .5})
    original = m.blend.copy(), m.xr.copy()
    stream = Stream(Settings(names="vpoyo"))
    values = face(stream.packets(m))
    assert set(values) == set(NAMES)
    assert values["tongueOut"] == values[carrier] == 1
    assert all(values[key] == (key == carrier) for key in vmc.VPOYO_TONGUE)
    assert values["jawOpen"] == pytest.approx(.3)
    assert dict(stream.catalog())[carrier] == "GNMXRTongue" + direction.title()
    # A lost face must not leave any of the five morphs extended.
    for rest in (face(stream.packets(m, False)), face(stream.packets(Motion.rest()))):
        assert not any(rest[k] for k in (*vmc.VPOYO_TONGUE, "tongueOut"))
    np.testing.assert_array_equal(m.blend, original[0])
    np.testing.assert_array_equal(m.xr, original[1])
    plain = face(Stream(Settings(names="arkit")).packets(m))
    assert plain["mouthDimpleLeft"] == pytest.approx(.35) and plain["mouthRollLower"] == .25


@pytest.mark.parametrize("preset,left,right,up", [
    ("vpoyo", "mouthDimpleLeft", "mouthDimpleRight", "mouthRollUpper"),
    ("vpoyo_shared", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft"),
])
def test_raised_tip_only_steers_the_two_vpoyo_carriers(preset, left, right, up):
    stream = Stream(Settings(names=preset), openxr=True)
    raw = tongue(up=.62, right=.04)
    before = face(stream.packets(raw))
    udp = raw.packet()
    other = Stream(Settings(names="arkit"), openxr=True)
    plain = face(other.packets(raw))
    raw.tongue_apex = (.24, 1.)
    after = face(stream.packets(raw))
    assert after[left] == pytest.approx(.24 * 2.15) and after[right] == 0
    assert after[up] == after["tongueOut"] == 1
    assert {k for k, v in after.items() if before[k] != v} == {left, right}
    assert face(other.packets(raw)) == plain and raw.packet() == udp
    stream.mirror = True
    flip = face(stream.packets(raw))
    assert flip[right] == after[left] and flip[left] == 0
    assert face(stream.packets(response.reflect(raw))) == after
    raw.tongue_apex = (.55, 1.)
    limited = face(stream.packets(raw))
    assert np.hypot(limited[right], limited[up]) == pytest.approx(1.2)
    assert limited[up] == after[up]
    assert face(stream.packets(raw, False))[right] == 0


@pytest.mark.parametrize("out,up,down", [(0., .6, 0.), (.08, .6, 0.), (.9, .21, 0.), (.9, 0., .6)])
def test_tip_cannot_start_a_tongue_or_change_a_low_or_downward_sweep(out, up, down):
    m = tongue(out, left=.2, up=up, down=down)
    s = Stream(Settings(names="vpoyo_shared"))
    before = face(s.packets(m))
    m.tongue_apex = (-.3, 1.)
    assert face(s.packets(m)) == before


def test_raised_tip_resampling_uses_confidence_and_crosses_zero():
    a, b = tongue(up=.6), tongue(up=.6)
    a.tongue_apex = (.24, 1.)
    b.tongue_apex = (-.24, .5)
    mid = between(a, b, .5)
    assert mid.tongue_apex == pytest.approx((.08, .75))
    b.tongue_apex = (-.24, 1.)
    v = face(Stream(Settings(names="vpoyo_shared")).packets(between(a, b, .5)))
    assert v["eyeLookInLeft"] == v["eyeLookOutLeft"] == 0 and v["eyeLookUpLeft"] == 1
    b.tongue_apex = None
    assert between(a, b, .5).tongue_apex == pytest.approx((.24, .5))
    assert between(a, b, 1.).tongue_apex is None


def test_vpoyo_signed_sweeps_diagonals_and_retraction():
    stream = Stream(Settings(names="vpoyo", eyes="off"), openxr=True)
    a, b = tongue(left=.5, up=.6), tongue(right=.5, up=.6)
    a.xr[0] = .51
    values = face(stream.packets(a))
    assert len(values) == 44 + 18 and not set(values).intersection(vmc.VPOYO_TONGUE.values())
    assert values["GNMXRCheekSuckLeft"] == pytest.approx(.51)
    assert np.hypot(values["mouthDimpleLeft"], values["mouthRollUpper"]) == pytest.approx(1.2)
    assert values["mouthDimpleRight"] == values["mouthRollLower"] == 0
    mid = face(stream.packets(between(a, b, .5)))
    assert mid["mouthDimpleLeft"] == mid["mouthDimpleRight"] == 0
    assert mid["mouthRollUpper"] == 1
    stream.mirror = True
    flip = face(stream.packets(a))
    assert flip["mouthDimpleRight"] == values["mouthDimpleLeft"]
    assert flip["mouthRollUpper"] == values["mouthRollUpper"]
    for m in (tongue(0, right=1), tongue(.01, up=1), expression(mouthRollUpper=.6)):
        assert not any(face(stream.packets(m))[k] for k in (*vmc.VPOYO_TONGUE, "tongueOut"))
    mild = face(stream.packets(tongue(.08, up=.5)))
    assert 0 < mild["mouthRollUpper"] <= mild["tongueOut"] < 1
    # A long downward extension can reduce the measured forward component.
    curled = face(stream.packets(tongue(.27, down=.34)))
    assert .9 < curled["mouthRollLower"] <= curled["tongueOut"] <= 1


@pytest.mark.parametrize("direction,wire,opposite,gaze1,gaze2", [
    ("left", "eyeLookInLeft", "eyeLookOutRight", "eyeLookInLeft", "eyeLookOutRight"),
    ("right", "eyeLookOutLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookInRight"),
    ("up", "eyeLookUpLeft", "eyeLookDownRight", "eyeLookDownLeft", "eyeLookDownRight"),
    ("down", "eyeLookDownLeft", "eyeLookUpRight", "eyeLookUpLeft", "eyeLookUpRight"),
])
def test_vpoyo_shared_gaze_opposes_tongue_and_preserves_lips(direction, wire, opposite, gaze1, gaze2):
    m = tongue(**{direction: .55})
    m.blend[INDEX["mouthDimpleRight"]] = .45
    m.blend[INDEX["mouthRollUpper"]] = .34
    m.blend[INDEX[gaze1]], m.blend[INDEX[gaze2]] = .5, .9
    original = m.blend.copy()
    s = Stream(Settings(names="vpoyo_shared", eyes="blend"))
    v = face(s.packets(m))
    assert set(v) == set(NAMES)
    assert v[wire] == v["tongueOut"] == 1
    assert v[opposite] == pytest.approx(.7)
    for i, key in enumerate(NAMES):
        if i not in vmc.GAZE:
            assert v[key] == pytest.approx(original[i])
        elif key not in (opposite, wire):
            assert v[key] == 0
    lost = face(s.packets(m, False))
    assert not lost["tongueOut"] and not any(lost[NAMES[i]] for i in vmc.GAZE)
    np.testing.assert_array_equal(m.blend, original)
    m.blend[INDEX["tongueOut"]] = 0
    rest = face(s.packets(m))
    assert rest[wire] == 0 and rest[opposite] == pytest.approx(.7)


def test_shared_gaze_wink_mirror_and_convergence():
    s = Stream(Settings(names="vpoyo_shared", eyes="blend"))
    m = tongue(left=.6)
    m.blend[INDEX["eyeLookInRight"]] = .75
    m.blend[INDEX["eyeLookInLeft"]] = .75
    v = face(s.packets(m))
    assert v["eyeLookInRight"] == v["eyeLookOutRight"] == 0
    m.blend[INDEX["eyeBlinkLeft"]] = 1
    v = face(s.packets(m))
    assert v["eyeBlinkLeft"] == 1 and v["eyeBlinkRight"] == 0
    assert v["eyeLookInRight"] == .75 and v["eyeLookInLeft"] == 1
    s.mirror = True
    v = face(s.packets(m))
    assert v["eyeBlinkRight"] == 1 and v["eyeBlinkLeft"] == 0
    assert v["eyeLookOutRight"] == .75 and v["eyeLookOutLeft"] == 1
    assert v["mouthDimpleRight"] == pytest.approx(.35)
    s.mirror = False
    neutral = face(s.packets(between(tongue(left=.7), tongue(right=.7), .5)))
    assert not any(neutral[NAMES[i]] for i in vmc.GAZE)


@pytest.mark.parametrize("iphone_axes", [False, True])
@pytest.mark.parametrize("basis,preview,flipped", [
    ("source", True, False), ("mirror", False, True),
    ("preview", False, False), ("preview", True, True),
])
def test_shared_tongue_follows_output_basis_once(basis, preview, flipped, iphone_axes):
    opts = Settings(names="vpoyo_shared", eyes="blend", basis=basis)
    stream = Stream(opts, mirror=opts.mirrored(preview) != iphone_axes)
    raw = tongue(left=.55, up=.25)
    before = raw.xr.copy()
    v = face(stream.packets(response.reflect(raw) if iphone_axes else raw))
    assert (v["eyeLookInLeft"] > 0) == flipped
    assert (v["eyeLookOutLeft"] > 0) != flipped
    assert v["eyeLookUpLeft"] > 0 and v["eyeLookDownLeft"] == 0
    np.testing.assert_array_equal(raw.xr, before)


@pytest.mark.parametrize("eyes", ["off", "bones", "blend", "both"])
def test_shared_tongue_carriers_do_not_depend_on_gaze_output(eyes):
    s = Stream(Settings(names="vpoyo_shared", eyes=eyes), openxr=True)
    m = tongue(down=.5)
    m.xr[0] = .48
    v = face(s.packets(m))
    assert len(v) == (52 if eyes in ("blend", "both") else 48) + 18
    assert v["eyeLookDownLeft"] == 1 and v["GNMXRCheekSuckLeft"] == pytest.approx(.48)
    assert not set(v).intersection(vmc.VPOYO_TONGUE.values())
    assert len(v) == len(s.names) == len(set(s.names))


@pytest.mark.parametrize("preset", ["vpoyo", "vpoyo_shared"])
def test_vpoyo_settings_migrate_and_preserve_other_modes(tmp_path, monkeypatch, preset):
    from PySide6.QtWidgets import QApplication

    from src import app
    from src.vmc_ui import VmcDialog

    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app, "cameras", list)
    prev = tmp_path / "settings-v049.json"
    old = json.dumps({
        "profiles": {}, "destinations": [asdict(Route()), asdict(Route(port=49984))],
        "use_second": False, "vmc": asdict(Settings(port=39542, names="arkit")),
    })
    prev.write_text(old)
    w = app.Window(tmp_path)
    assert w.vmc_settings == Settings(port=39542, names="arkit")
    w.mode.setCurrentIndex(w.mode.findData("vmc"))
    dialog = VmcDialog(w)
    names = dialog.choices["names"]
    names.setCurrentIndex(names.findData(preset))
    names.activated.emit(names.currentIndex())
    note = dialog.shared_note if preset == "vpoyo_shared" else dialog.vpoyo_note
    assert not note.isHidden() and dialog.note.isHidden()
    assert all(n in note.text() for n in vmc.VPOYO_TONGUE.values())
    if preset == "vpoyo_shared":
        assert all(field in note.text() and target in note.text() for _, field, target in vmc.VPOYO_SHARED)
        assert dialog.choices["eyes"].currentData() == "blend"
    dialog.save()
    w.vmc_settings = dialog.settings
    w.output_line()
    assert "VPOYO" in w.route_text.text()
    assert w.vmc_settings.mirrored(False) and not w.vmc_settings.mirrored(True)
    assert replace(w.vmc_settings, basis="source").mirrored(True)
    assert not replace(w.vmc_settings, basis="mirror").mirrored(False)
    for iphone in (True, False):
        w.profile.iphone_axes = iphone
        for mirror in (True, False):
            w.mirror.setChecked(mirror)
            assert w.vmc_options()["mirror"] == (mirror == iphone)
    w.save()
    w.close()
    qt.processEvents()
    again = app.Window(tmp_path)
    assert again.vmc_settings == Settings(port=39542, names=preset,
                                          eyes="blend" if preset == "vpoyo_shared" else "both")
    assert prev.read_text() == old
    again.close()
    qt.processEvents()


@pytest.mark.parametrize("change", [
    dict(host="example"), dict(host="0.0.0.0"), dict(port=0), dict(names="x"), dict(eye_scale=101),
    dict(eye_scale=True), dict(extras=1), dict(basis=None),
])
def test_settings_reject_and_repair_invalid_entries(change):
    with pytest.raises((ValueError, TypeError)):
        Settings(**change)
    saved = {**asdict(Settings(host="192.168.0.7", names="standard", extras=True)), **change}
    loaded = Settings.from_settings(json.loads(json.dumps(saved)))
    for key, value in asdict(loaded).items():
        assert value == (getattr(Settings(), key) if key in change else saved[key])


@pytest.mark.parametrize("data", [None, [], "x", {"unknown": 1}])
def test_missing_settings_use_defaults(data):
    assert Settings.from_settings(data) == Settings()


def receive(sock):
    """Collect datagrams until the message that completes a frame."""
    packets = []
    while True:
        packets.append(sock.recv(4096))
        if decode(packets[-1:])[-1] == (APPLY,):
            return packets


@pytest.mark.parametrize("names", ["perfect", "arkit", "vpoyo", "vpoyo_shared", "standard"])
def test_common_tongue_filter_precedes_vmc_mapping(names):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, closing(Output()) as out:
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(1)
        host, port = sock.getsockname()
        out.set_routes([Stream(Settings(host=host, port=port, names=names))])
        motion = tongue(out=.93, up=.7)
        for i, expected in enumerate((0., 0., 0., .93, 0.)):
            evidence = TongueInput(.65, jaw=.95, tip=(0., .05) if i in (2, 3) else None)
            result = out.push(motion, i / 30, tongue=evidence)
            assert result.blend[INDEX["tongueOut"]] == expected
            weights = face(receive(sock))
            if names == "standard":
                assert not any("tongue" in name.lower() for name in weights)
            elif names.startswith("vpoyo"):
                up = "eyeLookUpLeft" if names == "vpoyo_shared" else "mouthRollUpper"
                assert weights["tongueOut"] == weights[up] == float(bool(expected))
            else:
                key = "TongueOut" if names == "perfect" else "tongueOut"
                assert weights[key] == pytest.approx(expected)
            assert motion.blend[INDEX["tongueOut"]] == .93


@pytest.mark.parametrize("interpolate", [False, True])
@pytest.mark.parametrize("names", ["perfect", "vpoyo", "vpoyo_shared"])
def test_live_stream_over_udp_resets_the_avatar_on_stop(interpolate, names):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, closing(Output()) as out:
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(1)
        host, port = sock.getsockname()
        assert not out.independent
        out.set_routes([Stream(Settings(host=host, port=port, names=names))], interpolate)
        assert out.independent and out.sender.corner_link is None
        motion = tongue(up=.6) if names != "perfect" else expression({1: 15}, jawOpen=.5)
        for _ in range(8):
            out.push(motion, time.perf_counter(), True)
            time.sleep(1 / 60)
        packets = receive(sock)
        assert decode(packets)[0][-1] == 1
        if names == "vpoyo_shared":
            assert face(packets)["eyeLookUpLeft"] == face(packets)["tongueOut"] == 1
            assert face(packets)["mouthDimpleLeft"] == pytest.approx(.35)
        elif names == "vpoyo":
            assert face(packets)["mouthRollUpper"] == face(packets)["tongueOut"] == 1
        else:
            assert face(packets)["JawOpen"] == .5
        sent, _, ticks, _ = out.stats()
        assert ticks >= 1 and sent == ticks * len(packets)
        out.set_routes([])
        sock.settimeout(.2)
        with pytest.raises(TimeoutError):
            while True:
                packets = receive(sock)
        assert not any(face(packets).values()) and decode(packets)[0] == ("/VMC/Ext/OK", 1, 3, 0, 0)
        assert all(r.magnitude() == 0 for _, r in bones(packets).values())
        assert not out.independent


def test_send_error_is_reported_and_tracking_continues():
    with closing(Output()) as out:
        stream = Stream(Settings(port=50124))
        out.set_routes([stream])
        original = out.sender.sock

        class Broken:
            def sendto(self, *_):
                raise OSError(10051, "unreachable")

        out.sender.sock = Broken()
        out.push(Motion.rest(), time.perf_counter())
        assert "50124" in out.sender.failure
        out.sender.sock = original
        out.push(Motion.rest(), time.perf_counter())
        assert not out.sender.failure
        bad = Motion.rest()
        bad.pose[0] = np.nan
        with pytest.raises(ValueError):
            out.push(bad, time.perf_counter())


def test_window_saves_and_applies_vmc_settings(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from src import app
    from src.vmc_ui import VmcDialog

    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app, "cameras", list)
    w = app.Window(tmp_path)
    assert w.vmc_settings == Settings() and w.mode.currentIndex() == 0
    w.mode.setCurrentIndex(w.mode.findData("vmc"))
    assert w.routes() == [] and w.edit.isEnabled() and not w.edit.isHidden()
    assert "39539" in w.route_text.text() and "52 項目" in w.route_text.text()

    dialog = VmcDialog(w)
    dialog.address.setText("somewhere")
    dialog.save()
    assert dialog.warning.text() and not dialog.result()
    dialog.address.setText("127.0.0.1")
    dialog.port.setValue(39540)
    dialog.choices["names"].setCurrentIndex(dialog.choices["names"].findData("standard"))
    assert "11 項目" in dialog.count.text()
    dialog.extras.setChecked(True)
    assert "25 項目" in dialog.count.text()
    dialog.copy()
    assert "Blink_L\t" in qt.clipboard().text() and "MTJawDown\t" in qt.clipboard().text()
    dialog.save()
    assert dialog.result()
    w.vmc_settings = dialog.settings
    w.save()

    # Routes, live mirroring and the stop command, without a camera.
    class Worker:
        def __init__(self):
            self.sent = []
            self.commands = self

        def put(self, item):
            self.sent.append(item)

    w.worker = worker = Worker()
    w.send.setChecked(True)
    w.route()
    assert worker.sent[-1] == ("routes", [w.vmc]) and not w.edit.isEnabled()
    assert w.vmc.settings == dialog.settings and w.vmc.mirror == w.mirror.isChecked()
    w.mirror.click()
    assert w.vmc.mirror == w.mirror.isChecked()
    w.profile.iphone_axes = True
    w.changed()
    assert w.vmc.mirror != w.mirror.isChecked()
    w.send.setChecked(False)
    w.route()
    assert w.vmc is None and worker.sent[-1] == ("routes", [])
    w.worker = None
    w.mode.setCurrentIndex(0)
    assert w.routes() == [Route(expressive=True)]
    w.mode.setCurrentIndex(w.mode.findData("vmc"))
    w.close()
    qt.processEvents()

    again = app.Window(tmp_path)
    assert again.vmc_settings == dialog.settings and again.mode.currentData() == "vmc"
    again.close()
    qt.processEvents()
