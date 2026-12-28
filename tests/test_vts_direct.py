import json
import socket
import time
from contextlib import closing
from unittest.mock import patch

import numpy as np
import pytest

from src import geometry, openxr
from src.outputs import INDEX, Motion, Route
from src.resample import Output
from src.vts_direct import CUSTOM, DEFAULT_EYES, Direct, EyeResponse, Orientation, values
from tools.check_direct import fixture


def test_old_authorization_keeps_the_original_plugin_identity(tmp_path, monkeypatch):
    from src import vts
    from src.vts_direct import IDENTITY

    old = tmp_path / "MimicTrack"
    new = tmp_path / "GNMTracker"
    old.mkdir()
    monkeypatch.setattr(vts, "CONFIG", new)
    monkeypatch.setattr(vts, "LEGACY_CONFIG", old)
    monkeypatch.setattr(vts, "_protect", lambda data, decrypt: data)
    api = vts.Vts(None)
    for plugin, name in [(IDENTITY, "Direct"), (vts.PLUGIN, "Corners")]:
        assert plugin["pluginName"] == "GNM Tracker " + name
        path = old / ("vts-" + name.lower() + ".dpapi")
        path.write_bytes(b"fixture")
        with patch.object(api, "call", return_value={"authenticated": True}) as call:
            api.authorize(new / path.name, plugin, prompt=False)
            call.assert_called_once_with(
                "Authentication",
                {
                    "pluginName": "Mimic Track " + name,
                    "pluginDeveloper": "Mimic Track",
                    "authenticationToken": "fixture",
                },
            )
        assert path.read_bytes() == b"fixture" and not new.exists()


def wait_for(predicate):
    end = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < end
        time.sleep(0.005)


def test_raised_tongue_steers_only_direct_openxr_horizontal_inputs(tmp_path):
    m = Motion.rest()
    m.blend[INDEX["tongueOut"]] = .55
    m.xr = np.zeros(len(openxr.PARAMS))
    m.xr[list(openxr.TONGUE)] = [0., .04, .62, 0.]
    left, right = "GNMXRTongueLeft", "GNMXRTongueRight"
    normal = values(m)
    raw = values(m, openxr=True)
    before = m.packet(), m.xr.copy()
    m.tongue_apex = (.24, 1.)
    corrected = values(m, openxr=True)
    assert {k for k in raw if raw[k] != corrected[k]} == {left, right}
    assert corrected[left] == pytest.approx(.24 * 2.15) and corrected[right] == 0
    mirrored = values(m, openxr=True, orientation=Orientation(mirror=True))
    assert mirrored[right] == corrected[left] and mirrored[left] == 0
    assert values(m) == normal and m.packet() == before[0]
    np.testing.assert_array_equal(m.xr, before[1])

    sender = Direct(tmp_path, openxr=True)
    limits = {left: (0., .4), right: (0., 1.)}

    def sent(tracked):
        packet = sender._packet(m, tracked, limits)
        assert packet["faceFound"] is tracked
        return {p["id"]: p["value"] for p in packet["parameterValues"]}

    assert sent(True) == {left: .4, right: 0.}
    assert sent(False) == {left: raw[left], right: raw[right]}
    m.tongue_apex = (.24, .5)
    assert values(m, openxr=True)[left] == pytest.approx((.24 * 2.15 - .04) / 2)
    m.tongue_apex = (.55, 1.)
    assert values(m, openxr=True)[left] == pytest.approx(np.sqrt(1.2 ** 2 - 1.))


@pytest.mark.parametrize("out,up,down,confidence", [
    (0., .62, 0., 1.), (.08, .62, 0., 1.), (.9, .21, 0., 1.),
    (.9, 0., .62, 1.), (.9, .62, 0., 0.), (.9, .62, 0., np.nan),
])
def test_direct_preserves_both_raw_sides_without_a_confirmed_lift(out, up, down, confidence):
    m = Motion.rest()
    m.blend[INDEX["tongueOut"]] = out
    m.xr = np.zeros(len(openxr.PARAMS))
    m.xr[list(openxr.TONGUE)] = [.2, .04, up, down]
    before = values(m, openxr=True)
    m.tongue_apex = (-.3, confidence)
    assert values(m, openxr=True) == before


def test_mapping():
    m = Motion.rest()
    neutral = values(m)
    assert neutral["EyeOpenLeft"] == neutral["EyeOpenRight"] == pytest.approx(0.497)
    assert values(m, eyes=EyeResponse(mode="legacy"))["EyeOpenLeft"] == 1
    assert neutral["Brows"] == neutral["MouthSmile"] == 0.5
    assert not any(neutral[k] for k in CUSTOM)
    m.pose[:6] = [5, -11, 3, 0.01, 0.08, -0.02]
    m.cheeks = np.array([0.15, 0.88])
    m.corners = np.array([0.28, -0.61])
    for key, val in {
        "eyeBlinkRight": 0.8,
        "eyeLookOutLeft": 0.45,
        "eyeLookInRight": 0.45,
        "mouthPucker": 0.64,
        "jawOpen": 0.55,
        "mouthClose": 0.23,
    }.items():
        m.blend[INDEX[key]] = val
    packet = m.packet()
    v = values(m)
    assert [v["FaceAngle" + axis] for axis in "XYZ"] == [-11, -5, -3]
    assert [v["FacePosition" + axis] for axis in "XYZ"] == [1, 8, -2]
    assert v["EyeOpenRight"] == pytest.approx(0.165)
    assert values(m, eyes=EyeResponse(mode="legacy"))["EyeOpenRight"] == pytest.approx(0.2)
    assert v["EyeRightX"] == v["EyeLeftX"] == -0.45
    assert v["MouthOpen"] == pytest.approx(0.32)
    assert v["MouthPucker"] == -v["MTDirectMouthPucker"] == -0.64
    assert v["CheekPuff"] == v["MTDirectCheekPuffRight"] == 0.88
    assert v["MTDirectCheekPuffLeft"] == 0.15
    assert v["MTDirectMouthSmileLeft"] == v["MTMouthSmileLeft"] == 0.28
    assert v["MTDirectMouthFrownRight"] == 0.61
    assert v["MTDirectMouthSmileRight"] == v["MTDirectMouthFrownLeft"] == 0
    assert m.packet() == packet


@pytest.fixture
def asymmetric():
    m = Motion.rest()
    m.pose[:6] = [4, -16, 11, .03, .01, -.04]
    m.blend[INDEX["eyeLookOutLeft"]] = .75
    m.blend[INDEX["eyeLookInRight"]] = .15
    m.blend[INDEX["eyeLookUpLeft"]] = .45
    m.blend[INDEX["eyeBlinkRight"]] = .97
    m.blend[INDEX["mouthLeft"]] = .7
    m.corners = np.array([.1, -.5])
    m.cheeks = np.array([.12, .89])
    m.mouth_position = np.array([.62, .15, -.45])
    m.chewing = np.array([.2, .6, .32])
    m.geometry = np.linspace(.05, .95, geometry.COUNT)
    m.xr = np.linspace(.1, .9, len(openxr.PARAMS))
    return m


@pytest.mark.parametrize(("field", "changed"), [
    ("gaze_x", {"EyeLeftX", "EyeRightX"}),
    ("roll", {"FaceAngleZ"}),
    ("yaw", {"FaceAngleX"}),
    ("position_x", {"FacePositionX"}),
    ("mouth_x", {"MouthX", "MTMouthX"}),
    ("jaw_x", {"MTJawX"}),
])
def test_one_axis_only(asymmetric, field, changed):
    opts = dict(openxr=True, geometry_keys=geometry.BROW_KEYS)
    original = values(asymmetric, **opts)
    flipped = values(asymmetric, **opts, orientation=Orientation(**{field: True}))
    assert {k for k in original if original[k] != flipped[k]} == changed
    assert all(flipped[k] == -original[k] for k in changed)


def test_mirror_swaps_sides_before_filtering_and_model_axis_correction(asymmetric):
    from src.response import reflect

    opts = dict(openxr=True, geometry_keys=("BrowYL", "JawSlip"))
    raw = values(asymmetric, **opts)
    udp = asymmetric.packet(expressive=True)
    flipped = values(asymmetric, **opts, orientation=Orientation(mirror=True))
    assert flipped == values(reflect(asymmetric), **opts)
    assert flipped["EyeOpenLeft"] == raw["EyeOpenRight"]
    assert flipped["EyeRightX"] == -raw["EyeLeftX"]
    assert flipped["EyeRightY"] == raw["EyeLeftY"]
    assert flipped["FaceAngleX"] == -raw["FaceAngleX"]
    assert flipped["FaceAngleZ"] == -raw["FaceAngleZ"]
    assert flipped["FacePositionX"] == -raw["FacePositionX"]
    assert flipped["GNMBrowYL"] == asymmetric.geometry[geometry.INDEX["BrowYR"]]
    assert "GNMBrowYR" not in flipped
    assert flipped["GNMJawSlip"] == -raw["GNMJawSlip"]
    assert flipped["GNMXRCheekSuckRight"] == raw["GNMXRCheekSuckLeft"]
    assert flipped["MTDirectMouthSmileRight"] == raw["MTDirectMouthSmileLeft"]
    assert flipped["MTCheekPuffRight"] == raw["MTCheekPuffLeft"]
    assert flipped["MTJawX"] == -raw["MTJawX"]
    for key in ("MouthX", "MTMouthX"):
        assert flipped[key] == -raw[key] != 0
    for key in ("FaceAngleY", "FacePositionY", "FacePositionZ", "MTMouthY", "MTJawY"):
        assert flipped[key] == raw[key] != 0
    corrected = values(asymmetric, **opts, orientation=Orientation(mirror=True, roll=True, gaze_x=True))
    assert corrected == values(reflect(asymmetric), **opts, orientation=Orientation(roll=True, gaze_x=True))
    assert corrected["FaceAngleZ"] == raw["FaceAngleZ"]
    assert corrected["EyeOpenRight"] == raw["EyeOpenLeft"]
    assert corrected["EyeRightX"] == raw["EyeLeftX"]
    assert raw == values(asymmetric, **opts)
    assert asymmetric.packet(expressive=True) == udp


def test_switch_orientation_in_flight_without_reconnecting(tmp_path, asymmetric):
    with fixture() as service, closing(Direct(tmp_path)) as d:
        d.start()
        wait_for(lambda: d.available_inputs is not None)
        for i, mode in enumerate((Orientation(), Orientation(roll=True, gaze_x=True),
                                  Orientation(mirror=True), Orientation()), 1):
            d.orientation = mode
            d.push(asymmetric, True, True)
            wait_for(lambda: d.count == i)
            packet = {p["id"]: p["value"] for p in service.received[-1]["parameterValues"]}
            assert d.available_inputs == packet.keys()
            assert packet == {k: v for k, v in values(asymmetric, orientation=mode).items()
                              if k in packet}
        assert d.blended == 4 and service.prompts == 1
    d.thread.join(2)
    assert d.available_inputs is None


@pytest.mark.parametrize("mode,low,span", [("compact", .165, .4), ("full", 0, 1)])
def test_eyelids_independent_reversible_and_no_blink_tail(mode, low, span):
    eyes = EyeResponse(mode=mode)
    m = Motion.rest()
    baseline = values(m, eyes=eyes)

    def left(blink, squint, wide):
        for name, x in zip(("eyeBlink", "eyeSquint", "eyeWide"), (blink, squint, wide)):
            m.blend[INDEX[name + "Left"]] = x
        before = m.packet(expressive=True)
        result = values(m, eyes=eyes)
        assert m.packet(expressive=True) == before
        assert result["EyeOpenRight"] == baseline["EyeOpenRight"]
        assert result["EyeSquintR"] == 0
        return (result["EyeOpenLeft"] - low) / span, result["EyeSquintL"]

    neutral = left(0, 0, 0)
    assert neutral[0] == pytest.approx(.83)
    assert left(0, 0, .02) == neutral
    assert neutral[0] < left(0, 0, .12)[0] < left(0, 0, .33)[0] == pytest.approx(1)
    assert left(.06, .10, .21)[0] > .87  # relaxed chewing
    assert .42 < left(.26, .01, .09)[0] < .55  # partial closure on side glance
    assert .2 < left(.32, .02, .08)[0] < .37
    assert left(.40, .31, .03)[0] == pytest.approx(0)  # closed smiling eyes
    assert left(.47, .34, .02)[0] == pytest.approx(0)
    assert left(.47, .34, .02)[1] > .34  # retain lower-lid expression
    assert left(.14, .33, .09)[0] < left(.14, 0, .09)[0]
    assert left(.14, .33, .09)[1] > .33
    assert left(.97, .75, .86) == pytest.approx((0, 0))
    assert left(0, 0, 0) == neutral


def test_closure_assist_respects_widening_gain_and_rest():
    eyes = EyeResponse(mode="full")
    for blink, squint, wide in ((.06, .12, .2), (.12, .15, .05), (.25, .12, .25)):
        expected = .83 - .84 * blink - .32 * max(0, squint - .07)
        expected += .86 * max(0, wide - .035) * min(1., (.54 - blink) / .39)
        assert eyes.transform(blink, squint, wide)[0] == pytest.approx(expected)
    assert eyes.transform(.40, 0, 0)[0] < .025
    assert EyeResponse(mode="full", blink=70).transform(.40, 0, 0)[0] > .3
    for blink in (.12, .14, .16, .22, .3, .4):
        openings = [eyes.transform(blink, .15, n / 100)[0] for n in range(41)]
        assert np.all(np.diff(openings) >= -1e-10)
    disabled = EyeResponse(mode="full", wide=0)
    assert disabled.transform(.26, .1, 1) == disabled.transform(.26, .1, 0)
    for edge in (.12, .16):
        before, at, after = (eyes.transform(edge + x, .1, 0)[0] for x in (-1e-5, 0, 1e-5))
        assert before > at > after
        assert before - at == pytest.approx(at - after, abs=1e-8)


def test_eye_profile_is_bounded_and_monotone_even_at_slider_limits():
    for gain in (70, 100, 130):
        for squint, wide in ((0, 0), (.7, 1), (.9, .3)):
            eyes = EyeResponse(mode="full", rest=95, blink=gain, squint=160, wide=180)
            response = np.array([eyes.transform(n / 100, squint, wide) for n in range(101)])
            assert np.all((0 <= response) & (response <= 1))
            assert np.all(np.diff(response[:, 0]) <= 1e-10)
            assert tuple(response[-1]) == (0, 0)
    assert EyeResponse.from_settings(None) == DEFAULT_EYES
    assert EyeResponse.from_settings({"mode": [], "rest": 700, "blink": True,
                                      "wide": "5", "squint": False}) == DEFAULT_EYES


def test_only_direct_eyes_change_and_follow_mirror(asymmetric):
    m = asymmetric
    m.blend[INDEX["eyeSquintLeft"]] = .31
    m.blend[INDEX["eyeWideLeft"]] = .18
    udp = m.packet(), m.packet(expressive=True)
    opts = dict(openxr=True, geometry_keys=geometry.with_brows(()))
    legacy = values(m, eyes=EyeResponse(mode="legacy"), **opts)
    current = values(m, **opts)
    flipped = values(m, orientation=Orientation(mirror=True), **opts)
    assert legacy["EyeSquintL"] == .31
    assert legacy["EyeOpenRight"] == pytest.approx(.03)
    assert current["EyeSquintL"] == flipped["EyeSquintR"] > .31
    assert current["EyeOpenLeft"] == flipped["EyeOpenRight"]
    assert current.keys() == legacy.keys()
    assert {k for k in current if current[k] != legacy[k]} <= {
        "EyeOpenLeft", "EyeOpenRight", "EyeSquintL", "EyeSquintR"
    }
    assert (m.packet(), m.packet(expressive=True)) == udp


@pytest.mark.parametrize("revision", ["046", "047"])
def test_eyes_live_controls_and_migration(tmp_path, monkeypatch, revision):
    from PySide6.QtWidgets import QApplication
    from src import app
    from src.dialogs import DirectEyesDialog

    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app, "cameras", list)
    old = tmp_path / f"settings-v{revision}.json"
    prefs = dict(profiles={}, destinations=[{}, {}], use_second=False,
                 direct_output=True, direct_basis="source", direct_orientation={"roll": True})
    if revision == "047":
        prefs["direct_eyes"] = dict(rest=81, blink=89, squint=105, wide=74)
    sliders = prefs.get("direct_eyes", {})
    content = json.dumps(prefs)
    old.write_text(content, encoding="utf8")
    w = app.Window(tmp_path)
    assert w.direct_eyes == EyeResponse(**sliders) and w.direct_basis == "source" and w.orientation.roll
    m = Motion.rest()
    m.blend[INDEX["eyeBlinkLeft"]] = .24
    with fixture() as service, closing(Direct(tmp_path)) as d:
        d.start()
        wait_for(lambda: d.available_inputs is not None)
        w.direct = d
        dialog = DirectEyesDialog(w)
        for i, key in enumerate(("legacy", "full", "compact"), 1):
            dialog.mode.setCurrentIndex(dialog.mode.findData(key))
            assert dialog.controls["rest"][0].isEnabled() == (key != "legacy")
            d.push(m, True, False)
            wait_for(lambda: d.count == i)
            packet = {v["id"]: v["value"] for v in service.received[-1]["parameterValues"]}
            assert packet["EyeOpenLeft"] == values(m, eyes=EyeResponse(mode=key, **sliders))["EyeOpenLeft"]
        assert service.prompts == 1
        dialog.controls["wide"][0].setValue(41)
        assert w.direct.eyes.wide == 41
        dialog.reset()
        assert d.eyes == DEFAULT_EYES
        dialog.controls["rest"][0].setValue(78)
        dialog.close()
        w.direct = None
    d.thread.join(2)
    w.close()
    qt.processEvents()
    w = app.Window(tmp_path)
    assert w.direct_eyes == EyeResponse(rest=78) and w.orientation.roll
    assert old.read_text(encoding="utf8") == content
    w.close()


def test_direct_dialog_settings_and_names(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from src import app
    from src.dialogs import DirectInputsDialog, OrientationDialog, direct_input_rows

    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app, "cameras", list)
    old = tmp_path / "settings-v044.json"
    content = json.dumps(dict(profiles={}, destinations=[{}, {}], use_second=False,
                              direct_output=True, interpolate=True))
    old.write_text(content, encoding="utf8")
    w = app.Window(tmp_path)
    assert w.direct_basis == "preview" and w.mirror.isChecked()
    assert w.orientation == Orientation(mirror=True) and w.mode.currentData() == "direct"
    assert w.interpolate.isChecked() and not w.direct_options.isHidden()
    assert Orientation.from_settings({"mirror": "false", "yaw": 1, "extra": True}) == Orientation()
    assert Orientation.from_settings("on") == Orientation()
    d = OrientationDialog(w)
    d.checks["gaze_x"].click()
    d.checks["roll"].click()
    for basis in ("mirror", "source", "tracking", "preview"):
        d.basis.setCurrentIndex(d.basis.findData(basis))
        for tracked in (True, False):
            w.profile.iphone_axes = tracked
            w.changed()
            for preview in (False, True):
                w.mirror.setChecked(preview)
                target = dict(mirror=True, source=False, tracking=tracked, preview=preview)[basis]
                assert w.orientation == Orientation(mirror=target != tracked, gaze_x=True, roll=True)
    assert d.checks["yaw"].isEnabled()
    d.close()
    names = DirectInputsDialog(w)
    names.search.setText("横視線")
    assert {r[0].text() for _, r in names.rows if not r[0].isHidden()} == {"EyeLeftX", "EyeRightX"}
    assert {r[0] for r in direct_input_rows(("BrowYL",), True, {"EyeLeftX", "GNMBrowYL", "other"})} == {
        "EyeLeftX", "GNMBrowYL",
    }
    names.close()
    w.mode.setCurrentIndex(0)
    assert w.direct_options.isHidden() and w.routes() == [Route(expressive=True)]
    w.close()
    qt.processEvents()
    w = app.Window(tmp_path)
    assert w.direct_basis == "preview"
    assert w.orientation == Orientation(mirror=True, gaze_x=True, roll=True)
    assert old.read_text(encoding="utf8") == content
    w.close()


@pytest.mark.parametrize("tracked", [False, True])
def test_preview_flip_drives_standard_vts_without_axis_overrides(tmp_path, monkeypatch, asymmetric, tracked):
    from PySide6.QtWidgets import QApplication
    from src import app
    from src.response import reflect

    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app, "cameras", list)
    w = app.Window(tmp_path)
    w.mode.setCurrentIndex(w.mode.findData("direct"))
    w.profile.iphone_axes = tracked
    w.changed()
    assert w.direct_basis == "preview" and w.mirror.isChecked()
    motion = reflect(asymmetric) if tracked else asymmetric
    udp = motion.packet()
    with fixture() as service, closing(Direct(tmp_path, orientation=w.orientation)) as d:
        w.direct = d
        d.start()
        wait_for(lambda: d.available_inputs is not None)
        for i, mirrored in enumerate((True, False, True), 1):
            if i > 1:
                w.mirror.click()
            assert w.view.mirror == mirrored
            d.push(motion, True, i == 2)
            wait_for(lambda: d.count == i)
            params = {p["id"]: p["value"] for p in service.received[-1]["parameterValues"]}
            # Actual VTS input signs. EyeRightX is mapped to decreasing ParamEyeBallX.
            assert params["FaceAngleX"] == (16 if mirrored else -16)
            assert params["FaceAngleZ"] == (11 if mirrored else -11)
            assert params["FacePositionX"] == (-3 if mirrored else 3)
            assert params["FaceAngleY"] == -4
            assert params["EyeRightX"] == (.75 if mirrored else -.15)
            assert params["EyeLeftX"] == (.15 if mirrored else -.75)
            assert params["EyeOpenLeft" if mirrored else "EyeOpenRight"] == pytest.approx(.165)
            assert params["MTDirectCheekPuffLeft"] == (.89 if mirrored else .12)
            assert params["MTDirectMouthSmileLeft"] == (0 if mirrored else .1)
            assert params["MTMouthX"] == (-.62 if mirrored else .62)
            assert params["MTJawX"] == (.45 if mirrored else -.45)
            assert motion.packet() == udp
        assert service.prompts == 1 and w.direct is d
    d.thread.join(2)
    w.direct = None
    w.close()
    qt.processEvents()


def test_live_preview_flip_leaves_vbridger_and_extra_channels_unchanged(tmp_path, monkeypatch, asymmetric):
    from PySide6.QtWidgets import QApplication
    from src import app
    from src.vts import CornerLink

    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app, "cameras", list)
    w = app.Window(tmp_path)
    w.set_orientation(Orientation(gaze_x=True, roll=True, jaw_x=True), "preview")
    for index, expressive in ((0, True), (2, False), (w.mode.findData("corners"), True)):
        w.mode.setCurrentIndex(index)
        expected = asymmetric.packet(expressive=expressive)
        with (
            patch("src.outputs.socket.socket") as sock,
            patch.object(CornerLink, "start"),
            patch.object(CornerLink, "join"),
            closing(Output()) as out,
        ):
            out.set_routes(w.routes())
            assert out.direct is None
            transmitted = []
            for mirror in (False, True, False):
                w.mirror.setChecked(mirror)
                out.push(asymmetric, time.perf_counter())
                sock.return_value.sendto.assert_called_with(expected, ("127.0.0.1", 49983))
                link = out.sender.corner_link
                if w.mode.currentData() == "corners":
                    transmitted.append(link.pending[1])
                else:
                    assert link is None
            assert sock.return_value.sendto.call_count == 3
            if transmitted:
                assert transmitted[0] == transmitted[1] == transmitted[2]
                assert transmitted[0][4:7] == tuple(asymmetric.mouth_position)
    w.close()
    qt.processEvents()


@pytest.mark.parametrize(("previous", "basis"), [
    ("tracking", "preview"), ("preview", "preview"), ("mirror", "mirror"), ("source", "source"),
])
def test_045_axis_workaround_is_absorbed_only_once(tmp_path, monkeypatch, previous, basis):
    from PySide6.QtWidgets import QApplication
    from src import app

    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app, "cameras", list)
    old = tmp_path / "settings-v045.json"
    content = json.dumps(dict(
        profiles={}, destinations=[{}, {}], use_second=False, direct_output=True, mirror=False,
        direct_basis=previous, direct_orientation=dict(gaze_x=True, roll=True, jaw_x=True),
    ))
    old.write_text(content, encoding="utf8")
    w = app.Window(tmp_path)
    assert not w.mirror.isChecked() and w.direct_basis == basis
    assert w.orientation == Orientation(mirror=basis == "mirror", jaw_x=True)
    w.set_orientation(Orientation(gaze_x=True, roll=True), "preview")
    w.close()
    qt.processEvents()
    w = app.Window(tmp_path)
    assert w.orientation == Orientation(gaze_x=True, roll=True)
    assert old.read_text(encoding="utf8") == content
    w.close()


@pytest.mark.parametrize("key", ["blend", "pose", "cheeks"])
def test_invalid_frame(key):
    m = Motion.rest()
    m.cheeks = np.zeros(2)
    getattr(m, key)[0] = np.nan
    with pytest.raises(ValueError):
        values(m)


def test_denied_and_unavailable(tmp_path):
    with fixture() as service:
        service.deny = True
        d = Direct(tmp_path)
        d.start()
        d.thread.join(3)
        assert not d.thread.is_alive()
        assert "許可" in d.error and not d.token_file.exists() and not service.received
    with patch("src.vts_direct.local_socket", side_effect=ConnectionRefusedError):
        d = Direct(tmp_path)
        d.start()
        d.thread.join(3)
        assert "8001" in d.error and d.count == 0


def test_late_ack_only_sends_latest_then_switches_to_udp(tmp_path):
    with (
        fixture() as service,
        closing(Output()) as out,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp,
    ):
        udp.bind(("127.0.0.1", 0))
        udp.settimeout(1)
        d = Direct(tmp_path)
        out.set_routes(d)
        assert not out.sender.targets
        service.pause.clear()
        wait_for(lambda: "接続済み" in d.status)
        out.push(Motion.rest(), time.perf_counter(), False)
        wait_for(lambda: len(service.received) == 1)
        assert not service.received[0]["faceFound"]
        for angle in range(90):
            m = Motion.rest()
            m.pose[1] = angle
            out.push(m, time.perf_counter())
        assert out.stats()[0] == 0
        service.pause.set()
        wait_for(lambda: d.count == 2)
        last = service.received[1]
        assert last["faceFound"]
        params = {p["id"]: p["value"] for p in last["parameterValues"]}
        assert params["FaceAngleX"] == 30
        assert "MouthPucker" not in params
        out.idle()
        wait_for(lambda: d.count == 3)
        assert not service.received[-1]["faceFound"]
        out.set_routes([Route(*udp.getsockname())])
        out.push(m, time.perf_counter())
        assert udp.recv(4096) == m.packet()
        d.thread.join(2)
        assert not d.thread.is_alive() and len(service.received) == 3


def test_cancel_permission_prompt(tmp_path):
    with patch("src.vts_direct.local_socket") as connect:
        ws = connect.return_value.__enter__.return_value

        def timeout(**kwargs):
            time.sleep(kwargs["timeout"])
            raise TimeoutError

        ws.recv.side_effect = timeout
        d = Direct(tmp_path)
        d.start()
        wait_for(lambda: ws.recv.called)
        d.close()
        d.thread.join(1)
        assert not d.thread.is_alive() and not d.token_file.exists() and d.count == 0
