"""Output-only transformations, using a local VTS fixture and an independent OSC decoder."""

import json
import socket
import threading
import time
from contextlib import closing
from dataclasses import replace
from unittest.mock import Mock

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from src import app, assignments, vmc, vts_direct
from src.assignment_ui import AssignmentDialog
from src.assignments import Invalid, Rule
from src.dialogs import DirectInputsDialog
from src.i18n import set_language
from src.outputs import INDEX, Motion, Sender
from src.vts import Denied
from tools.check_direct import DEFAULTS, fixture


def wait_for(condition):
    until = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < until
        if QApplication.instance() is not None:
            QApplication.processEvents()
        time.sleep(.01)


def test_vts_wire_uses_existing_input_instead_of_creating_original(tmp_path):
    m = Motion.rest()
    m.blend[INDEX["cheekPuff"]] = .25
    original = m.packet()
    rules = {
        "MTDirectCheekPuffLeft": Rule("LeftPuff", invert=True, bounds=(.1, .9)),
        "MTDirectCheekPuffRight": Rule(enabled=False),
        "FaceAngleX": Rule(enabled=False),
    }
    with fixture() as service, closing(vts_direct.Direct(tmp_path, rules=rules)) as direct:
        service.created.add("LeftPuff")
        direct.start()
        wait_for(lambda: direct.available_inputs is not None)
        direct.push(m, True, False)
        wait_for(lambda: direct.count == 1)
        packet = service.received[-1]["parameterValues"]
        values = {p["id"]: p["value"] for p in packet}
        assert len(values) == len(packet)
        assert values.keys() == direct.available_inputs
        assert values["LeftPuff"] == pytest.approx(.7)
        assert not rules.keys() & (values.keys() | service.created)
        assert values["CheekPuff"] == .25 and m.packet() == original
        assert "FaceAngleX" in direct.registry[1]


def registry(*extra):
    api = Mock(stopped=threading.Event())
    api.authorize.return_value = vts_direct.IDENTITY
    created = {}

    def call(kind, data=None):
        if kind == "InputParameterList":
            return {"defaultParameters": [{"name": n, "min": a, "max": b} for n, (a, b) in DEFAULTS.items()],
                    "customParameters": list(extra), "modelName": "Demo"}
        assert kind == "ParameterCreation"
        created[data["parameterName"]] = data

    api.call.side_effect = call
    return api, created


def test_existing_foreign_ranges_and_signed_new_inputs(tmp_path):
    api, created = registry({"name": "Registered", "min": -10., "max": 10., "addedBy": "Other"},
                            {"name": "HandLeftFinger_1_Thumb", "min": 0., "max": 1., "addedBy": "Other"})
    rules = {"MTMouthX": Rule("CustomShift"), "MouthOpen": Rule("Registered"),
             "EyeLeftY": Rule("HandLeftFinger_1_Thumb"), "FaceAngleX": Rule(invert=True),
             "EyeRightY": Rule("NewEye", bounds=(-4, -2))}
    direct = vts_direct.Direct(tmp_path, rules=rules)
    limits = direct._prepare(api)
    assert created["CustomShift"]["min"] == -1
    assert created["NewEye"]["defaultValue"] == -2
    assert not {"Registered", "HandLeftFinger_1_Thumb", "MTMouthX"} & created.keys()
    m = Motion.rest()
    m.blend[INDEX["jawOpen"]] = .75
    m.pose[1] = 8
    values = {p["id"]: p["value"] for p in direct._packet(m, True, limits)["parameterValues"]}
    assert values["Registered"] == 5
    assert values["FaceAngleX"] == -8
    assert values["NewEye"] == -3
    assert values["HandLeftFinger_1_Thumb"] == .5
    api, created = registry()
    with pytest.raises(Denied):
        direct._prepare(api)
    assert not created


def test_registration_preflight_without_partial_creation(tmp_path):
    api, created = registry(*({"name": f"Used{i}", "min": 0., "max": 1.,
                                   "addedBy": vts_direct.IDENTITY["pluginName"]} for i in range(100)))
    with pytest.raises(Denied):
        vts_direct.Direct(tmp_path, rules={"MouthOpen": Rule("NewCustom")})._prepare(api)
    assert not created
    rules = {key: Rule(enabled=False) for key in vts_direct.CUSTOM}
    rules["MouthOpen"] = Rule("Used1")
    limits = vts_direct.Direct(tmp_path, rules=rules)._prepare(api)
    assert "Used1" in limits and not created


@pytest.mark.parametrize("rule", [
    Rule("FaceAngleX"), Rule("GNMXRTongueLeft"), Rule("a b c"), Rule("舌左"),
    Rule(bounds=(.8, .2)), Rule(bounds=(float("nan"), 2)), Rule(enabled=1),
    Rule(bounds=(0, float("inf"))), Rule(invert="false"),
])
def test_invalid_and_dormant_conflicts_rejected_before_sending(tmp_path, rule):
    with pytest.raises(Invalid):
        vts_direct.Direct(tmp_path, rules={"MouthOpen": rule})


def test_vmc_loopback_split_signed_ranges_and_disabled(tmp_path):
    osc = pytest.importorskip("pythonosc.osc_bundle")
    m = Motion.rest()
    m.blend[INDEX["jawOpen"]] = .2
    baseline = m.packet()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, closing(Sender()) as sender:
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(2)
        settings = vmc.Settings(port=sock.getsockname()[1], names="arkit", extras=True)
        rules = {"jawOpen": Rule("あご", invert=True, bounds=(.1, .6)),
                 "eyeBlinkRight": Rule(enabled=False), "MTJawLeft": Rule("Slide")}
        stream = vmc.Stream(settings, rules=rules)
        sender.set_routes([stream])
        sender.send(m)
        messages = []
        while not messages or messages[-1].address != "/VMC/Ext/Blend/Apply":
            packet = sock.recv(2048)
            assert len(packet) <= vmc.LIMIT
            messages.extend(osc.OscBundle(packet))
        sent = dict(p.params for p in messages if p.address == "/VMC/Ext/Blend/Val")
        assert sent.keys() == dict(stream.catalog()).keys() == set(stream.names)
        assert sent["あご"] == pytest.approx(.5) and "Slide" in sent
        assert not (sent.keys() & rules.keys()) and m.packet() == baseline
        assert {p.params[0] for p in messages if p.address == "/VMC/Ext/Bone/Pos"} == {
            "LeftEye", "RightEye", "Head", "Neck"}


def test_file_is_portable_and_strict(tmp_path):
    path = tmp_path / "test.json"
    rules = {"A": Rule("口開き", bounds=(.25, .75)), "I": Rule(enabled=False)}
    assignments.export_preset(path, "vmc:standard", "モデル", rules)
    sources = dict(vmc.all_expressions("standard"))
    assert assignments.import_preset(path, "vmc:standard", sources) == ("モデル", rules)
    data = json.loads(path.read_bytes())
    assert set(data) == {"name", "kind", "rules", "format"}
    with pytest.raises(Invalid):
        assignments.import_preset(path, "direct", vts_direct.sources())
    for bad in (b"[]", b"{" * 1050, b'{"a":1,"a":1}', b"{", b" " * 262145,
                json.dumps(dict(data, rules={"XYZ": {}})).encode()):
        path.write_bytes(bad)
        with pytest.raises(Invalid):
            assignments.import_preset(path, "vmc:standard", sources)
    with pytest.raises(Invalid):
        vmc.Stream(vmc.Settings(names="standard"), rules={"I": Rule(bounds=(-1., 1.))})


@pytest.fixture
def window(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app, "cameras", list)
    w = app.Window(tmp_path)
    w.mode.setCurrentIndex(w.mode.findData("direct"))
    w.openxr.setChecked(True)
    yield w
    w.close()
    qt.processEvents()
    set_language("ja")


def test_group_click_search_read_only_fetch_and_copy(window):
    d = AssignmentDialog(window)
    d.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    d.show()
    QApplication.processEvents()
    assert len(d.groups) == 7 and not any(x.isExpanded() for x in d.groups.values())
    group = d.groups["眉"]
    QTest.mouseClick(d.tree.viewport(), Qt.MouseButton.LeftButton, pos=d.tree.visualItemRect(group).center())
    assert group.isExpanded() and d.source and d.items[d.source].parent() == group
    d.search.setText("tongue")
    assert sum(not g.isHidden() for g in d.groups.values()) == 1
    assert d.groups["舌"].isExpanded() and d.source == "TongueOut"
    d.tree.setCurrentItem(d.items["GNMXRTongueLeft"])
    with fixture() as service:
        service.created.add("Existing")
        d.read.click()
        wait_for(d.read.isEnabled)
        assert service.created == {"Existing"} and not service.received
        assert d.target.findText("Existing") >= 0 and not d.rules
    d.target.setEditText("GNMXRTongueRight")
    d.apply()
    assert not d.result() and "重複" in d.notice.text()
    d.target.setCurrentIndex(d.target.findText("Existing"))
    d.name.setText("モデルA")
    d.invert.click()
    d.apply()
    assert d.result() == 1
    window.output_presets[d.key] = d.result_bank()
    assert window.output_rules()["GNMXRTongueLeft"] == Rule("Existing", invert=True)
    names = DirectInputsDialog(window)
    assert "Existing" in {cells[0].text() for _, cells in names.rows}
    names.close()


def test_model_presets_isolation_persistence_and_reset(window, tmp_path):
    window.mode.setCurrentIndex(window.mode.findData("vmc"))
    window.vmc_settings = settings = vmc.Settings(names="vpoyo_shared")
    d = AssignmentDialog(window)
    assert d.items["eyeLookOutLeft"].parent() == d.groups["舌"]
    d.search.setText("jawOpen")
    d.enabled.click()
    d.name.setText("A")
    d.apply()
    window.output_presets[d.key] = d.result_bank()
    window.save()
    assert not window.output_rules() and not window.output_rules(replace(settings, port=34444))
    assert not window.output_rules(replace(settings, names="arkit"))
    again = app.Window(tmp_path)
    try:
        assert "jawOpen" not in vmc.Stream(settings, **again.vmc_options()).names
        edit = AssignmentDialog(again)
        assert edit.active == "A"
        edit.name.setText("B")
        edit.search.setText("jawOpen")
        edit.reset_item()
        edit.apply()
        bank = edit.result_bank()
        assert set(bank["presets"]) == {"A", "B"} and bank["active"] == "B"
        again.output_presets[edit.key] = bank
        reset = AssignmentDialog(again)
        reset.choose("")
        reset.apply()
        assert reset.result_bank()["active"] == ""
        assert reset.result_bank()["presets"]["A"]["jawOpen"]["enabled"] is False
    finally:
        again.close()
