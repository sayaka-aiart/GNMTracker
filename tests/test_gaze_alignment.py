import csv
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.comparison import Capture, Comparison, save_comparison
from src.gaze_alignment import EYE_Y, NEGATIVE, POSITIVE, estimate_gaze
from src.iphone import FIELDS
from src.mapper_train import read_take
from src.outputs import INDEX, Motion


def paired(shift=24, *, seconds=6, lag=0, training=False):
    cap = Capture()
    cap.training = training
    for i in range(30 * seconds):
        t = 20 + i / 30
        # After the opening, cross neutral and preserve different eye angles.
        gaze = np.zeros(2) if i < 90 else np.array([18, 21]) * (-1 if i % 60 < 30 else 1)
        web = Motion.rest()
        web.blend[POSITIVE] = gaze.clip(min=0) / 100
        web.blend[NEGATIVE] = (-gaze).clip(min=0) / 100
        web.pose[[10, 7]] = gaze / 3
        web.blend[INDEX["jawOpen"]] = (i % 20) / 20
        cap.web(t, t - 0.008, i, web, True, expression=np.full(383, i / 1000))
        phone = np.r_[web.blend * 100, web.pose]
        phone[POSITIVE] = (gaze - shift).clip(min=0)
        phone[NEGATIVE] = (shift - gaze).clip(min=0)
        phone[EYE_Y] = (gaze - shift) / 3
        cap.phone(t - lag / 1000, phone)
    return cap


@pytest.mark.parametrize("shift, lag", [(24, -40), (-24, 50)])
def test_initial_offset_uses_both_clocks_and_preserves_raw_and_vergence(shift, lag):
    rec = paired(shift, lag=lag).read(20, 26)
    rec.phone.x[:10, INDEX["eyeBlinkLeft"]] = 90
    rec.web.x[10:20, FIELDS.index("headY")] = 25
    rec.phone.x[20:25, POSITIVE[0]] = np.nan
    rec.phone.x[25:29, EYE_Y] = 22  # a few unflagged outliers
    rec.web.x[30, INDEX["jawOpen"]] = 100  # calibration data must not affect MAE
    w, p = rec.web.x.copy(), rec.phone.x.copy()
    g = estimate_gaze(rec, lag)
    assert g.applied and 55 < g.pairs < 70
    assert (g.points, g.degrees) == pytest.approx((shift, shift / 3))
    c = Comparison(rec, lag, gaze=g)
    m = c.analysis_mask & (c.phone_time <= rec.phone.t[-1])
    assert rec.web.t[m].min() >= 23 and c.phone_time[m].min() >= 23
    assert np.isnan(c.phone[c.phone_time > rec.phone.t[-1]]).all()
    assert np.all(c.count == m.sum()) and np.max(c.mae) < 1e-6
    assert c.expression_score["pooled_pearson_r"] == pytest.approx(1)
    assert c.uncorrected_score["pooled_pearson_r"] < 0.99
    np.testing.assert_allclose(c.phone[m], w[m], atol=1e-6)
    assert np.isnan(c.phone_series[20:25, [POSITIVE[0], NEGATIVE[0]]]).all()
    np.testing.assert_array_equal(rec.phone.x, p)
    np.testing.assert_array_equal(rec.web.x, w)
    assert not Comparison(rec, lag).gaze.applied


def test_bad_opening_never_calibrates_on_later_good_frames():
    cap = paired()
    assert estimate_gaze(cap.read(20, 22), 0).status == "short"
    rec = cap.read(20, 26)
    rec.web.x[:80, INDEX["eyeBlinkRight"]] = 75
    assert estimate_gaze(rec, 0).status == "insufficient"
    rec.web.x[:90, INDEX["eyeBlinkRight"]] = 0
    rec.phone.x[:90:2, EYE_Y] = 10
    assert estimate_gaze(rec, 0).status == "unstable"
    rec.phone.x[:90] = np.nan
    assert estimate_gaze(rec, 0).status == "insufficient"
    assert estimate_gaze(Capture().read(20, 26), 0).status == "insufficient"
    tiny = paired(3).read(20, 26)
    assert estimate_gaze(tiny, 0).status == "small"
    only = cap.read(20, 23 - 0.001)
    only.end = 23
    c = Comparison(only, 0, gaze=estimate_gaze(only, 0))
    assert c.gaze.status == "short" and c.count[0] == 90


def test_center_poses_and_gaze_do_not_stack():
    rec = paired().read(20, 26)
    rec.phone.x[0, EYE_Y] = -11
    g = estimate_gaze(rec, 0)
    c = Comparison(rec, 0, center=True, gaze=g)
    assert np.all(c.phone[0, EYE_Y] == 0)
    assert np.all(c.phone[1, EYE_Y] == 3)
    np.testing.assert_allclose(c.phone_series, c.phone)
    np.testing.assert_allclose(c.phone[:, :52], c.web[:, :52])


def test_export_keeps_full_csv_and_excludes_opening_from_learning(tmp_path):
    rec = paired(training=True).read(20, 26)
    c = Comparison(rec, 0, gaze=estimate_gaze(rec, 0))
    out = save_comparison(tmp_path, c, training=True)
    meta = json.loads((out / "comparison.json").read_bytes())
    info = meta["horizontal_gaze"]
    assert info["excluded_opening"] and info["calibration_pairs"] == 90
    assert info["uncorrected_score_same_interval"] == c.uncorrected_score
    assert meta["expression_score"]["complete_pairs"] == 90
    for name, col, expected in [
        ("iphone", "eyeLookInLeft", 24),
        ("aligned", "eyeLookInLeft_iphone", 0),
        ("webcam", "eyeLookInLeft", 0),
    ]:
        with (out / (name + ".csv")).open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
            assert len(rows) == 180 and float(rows[0][col]) == expected
    raw = save_comparison(tmp_path, Comparison(rec, 0), training=True)
    a, b = [read_take(path / "mapper_training.npz") for path in (out, raw)]
    assert a.recording == b.recording
    assert a.ms.min() == 3000 and len(a.x) == 90
    np.testing.assert_array_equal(a.x, b.x[90:])
    np.testing.assert_array_equal(a.reference, b.reference[90:])
    np.testing.assert_allclose(a.y, rec.web.x[90:, :52] / 100)


def test_preview_freezes_opening_until_review_and_resets_between_takes(monkeypatch):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QWidget

    from src import compare_ui

    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    parent.tick = QTimer(parent)
    parent.worker = None
    parent.command = Mock()
    clock = Mock(return_value=20)
    monkeypatch.setattr(compare_ui, "time", SimpleNamespace(perf_counter=clock))
    d = compare_ui.CompareDialog(parent)
    d.receiver = Mock(
        error="", invalid=0, local="127.0.0.1", last_invalid=None, retry=None, recoveries=0
    )
    d.connected_at = 19
    d.store = paired(seconds=20)
    d.record()
    assert d.result.gaze.status == "pending" and not d.target.isHidden()
    assert not d.gaze.isEnabled()
    clock.return_value = 24
    d.refresh()
    g = d.result.gaze
    assert g.applied and d.target.isHidden()
    clock.return_value = 36
    d.refresh()
    assert d.result.record.start == 26 and d.result.gaze is g
    d.finish()
    assert d.result.gaze.applied and d.gaze.isEnabled()
    assert "補正前" in d.expression_score.toolTip()
    d.shift.setValue(500)
    assert d.result.gaze.pairs < g.pairs
    d.gaze.click()
    assert d.result.gaze.status == "off" and d.result.analysis_mask.all()
    d.input_settings = {"iphone_axes": False}
    d.gaze.click()
    assert d.result.gaze.status == "axes"
    d.live()
    d.record()
    assert d.opening is None and d.result.gaze.status == "pending"
    d.reject()
    parent.close()
    app.processEvents()
