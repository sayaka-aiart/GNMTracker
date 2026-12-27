"""Synchronized numeric-only exports for training and evaluating the landmark model."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.comparison import Capture, Comparison, save_comparison
from src.gaze_alignment import EYE_Y, GazeAlignment
from src.iphone import POSE
from src.mapper_data import DATA_SCHEMA, EXPRESSION_SCHEMA, TRAIN_FILE
from src.mapper_train import read_take
from src.outputs import Motion


def detection(i):
    motion = Motion.rest()
    motion.pose[:] = np.arange(12) + i
    ids = np.arange(729, dtype=np.int32) + 500
    ids.setflags(write=False)
    return SimpleNamespace(
        motion=motion,
        expression=np.full(383, -i, dtype="f"),
        points=np.full((729, 2), i + 0.25, dtype="f"),
        landmark_sigma=np.full(729, 0.001 * (i + 1), dtype="f"),
        landmark_visible=np.arange(729) != i,
        landmark_ids=ids,
        refreshed=bool(i % 2),
    )


def test_synchronized_geometry_owns_data_and_keeps_partial_phone_axes(tmp_path):
    cap = Capture()
    cap.training = True
    for i, t in enumerate([0.12, 0.14, 0.16, 0.27, 0.32, 0.42]):
        d = detection(i)
        d.hybrid = i == 5
        calibrated = Motion.rest()
        calibrated.pose[:] = d.motion.pose + 20
        cap.web(t, t - 0.01, 100 + i, calibrated, i != 4, detection=d,
                image_size=(1280, 720), iphone_axes=False)
        # Reuse of tracker/preview arrays must not alter any previous frame.
        d.points[:] = d.landmark_sigma[:] = d.expression[:] = d.motion.pose[:] = 99
        d.landmark_visible[:] = True
        calibrated.pose[:] = 100
    for t, value in [(0.1, 179), (0.14, -179), (0.3, 1), (0.4, 2)]:
        packet = np.zeros(64)
        packet[52] = value
        packet[55] = t
        packet[58:] = np.arange(6) + 10
        if t == 0.4:
            packet[61:] = np.nan
        cap.phone(t, packet)
    comparison = Comparison(cap.read(0, 1), 20)
    dest = save_comparison(tmp_path, comparison, training=True)
    meta = json.loads((dest / "comparison.json").read_text(encoding="utf8"))["mapper_training"]
    assert meta["pairs"] == meta["iphone_head_pairs"] == 4
    assert meta["iphone_gaze_pairs"] == 3 and meta["landmarks"] == 729
    rows = [0, 1, 2, 5]  # outage followed by one invalid webcam frame
    with np.load(dest / TRAIN_FILE, allow_pickle=False) as f:
        assert f["schema"].item() == DATA_SCHEMA
        assert tuple(f["pose_channels"]) == POSE
        assert f["frame"].tolist() == [100, 101, 102, 105]
        np.testing.assert_allclose(f["ready_ms"] - f["capture_ms"], 10)
        np.testing.assert_allclose(f["target_ms"], [100, 120, 140, 400])
        np.testing.assert_array_equal(f["image_size"], [[1280, 720]] * 4)
        np.testing.assert_array_equal(f["landmark_ids"], detection(0).landmark_ids)
        assert meta["hybrid_frames"] == 1
        np.testing.assert_array_equal(f["hybrid_estimated"], [False, False, False, True])
        np.testing.assert_array_equal(f["gmr_refreshed"], [False, True, False, False])
        assert not f["iphone_axes"].any()
        for key, attr in [("landmarks", "points"), ("landmark_visible", "landmark_visible"),
                          ("landmark_sigma", "landmark_sigma"), ("gnm", "expression")]:
            np.testing.assert_array_equal(f[key], [getattr(detection(i), attr) for i in rows])
        assert f["landmarks"].dtype == f["gnm"].dtype == np.float32
        native = np.stack([detection(i).motion.pose for i in rows])
        np.testing.assert_array_equal(f["head_pose"], native[:, :6])
        np.testing.assert_array_equal(f["gaze"], native[:, 6:].reshape(4, 2, 3))
        np.testing.assert_array_equal(f["web_head_pose"], native[:, :6] + 20)
        np.testing.assert_array_equal(f["web_gaze"], f["gaze"] + 20)
        np.testing.assert_allclose(f["iphone_head_pose"][:, 0], [179, -180, -179, 2])
        np.testing.assert_allclose(f["iphone_head_pose"][:, 3], [0.10, 0.12, 0.14, 0.40])
        np.testing.assert_array_equal(f["iphone_pose_valid"], np.isfinite(comparison.phone[rows, 52:]))
        assert np.isnan(f["iphone_gaze"][-1, 1]).all()
        np.testing.assert_array_equal(f["iphone_gaze"][-1, 0], [10, 11, 12])
    np.testing.assert_array_equal(read_take(dest / TRAIN_FILE).x[:, 0], [0, -1, -2, -5])


@pytest.mark.parametrize("center", (False, True))
def test_gaze_window_and_centering_match_comparison_without_altering_fit(tmp_path, center):
    cap = Capture()
    cap.training = True
    for i, t in enumerate([1, 2, 3, 4]):
        cap.web(t, t - 0.01, i, Motion.rest(), True, detection=detection(i), image_size=(800, 600))
        phone = np.zeros(64)
        phone[EYE_Y] = -10 + i
        cap.phone(t, phone)
    gaze = GazeAlignment("applied", pairs=64, points=15, degrees=8, until=3)
    c = Comparison(cap.read(0, 5), 0, center=center, gaze=gaze)
    path = save_comparison(tmp_path, c, training=True) / TRAIN_FILE
    with np.load(path, allow_pickle=False) as f:
        assert f["frame"].tolist() == [2, 3]
        assert f["pose_centered"].item() == center
        np.testing.assert_array_equal(f["gaze"][0], [[8, 9, 10], [11, 12, 13]])
        np.testing.assert_array_equal(f["iphone_gaze"][:, :, 1], c.phone[2:, EYE_Y[::-1]])
        np.testing.assert_array_equal(f["iphone_gaze"][:, 0, 1], [2, 3] if center else [0, 1])
        np.testing.assert_array_equal(c.record.phone.x[:, EYE_Y[0]], [-10, -9, -8, -7])


def test_disabled_and_unusable_tracking_never_fabricate_landmarks(tmp_path):
    cap = Capture()
    cap.web(0, 0, 0, Motion.rest(), True, detection=detection(0), image_size=(2, 2))
    cap.training = True
    bad = detection(1)
    bad.points[12, 0] = np.nan
    cap.web(1, 1, 1, Motion.rest(), True, detection=bad, image_size=(640, 480))
    assert all(s.observation is None for s in cap.webcam)
    cap.web(2, 2, 2, Motion.rest(), True, expression=np.ones(383))
    cap.phone(2, np.ones(64))
    c = Comparison(cap.read(0, 3), 0)
    assert not (save_comparison(tmp_path, c) / TRAIN_FILE).exists()
    path = save_comparison(tmp_path, c, training=True) / TRAIN_FILE
    with np.load(path, allow_pickle=False) as f:
        assert f["schema"].item() == EXPRESSION_SCHEMA and "landmarks" not in f
    assert read_take(path).x.shape == (1, 383)
