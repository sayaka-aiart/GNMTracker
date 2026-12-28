"""Tracking goes on while part of the face is outside the image."""

from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src import bundled_mapper
from src.hybrid import MotionEstimator
from src.paths import modules
from src.tracker import MIN_VISIBLE, Tracker

modules()
from gnm.prediction.predictors.core.region_of_interest import ROI, ROIFramingPolicy

W, H = 1280, 720


@dataclass
class Landmarks:
    image_coordinates: np.ndarray
    normalized_sigmas: np.ndarray
    rois: tuple = ()


def face(center=(640, 360), size=300):
    """A 27 x 27 grid, so the visible share follows from the position."""
    grid = np.stack(np.meshgrid(*[np.linspace(-0.5, 0.5, 27)] * 2), -1).reshape(-1, 2)
    return (grid * size + center).astype(np.float32)


@pytest.fixture
def tracker():
    t = Tracker.__new__(Tracker)
    t.fov, t.intrinsics_key, t.roi_pts = 65, None, None
    t.crops = []

    def roi(points, *, image_size, clip_to_image):
        t.crops.append((np.array(points), clip_to_image))
        return ROI.from_points(
            points, (448, 448), 0.2, framing_policy=ROIFramingPolicy.FIT_ASPECT_RATIO,
            image_size=image_size, clip_to_image=clip_to_image,
        )

    def show(points, sigma=0.004):
        points = np.asarray(points, np.float32)
        t.glr.decoder = lambda raw: Landmarks(points[None], np.full((1, 729, 2), sigma, np.float32))

    t.glr = SimpleNamespace(
        roi_from_points=roi, crop_to_image=False, border_mode=cv2.BORDER_CONSTANT,
        image_key="image", signature="serving_default", backend=lambda inputs, signature: None,
    )
    t.show = show
    return t


IMAGE = np.zeros((H, W, 3), np.uint8)


def test_crop_follows_the_whole_face_past_the_edge(tracker):
    points = face(center=(1220, 360))  # 30% beyond the right edge.
    tracker.roi_pts = points
    tracker.show(points)
    for _ in range(3):
        obs = tracker.extract(IMAGE)
        assert 0.65 < obs.visible.mean() < 0.75
        np.testing.assert_array_equal(obs.points, points)
        np.testing.assert_array_equal(tracker.roi_pts, points)
    for used, clipped in tracker.crops:
        assert used[:, 0].max() > W and clipped is False


@pytest.mark.parametrize("beyond, tracked", [(0.6, True), (0.7, False)])
def test_tracking_ends_when_most_of_the_face_is_gone(tracker, beyond, tracked):
    assert 0.3 < MIN_VISIBLE < 0.4
    points = face(center=(640, H + 300 * (beyond - 0.5)))
    tracker.roi_pts = points
    tracker.show(points)
    obs = tracker.extract(IMAGE)
    assert (obs is not None) is tracked
    assert (tracker.roi_pts is not None) is tracked


def test_uncertain_landmarks_still_end_tracking(tracker):
    tracker.roi_pts = points = face(center=(1220, 360))
    tracker.show(points, sigma=0.02)
    assert tracker.extract(IMAGE) is None and tracker.roi_pts is None


@pytest.mark.parametrize("size", [(W, H), (720, 1280), (640, 480)])
@pytest.mark.parametrize("miss_first", [False, True])
def test_search_adds_a_margin_only_after_a_miss(tracker, size, miss_first):
    w, h = size
    x0, y0, x1, y1 = 0, round(h * 0.3), round(w * 0.3), round(h * 0.7)
    image = np.zeros((h, w, 3), np.uint8)
    image[y0:y1, x0:x1] = 255
    seen = []

    def detect(small):
        seen.append(small)
        if miss_first and len(seen) == 1:
            return 0, None
        y, x = np.nonzero(small[..., 0] > 127)
        box = [x.min(), y.min(), np.ptp(x) + 1, np.ptp(y) + 1]
        return 1, np.array([[*box, *[0] * 10, 0.9]], np.float32)

    tracker.detector = SimpleNamespace(detect=detect)
    top_left, bottom_right = tracker.find_face(image)
    assert len(seen) == 1 + miss_first
    error = 1.6 * max(w, h) / 320
    assert top_left == pytest.approx([x0, y0 - 0.12 * (y1 - y0)], abs=error)
    assert bottom_right == pytest.approx([x1, y1], abs=error)
    if miss_first:
        # Empty space now surrounds a face at any edge.
        assert not seen[1][:, :50].any() and not seen[1][:50].any()


def test_image_without_a_face_is_searched_twice(tracker):
    calls = []
    tracker.detector = SimpleNamespace(detect=lambda small: (calls.append(1), None))
    assert tracker.extract(IMAGE) is None and len(calls) == 2


def test_eye_corners_outside_the_image_do_not_end_the_estimate():
    with np.load(bundled_mapper.HYBRID_PATH, allow_pickle=False) as data:
        estimator = MotionEstimator(data["ids"])
    # The average training face, 90 px between the eyes, looking at the camera.
    points = (estimator.mu.reshape(729, 2) * [1, -1] * 90 / 64 + [1255, 360]).astype(np.float32)
    f = np.hypot(W, H) / (2 * np.tan(np.deg2rad(32.5)))
    camera = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float32)
    visible = (points >= 0).all(1) & (points < [W, H]).all(1)
    assert not visible[[175, 186, 546, 557]].all()
    fit = SimpleNamespace(mean=1, pivots=np.zeros((4, 3), np.float32))
    prior = estimator.predict(SimpleNamespace(points=points, visible=visible, camera=camera), fit)
    assert prior is not None and np.isfinite(prior.expression).all()
    points[5] = np.nan
    assert estimator.predict(SimpleNamespace(points=points, visible=visible, camera=camera), fit) is None
