"""Offline equivalence checks for the tracking path. No GPU or camera."""

import json
import threading
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from src.paths import MODELS, modules

modules()
from gnm.prediction.predictors.core.rectangle import Rectangle
from gnm.prediction.predictors.core.region_of_interest import ROI

from src.fit import CHECK_COUNT, HOLD_SECONDS, LandmarkFit
from src.head import TRACKING_HEAD, head_path, template_edges
from src.tracker import Observation, Tracker, rgb_crop
from tools.package import pack_head


@pytest.fixture(scope="module")
def head(tmp_path_factory):
    folder = tmp_path_factory.mktemp("head")
    full = head_path(MODELS / "head")
    meta = [MODELS / "v4_0/landmarks/head/edge_xxs"]
    data = json.loads((meta[0] / "metadata.json").read_text(encoding="utf8"))
    ids = np.array(data["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"])
    pack_head(full, folder, meta)
    assert head_path(folder) == folder / TRACKING_HEAD
    return full, head_path(folder), ids


def test_packed_head_is_lossless_and_rejects_permuted_ids(head):
    full, small, ids = head
    assert small.stat().st_size < full.stat().st_size / 5
    a, b = LandmarkFit(full, ids), LandmarkFit(small, ids)
    for name in (
        "template",
        "joints",
        "jbasis",
        "identity",
        "weights",
        "expr",
        "correction",
        "trust",
        "basis",
        "diag",
    ):
        original, packed = getattr(a, name), getattr(b, name)
        assert np.array_equal(original, packed)
        if original is not None:
            assert original.dtype == packed.dtype
    v, edges, weights = template_edges(full)
    reduced, mapped, strength = template_edges(small)
    assert np.array_equal(v[edges], reduced[mapped])
    assert np.array_equal(weights, strength)
    changed = ids.copy()
    changed[[0, 1]] = changed[[1, 0]]
    with pytest.raises(ValueError, match="vertex orders"):
        LandmarkFit(small, changed)


def test_geometry_reuse_requires_identical_prior_and_clears_on_reset(head):
    _, path, ids = head
    fit = LandmarkFit(path, ids)

    def prior():
        return SimpleNamespace(
            identity=np.zeros((1, 253), dtype="f"),
            expression=np.zeros((1, 383), dtype="f"),
            rotations=np.zeros((1, 4, 3), dtype="f"),
            translation=np.array([[0, 0, 0.6]], dtype="f"),
        )

    first, second = prior(), prior()
    with patch.object(fit, "skin", wraps=fit.skin) as skin:
        geometry = fit.linearize(first, False)
        assert geometry is not None
        assert fit.linearize(first, True) is geometry
        assert skin.call_count == 1
        assert fit.linearize(second, True) is not geometry
        assert skin.call_count == 2
        fit.linearize(second, False)
        assert skin.call_count == 3 and fit.count == 2
        fit.reset()
        assert fit._linear_prior is fit._linear_geometry is None
        fit.linearize(second, False)
        assert skin.call_count == 4 and fit.count == 1


def test_short_loss_keeps_the_face_but_another_person_starts_over(head):
    _, path, ids = head
    fit = LandmarkFit(path, ids)
    rng = np.random.default_rng(5)

    def shape(mm):
        """An identity whose neutral differs from the average by a mean distance."""
        ident = rng.normal(size=253).astype("f")
        v = (ident @ fit.identity).reshape(-1, 3) * 1000
        v -= v.mean(axis=0)
        return ident * mm / np.sqrt((v**2).sum(axis=1)).mean()

    def see(ident, frames):
        for _ in range(frames):
            fit.skin(ident, np.zeros(383, "f"), np.zeros((4, 3), "f"), np.zeros(3, "f"), False)

    first, similar = shape(1.0), shape(1.0)
    other = -4.3 * first  # Below the magnitude limit that skin() applies.
    see(first, 30)
    kept, count = fit.mean.copy(), fit.count
    fit.previous = object()
    for _ in range(3):  # Several misses in a row describe one loss.
        fit.release()
    assert fit.previous is None and fit.count == count
    assert np.array_equal(fit.mean, kept)
    see(similar, CHECK_COUNT)
    assert fit.held is None and fit.count == count + CHECK_COUNT
    np.testing.assert_allclose(fit.mean, 0.97 * kept + 0.03 * similar, atol=1e-5)

    fit.release()
    see(other, CHECK_COUNT)
    np.testing.assert_allclose(fit.mean, other, atol=1e-5)
    assert fit.count == CHECK_COUNT and fit.held is None

    fit.reset()
    fit.release()
    assert fit.mean is None and fit.held is None


def test_cut_off_face_does_not_change_the_learned_shape(head):
    _, path, ids = head
    fit = LandmarkFit(path, ids)
    rng = np.random.default_rng(6)
    true, biased = (rng.normal(size=253).astype("f") * 0.3 for _ in range(2))

    def see(ident, frames, whole):
        for _ in range(frames):
            fit.skin(ident, np.zeros(383, "f"), np.zeros((4, 3), "f"), np.zeros(3, "f"), False, whole)

    see(true, 40, True)
    neutral, count = fit.neutral.copy(), fit.count
    see(biased, 60, False)
    assert np.array_equal(fit.neutral, neutral) and fit.count == count
    # Nor is a returning, still cut-off face mistaken for another person.
    fit.release()
    see(-5 * true, 3 * CHECK_COUNT, False)
    assert np.array_equal(fit.neutral, neutral) and fit.held is not None
    see(true, CHECK_COUNT, True)
    np.testing.assert_allclose(fit.mean, true, atol=1e-5)
    assert fit.held is None

    # A camera that never shows the whole face still gets an averaged shape.
    fit.reset()
    see(biased, 12, False)
    see(biased + 0.1, 12, False)
    np.testing.assert_allclose(fit.mean, biased + 0.05, atol=1e-5)
    # The first complete views then replace most of it, without a jump.
    before = fit.mean.copy()
    see(true, 1, True)
    np.testing.assert_allclose(fit.mean, 0.8 * before + 0.2 * true, atol=1e-5)
    see(true, 19, True)
    np.testing.assert_allclose(fit.mean, before / 6 + true * 5 / 6, atol=1e-5)
    see(biased, 5, False)
    np.testing.assert_allclose(fit.mean, before / 6 + true * 5 / 6, atol=1e-5)


@pytest.mark.parametrize("visible, whole", [(729, True), (660, True), (650, False), (300, False)])
def test_shape_updates_need_nine_tenths_of_the_landmarks(head, visible, whole):
    _, path, ids = head
    fit = LandmarkFit(path, ids)
    valid = np.arange(729) < visible
    with patch.object(fit, "linearize", return_value=None) as step:
        assert fit.run(None, np.zeros((729, 2), "f"), np.ones(729, "f"), valid, np.eye(3)) is None
    assert bool(step.call_args.args[-1]) is whole


def test_long_loss_and_video_loop_reset_the_face():
    tracker = Tracker.__new__(Tracker)
    calls = []
    tracker.cache = SimpleNamespace(clear=lambda: None)
    tracker.fit = SimpleNamespace(
        reset=lambda: calls.append("reset"), release=lambda: calls.append("release")
    )

    class Reached(Exception):
        pass

    class Seen:
        @property
        def points(self):
            raise Reached

    tracker.reset_fit()
    assert calls == ["reset"] and tracker.seen is None
    for gap, expected in [(HOLD_SECONDS - 0.1, []), (HOLD_SECONDS + 0.1, ["reset"])]:
        tracker.seen, tracker.lost = 10.0, 0
        calls.clear()
        for _ in range(3):
            assert tracker.resolve(None, 10.1, None) is None
        assert calls == []
        assert tracker.resolve(None, 10.2, None) is None
        assert calls == ["release"]
        calls.clear()
        with pytest.raises(Reached):
            tracker.resolve(None, 10.0 + gap, Seen())
        assert calls == expected


@pytest.mark.parametrize("mode", [cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE, cv2.BORDER_REFLECT])
def test_crop_is_exact_even_with_fractional_prescale_and_padding(mode):
    rng = np.random.default_rng(22)
    image = rng.integers(0, 256, (720, 1280, 3), np.uint8)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    for x, y, size, width in [
        (153.5, 242.1, 219.95, 448),
        (384.7, 33.9, 546.35, 252),
        (8.27, -39.2, 632.42, 252),
        (25.19, 6.31, 520, 252),
        (798.46, 69.31, 721.99, 252),
        (-69.3, -115, 937.93, 448),
        (-108.7, 45, 1008, 252),
        (43.68, 29.846, 504.2, 252),
    ]:
        roi = ROI(
            source_rectangle=Rectangle(top_left=(x, y), size=(size, size)),
            destination_rectangle=Rectangle(top_left=(0, 0), size=(width, width)),
        )
        expected = roi.extract_image(rgb, border_mode=mode)
        assert np.array_equal(rgb_crop(image, roi, mode), expected)


def test_file_and_camera_crop_parallelism_preserve_the_same_pixels():
    image = np.random.default_rng(72).integers(0, 256, (1080, 1920, 3), np.uint8)
    previous = cv2.getNumThreads()
    try:
        for extent, width in [(1143.8, 448), (937.3, 252), (435.1, 448)]:
            roi = ROI(
                source_rectangle=Rectangle(top_left=(453.7, -54.9), size=(extent, extent)),
                destination_rectangle=Rectangle(top_left=(0, 0), size=(width, width)),
            )
            cv2.setNumThreads(3)
            camera = rgb_crop(image, roi, cv2.BORDER_REPLICATE)
            cv2.setNumThreads(2)
            video = rgb_crop(image, roi, cv2.BORDER_REPLICATE)
            cv2.setNumThreads(1)
            single = rgb_crop(image, roi, cv2.BORDER_REPLICATE)
            np.testing.assert_array_equal(camera, video)
            np.testing.assert_array_equal(camera, single)
    finally:
        cv2.setNumThreads(previous)


@pytest.mark.parametrize("mode", [cv2.BORDER_REPLICATE, cv2.BORDER_CONSTANT])
def test_fast_area_uses_original_grid_and_handles_image_boundaries(monkeypatch, mode):
    from src import area

    if area._resize is None:
        pytest.skip("Optional x64 area resizer is not installed")
    calls = []
    native = area._resize

    def count(*args):
        result = native(*args)
        calls.append(result)
        return result

    monkeypatch.setattr(area, "_resize", count)
    image = np.random.default_rng(49).integers(0, 256, (900, 1536, 3), np.uint8)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    for x, y, width, out in [
        (211.2, 143.8, 554.9, 252),
        (-80.3, -170.9, 1094.4, 448),
        (859.9, 338.4, 988.8, 252),
        (3, 81, 1044.1, 448),
    ]:
        roi = ROI(
            source_rectangle=Rectangle(top_left=(x, y), size=(width, width)),
            destination_rectangle=Rectangle(top_left=(0, 0), size=(out, out)),
        )
        reference = roi.extract_image(rgb, border_mode=mode)
        np.testing.assert_array_equal(rgb_crop(image, roi, mode), reference)
    assert calls == [1, 1, 1, 1]


def test_concurrent_large_crops_keep_separate_row_scratch():
    from concurrent.futures import ThreadPoolExecutor

    from src import area

    if area._resize is None:
        pytest.skip("Optional x64 area resizer is not installed")
    rng = np.random.default_rng(203)
    cases = []
    for x, y, size in [(207.4, 8.8, 1031.7), (574.3, -57.9, 1200.3)]:
        image = rng.integers(0, 256, (1080, 1920, 3), np.uint8)
        roi = ROI(
            source_rectangle=Rectangle(top_left=(x, y), size=(size, size)),
            destination_rectangle=Rectangle(top_left=(0, 0), size=(448, 448)),
        )
        expected = roi.extract_image(image, border_mode=cv2.BORDER_REPLICATE)
        cases.append((image, roi, expected))

    def check(case):
        image, roi, expected = case
        got = area.crop(image, roi, cv2.BORDER_REPLICATE, 4 * roi.source_rectangle.width / 448)
        assert got is not None
        np.testing.assert_array_equal(got, expected)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(check, cases * 4))


@pytest.mark.parametrize("case", ["no_dll", "error", "integer", "strided", "inverted"])
def test_fast_area_falls_back_to_gnm_exactly(monkeypatch, case):
    from src import area

    image = np.random.default_rng(25).integers(0, 256, (720, 1280, 3), np.uint8)
    if case == "strided":
        image = image[:, ::2]
    if case == "inverted":
        image = image[::-1]
    size = 1008 if case == "integer" else 701
    roi = ROI(
        source_rectangle=Rectangle(top_left=(-20, 30), size=(size, size)),
        destination_rectangle=Rectangle(top_left=(0, 0), size=(252, 252)),
    )
    expected = roi.extract_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    calls = []

    def failed(*args):
        calls.append(True)
        return 0

    monkeypatch.setattr(area, "_resize", None if case == "no_dll" else failed)
    np.testing.assert_array_equal(rgb_crop(image, roi, cv2.BORDER_REPLICATE), expected)
    assert calls == ([True] if case == "error" else [])


@pytest.mark.parametrize(
    "camera,limit,threads",
    [(False, 60, 2), (True, 60, 3), (False, 30, 3), (True, 20, 3)],
)
def test_hybrid_bounds_image_workers(camera, limit, threads):
    from src.calibration import Profile
    from src.runtime import Session, Source

    session = Session(Source("fake", "", camera=camera), Profile(), limit=limit)
    session.stop.set()
    with (
        patch("src.tracker.Tracker") as tracker,
        patch("src.runtime.gc.collect"),
    ):
        session.run()
        tracker.assert_called_once_with(session.fov, image_threads=threads)
        tracker.return_value.close.assert_called_once()


def test_latency_tip_counts_only_recent_completed_detections():
    from src.app import LATENCY_HELP, latency_tip

    samples = [(0.0, 999.0), *[(n / 60 + 1, n) for n in range(1, 101)]]
    assert latency_tip(samples, 10) == LATENCY_HELP
    brief = latency_tip(samples[:18], 6)
    assert "17枚" in brief and "95%" not in brief
    medium = latency_tip(samples[:51], 6)
    assert "50枚" in medium and "95%" in medium and "99%" not in medium
    full = latency_tip(samples, 6)
    assert "100枚" in full and "平均 50.5 ms" in full and "最大 100.0 ms" in full
    assert "95%" in full and "99%" in full and "999" not in full
