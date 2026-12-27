"""Offline equivalence checks for the tracking path. No CUDA engine or camera."""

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

from src.detail import PriorCache
from src.fit import CHECK_COUNT, HOLD_SECONDS, LandmarkFit
from src.head import TRACKING_HEAD, head_path, template_edges
from src.pipeline import Pipeline
from src.tracker import Observation, Tracker, rgb_crop
from tools.package import pack_head


@pytest.fixture(scope="module")
def head(tmp_path_factory):
    folder = tmp_path_factory.mktemp("head")
    full = head_path(MODELS / "head")
    meta = [MODELS / "engines" / name for name in ("edge", "large")]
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
    "camera,mode,limit,native,threads",
    [
        (False, "edge", 60, True, 1), (True, "edge", 60, True, 1),
        (False, "edge", 30, True, 1), (True, "edge", 30, True, 1),
        (False, "edge", 60, False, 2), (True, "edge", 60, False, 3),
        (False, "edge", 30, False, 3), (False, "large", 60, True, 3),
        (True, "edge", 15, True, 3),
        (False, "fast", 60, True, 1), (True, "fast", 60, True, 1),
        (False, "fast", 60, False, 2), (True, "fast", 60, False, 3),
        (False, "full", 60, True, 3), (False, "compact", 60, True, 3),
    ],
)
def test_native_edge_pipeline_avoids_nested_worker_pools(camera, mode, limit, native, threads):
    from src.calibration import Profile
    from src.runtime import Session, Source

    session = Session(Source("fake", "", camera=camera), mode, Profile(), limit=limit)
    session.stop.set()
    with (
        patch("src.tracker.Tracker") as tracker,
        patch("src.runtime.gc.collect"),
        patch("src.area.available", return_value=native),
    ):
        session.run()
        tracker.assert_called_once_with(mode, session.fov, image_threads=threads)
        tracker.return_value.close.assert_called_once()


@pytest.mark.parametrize(
    "preset,landmarks,folder,shape,primed",
    [
        ("edge", "ReplayBackend", "gmr_stream", "StreamedGMR", True),
        ("compact", "ReplayBackend", "gmr_stream", "CompactGMR", True),
        # Every weight resident, but the same graph replay as the streaming modes.
        ("fast", "ReplayBackend", "gmr", "ReplayBackend", True),
        ("full", "TensorRTBackend", "gmr", "TensorRTBackend", False),
        ("large", "TensorRTBackend", "gmr", "TensorRTBackend", False),
    ],
)
def test_preset_selects_engine_and_backend(preset, landmarks, folder, shape, primed):
    with (
        patch("src.tracker.landmarks.LandmarkModel.from_custom_dir") as glr,
        patch("src.tracker.gmr.GMRModel.from_custom_dir") as gmr,
        patch("src.tracker.load_detector"),
        patch("src.tracker.Mapper"),
        patch("src.tracker.LandmarkFit"),
    ):
        tracker = Tracker(preset)
        assert glr.call_args.args[0].name == ("large" if preset == "large" else "edge")
        assert glr.call_args.kwargs["backend_cls"].__name__ == landmarks
        assert gmr.call_args.args[0].name == folder
        assert gmr.call_args.kwargs["backend_cls"].__name__ == shape
        tracker.prime(threading.Event())
        tracker.close()
        for model in (glr.return_value, gmr.return_value):
            assert model.backend.prime.called == primed
            assert model.backend.close.called == primed


def test_prefetch_guard_rechecked_after_fallback_and_expiration():
    pts = np.zeros((729, 2), dtype="f")
    obs = Observation(None, pts, None, np.ones(729, bool), pts, None, 0.004, 200, 0)
    plan, actual = PriorCache(), PriorCache()
    plan.remember(True, pts, 1.0)
    actual.remember(object(), pts, 1.0)
    assert obs.reusable(plan, 1.03)
    with patch.object(actual, "reusable", wraps=actual.reusable) as check:
        assert obs.reusable(actual, 1.03)
        check.assert_not_called()
        actual.remember(object(), pts + 10, 1.0)
        assert not obs.reusable(actual, 1.03)
        actual.remember(object(), pts, 1.0)
        assert obs.reusable(actual, 1.03)
        actual.age = 2
        assert not obs.reusable(actual, 1.03)
        actual.age = 0
        assert not obs.reusable(actual, 1.18)
        actual.clear()
        assert not obs.reusable(actual, 1.03)


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "fast",
        "uncertain",
        "new_lap",
        "gap",
        "old",
        "missing",
        "cold",
        "lost",
        "invalid",
        "fresh",
        "occluded",
        "newer_cache",
    ],
)
def test_completed_prior_only_bridges_one_valid_contiguous_frame(monkeypatch, case):
    monkeypatch.setattr("src.pipeline.time.perf_counter", lambda: 2.0)
    t = Tracker.__new__(Tracker)
    t.lost = int(case == "lost")
    t.adaptive = True
    t.fit = SimpleNamespace(mean=None if case == "cold" else np.zeros(1), previous=None)
    t.cache = PriorCache()
    points = np.zeros((729, 2), np.float32)
    t.cache.remember(object(), points, 1.92 if case == "newer_cache" else 1.86)
    initial = t.cache
    g = SimpleNamespace(
        expression=np.array([np.nan if case == "invalid" else 0]),
        identity=np.ones(2),
        rotations=np.zeros(3),
        translation=np.zeros(3),
    )
    raw = {"result": g}
    t.gmr = SimpleNamespace(decoder=lambda outputs: outputs["result"])
    visible = np.ones(729, bool)
    before = Observation(
        None, points, None, visible, points, None, 0.004, 200, 0, prior=raw
    )
    if case == "occluded":
        before.visible = np.zeros(729, bool)
    pts = points + 20 if case == "fast" else points
    current = Observation(None, pts, None, visible, pts, None, 0.004, 200, 0)
    if case == "uncertain":
        current.median = 0.012
    if case == "fresh":
        current.prior = {"result": object()}
    if case == "missing":
        current = None
    pipe = Pipeline(t, threading.Event(), live=True)
    pipe.frames.put((None, 1.98))
    pipe.ready.put((None, 1.80 if case == "old" else 1.913, 8, 0, before))
    pipe.ready.put(
        (None, 1.930, 10 if case == "gap" else 9, int(case == "new_lap"), current)
    )
    assert pipe.pull(pipe.ready)[-1] is current
    assert t.fit.previous is None
    if case == "ok":
        assert t.cache.prior is g
        assert t.cache.stamp == 1.913 and t.cache.age == 0
        assert current.prior is None and current.reusable(t.cache, 1.930)
    else:
        assert t.cache is initial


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
