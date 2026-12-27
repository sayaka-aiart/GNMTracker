"""Held-out improvements, inference equivalence and compatibility with old fits."""

from dataclasses import replace

import numpy as np
import pytest

from src import bundled_mapper
from src.calibration import Profile
from src.direct_mapper import FOCUS, DirectMapper, MapperOverride
from src.mapper_train import Take, _check_interactions, _select_interactions, fit
from src.outputs import INDEX, Motion
from src.response import BLEND
from tools.export_bundled_mapper import inference_only


def take(seed, n=800):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 383), "f")
    x[:, :10] = rng.uniform(-1, 1, (n, 10))
    y = np.zeros((n, 52), "f")
    # Independent columns and offsets expose permutations when writing the fit.
    for j, i in enumerate(FOCUS):
        y[:, i] = 0.25 + 0.035 * j + 0.12 * x[:, j] + 0.18 * x[:, j] * x[:, 9]
    # The auxiliary smile is observed directly, so its interaction with
    # the other expressions is identifiable from the projected labels.
    y[:, INDEX["mouthSmileLeft"]] = 0.4 + 0.33 * x[:, 9]
    y[:, INDEX["jawRight"]] = 0.032 * (1 + x[:, 1]) + 0.004 * x[:, 1] * x[:, 9]
    np.clip(y, 0, 1, out=y)
    reference = np.zeros_like(y)
    reference[:, INDEX["mouthSmileLeft"]] = y[:, INDEX["mouthSmileLeft"]]
    return Take(str(seed), x, y, reference, np.arange(n) * 16.7)


def test_final_fit_preserves_motion_order_gains_and_old_file_roundtrip(tmp_path):
    takes = [take(3), take(5), take(10)]
    model = fit(takes, kind="iphone", refit_all=True)
    assert model.approved[FOCUS].all()
    assert model.interactions is not None
    assert model.report["channels"]["jawRight"]["interactions"]
    independent = take(9, 65)
    expected = _check_interactions(takes, independent, model.center, model.scale)
    for m in (model, inference_only(model)):
        path = tmp_path / "active.npz"
        m.save(path)
        m = DirectMapper.load(path)
        actual = np.stack([m.predict(x) for x in independent.x])
        np.testing.assert_allclose(actual[:, FOCUS], expected, atol=1e-6)
        profile = Profile(iphone_axes=False)
        profile.gains[INDEX["jawLeft"]] = 0.5
        base = Motion.rest()
        result = MapperOverride(m).apply(base, independent.x[0], profile)
        expected_blend = np.where(m.approved, actual[0], 0)[BLEND] * profile.gains
        np.testing.assert_allclose(result.blend, expected_blend, atol=1e-6)
        assert MapperOverride(m).apply(base, None, profile) is base
    old = fit(takes[:2], kind="iphone", refit_all=True)
    assert old.interactions is None
    old.save(tmp_path / "v1.npz")
    restored = DirectMapper.load(tmp_path / "v1.npz")
    assert restored.interactions is None
    np.testing.assert_array_equal(restored.predict(takes[0].x[0]), old.predict(takes[0].x[0]))


def test_missing_labels_or_single_excursion_do_not_upgrade_small_jaw():
    takes = [take(4), take(6), take(7)]
    jaw = INDEX["jawRight"]
    for t in takes[1:]:
        t.y[:, jaw] *= 0.7  # Enough variance, but only one take reaches 5%.
    takes[1].y[:, INDEX["cheekPuff"]] = np.nan
    model = fit(takes, kind="iphone", refit_all=True)
    assert not model.approved[jaw]
    assert not model.report["channels"]["cheekPuff"].get("interactions")
    assert model.interactions is not None
    assert not model.interactions.weights[:, FOCUS == INDEX["cheekPuff"]].any()
    assert not model.interactions.weights[:, ~model.approved[FOCUS]].any()


def test_rejects_pooled_regression_even_for_perfect_individual_correlation():
    takes = [take(i) for i in range(3)]
    y = np.concatenate([t.y for t in takes])
    w = np.zeros_like(y)
    candidate = np.full((len(w), len(FOCUS)), np.nan)
    candidate[:, 0] = y[:, FOCUS[0]]
    old_score = {"r": 0.90}
    stats = {"jawLeft": {"standard": {"mae": 0.2}}}
    chosen, score = _select_interactions(
        takes, y, w, candidate, stats, lambda _: {"r": 0.89}, old_score
    )
    assert not chosen.any() and not w.any() and score == old_score


def test_reject_malformed_or_inactive_interaction_terms(tmp_path):
    model = bundled_mapper.load()
    t = model.interactions
    path = tmp_path / "bad.npz"
    for broken in (
        replace(t, projection=t.projection[:-1]),
        replace(t, weights=t.weights[:, :-1]),
        replace(t, projection=np.full_like(t.projection, np.inf)),
    ):
        replace(model, interactions=broken).save(path)
        with pytest.raises(ValueError):
            DirectMapper.load(path)
    model.approved[FOCUS[0]] = False
    model.save(path)
    with pytest.raises(ValueError):
        DirectMapper.load(path)
    safe = inference_only(model)
    assert not safe.interactions.weights[:, 0].any()
