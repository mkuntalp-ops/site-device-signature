from __future__ import annotations

import numpy as np

from site_signature.monitor import detection_auroc, drift_score, entropy, feature_drift
from site_signature.variance import decompose, eta_squared, summarise


def test_eta_squared_recovers_planted_group_effect() -> None:
    rng = np.random.default_rng(0)
    groups = np.repeat(np.array(["a", "b", "c"]), 200)
    values = rng.normal(0.0, 1.0, size=groups.size)
    values[groups == "a"] += 5.0
    assert eta_squared(values, groups) > 0.4
    shuffled = rng.permutation(values)
    assert eta_squared(shuffled, groups) < 0.05


def test_decompose_splits_cart_and_subject_variance() -> None:
    rng = np.random.default_rng(1)
    carts = np.repeat(np.array(["d1", "d2", "d3", "d4"]), 50)
    subjects = np.array([f"s{index // 5}" for index in range(carts.size)])
    values = rng.normal(0.0, 0.1, size=carts.size)
    values[carts == "d1"] += 3.0
    result = decompose(values, carts, subjects)
    assert result["cart_share"] > 0.5
    assert 0.0 <= result["residual_share"] <= 1.0
    assert result["subject_beyond_cart"] >= 0.0


def test_summarise_returns_one_entry_per_feature() -> None:
    rng = np.random.default_rng(2)
    values = rng.normal(0.0, 1.0, size=(100, 3))
    carts = np.repeat(np.array(["d1", "d2"]), 50)
    subjects = np.array([f"s{index // 10}" for index in range(100)])
    result = summarise(values, carts, subjects, feature_names=["p", "qrs", "t"])
    assert set(result) == {"p", "qrs", "t"}


def test_feature_drift_is_zero_for_same_distribution() -> None:
    rng = np.random.default_rng(3)
    reference = rng.normal(0.0, 1.0, size=(400, 3))
    same = rng.normal(0.0, 1.0, size=(400, 3))
    shifted = rng.normal(3.0, 1.0, size=(400, 3))
    small = feature_drift(reference, same).mean()
    large = feature_drift(reference, shifted).mean()
    assert small < 0.05
    assert large > 0.6


def test_drift_score_reports_attribution_and_confidence_terms() -> None:
    rng = np.random.default_rng(4)
    reference = rng.normal(0.0, 1.0, size=(100, 4))
    target = rng.normal(2.0, 1.0, size=(100, 4))
    reference_probs = np.full((100, 3), 1.0 / 3.0)
    target_probs = np.tile(np.array([[0.7, 0.2, 0.1]]), (100, 1))
    scores = drift_score(reference, target, reference_probs, target_probs)
    assert scores["attribution_drift_mean"] > 0.5
    assert "entropy_shift" in scores
    assert "confidence_shift" in scores


def test_entropy_ordering() -> None:
    peaked = np.array([[0.97, 0.01, 0.01, 0.01]])
    flat = np.array([[0.25, 0.25, 0.25, 0.25]])
    assert entropy(peaked)[0] < entropy(flat)[0]


def test_detection_auroc_is_one_for_separated_scores() -> None:
    scores = np.array([0.01, 0.02, 0.9, 0.95])
    degraded = np.array([False, False, True, True])
    assert detection_auroc(scores, degraded) == 1.0
    assert detection_auroc(scores, ~degraded) == 0.0


def test_detection_auroc_handles_single_class() -> None:
    scores = np.array([0.1, 0.2])
    assert np.isnan(detection_auroc(scores, np.array([True, True])))
