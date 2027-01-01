from __future__ import annotations

import numpy as np

from site_signature.metrics import attribution_agreement, band_mass, interval_mass, time_importance


def make_attr(n_records: int = 4, length: int = 100, leads: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.abs(rng.normal(1.0, 0.1, size=(n_records, length, leads)))


def test_interval_mass_covers_the_record() -> None:
    attr = make_attr()
    spans = {
        "first": np.tile(np.array([0, 50]), (4, 1)),
        "second": np.tile(np.array([50, 100]), (4, 1)),
    }
    masses = interval_mass(attr, spans)
    assert abs(masses["first"] + masses["second"] - 1.0) < 1e-6


def test_interval_mass_is_sensitive_to_where_attribution_lives() -> None:
    attr = np.zeros((2, 100, 2))
    attr[:, 60:80, :] = 1.0
    spans = {"early": np.tile(np.array([0, 40]), (2, 1)), "late": np.tile(np.array([60, 80]), (2, 1))}
    masses = interval_mass(attr, spans)
    assert masses["late"] > 0.99
    assert masses["early"] < 0.01


def test_band_mass_shares_sum_to_one() -> None:
    attr = make_attr()
    shares = band_mass(attr, fs=100.0, bands=[(0.5, 4.0), (4.0, 8.0), (8.0, 15.0), (15.0, 40.0)])
    assert shares.shape == (4, 4)
    assert np.allclose(shares.sum(axis=1), 1.0, atol=1e-6)


def test_band_mass_tracks_the_dominant_frequency() -> None:
    length = 200
    fs = 100.0
    axis = np.arange(length) / fs
    slow = np.sin(2 * np.pi * 1.5 * axis)[None, :, None] * np.ones((2, length, 3))
    fast = np.sin(2 * np.pi * 20.0 * axis)[None, :, None] * np.ones((2, length, 3))
    bands = [(0.5, 4.0), (4.0, 8.0), (8.0, 15.0), (15.0, 40.0)]
    slow_share = band_mass(np.abs(slow), fs, bands)[0]
    fast_share = band_mass(np.abs(fast), fs, bands)[0]
    assert slow_share[0] > 0.9
    assert fast_share[3] > 0.9


def test_agreement_is_one_for_identical_maps() -> None:
    attr = make_attr()
    agreement = attribution_agreement(attr, attr.copy())
    assert agreement["pearson"] > 0.999
    assert agreement["cosine"] > 0.999
    assert agreement["topk_overlap"] == 1.0


def test_agreement_drops_for_unrelated_maps() -> None:
    left = make_attr(seed=1)
    right = make_attr(seed=2)
    agreement = attribution_agreement(left, right)
    assert abs(agreement["pearson"]) < 0.2
    assert agreement["topk_overlap"] < 0.6


def test_time_importance_shape() -> None:
    attr = make_attr()
    assert time_importance(attr).shape == (4, 100)
