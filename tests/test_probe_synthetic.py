from __future__ import annotations

import numpy as np
import pandas as pd

from site_signature.io.synthetic import DEVICE_PROFILES, LEAD_FACTORS, make_cohort
from site_signature.io.synthetic import canonical
from site_signature.probe import cart_probe, spectral_fingerprint


def test_cohort_shapes_and_metadata() -> None:
    cohort = make_cohort(n_patients=12, records_per_patient=2, device_strength=0.5, seed=5)
    signals = np.asarray(cohort["signals"])
    assert signals.ndim == 3
    assert signals.shape[1:] == (1000, 12)
    assert len(cohort["labels"]) == len(cohort["devices"]) == len(cohort["patients"])
    assert set(np.unique(cohort["devices"])) <= set(DEVICE_PROFILES)
    assert LEAD_FACTORS.shape == (12,)


def test_device_strength_controls_device_separability() -> None:
    clean = make_cohort(n_patients=40, records_per_patient=2, device_strength=0.0, seed=7)
    stamped = make_cohort(n_patients=40, records_per_patient=2, device_strength=1.5, seed=7)
    clean_features = spectral_fingerprint(np.asarray(clean["signals"]), clean["fs"])
    stamped_features = spectral_fingerprint(np.asarray(stamped["signals"]), stamped["fs"])
    clean_probe = cart_probe(clean_features, np.asarray(clean["devices"]), np.asarray(clean["patients"]), n_splits=3, seed=1)
    stamped_probe = cart_probe(stamped_features, np.asarray(stamped["devices"]), np.asarray(stamped["patients"]), n_splits=3, seed=1)
    assert stamped_probe["auroc_ovr"] > clean_probe["auroc_ovr"]
    assert stamped_probe["auroc_ovr"] > 0.8


def test_canonical_frame_has_required_columns() -> None:
    cohort = make_cohort(n_patients=6, records_per_patient=2, seed=9)
    frame = canonical(cohort)
    for column in ("record_id", "patient_id", "device", "label", "timestamp", "cart", "site"):
        assert column in frame.columns
    assert pd.api.types.is_datetime64_any_dtype(frame["timestamp"])
