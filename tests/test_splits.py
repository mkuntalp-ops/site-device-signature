from __future__ import annotations

import numpy as np

from site_signature.splits import assert_disjoint, group_disjoint_split, patient_disjoint_folds


def test_patient_folds_are_disjoint() -> None:
    patients = np.repeat(np.array([f"p{index}" for index in range(60)]), 3)
    folds = patient_disjoint_folds(patients, n_folds=5, seed=11)
    assert set(folds.tolist()) == set(range(5))
    for fold in range(5):
        inside = set(patients[folds == fold].tolist())
        outside = set(patients[folds != fold].tolist())
        assert not inside & outside


def test_group_split_holds_out_whole_patients() -> None:
    patients = np.repeat(np.array([f"p{index}" for index in range(40)]), 4)
    train, test = group_disjoint_split(patients, test_fraction=0.25, seed=3)
    assert_disjoint(train, test, patients)
    assert len(test) > 0
    assert set(np.unique(patients[test])).isdisjoint(set(np.unique(patients[train])))


def test_same_seed_reproduces_splits() -> None:
    patients = np.array([f"p{index}" for index in range(50)])
    first = patient_disjoint_folds(patients, n_folds=4, seed=7)
    second = patient_disjoint_folds(patients, n_folds=4, seed=7)
    assert np.array_equal(first, second)
