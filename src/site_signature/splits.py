from __future__ import annotations

import numpy as np


def patient_disjoint_folds(patient_ids: np.ndarray, n_folds: int = 10, seed: int = 1337) -> np.ndarray:
    patients = np.asarray(patient_ids)
    unique = np.unique(patients)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    fold_of_patient = np.empty(len(unique), dtype=int)
    fold_of_patient[order] = np.arange(len(unique)) % int(n_folds)
    lookup = dict(zip(unique.tolist(), fold_of_patient.tolist()))
    return np.array([lookup[value] for value in patients], dtype=int)


def group_disjoint_split(
    groups: np.ndarray, test_fraction: float = 0.2, seed: int = 1337
) -> tuple[np.ndarray, np.ndarray]:
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    n_test = max(int(round(float(test_fraction) * len(unique))), 1)
    test_groups = set(shuffled[:n_test].tolist())
    mask = np.array([value in test_groups for value in groups])
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def assert_disjoint(train_index: np.ndarray, test_index: np.ndarray, groups: np.ndarray) -> None:
    groups = np.asarray(groups)
    overlap = set(groups[np.asarray(train_index)].tolist()) & set(groups[np.asarray(test_index)].tolist())
    if overlap:
        raise AssertionError(f"group leakage between splits: {sorted(overlap)[:5]}")
