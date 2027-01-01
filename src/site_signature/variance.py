from __future__ import annotations

import numpy as np


def eta_squared(values: np.ndarray, groups: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size == 0:
        return 0.0
    _, codes = np.unique(np.asarray(groups), return_inverse=True)
    grand = values.mean()
    total = float(((values - grand) ** 2).sum())
    if total <= 0.0:
        return 0.0
    counts = np.bincount(codes)
    sums = np.bincount(codes, weights=values)
    means = sums / np.maximum(counts, 1)
    between = float((counts * (means - grand) ** 2).sum())
    return between / total


def decompose(values: np.ndarray, cart: np.ndarray, subject: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).ravel()
    cart = np.asarray(cart)
    subject = np.asarray(subject)
    cart_share = eta_squared(values, cart)
    subject_share = eta_squared(values, subject)
    nested = np.char.add(np.char.add(cart.astype(str), "|"), subject.astype(str))
    joint_share = eta_squared(values, nested)
    return {
        "cart_share": cart_share,
        "subject_share": subject_share,
        "joint_share": joint_share,
        "subject_beyond_cart": max(subject_share - cart_share, 0.0),
        "joint_beyond_subject": max(joint_share - subject_share, 0.0),
        "residual_share": max(1.0 - joint_share, 0.0),
    }


def summarise(
    contributions: np.ndarray,
    cart: np.ndarray,
    subject: np.ndarray,
    feature_names: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    contributions = np.asarray(contributions, dtype=np.float64)
    if contributions.ndim == 1:
        contributions = contributions[:, None]
    names = feature_names or [f"feature_{index}" for index in range(contributions.shape[1])]
    return {
        name: decompose(contributions[:, index], cart, subject)
        for index, name in enumerate(names)
    }
