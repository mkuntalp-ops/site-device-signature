from __future__ import annotations

import numpy as np


def _histogram_js(left: np.ndarray, right: np.ndarray, bins: int = 20) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.size == 0 or right.size == 0:
        return 0.0
    low = float(min(left.min(), right.min()))
    high = float(max(left.max(), right.max()))
    if not np.isfinite(low) or not np.isfinite(high) or high - low < 1e-12:
        return 0.0
    edges = np.linspace(low, high, int(bins) + 1)
    p, _ = np.histogram(left, bins=edges, density=False)
    q, _ = np.histogram(right, bins=edges, density=False)
    p = p / max(p.sum(), 1)
    q = q / max(q.sum(), 1)
    midpoint = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        term_p = np.where(p > 0, p * np.log2(p / np.where(midpoint > 0, midpoint, 1)), 0.0)
        term_q = np.where(q > 0, q * np.log2(q / np.where(midpoint > 0, midpoint, 1)), 0.0)
    return float(max(0.5 * (term_p.sum() + term_q.sum()), 0.0))


def feature_drift(reference: np.ndarray, target: np.ndarray, bins: int = 20) -> np.ndarray:
    reference = np.asarray(reference, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if reference.ndim == 1:
        reference = reference[:, None]
    if target.ndim == 1:
        target = target[:, None]
    width = min(reference.shape[1], target.shape[1])
    return np.array(
        [_histogram_js(reference[:, index], target[:, index], bins) for index in range(width)]
    )


def entropy(probs: np.ndarray) -> np.ndarray:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return -(probs * np.log(probs)).sum(axis=1)


def drift_score(
    reference_attribution_features: np.ndarray,
    target_attribution_features: np.ndarray,
    reference_probs: np.ndarray | None = None,
    target_probs: np.ndarray | None = None,
) -> dict[str, float]:
    attribution = feature_drift(reference_attribution_features, target_attribution_features)
    scores = {
        "attribution_drift_mean": float(np.mean(attribution)),
        "attribution_drift_max": float(np.max(attribution)) if attribution.size else 0.0,
    }
    if reference_probs is not None and target_probs is not None:
        scores["entropy_shift"] = float(
            abs(float(np.mean(entropy(target_probs))) - float(np.mean(entropy(reference_probs))))
        )
        reference_confidence = np.asarray(reference_probs).max(axis=1)
        target_confidence = np.asarray(target_probs).max(axis=1)
        scores["confidence_shift"] = float(
            abs(float(np.mean(target_confidence)) - float(np.mean(reference_confidence)))
        )
    return scores


def detection_auroc(scores: np.ndarray, degraded: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64).ravel()
    degraded = np.asarray(degraded, dtype=bool).ravel()
    positives = scores[degraded]
    negatives = scores[~degraded]
    if positives.size == 0 or negatives.size == 0:
        return float("nan")
    comparisons = (positives[:, None] > negatives[None, :]).astype(np.float64)
    ties = 0.5 * (positives[:, None] == negatives[None, :]).astype(np.float64)
    return float((comparisons + ties).mean())
